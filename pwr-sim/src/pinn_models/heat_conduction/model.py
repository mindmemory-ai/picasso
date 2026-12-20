"""2D axisymmetric transient heat conduction PINN model.

Input:  (r, z, t, q_norm, T_clad_norm) — 5 columns
Output: T_F — fuel temperature [K]

Architecture:
    (r,z)     → FourierFeature2D ──┐
    t         → TimeEmbedding    ──┤
    q_norm                        ──┤
    T_clad_norm                   ──┼→ Concat → MLP(SiLU) → softplus → T_F
"""

import math
from typing import Dict, Any

import torch
import torch.nn as nn

from pinn_models.base_pinn import BasePINN


class FourierFeature2D(nn.Module):
    """Random Fourier feature encoding for 2D (r, z) coordinates."""

    def __init__(self, n_frequencies: int = 8, sigma: float = 1.0):
        super().__init__()
        self.B = nn.Parameter(
            torch.randn(n_frequencies, 2) * sigma, requires_grad=False
        )
        self.output_dim = 2 * n_frequencies

    def forward(self, rz: torch.Tensor) -> torch.Tensor:
        proj = rz @ self.B.T
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal time embedding for scalar t input.

    t → [cos(ω₁·t), sin(ω₁·t), ..., cos(ωₙ·t), sin(ωₙ·t)]
    ω_i = 2π / T_i with geometrically spaced periods.
    """

    def __init__(self, n_frequencies: int = 4, T_max: float = 10.0):
        super().__init__()
        # Geometrically spaced frequencies from 1/T_max to Nyquist
        freqs = torch.logspace(
            math.log10(1.0 / T_max), math.log10(10.0), n_frequencies
        )
        self.omega = nn.Parameter(2 * math.pi * freqs, requires_grad=False)
        self.output_dim = 2 * n_frequencies

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        proj = t @ self.omega.unsqueeze(0)  # (N, 1) @ (1, F) → (N, F)
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)


class HeatConductionPINN(BasePINN):
    """Fuel rod transient heat conduction PINN — 2D axisymmetric (r, z, t).

    Architecture:
        FourierFeature2D(r,z) + SinusoidalTimeEmbedding(t)
        + normalized(q''', T_clad) → MLP → T_F
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        n_layers: int = 6,
        n_frequencies: int = 8,
        fourier_sigma: float = 1.0,
        n_time_freq: int = 4,
        T_max: float = 10.0,
        activation: str = "silu",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.n_frequencies = n_frequencies

        self.spatial_enc = FourierFeature2D(n_frequencies, sigma=fourier_sigma)
        self.time_enc = SinusoidalTimeEmbedding(n_time_freq, T_max=T_max)

        # Scalar parameter normalization constants
        self.register_buffer("q_center", torch.tensor([100.0]))
        self.register_buffer("q_scale", torch.tensor([50.0]))
        self.register_buffer("T_clad_center", torch.tensor([600.0]))
        self.register_buffer("T_clad_scale", torch.tensor([30.0]))

        input_dim = self.spatial_enc.output_dim + self.time_enc.output_dim + 2

        act = {"silu": nn.SiLU(), "gelu": nn.GELU(), "tanh": nn.Tanh()}[activation]

        layers = []
        prev_dim = input_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(act)
            prev_dim = hidden_dim

        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=0.8)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            inputs: (N, 5) tensor of (r, z, t, q_norm, T_clad_norm)
                    q_norm = (q''' - 100) / 50  [q''' in W/cm³]
                    T_clad_norm = (T_clad - 600) / 30

        Returns:
            T: (N, 1) fuel temperature [K], positive via softplus
        """
        f_spatial = self.spatial_enc(inputs[:, 0:2])          # (N, 2*n_freq)
        f_time = self.time_enc(inputs[:, 2:3])                 # (N, 2*n_time_freq)

        q_norm = (inputs[:, 3:4] - self.q_center) / self.q_scale
        tc_norm = (inputs[:, 4:5] - self.T_clad_center) / self.T_clad_scale

        f = torch.cat([f_spatial, f_time, q_norm, tc_norm], dim=-1)
        h = self.body(f)
        return nn.functional.softplus(self.head(h))

    def get_input_spec(self) -> Dict[str, Any]:
        return {
            "variables": ["r", "z", "t", "q_norm", "T_clad_norm"],
            "shapes": {v: (None, 1) for v in ["r", "z", "t", "q_norm", "T_clad_norm"]},
            "description": (
                "2D cylindrical coordinates (r,z) in cm + time t in s + "
                "normalized heat source and clad temperature. "
                "r ∈ [0, R_pellet≈0.41], z ∈ [0, H_active≈366], t ∈ [0, T_max]"
            ),
        }

    def get_output_spec(self) -> Dict[str, Any]:
        return {
            "variables": ["T_F"],
            "shapes": {"T_F": (None, 1)},
            "description": "Fuel temperature T_F(r,z,t) > 0 [K]",
        }
