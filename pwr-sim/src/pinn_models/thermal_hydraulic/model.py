"""1D axial transient thermal-hydraulic PINN model.

Input:  (z, t, T_in, m_dot, q_wall_norm, F_z) — 6 columns
Output: T_M — coolant temperature [K]

Architecture:
    z → FourierFeature1D ──┐
    t → TimeEmbedding   ──┤
    T_in (normalized)   ──┤
    m_dot (normalized)  ──┼→ Concat → MLP(SiLU) → softplus → T_M
    q_wall_norm         ──┤
    F_z                 ──┘
"""

import math
from typing import Dict, Any

import torch
import torch.nn as nn

from pinn_models.base_pinn import BasePINN


class FourierFeature1D(nn.Module):
    """Random Fourier feature encoding for 1D (z) coordinate."""

    def __init__(self, n_frequencies: int = 8, sigma: float = 1.0):
        super().__init__()
        self.B = nn.Parameter(
            torch.randn(n_frequencies, 1) * sigma, requires_grad=False
        )
        self.output_dim = 2 * n_frequencies

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = x @ self.B.T
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal time embedding for scalar t input."""

    def __init__(self, n_frequencies: int = 4, T_max: float = 10.0):
        super().__init__()
        freqs = torch.logspace(
            math.log10(1.0 / T_max), math.log10(10.0), n_frequencies
        )
        self.omega = nn.Parameter(2 * math.pi * freqs, requires_grad=False)
        self.output_dim = 2 * n_frequencies

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        proj = t @ self.omega.unsqueeze(0)
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)


class ThermalHydraulicPINN(BasePINN):
    """Coolant channel thermal-hydraulic PINN — 1D axial (z, t).

    Architecture:
        FourierFeature1D(z) + SinusoidalTimeEmbedding(t)
        + normalized(T_in, m_dot, q_wall, F_z) → MLP → T_M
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

        self.spatial_enc = FourierFeature1D(n_frequencies, sigma=fourier_sigma)
        self.time_enc = SinusoidalTimeEmbedding(n_time_freq, T_max=T_max)

        # Scalar parameter normalization constants
        self.register_buffer("T_in_center", torch.tensor([560.0]))
        self.register_buffer("T_in_scale", torch.tensor([20.0]))
        self.register_buffer("m_dot_center", torch.tensor([18500.0]))
        self.register_buffer("m_dot_scale", torch.tensor([5000.0]))
        self.register_buffer("q_wall_center", torch.tensor([0.65]))
        self.register_buffer("q_wall_scale", torch.tensor([0.3]))
        self.register_buffer("F_z_center", torch.tensor([1.55]))
        self.register_buffer("F_z_scale", torch.tensor([0.5]))

        input_dim = self.spatial_enc.output_dim + self.time_enc.output_dim + 4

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
            inputs: (N, 6) tensor of (z, t, T_in, m_dot, q_wall_norm, F_z)
                    [m, s, K, kg/s, MW/m², -]

        Returns:
            T: (N, 1) coolant temperature [K], positive via softplus
        """
        f_spatial = self.spatial_enc(inputs[:, 0:1])       # (N, 2*n_freq)
        f_time = self.time_enc(inputs[:, 1:2])              # (N, 2*n_time_freq)

        T_in_norm = (inputs[:, 2:3] - self.T_in_center) / self.T_in_scale
        m_dot_norm = (inputs[:, 3:4] - self.m_dot_center) / self.m_dot_scale
        q_wall_norm = (inputs[:, 4:5] - self.q_wall_center) / self.q_wall_scale
        F_z_norm = (inputs[:, 5:6] - self.F_z_center) / self.F_z_scale

        f = torch.cat([f_spatial, f_time,
                       T_in_norm, m_dot_norm, q_wall_norm, F_z_norm], dim=-1)
        h = self.body(f)
        return nn.functional.softplus(self.head(h))

    def get_input_spec(self) -> Dict[str, Any]:
        return {
            "variables": ["z", "t", "T_in", "m_dot", "q_wall_norm", "F_z"],
            "shapes": {v: (None, 1) for v in
                       ["z", "t", "T_in", "m_dot", "q_wall_norm", "F_z"]},
            "description": (
                "1D axial coordinate z [m] + time t [s] + inlet temperature T_in [K] "
                "+ mass flow rate m_dot [kg/s] + wall heat flux q_wall [MW/m²] "
                "+ axial peaking factor F_z [-]. z ∈ [0, H_active≈3.66]."
            ),
        }

    def get_output_spec(self) -> Dict[str, Any]:
        return {
            "variables": ["T_M"],
            "shapes": {"T_M": (None, 1)},
            "description": "Coolant temperature T_M(z,t) > 0 [K]",
        }
