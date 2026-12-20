"""3D two-group neutronics PINN model.

Input:  (x, y, z, t, rod_norm, C_B_norm, T_F_norm, T_M_norm) — 8 columns
Output: [φ₁, φ₂, C₁..C₆] — fast/thermal flux + 6 precursor concentrations

Architecture:
    (x,y,z) → FourierFeature3D ──┐
    t       → TimeEmbedding   ──┤
    rod_norm                   ──┤
    C_B_norm                   ──┼→ Concat → MLP(SiLU) → softplus → 8 outputs
    T_F_norm                   ──┤
    T_M_norm                   ──┘
"""

import math
from typing import Dict, Any

import torch
import torch.nn as nn

from pinn_models.base_pinn import BasePINN


class FourierFeature3D(nn.Module):
    """Random Fourier feature encoding for 3D spatial coordinates."""

    def __init__(self, n_frequencies: int = 8, sigma: float = 1.0):
        super().__init__()
        self.B = nn.Parameter(
            torch.randn(n_frequencies, 3) * sigma, requires_grad=False
        )
        self.output_dim = 2 * n_frequencies

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        proj = xyz @ self.B.T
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


class Neutronics3DPINN(BasePINN):
    """3D two-group neutron diffusion PINN with delayed neutron precursors.

    Architecture:
        FourierFeature3D(x,y,z) + SinusoidalTimeEmbedding(t)
        + normalized(rod, C_B, T_F, T_M) → MLP → softplus → [φ₁, φ₂, C₁..C₆]

    All outputs use softplus to enforce positivity.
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
        self.n_outputs = 8  # φ₁, φ₂, C₁..C₆

        self.fourier = FourierFeature3D(n_frequencies, sigma=fourier_sigma)
        self.time_enc = SinusoidalTimeEmbedding(n_time_freq, T_max=T_max)

        # Scalar parameter normalization constants
        self.register_buffer("rod_center", torch.tensor([114.0]))
        self.register_buffer("rod_scale", torch.tensor([114.0]))
        self.register_buffer("C_B_center", torch.tensor([1200.0]))
        self.register_buffer("C_B_scale", torch.tensor([1200.0]))
        self.register_buffer("T_F_center", torch.tensor([900.0]))
        self.register_buffer("T_F_scale", torch.tensor([300.0]))
        self.register_buffer("T_M_center", torch.tensor([583.0]))
        self.register_buffer("T_M_scale", torch.tensor([100.0]))

        input_dim = self.fourier.output_dim + self.time_enc.output_dim + 4

        act = {"silu": nn.SiLU(), "gelu": nn.GELU(), "tanh": nn.Tanh()}[activation]

        layers = []
        prev_dim = input_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(act)
            prev_dim = hidden_dim

        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, self.n_outputs)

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
            inputs: (N, 8) tensor of (x, y, z, t, rod_norm, C_B_norm,
                    T_F_norm, T_M_norm)
                    units: [cm, cm, cm, s, -, -, -, -]
                    rod_norm = (rod_steps - 114) / 114
                    C_B_norm = (C_B - 1200) / 1200
                    T_F_norm = (T_F - 900) / 300
                    T_M_norm = (T_M - 583) / 100

        Returns:
            outputs: (N, 8) tensor [φ₁, φ₂, C₁, C₂, C₃, C₄, C₅, C₆]
                     all positive via softplus
        """
        f_spatial = self.fourier(inputs[:, 0:3])          # (N, 2*n_freq)
        f_time = self.time_enc(inputs[:, 3:4])             # (N, 2*n_time_freq)

        rod_norm = (inputs[:, 4:5] - self.rod_center) / self.rod_scale
        cb_norm = (inputs[:, 5:6] - self.C_B_center) / self.C_B_scale
        tf_norm = (inputs[:, 6:7] - self.T_F_center) / self.T_F_scale
        tm_norm = (inputs[:, 7:8] - self.T_M_center) / self.T_M_scale

        f = torch.cat([f_spatial, f_time,
                       rod_norm, cb_norm, tf_norm, tm_norm], dim=-1)
        h = self.body(f)
        raw = self.head(h)
        return nn.functional.softplus(raw)

    def get_input_spec(self) -> Dict[str, Any]:
        return {
            "variables": ["x", "y", "z", "t", "rod_norm", "C_B_norm",
                         "T_F_norm", "T_M_norm"],
            "shapes": {v: (None, 1) for v in
                       ["x", "y", "z", "t", "rod_norm", "C_B_norm",
                        "T_F_norm", "T_M_norm"]},
            "description": (
                "3D spatial coordinates (x,y,z) in cm + time t in s + "
                "normalized control params: rod_norm, C_B_norm, T_F_norm, T_M_norm. "
                "Cylinder domain r < R_extrap=174 cm, |z| < H_extrap/2=187 cm."
            ),
        }

    def get_output_spec(self) -> Dict[str, Any]:
        return {
            "variables": ["phi_fast", "phi_thermal", "C1", "C2", "C3", "C4", "C5", "C6"],
            "shapes": {
                "phi_fast": (None, 1),
                "phi_thermal": (None, 1),
                "C1": (None, 1),
                "C2": (None, 1),
                "C3": (None, 1),
                "C4": (None, 1),
                "C5": (None, 1),
                "C6": (None, 1),
            },
            "description": (
                "Fast/thermal neutron flux φ₁,φ₂ > 0 and "
                "6-group delayed neutron precursor concentrations C_i > 0"
            ),
        }
