"""2D single-group neutronics PINN model.

Input:  (x, y) — 2D spatial coordinates [cm]
Output: φ(x, y) — scalar neutron flux

Uses Fourier feature encoding for spatial frequencies, followed by
a configurable MLP with sinusoidal activation.
"""

import math
from typing import Dict, Any, Optional

import torch
import torch.nn as nn

from pinn_models.base_pinn import BasePINN


class FourierFeature2D(nn.Module):
    """Random Fourier feature encoding for 2D spatial coordinates.

    Projects (x,y) onto n_frequencies random directions B_i ~ N(0, sigma²),
    then applies [cos, sin] to each projection:
        γ(x,y) = [cos(B₁·[x,y]), sin(B₁·[x,y]), ..., cos(Bₙ·[x,y]), sin(Bₙ·[x,y])]
    Output dimension = 2 * n_frequencies.
    """

    def __init__(self, n_frequencies: int = 6, sigma: float = 1.0):
        super().__init__()
        # (n_frequencies, 2) — random projection directions
        self.B = nn.Parameter(
            torch.randn(n_frequencies, 2) * sigma,
            requires_grad=False,
        )
        self.output_dim = 2 * n_frequencies

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        # xy: (N, 2); proj: (N, n_frequencies)
        proj = xy @ self.B.T
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)


class Neutronics2DPINN(BasePINN):
    """2D single-group neutron diffusion PINN.

    Architecture:
        FourierFeature2D → MLP(hidden_dim, n_layers, SiLU) → softplus → φ
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        n_layers: int = 6,
        n_frequencies: int = 8,
        fourier_sigma: float = 0.5,
        activation: str = "silu",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.n_frequencies = n_frequencies

        # Spatial encoding
        self.fourier = FourierFeature2D(n_frequencies, sigma=fourier_sigma)
        input_dim = self.fourier.output_dim  # 4 * n_frequencies

        # MLP body
        layers = []
        prev_dim = input_dim
        act = {"silu": nn.SiLU(), "gelu": nn.GELU(), "tanh": nn.Tanh()}[activation]

        for _ in range(n_layers):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(act)
            prev_dim = hidden_dim

        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, 1)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=0.8)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            xy: (N, 2) tensor of (x, y) coordinates [cm]

        Returns:
            phi: (N, 1) tensor of scalar flux (positive via softplus)
        """
        f = self.fourier(xy)
        h = self.body(f)
        phi = nn.functional.softplus(self.head(h))
        return phi

    def get_input_spec(self) -> Dict[str, Any]:
        return {
            "variables": ["x", "y"],
            "shapes": {"x": (None, 1), "y": (None, 1)},
            "description": "2D spatial coordinates (x,y) in cm, "
                           "disk domain r < R_extrap = 154 cm",
        }

    def get_output_spec(self) -> Dict[str, Any]:
        return {
            "variables": ["phi"],
            "shapes": {"phi": (None, 1)},
            "description": "Scalar neutron flux φ(x,y) > 0",
        }
