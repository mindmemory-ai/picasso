"""
FuelRadialPINN — Predicts T_f(r,z,t) in a cylindrical UO2 fuel pellet.

Architecture:
  1. Fourier Feature Encoding on (r, z, t) → 36 dims
  2. Volumetric heat source q''' concatenated → 37 dims
  3. MLP: 6 layers × 128, Swish, LayerNorm, skip connections
  4. Output: scalar T_f(r,z,t) in Kelvin

Solves: rho*cp*dT/dt = (1/r)*d/dr(r*k_f*dT/dr) + q'''
BC: dT/dr|_{r=0} = 0, -k_f*dT/dr|_{r=R} = h_gap*(T(R) - T_clad)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any

from pinn_framework.base_model import BasePINN


class FuelRadialPINN(BasePINN):
    """PINN for radial temperature distribution in a UO2 fuel pellet.

    Input: (r_norm, z_norm, t_norm, q_norm)
    Output: T_f(r,z,t) in Kelvin
    """

    def __init__(self, n_frequencies: int = 6, hidden_dim: int = 128,
                 n_layers: int = 6,
                 T_scale: tuple = (700.0, 2800.0)):
        """
        Args:
            n_frequencies: Fourier feature frequencies
            hidden_dim: hidden layer width
            n_layers: number of hidden layers
            T_scale: (T_offset, T_range) -> output = raw * T_range + T_offset
        """
        super().__init__()
        self.T_offset, self.T_range = T_scale

        # Fourier encoding for (r, z, t)
        freqs = 2.0 ** torch.arange(n_frequencies) * torch.pi
        self.register_buffer('B', freqs.view(1, 1, -1).expand(3, 1, -1).clone())
        fourier_dim = 2 * 3 * n_frequencies  # 36

        # Total input: Fourier(r,z,t) + q''' = 37
        input_dim = fourier_dim + 1

        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.hidden_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        for i in range(n_layers):
            in_f = hidden_dim + (input_dim if i > 0 and i % 2 == 0 else 0)
            self.hidden_layers.append(nn.Linear(in_f, hidden_dim))
            self.layer_norms.append(nn.LayerNorm(hidden_dim))

        self.output_layer = nn.Linear(hidden_dim, 1)
        self.U = nn.Linear(input_dim, hidden_dim)
        self.V = nn.Linear(input_dim, hidden_dim)

    def _fourier_encode(self, r_norm, z_norm, t_norm):
        """Encode (r,z,t) with Fourier features. [..., 3] -> [..., 36]."""
        x = torch.stack([r_norm, z_norm, t_norm], dim=-1)
        proj = torch.einsum('...d,dmL->...dmL', x, self.B)
        proj = proj.squeeze(-2)
        encoded = torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)
        return encoded.flatten(-2)

    def forward(self, r_norm: torch.Tensor, z_norm: torch.Tensor,
                t_norm: torch.Tensor, q_norm: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            r_norm: normalized radius r/R_pellet in [0,1]
            z_norm: normalized axial position z/H in [0,1]
            t_norm: normalized time t/t_max in [0,1]
            q_norm: normalized heat source q'''/q_max in [0,1]

        Returns:
            T_f(r,z,t) in Kelvin
        """
        fourier = self._fourier_encode(r_norm, z_norm, t_norm)
        x = torch.cat([fourier, q_norm.unsqueeze(-1)], dim=-1)

        Ux = self.U(x)
        Vx = self.V(x)
        h = self.input_layer(x)
        h = h * Ux + (1 - h) * Vx

        for i, (layer, ln) in enumerate(zip(self.hidden_layers, self.layer_norms)):
            if i > 0 and i % 2 == 0:
                h_flat = h.flatten(0, -2)
                x_flat = x.flatten(0, -2).expand(h_flat.shape[0], -1)
                h_in = torch.cat([h_flat, x_flat], dim=-1).view(*h.shape[:-1], -1)
            else:
                h_in = h
            h = layer(h_in)
            h = ln(h)
            h = F.silu(h)

        raw = self.output_layer(h).squeeze(-1)
        return raw * self.T_range + self.T_offset

    def get_input_spec(self) -> Dict[str, Any]:
        return {
            'variables': ['r_norm', 'z_norm', 't_norm', 'q_norm'],
            'shapes': {v: 'any' for v in ['r_norm', 'z_norm', 't_norm', 'q_norm']},
            'description': (
                'Normalized radius r/R [0,1], axial position z/H [0,1], '
                'time t/t_max [0,1], volumetric heat rate q_heat/q_max [0,1].'
            ),
        }

    def get_output_spec(self) -> Dict[str, Any]:
        return {
            'variables': ['T_f'],
            'shapes': {'T_f': 'same as input'},
            'description': (
                'Fuel temperature T_f(r,z,t) in Kelvin. Range ~700-3120K '
                'for normal operation; >2800K indicates centerline melt risk.'
            ),
        }
