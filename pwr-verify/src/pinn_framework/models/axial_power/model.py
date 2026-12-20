"""
AxialPowerPINN — Predicts ΔF_z(z,t) deviation from ideal cosine axial power shape.

Architecture:
  1. Fourier Feature Encoding on (z, t) → 24 dims
  2. Scalar inputs (ρ_ext, T_f, T_m) concatenated → 27 dims
  3. MLP: 6 layers × 128, Swish, LayerNorm, skip connections
  4. Output: scalar ΔF_z(z,t) — dimensionless deviation from cosine

The ideal axial power shape for a bare cylindrical reactor:
  F_z^cos(z) = cos(π(z - H/2) / H_ext)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Tuple

from pinn_framework.base_model import BasePINN


class AxialPowerPINN(BasePINN):
    """PINN for axial power shape deviation from ideal cosine.

    Input: (z_norm, t_norm, rho_ext_norm, T_f_norm, T_m_norm)
    Output: ΔF_z(z,t) — dimensionless, typically |ΔF_z| ≤ 0.3
    """

    def __init__(self, n_frequencies: int = 6, hidden_dim: int = 128,
                 n_layers: int = 6):
        super().__init__()
        self.n_frequencies = n_frequencies
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        # Fourier encoding for (z, t)
        freqs = 2.0 ** torch.arange(n_frequencies) * torch.pi
        self.register_buffer('B', freqs.view(1, 1, -1).expand(2, 1, -1).clone())
        fourier_dim = 2 * 2 * n_frequencies  # 24

        # Total input: Fourier(z,t) + 3 scalar params = 27
        input_dim = fourier_dim + 3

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

    def _fourier_encode(self, z_norm: torch.Tensor, t_norm: torch.Tensor
                        ) -> torch.Tensor:
        """Encode (z,t) with Fourier features. [..., 2] -> [..., 24]."""
        x = torch.stack([z_norm, t_norm], dim=-1)
        proj = torch.einsum('...d,dmL->...dmL', x, self.B)
        proj = proj.squeeze(-2)
        encoded = torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)
        return encoded.flatten(-2)

    def forward(self, z_norm: torch.Tensor, t_norm: torch.Tensor,
                rho_ext_norm: torch.Tensor, T_f_norm: torch.Tensor,
                T_m_norm: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            z_norm: normalized z in [0,1], any shape
            t_norm: normalized t in [0,1], same shape
            rho_ext_norm: normalized external reactivity, same shape
            T_f_norm: normalized fuel temperature, same shape
            T_m_norm: normalized coolant temperature, same shape

        Returns:
            ΔF_z(z,t), same shape as inputs, dimensionless
        """
        fourier = self._fourier_encode(z_norm, t_norm)
        scalars = torch.stack([rho_ext_norm, T_f_norm, T_m_norm], dim=-1)
        x = torch.cat([fourier, scalars], dim=-1)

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

        return self.output_layer(h).squeeze(-1)

    def get_input_spec(self) -> Dict[str, Any]:
        return {
            'variables': ['z_norm', 't_norm', 'rho_ext_norm', 'T_f_norm', 'T_m_norm'],
            'shapes': {v: 'any' for v in ['z_norm', 't_norm', 'rho_ext_norm', 'T_f_norm', 'T_m_norm']},
            'description': (
                'Normalized axial position z/H [0,1], time t/t_max [0,1], '
                'external reactivity ρ_ext/ρ_range [-1,1], '
                'fuel temperature anomaly (T_f-T_f_nom)/T_f_range [-1,1], '
                'coolant temperature anomaly (T_m-T_m_nom)/T_m_range [-1,1].'
            ),
        }

    def get_output_spec(self) -> Dict[str, Any]:
        return {
            'variables': ['delta_F_z'],
            'shapes': {'delta_F_z': 'same as input'},
            'description': (
                'Deviation from ideal cosine axial power shape, dimensionless. '
                'Typically |ΔF_z| ≤ 0.3 for normal operation.'
            ),
        }
