"""LoopCoolantPINN — Full-loop 1D thermal-hydraulic convection PINN.

Predicts T(s,t) along the full 37m primary loop with multi-section physics:
  - Core (0-4m):      heated by fuel rods
  - Hot leg (4-10m):  adiabatic transport
  - SG primary (10-20m): cooled by steam generator
  - Crossover (20-25m): adiabatic pipe
  - Pump (25-27m):     small frictional heating
  - Cold leg (27-33m): adiabatic transport
  - Core inlet (33-37m): connects back to core inlet (periodic BC)

Architecture:
  1. Fourier Feature Encoding on (s, t) → 24 dims
  2. Section embedding (0-5) → 8 dims
  3. Total input 32 dims → Modified MLP (8 layers × 128, Swish, LayerNorm)
  4. Output: scalar T(s,t) in Kelvin
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any

from pinn_framework.base_model import BasePINN


class LoopCoolantPINN(BasePINN):
    """PINN for full-loop 1D convection temperature field.

    Input: (s_norm, t_norm, section_id)
    Output: T(s,t) in Kelvin
    """

    def __init__(self, n_frequencies: int = 6, hidden_dim: int = 128,
                 n_layers: int = 8, n_sections: int = 7,
                 T_offset: float = 560.0, T_scale: float = 10.0):
        super().__init__()
        self.n_frequencies = n_frequencies
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.n_sections = n_sections
        self.T_offset = T_offset
        self.T_scale = T_scale

        # Fourier encoding for (s, t)
        freqs = 2.0 ** torch.arange(n_frequencies) * torch.pi
        self.register_buffer('B', freqs.view(1, 1, -1).expand(2, 1, -1).clone())
        fourier_dim = 2 * 2 * n_frequencies  # 24

        # Section embedding
        self.section_embed = nn.Embedding(n_sections, 8)

        # Total input: Fourier(s,t) + section_embed = 24 + 8 = 32
        input_dim = fourier_dim + 8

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

    def _fourier_encode(self, s_norm: torch.Tensor, t_norm: torch.Tensor
                        ) -> torch.Tensor:
        """Encode (s,t) with Fourier features. [..., 2] → [..., 24]."""
        x = torch.stack([s_norm, t_norm], dim=-1)
        proj = torch.einsum('...d,dmL->...dmL', x, self.B)
        proj = proj.squeeze(-2)
        encoded = torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)
        return encoded.flatten(-2)

    def forward(self, s_norm: torch.Tensor, t_norm: torch.Tensor,
                section_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            s_norm: normalized arc-length s/L_total in [0,1], any shape
            t_norm: normalized time t/t_max in [0,1], same shape
            section_ids: integer section ID (0-6), same shape

        Returns:
            T(s,t) in Kelvin, same shape as inputs
        """
        fourier = self._fourier_encode(s_norm, t_norm)
        sec_embed = self.section_embed(section_ids.long())
        x = torch.cat([fourier, sec_embed], dim=-1)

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
        return raw * self.T_scale + self.T_offset

    def get_input_spec(self) -> Dict[str, Any]:
        return {
            'variables': ['s_norm', 't_norm', 'section_id'],
            'shapes': {'s_norm': 'any', 't_norm': 'any', 'section_id': 'int'},
            'description': (
                'Normalized arc-length s/L_total [0,1], normalized time t/t_max [0,1], '
                'section ID: 0=core, 1=hot_leg, 2=sg_primary, 3=crossover, 4=pump, '
                '5=cold_leg, 6=core_inlet.'
            ),
        }

    def get_output_spec(self) -> Dict[str, Any]:
        return {
            'variables': ['T'],
            'shapes': {'T': 'same as input'},
            'description': (
                'Coolant temperature T(s,t) in Kelvin along the full primary loop. '
                'Range: approximately 560-620K for normal PWR operation.'
            ),
        }
