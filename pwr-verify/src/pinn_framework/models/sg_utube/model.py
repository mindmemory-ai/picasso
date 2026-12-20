"""SGUtubePINN — SG U-tube counter-flow heat exchanger PINN.

Predicts primary-side T_p(x,t) and secondary-side T_s(x,t) along the U-tube
length. Detects local fouling, flow maldistribution, and dry-out anomalies
that the lumped r_U_sg residual cannot see.

Architecture:
  1. Fourier Feature Encoding on (x, t) → 24 dims
  2. Modified MLP with shared trunk (8 layers × 128, Swish, LayerNorm)
  3. Dual output head → (T_p, T_s)
  4. Parameters: ~400K
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any


class SGUtubePINN(nn.Module):
    """PINN for SG U-tube counter-flow heat exchanger.

    Input: (x_norm, t_norm) — normalized tube position and time
    Output: (T_p, T_s) — primary and secondary temperature in Kelvin
    """

    def __init__(self, n_frequencies: int = 6, hidden_dim: int = 128,
                 n_layers: int = 8,
                 T_p_offset: float = 560.0, T_p_scale: float = 20.0,
                 T_s_offset: float = 520.0, T_s_scale: float = 20.0):
        super().__init__()
        self.n_frequencies = n_frequencies
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.T_p_offset = T_p_offset
        self.T_p_scale = T_p_scale
        self.T_s_offset = T_s_offset
        self.T_s_scale = T_s_scale

        # Fourier encoding for (x, t)
        freqs = 2.0 ** torch.arange(n_frequencies) * torch.pi
        self.register_buffer('B', freqs.view(1, 1, -1).expand(2, 1, -1).clone())
        fourier_dim = 2 * 2 * n_frequencies  # 24

        input_dim = fourier_dim  # no section embedding needed

        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.hidden_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        for i in range(n_layers):
            in_f = hidden_dim + (input_dim if i > 0 and i % 2 == 0 else 0)
            self.hidden_layers.append(nn.Linear(in_f, hidden_dim))
            self.layer_norms.append(nn.LayerNorm(hidden_dim))

        # Dual output heads for T_p and T_s
        self.output_Tp = nn.Linear(hidden_dim, 1)
        self.output_Ts = nn.Linear(hidden_dim, 1)

        self.U = nn.Linear(input_dim, hidden_dim)
        self.V = nn.Linear(input_dim, hidden_dim)

    def _fourier_encode(self, x_norm, t_norm):
        """Encode (x,t) with Fourier features. [..., 2] → [..., 24]."""
        inp = torch.stack([x_norm, t_norm], dim=-1)
        proj = torch.einsum('...d,dmL->...dmL', inp, self.B)
        proj = proj.squeeze(-2)
        encoded = torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)
        return encoded.flatten(-2)

    def forward(self, x_norm: torch.Tensor, t_norm: torch.Tensor
                ) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            x_norm: normalized tube position x/L_tube [0,1], any shape
            t_norm: normalized time t/t_max [0,1], same shape

        Returns:
            dict with 'T_p' and 'T_s' tensors, same shape as inputs
        """
        fourier = self._fourier_encode(x_norm, t_norm)
        x = fourier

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

        T_p = self.output_Tp(h).squeeze(-1) * self.T_p_scale + self.T_p_offset
        T_s = self.output_Ts(h).squeeze(-1) * self.T_s_scale + self.T_s_offset

        return {'T_p': T_p, 'T_s': T_s}

    def get_input_spec(self) -> Dict[str, Any]:
        return {
            'variables': ['x_norm', 't_norm'],
            'shapes': {'x_norm': 'any', 't_norm': 'any'},
            'description': (
                'Normalized tube position x/L_tube [0,1], '
                'normalized time t/t_max [0,1].'
            ),
        }

    def get_output_spec(self) -> Dict[str, Any]:
        return {
            'variables': ['T_p', 'T_s'],
            'shapes': {'T_p': 'same as input', 'T_s': 'same as input'},
            'description': (
                'Primary coolant temperature T_p(x,t) ~560-595K, '
                'secondary temperature T_s(x,t) ~500-555K '
                'along the U-tube counter-flow path.'
            ),
        }
