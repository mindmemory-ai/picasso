"""
Fourier Feature + Modified MLP for CoolantPINN.

Architecture:
  1. Fourier Feature Encoding: gamma(v) = [cos(2^i * pi * v), sin(2^i * pi * v)]
     with L=6 frequencies, mapping (z,t) from [0,1]^2 -> 2+4L = 26 dims.
  2. Modified MLP: 8 hidden layers x 128 neurons, Swish activation,
     LayerNorm after each layer, skip connection every 2 layers.
  3. Final linear projection to scalar T(z,t).

Based on: Tancik et al. (Fourier Features) and Wang et al. (Modified MLP).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Any

from pinn_framework.base_model import BasePINN


class FourierFeatureEncoding(nn.Module):
    """Random Fourier Feature encoding for spatial-temporal inputs.

    gamma(v) = [cos(2*pi*B*v), sin(2*pi*B*v)] where B are powers of 2.
    For L frequencies, maps d-dim input -> 2*d*L features.
    """

    def __init__(self, input_dim: int = 2, n_frequencies: int = 6,
                 sigma: float = 1.0):
        super().__init__()
        self.input_dim = input_dim
        self.n_frequencies = n_frequencies
        freqs = 2.0 ** torch.arange(n_frequencies) * torch.pi
        self.register_buffer('B', freqs.view(1, 1, -1).expand(input_dim, 1, -1).clone())
        self.output_dim = 2 * input_dim * n_frequencies

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., input_dim] -> [..., output_dim]."""
        proj = torch.einsum('...d,dmL->...dmL', x, self.B)
        proj = proj.squeeze(-2)
        encoded = torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)
        return encoded.flatten(-2)


class ModifiedMLP(nn.Module):
    """Modified MLP with Swish, LayerNorm, and skip connections."""

    def __init__(self, input_dim: int, hidden_dim: int = 128,
                 n_layers: int = 8, output_dim: int = 1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.hidden_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        for i in range(n_layers):
            in_features = hidden_dim + (input_dim if i > 0 and i % 2 == 0 else 0)
            self.hidden_layers.append(nn.Linear(in_features, hidden_dim))
            self.layer_norms.append(nn.LayerNorm(hidden_dim))

        self.output_layer = nn.Linear(hidden_dim, output_dim)
        self.U = nn.Linear(input_dim, hidden_dim)
        self.V = nn.Linear(input_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., input_dim] -> [..., output_dim]."""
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

        return self.output_layer(h)


class CoolantPINN(BasePINN):
    """Full PINN model: Fourier Encoding + Modified MLP -> T(z,t).

    Input: normalized (z/H, t/t_max) in [0,1]^2
    Output: T(z,t) in K
    """

    def __init__(self, n_frequencies: int = 6, hidden_dim: int = 128,
                 n_layers: int = 8, T_scale: Tuple[float, float] = (550.0, 350.0)):
        """
        Args:
            n_frequencies: Fourier feature frequencies (L)
            hidden_dim: hidden layer width
            n_layers: number of hidden layers
            T_scale: (T_offset, T_scale) — output = raw * T_scale + T_offset
        """
        super().__init__()
        self.T_offset, self.T_scale = T_scale

        self.encoder = FourierFeatureEncoding(
            input_dim=2, n_frequencies=n_frequencies)
        self.mlp = ModifiedMLP(
            input_dim=self.encoder.output_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            output_dim=1,
        )

    def forward(self, z_norm: torch.Tensor, t_norm: torch.Tensor
                ) -> torch.Tensor:
        """Forward pass with normalized inputs.

        Args:
            z_norm: normalized z in [0,1], any shape
            t_norm: normalized t in [0,1], same shape

        Returns:
            T(z,t) in Kelvin, same shape as inputs
        """
        x = torch.stack([z_norm, t_norm], dim=-1)
        encoded = self.encoder(x)
        raw = self.mlp(encoded).squeeze(-1)
        return raw * self.T_scale + self.T_offset

    def get_input_spec(self) -> Dict[str, Any]:
        return {
            'variables': ['z_norm', 't_norm'],
            'shapes': {'z_norm': 'any', 't_norm': 'any'},
            'description': (
                'Normalized spatial coordinate z/H [0,1] and time t/t_max [0,1]. '
                'z in [0, H] meters along coolant channel, t in seconds.'
            ),
        }

    def get_output_spec(self) -> Dict[str, Any]:
        return {
            'variables': ['T'],
            'shapes': {'T': 'same as input'},
            'description': (
                'Coolant temperature T(z,t) in Kelvin, range ~550-620K for '
                'typical PWR conditions.'
            ),
        }
