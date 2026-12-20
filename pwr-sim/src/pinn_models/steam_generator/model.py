"""U-tube steam generator 1D transient PINN model.

Input:  (z, t, T_hot, T_cold, m_dot_fw, T_feed, m_dot_primary) — 7 columns
Output: T_SG — secondary-side temperature [K]

Architecture:
    z → FourierFeature1D ──┐
    t → TimeEmbedding   ──┤
    T_hot (normalized)  ──┤
    T_cold (normalized) ──┤
    m_dot_fw (norm.)    ──┼→ Concat → MLP(SiLU) → softplus → T_SG
    T_feed (normalized) ──┤
    m_dot_primary (norm)──┘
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


class SteamGeneratorPINN(BasePINN):
    """U-tube SG secondary-side PINN — 1D axial (z, t).

    Architecture:
        FourierFeature1D(z) + SinusoidalTimeEmbedding(t)
        + normalized(T_hot, T_cold, m_dot_fw, T_feed, m_dot_primary) → MLP → T_SG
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
        self.register_buffer("T_hot_center", torch.tensor([595.0]))
        self.register_buffer("T_hot_scale", torch.tensor([25.0]))
        self.register_buffer("T_cold_center", torch.tensor([565.0]))
        self.register_buffer("T_cold_scale", torch.tensor([25.0]))
        self.register_buffer("m_dot_center", torch.tensor([1650.0]))
        self.register_buffer("m_dot_scale", torch.tensor([500.0]))
        self.register_buffer("T_feed_center", torch.tensor([493.0]))
        self.register_buffer("T_feed_scale", torch.tensor([20.0]))
        self.register_buffer("m_dot_prim_center", torch.tensor([18500.0]))
        self.register_buffer("m_dot_prim_scale", torch.tensor([5000.0]))

        input_dim = (
            self.spatial_enc.output_dim + self.time_enc.output_dim + 5  # +5 params
        )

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
            inputs: (N, 7) tensor (z, t, T_hot, T_cold, m_dot_fw, T_feed, m_dot_primary)
                    units: [m, s, K, K, kg/s, K, kg/s]

        Returns:
            T: (N, 1) SG secondary temperature [K]
        """
        f_spatial = self.spatial_enc(inputs[:, 0:1])       # (N, 2*n_freq)
        f_time = self.time_enc(inputs[:, 1:2])              # (N, 2*n_time_freq)

        T_hot_norm = (inputs[:, 2:3] - self.T_hot_center) / self.T_hot_scale
        T_cold_norm = (inputs[:, 3:4] - self.T_cold_center) / self.T_cold_scale
        m_dot_norm = (inputs[:, 4:5] - self.m_dot_center) / self.m_dot_scale
        T_feed_norm = (inputs[:, 5:6] - self.T_feed_center) / self.T_feed_scale
        m_dot_prim_norm = (inputs[:, 6:7] - self.m_dot_prim_center) / self.m_dot_prim_scale

        f = torch.cat([f_spatial, f_time,
                       T_hot_norm, T_cold_norm, m_dot_norm, T_feed_norm,
                       m_dot_prim_norm], dim=-1)
        h = self.body(f)
        return nn.functional.softplus(self.head(h))

    def get_input_spec(self) -> Dict[str, Any]:
        return {
            "variables": ["z", "t", "T_hot", "T_cold", "m_dot_fw", "T_feed",
                         "m_dot_primary"],
            "shapes": {v: (None, 1) for v in
                       ["z", "t", "T_hot", "T_cold", "m_dot_fw", "T_feed",
                        "m_dot_primary"]},
            "description": (
                "1D axial coordinate z [m] + time t [s] + primary inlet T_hot [K] "
                "+ primary outlet T_cold [K] + feedwater flow m_dot_fw [kg/s] "
                "+ feedwater temperature T_feed [K] + primary flow m_dot_primary [kg/s]. "
                "z ∈ [0, L_eff≈21.4]."
            ),
        }

    def get_output_spec(self) -> Dict[str, Any]:
        return {
            "variables": ["T_SG"],
            "shapes": {"T_SG": (None, 1)},
            "description": "SG secondary side temperature T_SG(z,t) > 0 [K]",
        }
