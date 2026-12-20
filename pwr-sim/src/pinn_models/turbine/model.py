"""Turbine 0D transient PINN model.

Input:  (t, P_in, T_in, valve_opening, P_condenser, m_dot) — 6 columns
Output: P_elec — electrical power [MW]

Architecture:
    t → TimeEmbedding ──┐
    P_in (normalized) ──┤
    T_in (normalized) ──┤
    valve (normalized) ─┼→ Concat → MLP(SiLU) → softplus → P_elec
    P_cond (normalized) ┤
    m_dot (normalized) ─┘

No spatial encoding — the turbine is a 0D lumped model.
"""

import math
from typing import Dict, Any

import torch
import torch.nn as nn

from pinn_models.base_pinn import BasePINN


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


class TurbinePINN(BasePINN):
    """Turbine rotor dynamics PINN — 0D (time only).

    Architecture:
        SinusoidalTimeEmbedding(t)
        + normalized(P_in, T_in, valve, P_cond, m_dot) → MLP → P_elec
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        n_layers: int = 4,
        n_time_freq: int = 4,
        T_max: float = 10.0,
        activation: str = "silu",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        self.time_enc = SinusoidalTimeEmbedding(n_time_freq, T_max=T_max)

        # Scalar parameter normalization constants
        self.register_buffer("P_in_center", torch.tensor([6.5]))
        self.register_buffer("P_in_scale", torch.tensor([2.0]))
        self.register_buffer("T_in_center", torch.tensor([555.0]))
        self.register_buffer("T_in_scale", torch.tensor([30.0]))
        self.register_buffer("valve_center", torch.tensor([0.85]))
        self.register_buffer("valve_scale", torch.tensor([0.3]))
        self.register_buffer("P_cond_center", torch.tensor([7.5]))
        self.register_buffer("P_cond_scale", torch.tensor([5.0]))
        self.register_buffer("m_dot_center", torch.tensor([1650.0]))
        self.register_buffer("m_dot_scale", torch.tensor([500.0]))

        input_dim = self.time_enc.output_dim + 5  # +5 scalar params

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

    def forward(self, t_params: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            t_params: (N, 6) tensor (t, P_in, T_in, valve, P_cond, m_dot)
                       units: [s, MPa, K, -, kPa, kg/s]

        Returns:
            P_elec: (N, 1) electrical power [MW]
        """
        f_time = self.time_enc(t_params[:, 0:1])          # (N, 2*n_time_freq)

        P_in_norm = (t_params[:, 1:2] - self.P_in_center) / self.P_in_scale
        T_in_norm = (t_params[:, 2:3] - self.T_in_center) / self.T_in_scale
        valve_norm = (t_params[:, 3:4] - self.valve_center) / self.valve_scale
        P_cond_norm = (t_params[:, 4:5] - self.P_cond_center) / self.P_cond_scale
        m_dot_norm = (t_params[:, 5:6] - self.m_dot_center) / self.m_dot_scale

        f = torch.cat([f_time,
                       P_in_norm, T_in_norm, valve_norm, P_cond_norm, m_dot_norm],
                      dim=-1)
        h = self.body(f)
        return nn.functional.softplus(self.head(h))

    def get_input_spec(self) -> Dict[str, Any]:
        return {
            "variables": ["t", "P_in", "T_in", "valve_opening", "P_condenser", "m_dot"],
            "shapes": {v: (None, 1) for v in
                       ["t", "P_in", "T_in", "valve_opening", "P_condenser", "m_dot"]},
            "description": (
                "Time t [s] + inlet steam pressure P_in [MPa] "
                "+ inlet steam temperature T_in [K] + valve opening [0-1] "
                "+ condenser pressure P_cond [kPa] + steam mass flow m_dot [kg/s]"
            ),
        }

    def get_output_spec(self) -> Dict[str, Any]:
        return {
            "variables": ["P_elec"],
            "shapes": {"P_elec": (None, 1)},
            "description": "Electrical power output P_elec(t) > 0 [MW]",
        }
