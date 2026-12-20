"""Turbine 0D transient rotor dynamics — first-order ODE.

Domain: 0D (lumped, time-only)
  t ∈ [0, T_max]       — time [s]

Rotor dynamics equation (simplified):
  τ_rotor · ∂P_elec/∂t + P_elec = P_ss(params)

Steady-state power:
  P_ss = η_overall · m_dot · c_p_steam · (T_in − T_sat_cond) · α_valve

The simplification P_mech ≈ P_elec/η_genη_mech and ω ∝ P_elec
collapses the pair of rotor equations into a single first-order ODE for P_elec.
This is adequate for smoke tests; full training would use IAPWS-IF97 for Δh.
"""

from pathlib import Path
from typing import Dict, Tuple, Optional

import torch
import yaml


# ---------------------------------------------------------------------------
# Differential operator (time derivative only — 0D model)
# ---------------------------------------------------------------------------

def time_derivative(u: torch.Tensor, t_params: torch.Tensor) -> torch.Tensor:
    """Compute ∂u/∂t.  t_params cols: (t, P_in, T_in, valve, P_cond, m_dot)."""
    return torch.autograd.grad(
        u, t_params, grad_outputs=torch.ones_like(u), create_graph=True
    )[0][:, 0:1]


# ---------------------------------------------------------------------------
# PDE class
# ---------------------------------------------------------------------------

class TurbinePDE:
    """0D turbine rotor dynamics — first-order ODE for P_elec(t).

    Smoke test: simplified Δh via constant c_p_steam.
    Full training: IAPWS-IF97 steam tables for h(P,T).
    """

    def __init__(self, params_path: Optional[str] = None):
        if params_path is None:
            params_path = str(
                Path(__file__).parent.parent.parent.parent / "configs" / "parameters.yaml"
            )
        with open(params_path) as f:
            p = yaml.safe_load(f)

        # ---- Nominal point (C.7) ----
        nom = p["nominal_point"]
        self.P_elec_nom = nom["P_elec"]["value"]        # 1050 MWe
        self.valve_nom = nom["valve_opening"]["value"]  # 0.85
        self.T_in_nom = nom["T_out"]["value"]           # 595 K (steam from SG)
        self.P_cond_nom = nom["P_condenser"]["value"]   # 7.5 kPa
        self.m_dot_nom = nom["feedwater_flow"]["value"] # 1650 kg/s

        # ---- Efficiencies (C.8) ----
        eff = p["materials"]["efficiencies"]
        self.eta_overall = eff["eta_overall"]["value"]  # 0.35

        # ---- Turbine dynamics (C.8) ----
        turb = p["materials"]["turbine"]
        self.tau_rotor = turb["tau_rotor"]["value"]     # 8.0 s

        # ---- Physical constants ----
        self.c_p_steam = 2200.0     # J/(kg·K) — superheated steam

        # ---- Time domain ----
        self.T_max = 10.0  # s

    def _T_sat_cond(self, P_cond):
        """Condenser saturation temperature [K] for pressure [kPa].

        Log-linear fit valid for 5–15 kPa:
          P=5 kPa → ~306 K, P=7.5 kPa → ~313 K, P=15 kPa → ~327 K
        """
        return 275.3 + 19.1 * torch.log(P_cond)

    def _P_ss(self, P_in, m_dot, T_in, valve, P_cond):
        """Steady-state electrical power [MW].

        Uses P_in (SG steam pressure) alongside T_in for approximate enthalpy:
          Δh ≈ c_p_steam · (T_in − T_sat(P_cond)) · (1 + 0.05·ln(P_in/P_nom))
        """
        T_sat = self._T_sat_cond(P_cond)
        delta_T = torch.clamp(T_in - T_sat, min=1.0)
        # Pressure correction: higher P_in → more available enthalpy
        P_nom = 6.5  # MPa nominal SG pressure
        p_factor = 1.0 + 0.05 * torch.log((P_in + 0.1) / P_nom)
        return self.eta_overall * m_dot * self.c_p_steam * delta_T * p_factor * valve / 1e6

    # ------------------------------------------------------------------
    # Residuals
    # ------------------------------------------------------------------

    def residual(
        self, model: torch.nn.Module, t_params: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute rotor dynamics ODE residual.

        τ · ∂P_elec/∂t + P_elec − P_ss(params) = 0

        Args:
            model: (N,6) → (N,1) mapping (t,P_in,T_in,valve,P_cond,m_dot) → P_elec
            t_params: (N, 6) tensor [t, P_in, T_in, valve, P_cond, m_dot]
                       units: [s, MPa, K, -, kPa, kg/s]

        Returns:
            residuals: (N, 1) PDE residuals [MW]
            components: dict of loss components
        """
        t_params.requires_grad_(True)
        P_elec = model(t_params)  # (N, 1)

        dP_dt = time_derivative(P_elec, t_params)

        m_dot = t_params[:, 5:6]
        T_in = t_params[:, 2:3]
        P_in = t_params[:, 1:2]    # SG steam pressure [MPa]
        valve = t_params[:, 3:4]
        P_cond = t_params[:, 4:5]

        P_ss = self._P_ss(P_in, m_dot, T_in, valve, P_cond)

        residual = self.tau_rotor * dP_dt + P_elec - P_ss

        return residual, {"loss_pde": residual.pow(2).mean()}

    def initial_condition(
        self, model: torch.nn.Module, t0_params: torch.Tensor,
    ) -> torch.Tensor:
        """IC: P_elec(t=0) = η_overall · m_dot · c_p · (T_in − T_sat) · valve.

        At t=0, the turbine starts from a steady-state power level determined
        by the input parameters (not necessarily nominal).
        """
        t0_params.requires_grad_(True)
        P_0 = model(t0_params)

        m_dot = t0_params[:, 5:6]
        T_in = t0_params[:, 2:3]
        P_in = t0_params[:, 1:2]
        valve = t0_params[:, 3:4]
        P_cond = t0_params[:, 4:5]

        P_init = self._P_ss(P_in, m_dot, T_in, valve, P_cond)

        return (P_0 - P_init).pow(2).mean()

    def data_loss(
        self, model: torch.nn.Module,
        t_params: torch.Tensor,
        P_ref: torch.Tensor,
    ) -> torch.Tensor:
        """MSE between model prediction and reference P_elec."""
        P_pred = model(t_params)
        return (P_pred - P_ref).pow(2).mean()
