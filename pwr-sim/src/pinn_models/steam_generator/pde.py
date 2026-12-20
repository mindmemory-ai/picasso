"""U-tube steam generator 1D transient energy conservation — axial (z, t).

Domain: U-tube SG secondary side, 1D axial (counter-flow)
  z ∈ [0, L_eff]      — axial coordinate [m] (0=bottom/feedwater, L=top/steam)
  t ∈ [0, T_max]       — time [s]

Simplified energy equation (single-phase, constant properties — smoke test):
  ρ_s·c_ps·(∂T_SG/∂t + u_s·∂T_SG/∂z) = (U·P_h_tubes)/A_flow · (T_prim(z) − T_SG)

Counter-flow primary temperature profile:
  T_prim(z) = T_cold + (T_hot − T_cold) · z/L_eff

Boundary conditions:
  T_SG(z=0, t) = T_feed           (feedwater inlet at bottom)
  ∂T_SG/∂z|_{z=L_eff} = 0         (outlet, convective)

Initial condition:
  T_SG(z, t=0) = linear profile from T_feed to T_sat_nom

Parameters from configs/parameters.yaml (C.3, C.7).
"""

import math
from typing import Dict, Tuple, Optional

import torch
import yaml


# ---------------------------------------------------------------------------
# Differential operators (accept full zt_params for autograd connectivity)
# ---------------------------------------------------------------------------

def laplacian_1d(u: torch.Tensor, zt_params: torch.Tensor) -> torch.Tensor:
    """Compute ∂²u/∂z².  zt_params cols: (z, t, ...params)."""
    du_dz = torch.autograd.grad(
        u, zt_params, grad_outputs=torch.ones_like(u), create_graph=True
    )[0][:, 0:1]
    d2u_dz2 = torch.autograd.grad(
        du_dz, zt_params, grad_outputs=torch.ones_like(du_dz), create_graph=True
    )[0][:, 0:1]
    return d2u_dz2


def grad_z(u: torch.Tensor, zt_params: torch.Tensor) -> torch.Tensor:
    """Compute ∂u/∂z."""
    return torch.autograd.grad(
        u, zt_params, grad_outputs=torch.ones_like(u), create_graph=True
    )[0][:, 0:1]


def time_derivative(u: torch.Tensor, zt_params: torch.Tensor) -> torch.Tensor:
    """Compute ∂u/∂t."""
    return torch.autograd.grad(
        u, zt_params, grad_outputs=torch.ones_like(u), create_graph=True
    )[0][:, 1:2]


# ---------------------------------------------------------------------------
# PDE class
# ---------------------------------------------------------------------------

class SteamGeneratorPDE:
    """1D U-tube SG secondary-side energy conservation (counter-flow).

    For smoke test: single-phase, constant properties, linear primary T profile.
    Full training: two-phase, IAPWS properties, LMTD, ONB/DNB detection.
    """

    def __init__(self, params_path: Optional[str] = None):
        if params_path is None:
            from pathlib import Path
            params_path = str(
                Path(__file__).parent.parent.parent.parent / "configs" / "parameters.yaml"
            )
        with open(params_path) as f:
            p = yaml.safe_load(f)

        # ---- Geometry (C.3) ----
        sg = p["geometry"]["sg"]
        self.L_eff = sg["L_eff"]["value"]         # m — effective tube length
        self.N_tubes = sg["N_tubes"]["value"]     # — number of U-tubes
        self.d_o = sg["d_o"]["value"] / 100.0     # cm → m
        self.A_SG = sg["A_SG"]["value"]           # m² — total heat transfer area
        self.P_SG_nom = sg["P_SG_nom"]["value"]   # MPa

        # ---- Nominal conditions (C.7) ----
        nom = p["nominal_point"]
        self.T_hot_nom = nom["T_out"]["value"]        # K (primary hot leg)
        self.T_cold_nom = nom["T_in"]["value"]         # K (primary cold leg)
        self.T_feed_nom = nom["T_feed"]["value"]        # K
        self.m_dot_fw_nom = nom["feedwater_flow"]["value"]  # kg/s
        self.m_dot_steam_nom = nom.get("m_dot_steam", {}).get("value", 1650.0)  # kg/s

        # ---- Physical constants (typical PWR SG values) ----
        self.rho_s = 750.0       # kg/m³ (water density near saturation)
        self.c_ps = 5000.0       # J/(kg·K)
        self.U_nom = 4000.0      # W/(m²·K) — overall HTC
        self.T_sat_nom = 554.0   # K — T_sat at 6.5 MPa

        # ---- Derived ----
        # Total tube perimeter per unit length: N_tubes * π * d_o
        self.P_h_tubes = self.N_tubes * math.pi * self.d_o  # m

        # Secondary-side cross-sectional flow area (shell side, estimated)
        self.A_flow_s = 8.0  # m²

        # Secondary velocity
        self.u_s_nom = self.m_dot_fw_nom / (self.rho_s * self.A_flow_s)  # m/s

        # Lumped heat transfer parameter
        self.H_lumped = (self.U_nom * self.P_h_tubes) / (
            self.rho_s * self.c_ps * self.A_flow_s
        )  # 1/s

        # ---- Time domain ----
        self.T_max = 10.0  # s

    def _T_primary(self, z: torch.Tensor, T_hot: torch.Tensor, T_cold: torch.Tensor) -> torch.Tensor:
        """Counter-flow primary temperature profile.

        z=0 (bottom): T_prim = T_cold (primary exit)
        z=L_eff (top): T_prim = T_hot (primary inlet)
        """
        return T_cold + (T_hot - T_cold) * (z / self.L_eff)

    # ------------------------------------------------------------------
    # Residuals
    # ------------------------------------------------------------------

    def residual(
        self, model: torch.nn.Module, inputs: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute energy conservation PDE residual.

        ρc_p·(∂T/∂t + u_s·∂T/∂z) − U·P_h/A·(T_prim − T)·(m_dot_prim/m_dot_prim_nom) = 0

        Args:
            model: (N,7) → (N,1) mapping (z,t,T_hot,T_cold,m_dot_fw,T_feed,m_dot_primary) → T_SG
            inputs: (N, 7) tensor [m, s, K, K, kg/s, K, kg/s]

        Returns:
            residuals: (N, 1) PDE residuals
            components: dict of loss components
        """
        inputs.requires_grad_(True)
        T = model(inputs)  # (N, 1)

        # Spatial derivatives
        dT_dz = grad_z(T, inputs)
        d2T_dz2 = laplacian_1d(T, inputs)

        # Time derivative
        dT_dt = time_derivative(T, inputs)

        # Extract params from columns
        z = inputs[:, 0:1]
        T_hot = inputs[:, 2:3]
        T_cold = inputs[:, 3:4]
        m_dot_fw = inputs[:, 4:5]
        m_dot_primary = inputs[:, 6:7]

        # Velocity from feedwater mass flow
        u_s = m_dot_fw / (self.rho_s * self.A_flow_s)

        # Primary temperature at position z
        T_prim = self._T_primary(z, T_hot, T_cold)

        # Heat transfer scales with primary flow rate relative to nominal
        heat_scale = m_dot_primary / (self.m_dot_steam_nom * 11.0 + 1e-8)
        # m_dot_steam_nom ≈ 1650 kg/s → primary nominal ≈ 18500 kg/s (ratio ~11:1)
        heat_source = self.H_lumped * heat_scale * (T_prim - T)

        # Energy equation (with small diffusion for numerical stability)
        nu = 0.01  # small artificial diffusion [m²/s]
        residual = (
            self.rho_s * self.c_ps * (dT_dt + u_s * dT_dz)
            - self.rho_s * self.c_ps * heat_source
            - self.rho_s * self.c_ps * nu * d2T_dz2
        )

        return residual, {"loss_pde": residual.pow(2).mean()}

    def boundary_residual(
        self, model: torch.nn.Module,
        zt_inlet: torch.Tensor,    # z = 0 (Dirichlet inlet = T_feed)
        zt_outlet: torch.Tensor,   # z = L_eff (Neumann outlet)
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute boundary condition residuals."""
        losses = {}

        # Dirichlet: T_SG(z=0, t) = T_feed (col 5)
        zt_inlet.requires_grad_(True)
        T_inlet = model(zt_inlet)
        T_feed_target = zt_inlet[:, 5:6]
        loss_inlet = (T_inlet - T_feed_target).pow(2).mean()
        losses["loss_bc_inlet"] = loss_inlet

        # Neumann: ∂T_SG/∂z|_{z=L} = 0
        zt_outlet.requires_grad_(True)
        T_out = model(zt_outlet)
        dT_dz_out = grad_z(T_out, zt_outlet)
        loss_outlet = dT_dz_out.pow(2).mean()
        losses["loss_bc_outlet"] = loss_outlet

        total_bc = loss_inlet + loss_outlet
        return total_bc, losses

    def initial_condition(
        self, model: torch.nn.Module, z0_params: torch.Tensor,
    ) -> torch.Tensor:
        """IC: linear profile T(z,0) from T_feed to mid-point between T_feed and T_sat."""
        z0_params.requires_grad_(True)
        T_0 = model(z0_params)

        z = z0_params[:, 0:1]
        T_feed = z0_params[:, 5:6]
        # Linear IC: T_feed at bottom, approaching T_sat at top
        T_init = T_feed + (self.T_sat_nom - self.T_feed_nom) * (z / self.L_eff)

        return (T_0 - T_init).pow(2).mean()

    def data_loss(
        self, model: torch.nn.Module,
        zt_params: torch.Tensor,
        T_ref: torch.Tensor,
    ) -> torch.Tensor:
        """MSE between model prediction and reference T_SG."""
        T_pred = model(zt_params)
        return (T_pred - T_ref).pow(2).mean()
