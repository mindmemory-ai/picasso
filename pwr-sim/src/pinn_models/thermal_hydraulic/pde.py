"""Coolant channel 1D transient thermal-hydraulic PDE — axial (z, t).

Domain: single coolant channel, 1D axial
  z ∈ [0, H_active]   — axial coordinate [m]
  t ∈ [0, T_max]       — time [s]

Energy conservation (constant properties for smoke test):
  ρ_M·c_pM·(∂T_M/∂t + u·∂T_M/∂z) = q''_wall·P_h/A_flow + k_eff·∂²T_M/∂z²

Boundary conditions:
  T_M(z=0, t) = T_in              (fixed inlet temperature)
  ∂T_M/∂z|_{z=H_active} = 0       (convective outflow, Neumann)

Initial condition:
  T_M(z, t=0) = linear profile from T_in to T_out_nom

Parameters from configs/parameters.yaml (C.4, C.7).
"""

import math
from typing import Dict, Tuple, Optional

import torch
import yaml


# ---------------------------------------------------------------------------
# Differential operators (1D — accept full zt_params for autograd connectivity)
# ---------------------------------------------------------------------------

def laplacian_1d(u: torch.Tensor, zt_params: torch.Tensor) -> torch.Tensor:
    """Compute ∂²u/∂z².  zt_params cols: (z, t, T_in, m_dot)."""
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
    """Compute ∂u/∂t.  zt_params cols: (z, t, T_in, m_dot)."""
    return torch.autograd.grad(
        u, zt_params, grad_outputs=torch.ones_like(u), create_graph=True
    )[0][:, 1:2]


# ---------------------------------------------------------------------------
# PDE class
# ---------------------------------------------------------------------------

class ThermalHydraulicPDE:
    """1D coolant channel transient energy conservation.

    For smoke test: constant water properties, no IAPWS coupling.
    Full training: IAPWS-IF97 properties as differentiable functions of T,p.
    """

    def __init__(self, params_path: Optional[str] = None):
        if params_path is None:
            from pathlib import Path
            params_path = str(
                Path(__file__).parent.parent.parent.parent / "configs" / "parameters.yaml"
            )
        with open(params_path) as f:
            p = yaml.safe_load(f)

        # ---- Geometry ----
        core = p["geometry"]["core"]
        self.H_active = core["active_height"]["value"]  # m

        # ---- Primary loop (C.4) ----
        loop = p["geometry"]["primary_loop"]
        self.P_h = loop["P_h"]["value"]          # m — heated perimeter
        self.A_flow = loop["A_flow"]["value"]    # m² — flow area
        self.D_h = loop["D_h"]["value"] / 100.0  # cm → m
        self.m_dot_nom = loop["m_dot_nom"]["value"]  # kg/s

        # ---- Nominal conditions (C.7) ----
        nom = p["nominal_point"]
        self.T_in_nom = nom["T_in"]["value"]    # K
        self.T_out_nom = nom["T_out"]["value"]  # K

        # ---- Water properties at 15.5 MPa, ~580 K (constant for smoke test) ----
        # ρ ≈ 740 kg/m³, cp ≈ 5400 J/(kg·K), k ≈ 0.6 W/(m·K)
        self.rho_M = 740.0       # kg/m³
        self.c_pM = 5400.0       # J/(kg·K)
        self.k_eff = 10.0        # W/(m·K) — includes turbulent mixing enhancement
        self.u_nom = self.m_dot_nom / (self.rho_M * self.A_flow)  # m/s

        # ---- Time domain ----
        self.T_max = 10.0  # s

    def _q_wall_profile(self, z: torch.Tensor, q_wall_avg: torch.Tensor,
                        F_z: torch.Tensor, delta: float = 0.05) -> torch.Tensor:
        """Parameterized axial heat flux profile.

        q''(z) = q_wall_avg * F_z * cos(π·z/H_active)

        Cosine profile peaking at midplane (z=H/2).
        q_wall_avg and F_z are per-point tensors extracted from model input.
        """
        return q_wall_avg * F_z * torch.cos(
            math.pi * (z - self.H_active / 2.0) / (self.H_active + 2.0 * delta)
        )

    # ------------------------------------------------------------------
    # Residuals
    # ------------------------------------------------------------------

    def residual(
        self, model: torch.nn.Module, inputs: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute energy conservation PDE residual.

        ρc_p·(∂T/∂t + u·∂T/∂z) − k_eff·∂²T/∂z² − q_wall·P_h/A_flow = 0

        Args:
            model: (N,6) → (N,1) mapping (z,t,T_in,m_dot,q_wall_norm,F_z) → T_M
            inputs: (N, 6) tensor [m, s, K, kg/s, MW/m², -]

        Returns:
            residuals: (N, 1) PDE residuals
            components: dict of loss components
        """
        # Un-normalize q_wall from column 4
        q_wall_avg = inputs[:, 4:5] * 0.3 + 0.65  # MW/m²
        q_wall_avg_W = q_wall_avg * 1e6             # W/m²
        F_z = inputs[:, 5:6] * 0.5 + 1.55

        # Compute heat flux profile
        q_wall = self._q_wall_profile(inputs[:, 0:1], q_wall_avg_W, F_z)

        # Only spatial coords need grad
        zt = inputs[:, 0:2].clone().detach().requires_grad_(True)

        # Rebuild full input with grad-enabled spatial coords
        model_input = torch.cat([zt, inputs[:, 2:6]], dim=1)
        T = model(model_input)  # (N, 1)

        # Spatial derivatives
        dT_dz = grad_z(T, model_input)
        d2T_dz2 = laplacian_1d(T, model_input)

        # Time derivative
        dT_dt = time_derivative(T, model_input)

        # Velocity from m_dot parameter (col 3)
        m_dot = model_input[:, 3:4]
        u = m_dot / (self.rho_M * self.A_flow)

        # Volumetric heat source: surface flux → volumetric
        Q_vol = q_wall * self.P_h / self.A_flow

        # Energy equation: ρc_p(∂T/∂t + u·∂T/∂z) − k_eff·∂²T/∂z² − Q_vol = 0
        residual = (
            self.rho_M * self.c_pM * (dT_dt + u * dT_dz)
            - self.k_eff * d2T_dz2
            - Q_vol
        )

        return residual, {"loss_pde": residual.pow(2).mean()}

    def boundary_residual(
        self, model: torch.nn.Module,
        zt_inlet: torch.Tensor,    # z = 0 (Dirichlet inlet)
        zt_outlet: torch.Tensor,   # z = H_active (Neumann outlet)
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute boundary condition residuals."""
        losses = {}

        # Dirichlet: T_M(z=0, t) = T_in
        # T_in is the 3rd column of zt_params
        zt_inlet.requires_grad_(True)
        T_inlet = model(zt_inlet)
        T_in_target = zt_inlet[:, 2:3]  # T_in parameter
        loss_inlet = (T_inlet - T_in_target).pow(2).mean()
        losses["loss_bc_inlet"] = loss_inlet

        # Neumann: ∂T_M/∂z|_{z=H} = 0 (convective outflow)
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
        """IC: T_M(z, t=0) = linear profile from T_in to T_out_nom."""
        # z0_params is (N, 4) with t=0
        z0_params.requires_grad_(True)
        T_0 = model(z0_params)

        # Linear initial profile: T(z) = T_in + (T_out - T_in) * z/H
        z = z0_params[:, 0:1]
        T_in = z0_params[:, 2:3]
        T_init = T_in + (self.T_out_nom - self.T_in_nom) * (z / self.H_active)

        return (T_0 - T_init).pow(2).mean()

    def data_loss(
        self, model: torch.nn.Module,
        zt_params: torch.Tensor,
        T_ref: torch.Tensor,
    ) -> torch.Tensor:
        """MSE between model prediction and reference T_M."""
        T_pred = model(zt_params)
        return (T_pred - T_ref).pow(2).mean()

    # ------------------------------------------------------------------
    # Analytical solution (1D steady-state with constant q'', for verification)
    # ------------------------------------------------------------------

    def analytical_1d_steady(self, z: torch.Tensor) -> torch.Tensor:
        """Steady-state 1D axial: T(z) = T_in + (Q_vol/(ρc_p·u)) · z.

        Derived from: ρc_p·u·∂T/∂z = Q_vol (steady, constant properties, no diffusion).
        """
        q_avg = 3000e6 / (self.P_h * self.H_active)
        Q_vol = q_avg * self.P_h / self.A_flow
        return self.T_in_nom + Q_vol / (self.rho_M * self.c_pM * self.u_nom) * z
