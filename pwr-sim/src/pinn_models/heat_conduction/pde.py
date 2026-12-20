"""Fuel rod transient heat conduction PDE — 2D axisymmetric (r, z, t).

Domain: single fuel rod cross-section
  r ∈ [0, R_pellet]   — radial coordinate [cm]
  z ∈ [0, H_active]    — axial coordinate [cm]
  t ∈ [0, T_max]       — time [s]

Equation (transient, temperature-dependent k_F):
  ρ_F·c_pF·∂T_F/∂t = (1/r)·∂/∂r(r·k_F·∂T_F/∂r) + ∂/∂z(k_F·∂T_F/∂z) + q'''(r,z,t)

Boundary conditions:
  ∂T_F/∂r|_{r=0} = 0          (symmetry at pellet centerline)
  T_F(r=R_pellet, z, t) = T_clad  (fixed clad inner wall temperature)
  ∂T_F/∂z|_{z=0} = 0          (insulated bottom)
  ∂T_F/∂z|_{z=H_active} = 0   (insulated top)

Initial condition:
  T_F(r, z, t=0) = T_init

Parameters from configs/parameters.yaml (C.2, C.8).
"""

import math
from typing import Dict, Tuple, Optional

import torch
import yaml


# ---------------------------------------------------------------------------
# Differential operators
# ---------------------------------------------------------------------------

def laplacian_cylindrical(u: torch.Tensor, rzt: torch.Tensor) -> torch.Tensor:
    """Compute ∇²u in axisymmetric cylindrical coordinates (r, z).

    ∇²u = ∂²u/∂r² + (1/r)·∂u/∂r + ∂²u/∂z²

    Accepts full (r,z,t) tensor to preserve autograd connectivity through the
    model's internal slice operations. Only spatial gradient components (cols 0,1)
    are used.

    Handles 1/r singularity at r=0 via L'Hôpital: lim_{r→0} (1/r)·∂u/∂r = ∂²u/∂r².
    """
    grad_u = torch.autograd.grad(
        u, rzt, grad_outputs=torch.ones_like(u), create_graph=True
    )[0]  # (N, 3): [du/dr, du/dz, du/dt]

    du_dr = grad_u[:, 0:1]
    du_dz = grad_u[:, 1:2]

    # ∂²u/∂r²  — differentiate du/dr w.r.t. full rzt, take r-component
    d2u_dr2 = torch.autograd.grad(
        du_dr, rzt, grad_outputs=torch.ones_like(du_dr), create_graph=True
    )[0][:, 0:1]

    # ∂²u/∂z²  — differentiate du/dz w.r.t. full rzt, take z-component
    d2u_dz2 = torch.autograd.grad(
        du_dz, rzt, grad_outputs=torch.ones_like(du_dz), create_graph=True
    )[0][:, 1:2]

    # (1/r)·∂u/∂r — safe at r≈0
    r = rzt[:, 0:1].clamp(min=1e-6)
    one_over_r_du_dr = du_dr / r

    return d2u_dr2 + one_over_r_du_dr + d2u_dz2


def grad_r(u: torch.Tensor, rzt: torch.Tensor) -> torch.Tensor:
    """Compute ∂u/∂r. Accepts full (r,z,t) tensor for autograd connectivity."""
    return torch.autograd.grad(
        u, rzt, grad_outputs=torch.ones_like(u), create_graph=True
    )[0][:, 0:1]


def grad_z(u: torch.Tensor, rzt: torch.Tensor) -> torch.Tensor:
    """Compute ∂u/∂z. Accepts full (r,z,t) tensor for autograd connectivity."""
    return torch.autograd.grad(
        u, rzt, grad_outputs=torch.ones_like(u), create_graph=True
    )[0][:, 1:2]


def time_derivative(u: torch.Tensor, rzt: torch.Tensor) -> torch.Tensor:
    """Compute ∂u/∂t. Accepts full (r,z,t) tensor for autograd connectivity."""
    return torch.autograd.grad(
        u, rzt, grad_outputs=torch.ones_like(u), create_graph=True
    )[0][:, 2:3]


# ---------------------------------------------------------------------------
# Material properties
# ---------------------------------------------------------------------------

def k_uo2(T_F: torch.Tensor) -> torch.Tensor:
    """UO₂ thermal conductivity [W/(cm·K)] — MATPRO correlation.

    k(T) = 1 / (A + B·T)  [simplified form for smoke test]
    A = 0.0375 m·K/W, B = 2.165×10⁻⁴ m/W

    Converts to W/(cm·K) by dividing by 100.
    """
    A = 0.0375 / 100.0   # m·K/W → cm·K/W
    B = 2.165e-4          # m/W → cm/W
    return 1.0 / (A + B * T_F)


# ---------------------------------------------------------------------------
# PDE class
# ---------------------------------------------------------------------------

class HeatConductionPDE:
    """Transient fuel rod heat conduction PDE — 2D axisymmetric (r, z, t).

    For smoke test: constant k_F, data-free PDE training.
    Full training: temperature-dependent k_F(T), OpenFOAM reference data.
    """

    def __init__(self, params_path: Optional[str] = None):
        if params_path is None:
            from pathlib import Path
            params_path = str(
                Path(__file__).parent.parent.parent.parent / "configs" / "parameters.yaml"
            )
        with open(params_path) as f:
            p = yaml.safe_load(f)

        # ---- Geometry (C.2) — values already in cm ----
        geom = p["geometry"]["fuel_rod"]
        self.R_pellet = geom["R_pellet"]["value"]       # cm
        self.R_clad_inner = geom["R_clad_inner"]["value"]  # cm
        self.R_clad_outer = geom["R_clad_outer"]["value"]  # cm
        self.t_gap = (self.R_clad_inner - self.R_pellet)     # cm
        self.t_clad = (self.R_clad_outer - self.R_clad_inner)  # cm
        self.H_active = p["geometry"]["core"]["active_height"]["value"] * 100.0  # m → cm

        # ---- Material properties (C.8) ----
        mat = p["materials"]
        uo2 = mat["uo2"]
        self.k_F_nom = uo2["k_F_at_900K"]["value"] / 100.0   # W/(m·K) → W/(cm·K)
        self.k_clad = mat["clad"]["k_clad"]["value"] / 100.0
        self.rho_F = uo2["density"]["value"] / 1e6            # kg/m³ → kg/cm³
        # MATPRO UO2 cp at 900K ≈ 226 J/(kg·K)
        self.c_pF = 226.0                                     # J/(kg·K)
        self.h_gap = mat["gap"]["h_gap_init"]["value"] / 1e4  # W/(m²·K) → W/(cm²·K)

        # ---- Nominal conditions (C.7) ----
        nom = p["nominal_point"]
        self.T_F_avg = nom["T_F_avg"]["value"]        # 900 K
        self.T_clad_outer = nom.get("T_clad_outer", {}).get("value", 618.0)  # K

        # Clad inner wall temperature — approximates cooler than outer by ~2-5K
        self.T_clad = self.T_clad_outer - 3.0  # ~615 K

        # ---- Average power density ----
        P_th = nom["P_th"]["value"]  # 3000 MW
        n_rods = (p["geometry"]["core"]["n_assemblies"]["value"]
                  * p["geometry"]["core"]["rods_per_assembly"]["value"])
        V_fuel_per_rod = math.pi * self.R_pellet**2 * self.H_active  # cm³
        self.q_avg = (P_th * 1e6) / (n_rods * V_fuel_per_rod)  # W/cm³

        # ---- Time domain for smoke test ----
        self.T_max = 10.0  # 10 seconds smoke test

    # ------------------------------------------------------------------
    # Residuals
    # ------------------------------------------------------------------

    def residual(
        self, model: torch.nn.Module, inputs: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute PDE residual: ρc_p·∂T/∂t − k·∇²T − q''' = 0.

        Args:
            model: (N,5) → (N,1) mapping (r,z,t,q_norm,T_clad_norm) → T_F
            inputs: (N, 5) tensor of (r, z, t, q_norm, T_clad_norm)
                    q_norm = (q''' - 100) / 50
                    T_clad_norm = (T_clad - 600) / 30

        Returns:
            residuals: (N, 1) PDE residuals
            components: dict of loss components
        """
        # Un-normalize q''' from column 3
        q_src = inputs[:, 3:4] * 50.0 + 100.0  # W/cm³

        # Only spatial coords need grad
        rzt = inputs[:, 0:3].clone().detach().requires_grad_(True)

        # Rebuild full input with grad-enabled spatial coords
        model_input = torch.cat([rzt, inputs[:, 3:5]], dim=1)
        T = model(model_input)  # (N, 1)

        # Spatial Laplacian in (r,z) — pass full rzt for autograd connectivity
        lap_T = laplacian_cylindrical(T, rzt)

        # Time derivative ∂T/∂t — pass full rzt for autograd connectivity
        dT_dt = time_derivative(T, rzt)

        # Heat equation: ρc_p·∂T/∂t − k·∇²T − q''' = 0
        residual = self.rho_F * self.c_pF * dT_dt - self.k_F_nom * lap_T - q_src

        return residual, {"loss_pde": residual.pow(2).mean()}

    def boundary_residual(
        self, model: torch.nn.Module,
        inputs_wall: torch.Tensor,     # r = R_pellet (Dirichlet wall)
        inputs_axis: torch.Tensor,     # r = 0 (Neumann axis)
        inputs_top: torch.Tensor,      # z = H_active (Neumann top)
        inputs_bottom: torch.Tensor,   # z = 0 (Neumann bottom)
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute boundary condition residuals.

        inputs_* are (N, 5) tensors [r, z, t, q_norm, T_clad_norm].
        T_clad is extracted from column 4 (un-normalized).
        """
        losses = {}

        # Dirichlet: T(r=R_pellet, z, t) = T_clad (from input column 4)
        inputs_wall.requires_grad_(True)
        T_wall = model(inputs_wall)
        T_clad_target = inputs_wall[:, 4:5] * 30.0 + 600.0
        loss_dirichlet = (T_wall - T_clad_target).pow(2).mean()
        losses["loss_bc_dirichlet"] = loss_dirichlet

        # Neumann: ∂T/∂r|_{r=0} = 0
        inputs_axis.requires_grad_(True)
        T_axis = model(inputs_axis)
        # grad w.r.t. spatial coords only — extract r component
        rzt_axis = inputs_axis[:, 0:3]
        rzt_axis = rzt_axis.detach().requires_grad_(True)
        T_axis2 = model(torch.cat([rzt_axis, inputs_axis[:, 3:5].detach()], dim=1))
        dT_dr_axis = grad_r(T_axis2, rzt_axis)
        loss_axis = dT_dr_axis.pow(2).mean()
        losses["loss_bc_axis"] = loss_axis

        # Neumann: ∂T/∂z|_{z=0} = 0
        inputs_bottom.requires_grad_(True)
        T_bot = model(inputs_bottom)
        rzt_bot = inputs_bottom[:, 0:3].detach().requires_grad_(True)
        T_bot2 = model(torch.cat([rzt_bot, inputs_bottom[:, 3:5].detach()], dim=1))
        dT_dz_bot = grad_z(T_bot2, rzt_bot)
        loss_bottom = dT_dz_bot.pow(2).mean()
        losses["loss_bc_bottom"] = loss_bottom

        # Neumann: ∂T/∂z|_{z=H_active} = 0
        inputs_top.requires_grad_(True)
        T_top = model(inputs_top)
        rzt_top = inputs_top[:, 0:3].detach().requires_grad_(True)
        T_top2 = model(torch.cat([rzt_top, inputs_top[:, 3:5].detach()], dim=1))
        dT_dz_top = grad_z(T_top2, rzt_top)
        loss_top = dT_dz_top.pow(2).mean()
        losses["loss_bc_top"] = loss_top

        total_bc = loss_dirichlet + loss_axis + loss_bottom + loss_top
        return total_bc, losses

    def initial_condition(
        self, model: torch.nn.Module, inputs_ic: torch.Tensor,
    ) -> torch.Tensor:
        """IC: T_F(r, z, t=0) = T_clad (from input column 4 un-normalized)."""
        # inputs_ic is (N, 5) with t=0
        inputs_ic.requires_grad_(True)
        T_0 = model(inputs_ic)
        T_init = inputs_ic[:, 4:5] * 30.0 + 600.0
        return (T_0 - T_init).pow(2).mean()

    # ------------------------------------------------------------------
    # Data loss (for supervised training with OpenFOAM data)
    # ------------------------------------------------------------------

    def data_loss(
        self, model: torch.nn.Module,
        rzt_data: torch.Tensor,
        T_ref: torch.Tensor,
    ) -> torch.Tensor:
        """MSE between model prediction and reference T_F."""
        T_pred = model(rzt_data)
        return (T_pred - T_ref).pow(2).mean()

    # ------------------------------------------------------------------
    # Analytical solution (1D radial steady-state, for verification)
    # ------------------------------------------------------------------

    def analytical_1d_radial(self, r: torch.Tensor) -> torch.Tensor:
        """1D radial steady-state: T(r) = T_clad + q'''/(4k) · (R² − r²)."""
        return self.T_clad + (self.q_avg / (4.0 * self.k_F_nom)) * (
            self.R_pellet**2 - r**2
        )
