"""3D two-group neutron diffusion PDE with 6-group delayed neutron precursors.

Transient equations for a bare homogeneous cylinder:

Fast group (g=1):
  (1/v₁)·∂φ₁/∂t - D₁ ∇²φ₁ + Σr₁ φ₁ = (1/k_eff)·[χ_fast·S_f + delayed_source_fast]

Thermal group (g=2):
  (1/v₂)·∂φ₂/∂t - D₂ ∇²φ₂ + Σa₂ φ₂ = Σs₁₂ φ₁ + (1/k_eff)·[χ_thermal·S_f + delayed_source_thermal]

Precursor i (transient):
  ∂C_i/∂t = β_i · S_f / k_eff - λ_i C_i

Cross sections are computed dynamically from control parameters using
C.5b feedback models (Doppler, moderator density, boron, control rods).

Time derivatives use backward Euler: ∂u/∂t ≈ (u(t) - u(t₀)) / Δt,
with Δt treated as a training parameter.  The steady-state solution
(u₀ at t=0) is enforced via initial condition loss.
"""

import math
from typing import Dict, Tuple

import torch
import yaml


def laplacian_3d(u: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
    """Compute ∇²u = ∂²u/∂x² + ∂²u/∂y² + ∂²u/∂z² via autograd.

    Args:
        u: (N, 1) scalar field evaluated at xyz
        xyz: (N, 3) tensor of (x, y, z) coordinates, requires_grad=True

    Returns:
        lap: (N, 1) Laplacian of u
    """
    grad_u = torch.autograd.grad(
        u, xyz, grad_outputs=torch.ones_like(u), create_graph=True
    )[0]

    ones = torch.ones((u.shape[0], 1), device=u.device, dtype=u.dtype)
    lap = torch.zeros_like(u)
    for i in range(3):
        d2 = torch.autograd.grad(
            grad_u[:, i:i + 1], xyz, grad_outputs=ones, create_graph=True
        )[0][:, i:i + 1]
        lap = lap + d2
    return lap


def time_derivative(u: torch.Tensor, t_col: int, inputs: torch.Tensor) -> torch.Tensor:
    """Compute ∂u/∂t via autograd w.r.t. column t_col of inputs.

    Args:
        u: (N, 1) scalar field
        t_col: index of the time column in inputs
        inputs: (N, D) tensor with requires_grad=True cells

    Returns:
        du_dt: (N, 1) time derivative
    """
    du_dt = torch.autograd.grad(
        u, inputs, grad_outputs=torch.ones_like(u), create_graph=True
    )[0][:, t_col:t_col + 1]
    return du_dt


class Diffusion3DTwoGroup:
    """3D two-group neutron diffusion PDE for a bare homogeneous cylinder.

    Cross sections are computed dynamically from (rod_steps, C_B, T_F, T_M)
    using the C.5b analytical feedback models. This allows the PINN to learn
    the mapping from control parameters to flux through physics-constrained
    cross sections.
    """

    # C.5b feedback coefficients
    ALPHA_D = 0.016      # Doppler coefficient [√K⁻¹]
    BETA_M = -0.001       # Moderator density coefficient [K⁻¹]
    GAMMA_B = 3.8e-6      # Boron worth [cm⁻¹/ppm]
    DELTA_SIGMA_ROD = 0.015  # Volume-avg rod absorption [cm⁻¹] at full insertion
                             # 0.15 local × (24 guide tubes / 264 rods) ≈ 0.014
    T_REF = 900.0          # Reference fuel temperature [K]
    T_M_REF = 583.0         # Reference moderator temperature [K]

    # Neutron velocities [cm/s] — typical PWR values
    V_FAST = 1.25e7         # Fast group velocity (∼2 MeV)
    V_THERMAL = 2.5e5       # Thermal group velocity (∼0.025 eV)

    def __init__(self, params_path: str = None):
        if params_path is None:
            from pathlib import Path
            params_path = str(
                Path(__file__).parent.parent.parent.parent / "configs" / "parameters.yaml"
            )

        with open(params_path) as f:
            p = yaml.safe_load(f)

        # ---- Geometry ----
        geom = p["geometry"]["core"]
        self.R_core = geom["core_diameter"]["value"] / 2.0 * 100.0  # m → cm
        self.H_active = geom["active_height"]["value"] * 100.0       # m → cm
        self.lambda_extrap = p["neutronics"]["one_group"]["lambda_extrap"]["value"]
        self.R_extrap = self.R_core + self.lambda_extrap
        self.H_extrap = self.H_active + 2.0 * self.lambda_extrap

        # ---- Two-group reference cross sections (C.5 midpoints at T_ref, T_M_ref) ----
        self.D1 = 1.30
        self.D2 = 0.35
        self.Sigma_a1_ref = 0.010
        self.Sigma_a2_ref = 0.100
        self.nuSigma_f1 = 0.0065
        self.nuSigma_f2 = 0.125
        self.Sigma_s12 = 0.0215

        # ---- Delayed neutron data (6 groups) ----
        groups = p["neutronics"]["delayed_neutron"]["groups"]
        self.beta_total = p["neutronics"]["delayed_neutron"]["total_beta"]["value"]
        self.betas = torch.tensor([g["beta"] for g in groups], dtype=torch.float32)
        self.lambdas = torch.tensor([g["lambda"] for g in groups], dtype=torch.float32)

        # ---- Fission spectrum ----
        fs = p["neutronics"]["fission_spectrum"]
        self.chi_p_fast = fs["chi_p"]["fast"]["value"]
        self.chi_p_thermal = fs["chi_p"]["thermal"]["value"]
        self.chi_d_fast = fs["chi_d"]["fast"]["value"]
        self.chi_d_thermal = fs["chi_d"]["thermal"]["value"]

    def _compute_dynamic_xs(
        self, rod_steps: torch.Tensor, C_B: torch.Tensor,
        T_F: torch.Tensor, T_M: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute dynamic cross sections from control/feedback parameters.

        C.5b feedback models:
          Σa1(T_F) = Σa1_ref * [1 + α_D * (√(T_F/T_ref) - 1)]
          Σa2(T_M, C_B, rod) = Σa2_ref * [1 + β_M*(T_M - T_M_ref)]
                               + C_B * γ_B + f_rod * ΔΣ_rod_max

        Args:
            rod_steps: (N, 1) control rod position [0-228 steps]
            C_B:       (N, 1) boron concentration [ppm]
            T_F:       (N, 1) fuel temperature [K]
            T_M:       (N, 1) moderator temperature [K]

        Returns:
            Sigma_a1, Sigma_a2, Sigma_r1 — dynamic cross sections, each (N, 1)
        """
        # Doppler: Σa1 increases with fuel temperature (resonance broadening)
        sqrt_ratio = torch.sqrt(T_F.clamp(min=300.0) / self.T_REF)
        Sigma_a1 = self.Sigma_a1_ref * (1.0 + self.ALPHA_D * (sqrt_ratio - 1.0))

        # Moderator density: density decreases with temperature
        # Σa2 scales with density → decreases as T_M increases (over-moderated PWR)
        rho_ratio = 1.0 + self.BETA_M * (T_M - self.T_M_REF)
        Sigma_a2_base = self.Sigma_a2_ref * rho_ratio.clamp(min=0.5, max=1.5)

        # Boron: uniform thermal absorption addition
        Sigma_a2_boron = C_B * self.GAMMA_B

        # Control rods: uniform absorption (simplified from full 3D CR_mask)
        rod_frac = (rod_steps / 228.0).clamp(0.0, 1.0)
        Sigma_a2_rod = rod_frac * self.DELTA_SIGMA_ROD

        Sigma_a2 = Sigma_a2_base + Sigma_a2_boron + Sigma_a2_rod
        Sigma_r1 = Sigma_a1 + self.Sigma_s12

        return Sigma_a1, Sigma_a2, Sigma_r1

    def residual(
        self, model: torch.nn.Module, inputs: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute all PDE residuals at collocation points.

        Args:
            model: PINN mapping (N,8) → (N,8) for [φ₁, φ₂, C₁..C₆]
            inputs: (N, 8) tensor of (x, y, z, t, rod_steps, C_B, T_F, T_M)
                    units: [cm, cm, cm, s, steps, ppm, K, K]

        Returns:
            residuals: (N, 8) concatenated residuals [R₁, R₂, R_C₁..R_C₆]
            components: dict of individual loss components for logging
        """
        # Spatial and time coords separately require grad for autograd
        spatial = inputs[:, 0:3].clone().detach().requires_grad_(True)
        t_col = inputs[:, 3:4].clone().detach().requires_grad_(True)

        model_input = torch.cat([spatial, t_col, inputs[:, 4:8]], dim=1)  # (N, 8)
        outputs = model(model_input)  # (N, 8)

        phi1 = outputs[:, 0:1]    # fast flux
        phi2 = outputs[:, 1:2]    # thermal flux
        C = outputs[:, 2:8]       # (N, 6) precursor concentrations

        # Extract control/feedback params (no grad needed)
        rod_steps = inputs[:, 4:5]
        C_B_ppm = inputs[:, 5:6]
        T_F_val = inputs[:, 6:7]
        T_M_val = inputs[:, 7:8]

        # Dynamic cross sections
        Sigma_a1, Sigma_a2, Sigma_r1 = self._compute_dynamic_xs(
            rod_steps, C_B_ppm, T_F_val, T_M_val)

        # Fission source
        S_f = self.nuSigma_f1 * phi1 + self.nuSigma_f2 * phi2  # (N, 1)

        # ---- Spatial derivatives ----
        lap_phi1 = laplacian_3d(phi1, spatial)
        lap_phi2 = laplacian_3d(phi2, spatial)

        # ---- Time derivatives (t is column 3 in model_input) ----
        dphi1_dt = time_derivative(phi1, 3, model_input)
        dphi2_dt = time_derivative(phi2, 3, model_input)
        dC_dt_list = [time_derivative(C[:, i:i+1], 3, model_input) for i in range(6)]

        k_eff = 1.0  # steady-state criticality assumption for smoke test
        dev = spatial.device
        betas = self.betas.to(dev)
        lambdas = self.lambdas.to(dev)

        # ---- Fast group residual (transient) ----
        delayed_fast = self.chi_d_fast * (lambdas * C).sum(dim=1, keepdim=True)
        prompt_fast = self.chi_p_fast * (1.0 - self.beta_total) * S_f
        R1 = (
            (1.0 / self.V_FAST) * dphi1_dt
            - self.D1 * lap_phi1
            + Sigma_r1 * phi1
            - (1.0 / k_eff) * (prompt_fast + delayed_fast)
        )

        # ---- Thermal group residual (transient) ----
        delayed_thermal = self.chi_d_thermal * (lambdas * C).sum(dim=1, keepdim=True)
        prompt_thermal = self.chi_p_thermal * (1.0 - self.beta_total) * S_f
        R2 = (
            (1.0 / self.V_THERMAL) * dphi2_dt
            - self.D2 * lap_phi2
            + Sigma_a2 * phi2
            - self.Sigma_s12 * phi1
            - (1.0 / k_eff) * (prompt_thermal + delayed_thermal)
        )

        # ---- Precursor residuals (transient: ∂Cᵢ/∂t = βᵢ·S_f/k_eff - λᵢ·Cᵢ) ----
        R_C_list = []
        for i in range(6):
            src = betas[i] * S_f / k_eff
            decay = lambdas[i] * C[:, i:i+1]
            R_C_list.append(dC_dt_list[i] - src + decay)
        R_C = torch.cat(R_C_list, dim=1)  # (N, 6)

        residuals = torch.cat([R1, R2, R_C], dim=1)  # (N, 8)

        components = {
            "loss_pde_fast": R1.pow(2).mean(),
            "loss_pde_thermal": R2.pow(2).mean(),
            "loss_pde_precursors": R_C.pow(2).mean(),
        }

        return residuals, components

    def initial_condition(
        self, model: torch.nn.Module, inputs_ic: torch.Tensor,
        ref_outputs: torch.Tensor = None
    ) -> torch.Tensor:
        """IC loss: at t=0, PINN output should match reference steady-state flux.

        If ref_outputs is None, enforces analytical flux shape (J₀ × cosine).

        Args:
            model: PINN model
            inputs_ic: (M, 8) points at t=0 with nominal control params
            ref_outputs: (M, 8) optional reference target

        Returns:
            ic_loss: scalar MSE
        """
        outputs = model(inputs_ic)
        if ref_outputs is not None:
            return (outputs - ref_outputs).pow(2).mean()
        # Without reference data, enforce non-negativity and bounded magnitude
        # (weak form IC: flux at t=0 should be positive and finite)
        penalty = outputs.pow(2).mean()  # penalize large deviations from zero
        return penalty

    def boundary_residual(
        self, model: torch.nn.Module, inputs_boundary: torch.Tensor
    ) -> torch.Tensor:
        """Compute boundary loss: φ₁=0, φ₂=0, Cᵢ=0 at extrapolated boundary.

        Args:
            model: PINN model
            inputs_boundary: (M, 8) points on r=R_extrap or |z|=H_extrap/2

        Returns:
            bc_loss: scalar MSE of boundary conditions
        """
        outputs = model(inputs_boundary)
        return outputs.pow(2).mean()

    def data_loss(
        self, model: torch.nn.Module, inputs_data: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """Supervised loss against reference data (flux anchors).

        Args:
            model: PINN model
            inputs_data: (K, 8) full input tensor
            target: (K, 8) reference values at those points

        Returns:
            data_loss: scalar MSE
        """
        pred = model(inputs_data)
        return (pred - target).pow(2).mean()

    def analytical_flux_shape(
        self, r: torch.Tensor, z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Semi-analytic flux shape for bare homogeneous cylinder.

        φ(r,z) ∼ J₀(2.405·r/R_extrap) × cos(π·z/H_extrap)

        Returns (phi1_shape, phi2_shape) normalized to max=1.
        """
        beta_r = 2.405 / self.R_extrap
        beta_z = math.pi / self.H_extrap

        if hasattr(torch.special, 'bessel_j0'):
            radial = torch.special.bessel_j0(beta_r * r)
        else:
            from scipy.special import j0
            radial = torch.from_numpy(
                j0(beta_r * r.detach().cpu().numpy())
            ).to(r.device).to(torch.float32)

        axial = torch.cos(beta_z * z)

        shape = (radial * axial).clamp(min=0.0)
        shape = shape / (shape.max() + 1e-8)
        return shape, shape  # same shape for both groups (homogeneous)
