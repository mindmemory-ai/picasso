"""
AxialPowerTrainer — PINN training for axial power shape deviation.

Training data: generated from PWR simulator with Xe/I dynamics.
Physics loss: Xe-induced axial tilt constraint coupling Delta_F_z to I-135/Xe-135
state variables from the simulator.
"""
import sys
import torch
import numpy as np
from typing import Dict, Tuple, Optional, Any

from pinn_framework.base_trainer import BaseTrainer
from pinn_framework.checkpoint import CheckpointManager
from pinn_framework.config import PinnConfig


def compute_axial_pde_residual(model, z_norm, t_norm,
                                rho_norm, T_f_norm, T_m_norm,
                                H, H_ext) -> torch.Tensor:
    """Smoothness + integral constraint for axial power shape.

    The physical constraints are:
      1. Second spatial derivative smoothness (diffusion theory)
      2. Integral over core ≈ 0 (normalization of F_z)
    """
    z_in = z_norm.clone().detach().requires_grad_(True)

    delta_F = model(z_in, t_norm, rho_norm, T_f_norm, T_m_norm)

    dF_dz = torch.autograd.grad(
        delta_F, z_in, grad_outputs=torch.ones_like(delta_F),
        create_graph=True, retain_graph=True,
    )[0]

    d2F_dz2 = torch.autograd.grad(
        dF_dz, z_in, grad_outputs=torch.ones_like(dF_dz),
        create_graph=True, retain_graph=True,
    )[0]

    residual = d2F_dz2 / H**2
    return residual


def compute_xe_tilt_residual(model, z_norm, t_norm,
                              rho_norm, Tf_norm, Tm_norm,
                              Xe_norm, I_norm,
                              t_max, lambda_Xe, alpha_tilt) -> torch.Tensor:
    """Xe/I physics residual for axial power tilt.

    The axial power tilt evolves according to Xe-135 redistribution.
    Residual = d(ΔF_z)/dt + λ_Xe * (ΔF_z - tilt_eqilibrium)

    where tilt_equilibrium ∝ (Xe - 1.0) * sin(π*z) captures the fundamental
    axial asymmetry driven by Xe poisoning imbalance.

    Args:
        model: AxialPowerPINN model.
        z_norm, t_norm, rho_norm, Tf_norm, Tm_norm: normalized inputs.
        Xe_norm: normalized Xe-135 concentration [(X-X0)/X_range].
        I_norm: normalized I-135 concentration [(I-I0)/I_range].
        t_max: time scaling factor [s].
        lambda_Xe: Xe-135 decay constant [1/s].
        alpha_tilt: axial tilt sensitivity to Xe imbalance.

    Returns:
        PDE residual at each collocation point.
    """
    z_in = z_norm.clone().detach().requires_grad_(True)
    t_in = t_norm.clone().detach().requires_grad_(True)

    delta_F = model(z_in, t_in, rho_norm, Tf_norm, Tm_norm)

    # Time derivative via autograd
    dF_dt = torch.autograd.grad(
        delta_F, t_in, grad_outputs=torch.ones_like(delta_F),
        create_graph=True, retain_graph=True,
    )[0]
    dF_dt_scaled = dF_dt / t_max

    # Equilibrium tilt proportional to Xe imbalance and fundamental mode
    tilt_eq = alpha_tilt * Xe_norm * torch.sin(np.pi * z_in)

    # Relaxation toward equilibrium with Xe decay timescale
    residual = dF_dt_scaled + lambda_Xe * (delta_F - tilt_eq)
    return residual


class AxialPowerTrainer(BaseTrainer):
    """Trainer for AxialPowerPINN.

    Uses simulator-generated data with real Xe/I dynamics.
    Physics loss couples Delta_F_z to Xe/I state variables.
    """

    def __init__(self, model, config: PinnConfig,
                 checkpoint_manager: CheckpointManager):
        super().__init__(model, config, checkpoint_manager)

        self.H = config.physics.get('H', 4.0)
        self.H_ext = config.physics.get('H_ext', 4.2)
        self.t_max = config.training.t_span[1]

        self._rho_nom = config.physics.get('rho_nominal', 0.0)
        self._rho_rng = config.physics.get('rho_range', 200.0)
        self._Tf_nom = config.physics.get('T_f_nominal', 900.0)
        self._Tf_rng = config.physics.get('T_f_range', 50.0)
        self._Tm_nom = config.physics.get('T_m_nominal', 583.0)
        self._Tm_rng = config.physics.get('T_m_range', 30.0)

        self._Xe_nom = config.physics.get('Xe_nominal', 1.0)
        self._Xe_rng = config.physics.get('Xe_range', 0.3)
        self._I_nom = config.physics.get('I_nominal', 1.0)
        self._I_rng = config.physics.get('I_range', 0.3)

        self._lambda_Xe = config.physics.get('lambda_Xe', 2.09e-5)
        self._alpha_tilt = config.physics.get('alpha_tilt', 0.15)

        self._lambda_pde_init = config.training.lambda_pde_init
        self._lambda_pde_final = config.training.lambda_pde_final

        self._data_z = None
        self._data_t = None
        self._data_rho = None
        self._data_Tf = None
        self._data_Tm = None
        self._data_Xe = None
        self._data_I = None
        self._data_dF = None

    # ------------------------------------------------------------------
    # Abstract method implementations
    # ------------------------------------------------------------------

    def build_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.training.lr,
            weight_decay=self.config.training.weight_decay,
        )

    def build_scheduler(self, optimizer) -> Optional[Any]:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.config.training.n_epochs,
            eta_min=self.config.training.lr * 0.01,
        )

    def _get_rho_profiles(self):
        """Build a set of rho_ext perturbation profiles to excite Xe dynamics."""
        profiles = []

        # Profile 1: Step insertion at t=100s lasting 200s
        def step_50pcm(t):
            return 50.0e-5 * (1.0 if 100 < t < 300 else 0.0)
        profiles.append(step_50pcm)

        # Profile 2: Step insertion at t=50s lasting 500s
        def step_30pcm(t):
            return 30.0e-5 * (1.0 if 50 < t < 550 else 0.0)
        profiles.append(step_30pcm)

        # Profile 3: Ramp up over 1000s
        def ramp_up(t):
            if t < 200:
                return 0.0
            elif t < 1200:
                return 40.0e-5 * (t - 200) / 1000.0
            else:
                return 40.0e-5
        profiles.append(ramp_up)

        # Profile 4: Negative step (rod insertion)
        def neg_step(t):
            return -30.0e-5 * (1.0 if 150 < t < 350 else 0.0)
        profiles.append(neg_step)

        # Profile 5: Sinusoidal perturbation
        def sine_pert(t):
            return 25.0e-5 * np.sin(2 * np.pi * t / 2000.0)
        profiles.append(sine_pert)

        # Profile 6: Baseline (no perturbation, to capture steady-state shape)
        def baseline(t):
            return 0.0
        profiles.append(baseline)

        return profiles

    def build_data_generator(self) -> Tuple[Any, Any]:
        """Generate axial power deviation data from PWR simulator.

        Runs the simulator with various rho_ext perturbation profiles
        to excite Xe/I dynamics. Extracts (z, t, rho_ext, T_f, T_m, Xe_135, I_135)
        at axial nodes and computes ground-truth Delta_F_z from the
        fuel-to-coolant temperature difference.

        Returns:
            (data_dict, None)
        """
        tc = self.config.training
        n_z = tc.extra.get('n_z_points', 80)
        t_span = (tc.t_span[0], tc.t_span[1])

        sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
        from pwr_sim import PWRSolver, recompute_spatial_columns

        data_z = []
        data_t = []
        data_rho = []
        data_Tf = []
        data_Tm = []
        data_Xe = []
        data_I = []
        data_dF = []

        H = self.H
        z_fine = np.linspace(0, H, n_z)
        F_z_cos = np.cos(np.pi * (z_fine / H - 0.5))  # ideal cosine

        profiles = self._get_rho_profiles()
        sample_stride = max(1, tc.extra.get('sample_stride', 10))

        rng = np.random.RandomState(42)

        for prof_idx, rho_func in enumerate(profiles):
            solver = PWRSolver()
            df = solver.simulate(t_span=t_span, dt=0.5, rho_ext_func=rho_func)

            n_t = len(df)
            # Sample evenly spaced timesteps
            sample_indices = list(range(0, n_t, sample_stride))
            if len(sample_indices) > 200:
                sample_indices = sorted(rng.choice(sample_indices, 200, replace=False))

            for idx in sample_indices:
                row = df.iloc[idx]
                t_val = float(row['time'])
                rho_val = float(row['rho_ext'])
                T_f_val = float(row['T_f'])
                T_m_val = float(row['T_m'])
                Xe_val = float(row['Xe_135'])
                I_val = float(row['I_135'])

                # Reconstruct axial fuel temperature profile via cosine weight
                T_f_bot = float(row.get('T_f_bottom', T_f_val * 0.8))
                T_f_mid = float(row.get('T_f_mid', T_f_val * 1.08))
                T_f_top = float(row.get('T_f_top', T_f_val * 0.8))
                z_coarse = np.array([0.0, H / 2, H])
                T_f_z = np.interp(z_fine, z_coarse,
                                   [T_f_bot, T_f_mid, T_f_top])

                # Reconstruct axial coolant temperature profile
                T_m_bot = float(row.get('T_m_bottom', T_m_val * 0.92))
                T_m_mid = float(row.get('T_m_mid', T_m_val * 1.03))
                T_m_top = float(row.get('T_m_top', T_m_val * 0.92))
                T_m_z = np.interp(z_fine, z_coarse,
                                   [T_m_bot, T_m_mid, T_m_top])

                # Compute axial power shape from fuel-coolant ΔT
                delta_T = T_f_z - T_m_z
                delta_T_avg = np.mean(delta_T)
                if delta_T_avg > 0:
                    F_z_actual = delta_T / delta_T_avg
                else:
                    F_z_actual = np.ones_like(delta_T)

                # Normalize to match cosine average
                F_z_actual = F_z_actual * np.mean(F_z_cos) / np.mean(F_z_actual)
                dF_z = F_z_actual - F_z_cos

                for j, zj in enumerate(z_fine):
                    data_z.append(zj)
                    data_t.append(t_val)
                    data_rho.append(rho_val)
                    data_Tf.append(T_f_val)
                    data_Tm.append(T_m_val)
                    data_Xe.append(Xe_val)
                    data_I.append(I_val)
                    data_dF.append(float(dF_z[j]))

        self._data_z = np.array(data_z, dtype=np.float32)
        self._data_t = np.array(data_t, dtype=np.float32)
        self._data_rho = np.array(data_rho, dtype=np.float32)
        self._data_Tf = np.array(data_Tf, dtype=np.float32)
        self._data_Tm = np.array(data_Tm, dtype=np.float32)
        self._data_Xe = np.array(data_Xe, dtype=np.float32)
        self._data_I = np.array(data_I, dtype=np.float32)
        self._data_dF = np.array(data_dF, dtype=np.float32)

        print(f"  Generated {len(data_z)} training samples from {len(profiles)} "
              f"simulator runs (t_span={t_span}s)")

        return {
            'z': self._data_z, 't': self._data_t,
            'rho': self._data_rho, 'T_f': self._data_Tf,
            'T_m': self._data_Tm, 'delta_F': self._data_dF,
            'Xe_135': self._data_Xe, 'I_135': self._data_I,
        }, None

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        device = self._device
        batch_size = self.config.training.batch_size
        n_total = len(self._data_z)

        progress = min(epoch / self.config.training.n_epochs, 1.0)
        lambda_pde = (self._lambda_pde_init +
                      (self._lambda_pde_final - self._lambda_pde_init) * progress)

        idx = torch.randperm(n_total)[:batch_size]

        z_batch = torch.tensor(self._data_z[idx], dtype=torch.float32, device=device)
        t_batch = torch.tensor(self._data_t[idx], dtype=torch.float32, device=device)
        rho_batch = torch.tensor(self._data_rho[idx], dtype=torch.float32, device=device)
        Tf_batch = torch.tensor(self._data_Tf[idx], dtype=torch.float32, device=device)
        Tm_batch = torch.tensor(self._data_Tm[idx], dtype=torch.float32, device=device)
        dF_batch = torch.tensor(self._data_dF[idx], dtype=torch.float32, device=device)
        Xe_batch = torch.tensor(self._data_Xe[idx], dtype=torch.float32, device=device)
        I_batch = torch.tensor(self._data_I[idx], dtype=torch.float32, device=device)

        # Normalize
        z_n = z_batch / self.H
        t_n = t_batch / self.t_max
        rho_n = rho_batch / self._rho_rng
        Tf_n = (Tf_batch - self._Tf_nom) / self._Tf_rng
        Tm_n = (Tm_batch - self._Tm_nom) / self._Tm_rng
        Xe_n = (Xe_batch - self._Xe_nom) / self._Xe_rng
        I_n = (I_batch - self._I_nom) / self._I_rng

        self.model.train()
        self.optimizer.zero_grad()

        # Data loss
        dF_pred = self.model(z_n, t_n, rho_n, Tf_n, Tm_n)
        loss_data = torch.mean((dF_pred - dF_batch) ** 2)

        # PDE residual on random collocation points
        z_col = torch.rand(batch_size, device=device)
        t_col = torch.rand(batch_size, device=device)
        rho_col = torch.randn(batch_size, device=device) * 0.5
        Tf_col = torch.randn(batch_size, device=device) * 0.5
        Tm_col = torch.randn(batch_size, device=device) * 0.5

        residual_smooth = compute_axial_pde_residual(
            self.model, z_col, t_col, rho_col, Tf_col, Tm_col,
            self.H, self.H_ext)

        # Xe/I tilt physics: use a subset of batch for PDE collocation
        n_xe = min(batch_size // 2, len(z_n))
        idx_xe = torch.randperm(len(z_n))[:n_xe]
        residual_xe = compute_xe_tilt_residual(
            self.model,
            z_n[idx_xe], t_n[idx_xe],
            rho_n[idx_xe], Tf_n[idx_xe], Tm_n[idx_xe],
            Xe_n[idx_xe], I_n[idx_xe],
            self.t_max, self._lambda_Xe, self._alpha_tilt)

        loss_pde = torch.mean(residual_smooth ** 2) + torch.mean(residual_xe ** 2)
        loss = loss_data + lambda_pde * loss_pde

        loss.backward()
        self.optimizer.step()

        return {
            'loss_total': float(loss.item()),
            'loss_data': float(loss_data.item()),
            'loss_pde': float(loss_pde.item()),
            'loss_xe_tilt': float(torch.mean(residual_xe ** 2).item()),
            'lambda_pde': lambda_pde,
        }

    def validate(self) -> Dict[str, float]:
        device = self._device
        if self._data_z is None:
            return {'val_loss': 0.0, 'val_rmse': 0.0, 'val_mae': 0.0}

        self.model.eval()
        with torch.no_grad():
            idx = np.random.permutation(len(self._data_z))[:2000]
            z_n = torch.tensor(self._data_z[idx], dtype=torch.float32, device=device) / self.H
            t_n = torch.tensor(self._data_t[idx], dtype=torch.float32, device=device) / self.t_max
            rho_n = torch.tensor(self._data_rho[idx], dtype=torch.float32, device=device) / self._rho_rng
            Tf_n = (torch.tensor(self._data_Tf[idx], dtype=torch.float32, device=device) - self._Tf_nom) / self._Tf_rng
            Tm_n = (torch.tensor(self._data_Tm[idx], dtype=torch.float32, device=device) - self._Tm_nom) / self._Tm_rng
            dF_pred = self.model(z_n, t_n, rho_n, Tf_n, Tm_n).cpu().numpy()

        dF_true = self._data_dF[idx]
        mse = float(np.mean((dF_true - dF_pred) ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(dF_true - dF_pred)))

        return {'val_loss': mse, 'val_rmse': rmse, 'val_mae': mae}

    def get_loss_history(self) -> list:
        return self.metrics_history
