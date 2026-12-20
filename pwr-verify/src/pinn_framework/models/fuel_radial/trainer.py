"""
FuelRadialTrainer — Training for fuel pellet radial heat conduction PINN.

Training data: Fourier-Bessel analytical solution for cylindrical UO2 pellet
with uniform volumetric heat generation:
  T(r) = T_surface + (q''' / 4k_f) * (R^2 - r^2)

Adds transient perturbation to q'''(t) for time-dependent training.
"""

import torch
import numpy as np
from typing import Dict, Tuple, Optional, Any

from pinn_framework.base_trainer import BaseTrainer
from pinn_framework.checkpoint import CheckpointManager
from pinn_framework.config import PinnConfig


def compute_radial_pde_residual(model, r_norm, z_norm, t_norm, q_norm,
                                R_pellet, rho_f, cp_f, k_f, t_max) -> torch.Tensor:
    """Compute radial heat conduction PDE residual via autograd.

    PDE: rho*cp * dT/dt = (1/r) * d/dr(r * k_f * dT/dr) + q'''

    In normalized coordinates (r_norm = r/R), the Laplacian term is:
      (1/r) d/dr(r * k_f * dT/dr) = (k_f / R^2) * [d^2T/dr_n^2 + (1/r_n) * dT/dr_n]
    """
    r_in = r_norm.clone().detach().requires_grad_(True)
    t_in = t_norm.clone().detach().requires_grad_(True)

    T_pred = model(r_in, z_norm, t_in, q_norm)

    # Spatial derivatives
    dT_dr = torch.autograd.grad(
        T_pred, r_in, grad_outputs=torch.ones_like(T_pred),
        create_graph=True, retain_graph=True,
    )[0]

    d2T_dr2 = torch.autograd.grad(
        dT_dr, r_in, grad_outputs=torch.ones_like(dT_dr),
        create_graph=True, retain_graph=True,
    )[0]

    # Time derivative
    dT_dt = torch.autograd.grad(
        T_pred, t_in, grad_outputs=torch.ones_like(T_pred),
        create_graph=True, retain_graph=True,
    )[0]

    # Physical-scale derivatives
    dT_dr_phys = dT_dr / R_pellet
    d2T_dr2_phys = d2T_dr2 / R_pellet**2
    dT_dt_phys = dT_dt / t_max

    # Avoid division by zero at r=0 with a safe minimum
    r_phys = r_norm * R_pellet
    r_safe = torch.clamp(r_phys, min=1e-8)
    laplacian = k_f * (d2T_dr2_phys + dT_dr_phys / r_safe)

    q_phys = q_norm * 5.0e8  # q_max from config

    residual = rho_f * cp_f * dT_dt_phys - laplacian - q_phys

    # Scale for numerical stability
    scale = q_phys.abs().mean() + 1e-8
    return residual / scale


class FuelRadialTrainer(BaseTrainer):
    """Trainer for FuelRadialPINN.

    Uses Fourier-Bessel analytical solution for training data.
    Physics loss enforces the radial heat conduction PDE in cylindrical coords.
    """

    def __init__(self, model, config: PinnConfig,
                 checkpoint_manager: CheckpointManager):
        super().__init__(model, config, checkpoint_manager)

        self.R = float(config.physics.get('R_pellet', 0.0041))
        self.H = float(config.physics.get('H', 4.0))
        self.t_max = float(config.training.t_span[1])
        self.rho_f = float(config.physics.get('rho_f', 10970.0))
        self.cp_f = float(config.physics.get('cp_f', 300.0))
        self.k_f = float(config.physics.get('k_f', 3.5))
        self.q_max = float(config.physics.get('q_max', 5.0e8))
        self.q_nominal = float(config.physics.get('q_nominal', 2.5e8))
        self.T_surface = float(config.physics.get('T_surface_nominal', 700.0))

        self._lambda_pde_init = config.training.lambda_pde_init
        self._lambda_pde_final = config.training.lambda_pde_final

        self._data_r = None
        self._data_z = None
        self._data_t = None
        self._data_q = None
        self._data_T = None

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

    def build_data_generator(self) -> Tuple[Any, Any]:
        """Generate training data using Fourier-Bessel analytical solution.

        Steady-state: T(r) = T_surface + (q''' / 4k_f) * (R^2 - r^2)

        Adds time-dependent perturbation for transient training.
        """
        tc = self.config.training
        n_r = tc.extra.get('n_r_points', 50)
        n_z = tc.extra.get('n_z_samples', 8)
        n_t = tc.extra.get('n_t_samples', 60)
        n_q = tc.extra.get('n_q_samples', 15)

        rng = np.random.RandomState(42)
        r_vals = np.linspace(0, self.R, n_r)
        z_vals = np.linspace(0, self.H, n_z)
        t_vals = np.linspace(tc.t_span[0], tc.t_span[1], n_t)
        q_vals = np.linspace(0.2 * self.q_max, self.q_max, n_q)

        data_r, data_z, data_t, data_q, data_T = [], [], [], [], []

        for q_val in q_vals:
            for z_val in z_vals:
                # Axial variation: cosine shape
                q_axial = q_val * (1.0 + 0.3 * np.cos(np.pi * (z_val / self.H - 0.5)))
                T_surface_z = self.T_surface + 50.0 * np.cos(np.pi * (z_val / self.H - 0.5))

                for ti in t_vals:
                    # Time perturbation on q''' (simulates power changes)
                    q_t = q_axial * (1.0 + 0.05 * np.sin(2 * np.pi * ti / 10.0)
                                     + 0.02 * np.sin(2 * np.pi * ti / 2.0))
                    T_surface_t = T_surface_z + 5.0 * np.sin(2 * np.pi * ti / 10.0)

                    for r_val in r_vals:
                        # Fourier-Bessel steady-state solution
                        T_ss = T_surface_t + (q_t / (4 * self.k_f)) * (self.R**2 - r_val**2)
                        # Add small random noise for realism
                        T_val = T_ss + rng.normal(0, 2.0)

                        data_r.append(r_val)
                        data_z.append(z_val)
                        data_t.append(ti)
                        data_q.append(q_t)
                        data_T.append(T_val)

        self._data_r = np.array(data_r, dtype=np.float32)
        self._data_z = np.array(data_z, dtype=np.float32)
        self._data_t = np.array(data_t, dtype=np.float32)
        self._data_q = np.array(data_q, dtype=np.float32)
        self._data_T = np.array(data_T, dtype=np.float32)

        return {
            'r': self._data_r, 'z': self._data_z, 't': self._data_t,
            'q': self._data_q, 'T': self._data_T,
        }, None

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        device = self._device
        batch_size = self.config.training.batch_size
        n_total = len(self._data_r)

        progress = min(epoch / self.config.training.n_epochs, 1.0)
        lambda_pde = (self._lambda_pde_init +
                      (self._lambda_pde_final - self._lambda_pde_init) * progress)

        idx = torch.randperm(n_total)[:min(batch_size, n_total)]

        r_batch = torch.tensor(self._data_r[idx], dtype=torch.float32, device=device)
        z_batch = torch.tensor(self._data_z[idx], dtype=torch.float32, device=device)
        t_batch = torch.tensor(self._data_t[idx], dtype=torch.float32, device=device)
        q_batch = torch.tensor(self._data_q[idx], dtype=torch.float32, device=device)
        T_batch = torch.tensor(self._data_T[idx], dtype=torch.float32, device=device)

        r_n = r_batch / self.R
        z_n = z_batch / self.H
        t_n = t_batch / self.t_max
        q_n = q_batch / self.q_max

        self.model.train()
        self.optimizer.zero_grad()

        T_pred = self.model(r_n, z_n, t_n, q_n)
        loss_data = torch.mean((T_pred - T_batch) ** 2)

        # PDE residual on random collocation points
        r_col = torch.rand(batch_size, device=device)
        z_col = torch.rand(batch_size, device=device)
        t_col = torch.rand(batch_size, device=device)
        q_col = torch.rand(batch_size, device=device)

        residual = compute_radial_pde_residual(
            self.model, r_col, z_col, t_col, q_col,
            self.R, self.rho_f, self.cp_f, self.k_f, self.t_max)

        loss_pde = torch.mean(residual ** 2)
        loss = loss_data + lambda_pde * loss_pde

        loss.backward()
        self.optimizer.step()

        return {
            'loss_total': float(loss.item()),
            'loss_data': float(loss_data.item()),
            'loss_pde': float(loss_pde.item()),
            'lambda_pde': lambda_pde,
        }

    def validate(self) -> Dict[str, float]:
        device = self._device
        if self._data_r is None:
            return {'val_loss': 0.0, 'val_rmse': 0.0, 'val_mae': 0.0}

        self.model.eval()
        with torch.no_grad():
            idx = np.random.permutation(len(self._data_r))[:min(2000, len(self._data_r))]
            r_n = torch.tensor(self._data_r[idx], dtype=torch.float32, device=device) / self.R
            z_n = torch.tensor(self._data_z[idx], dtype=torch.float32, device=device) / self.H
            t_n = torch.tensor(self._data_t[idx], dtype=torch.float32, device=device) / self.t_max
            q_n = torch.tensor(self._data_q[idx], dtype=torch.float32, device=device) / self.q_max
            T_pred = self.model(r_n, z_n, t_n, q_n).cpu().numpy()

        T_true = self._data_T[idx]
        mse = float(np.mean((T_true - T_pred) ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(T_true - T_pred)))

        return {'val_loss': mse, 'val_rmse': rmse, 'val_mae': mae}

    def get_loss_history(self) -> list:
        return self.metrics_history
