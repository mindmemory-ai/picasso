"""
CoolantTrainer — Causal time-marching training for CoolantPINN.

Refactored from the original causal_time_marching_train() function into
a BaseTrainer subclass with CheckpointManager integration.
"""

import torch
import numpy as np
from typing import Dict, Tuple, Optional, Any

from pinn_framework.base_trainer import BaseTrainer
from pinn_framework.checkpoint import CheckpointManager
from pinn_framework.config import PinnConfig


def compute_pde_residual(model, z_norm, t_norm,
                         rho, cp, v, U_coeff, H, t_max,
                         T_f_func=None) -> torch.Tensor:
    """Compute convection PDE residual via autograd.

    PDE: rho*cp * dT/dt + v * dT/dz = U * (T_f(z) - T(z))
    """
    dT_char = 35.0

    z_in = z_norm.clone().detach().requires_grad_(True)
    t_in = t_norm.clone().detach().requires_grad_(True)

    T_pred = model(z_in, t_in)

    dT_dzn = torch.autograd.grad(
        T_pred, z_in, grad_outputs=torch.ones_like(T_pred),
        create_graph=True, retain_graph=True,
    )[0]

    dT_dtn = torch.autograd.grad(
        T_pred, t_in, grad_outputs=torch.ones_like(T_pred),
        create_graph=True, retain_graph=True,
    )[0]

    dT_dz_phys = dT_dzn / H
    dT_dt_phys = dT_dtn / t_max

    if T_f_func is not None:
        T_f_val = T_f_func(z_in)
    else:
        T_f_val = 900.0 * (1.0 + torch.cos(torch.pi * (z_in - 0.5)))

    residual_phys = (dT_dt_phys + v * dT_dz_phys -
                     U_coeff / (rho * cp) * (T_f_val - T_pred))

    scale = v * dT_char / H + 1e-8
    residual = residual_phys / scale
    return residual


class CoolantTrainer(BaseTrainer):
    """Causal time-marching trainer for the coolant convection PINN.

    Trains sequentially in time windows so the model learns early-time
    physics before late-time extrapolation.
    """

    def __init__(self, model, config: PinnConfig,
                 checkpoint_manager: CheckpointManager):
        super().__init__(model, config, checkpoint_manager)

        self.H = config.physics.get('H', 4.0)
        self.t_max = config.training.t_span[1]
        self.rho = config.physics.get('rho', 740.0)
        self.cp = config.physics.get('cp', 5400.0)
        self.v = config.physics.get('v', 3.7)
        self.U_coeff = config.physics.get('U', 50000.0)

        self._n_windows = config.training.extra.get('n_windows', 10)
        self._epochs_per_window = config.training.extra.get('epochs_per_window', 2000)
        self._lambda_pde_init = config.training.lambda_pde_init
        self._lambda_pde_final = config.training.lambda_pde_final

        self._data_t = None
        self._data_z = None
        self._data_T = None
        self._window = 0
        self._T_f_func = None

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
            T_max=self._n_windows * self._epochs_per_window,
            eta_min=self.config.training.lr * 0.01,
        )

    def build_data_generator(self) -> Tuple[Any, Any]:
        """Generate training data from ConvectionPDESolver.

        Returns:
            (data_dict, None) — data as dict since we use random collocation
        """
        from .pde_solver import ConvectionPDESolver

        tc = self.config.training
        solver = ConvectionPDESolver(
            n_nodes=tc.n_nodes_pde, H=self.H,
            rho=self.rho, cp=self.cp,
            mdot=self.rho * self.v * 1.5,  # reconstruct mdot
            A_flow=1.5, U=self.U_coeff,
        )

        T_in = lambda t: 563.0 + 2.0 * np.sin(2 * np.pi * t / 60.0)
        T_f = lambda t: 900.0 + 10.0 * np.sin(2 * np.pi * t / 30.0)

        result = solver.solve(t_span=tc.t_span, dt_eval=tc.dt_eval,
                              T_in_func=T_in, T_f_func=T_f)

        tt, zz = np.meshgrid(result['t'], result['z'], indexing='ij')
        data_t = tt.flatten()[::2]   # subsample for speed
        data_z = zz.flatten()[::2]
        data_T = result['T'].flatten()[::2]

        self._data_t = data_t
        self._data_z = data_z
        self._data_T = data_T

        return {'t': data_t, 'z': data_z, 'T': data_T}, None

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train one epoch within the current time window.

        The causal marching windows are handled by the flat epoch count:
        window = epoch // epochs_per_window.
        """
        device = self._device
        batch_size = self.config.training.batch_size

        # Compute current time window
        window = epoch // self._epochs_per_window
        window = min(window, self._n_windows - 1)
        t_win_end = (window + 1) * (self.t_max / self._n_windows)

        # Filter data to current window
        t_tensor = torch.tensor(self._data_t, dtype=torch.float32)
        z_tensor = torch.tensor(self._data_z, dtype=torch.float32)
        T_tensor = torch.tensor(self._data_T, dtype=torch.float32)

        if window < self._n_windows - 1:
            mask = t_tensor <= t_win_end
        else:
            mask = torch.ones_like(t_tensor, dtype=torch.bool)

        z_win = (z_tensor[mask] / self.H).to(device)
        t_win = (t_tensor[mask] / self.t_max).to(device)
        T_win = T_tensor[mask].to(device)

        n_data = len(z_win)
        n_collocation = max(batch_size, n_data)

        # PDE weight schedule
        lambda_pde = (self._lambda_pde_init +
                      (self._lambda_pde_final - self._lambda_pde_init) *
                      (window / max(self._n_windows - 1, 1)))

        self.model.train()
        self.optimizer.zero_grad()

        # Data loss
        if n_data > batch_size:
            idx = torch.randperm(n_data)[:batch_size]
        else:
            idx = torch.arange(n_data)

        T_pred_data = self.model(z_win[idx], t_win[idx])
        loss_data = torch.mean((T_pred_data - T_win[idx]) ** 2)

        # PDE residual on random collocation points
        z_col = torch.rand(batch_size, device=device)
        t_col = (t_win_end / self.t_max) * torch.rand(batch_size, device=device)

        residual = compute_pde_residual(
            self.model, z_col, t_col,
            self.rho, self.cp, self.v, self.U_coeff,
            self.H, self.t_max, self._T_f_func)

        loss_pde = torch.mean(residual ** 2)
        loss = loss_data + lambda_pde * loss_pde

        loss.backward()
        self.optimizer.step()

        return {
            'loss_total': float(loss.item()),
            'loss_data': float(loss_data.item()),
            'loss_pde': float(loss_pde.item()),
            'lambda_pde': lambda_pde,
            'window': window,
            't_win_end': t_win_end,
        }

    def validate(self) -> Dict[str, float]:
        """Compute RMSE and MAE on full data."""
        device = self._device
        if self._data_t is None:
            return {'val_loss': 0.0, 'val_rmse': 0.0, 'val_mae': 0.0}

        self.model.eval()
        with torch.no_grad():
            z_n = torch.tensor(self._data_z, dtype=torch.float32).to(device) / self.H
            t_n = torch.tensor(self._data_t, dtype=torch.float32).to(device) / self.t_max
            T_pred = self.model(z_n, t_n).cpu().numpy()

        T_true = self._data_T
        mse = float(np.mean((T_true - T_pred) ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(T_true - T_pred)))

        return {'val_loss': mse, 'val_rmse': rmse, 'val_mae': mae}

    def get_loss_history(self) -> list:
        return self.metrics_history
