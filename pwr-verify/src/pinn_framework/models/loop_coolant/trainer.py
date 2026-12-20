"""LoopCoolantTrainer — PINN training for full-loop 1D convection PDE.

Solves: rho*cp*dT/dt + mdot*cp/A*dT/ds = Q_section(s, T, t)

Training data from LoopPDESolver.generate_from_simulator().
PDE loss via autograd on (s, t) partial derivatives.
Periodic BC loss enforces T(s=0) = T(s=L) = T_in.
"""

import sys
import torch
import numpy as np
from typing import Dict, Tuple, Optional, Any

from pinn_framework.base_trainer import BaseTrainer
from pinn_framework.checkpoint import CheckpointManager
from pinn_framework.config import PinnConfig


def compute_loop_pde_residual(model, s_norm, t_norm, section_ids,
                               L_total, t_max, rho, cp, mdot, A_flow,
                               U_core, U_sg, T_f_val, T_sg_ref, T_in_val
                               ) -> torch.Tensor:
    """Full-loop convection PDE residual.

    residual = rho*cp*dT/dt + mdot*cp/A*dT/ds - Q_section(s, T)

    Args:
        model: LoopCoolantPINN instance.
        s_norm, t_norm, section_ids: collocation point coordinates.
        L_total, t_max: spatial and temporal scaling for derivatives.
        rho, cp, mdot, A_flow: coolant properties.
        U_core, U_sg: heat transfer coefficients.
        T_f_val: fuel temperature [K] (drives core heating).
        T_sg_ref: SG saturation temperature [K] (drives SG cooling).
        T_in_val: core inlet temperature [K] (for BC).

    Returns:
        PDE residual at each collocation point [K/s].
    """
    s_in = s_norm.clone().detach().requires_grad_(True)
    t_in = t_norm.clone().detach().requires_grad_(True)

    T_pred = model(s_in, t_in, section_ids)

    # dT/dt via autograd
    dT_dt = torch.autograd.grad(
        T_pred, t_in, grad_outputs=torch.ones_like(T_pred),
        create_graph=True, retain_graph=True,
    )[0]

    # dT/ds via autograd
    dT_ds = torch.autograd.grad(
        T_pred, s_in, grad_outputs=torch.ones_like(T_pred),
        create_graph=True, retain_graph=True,
    )[0]

    # Scale derivatives to physical units
    dT_dt_scaled = dT_dt / t_max       # [K/s]
    dT_ds_scaled = dT_ds / L_total     # [K/m]

    v = mdot / (rho * A_flow)

    # Section-dependent heat source
    Q_source = torch.zeros_like(T_pred)
    core_mask = (section_ids == 0)
    sg_mask = (section_ids == 2)

    if core_mask.any():
        Q_source[core_mask] = U_core * (T_f_val - T_pred[core_mask])
    if sg_mask.any():
        Q_source[sg_mask] = -U_sg * (T_pred[sg_mask] - T_sg_ref)

    # PDE: rho*cp*dT/dt + mdot*cp/A*dT/ds = Q
    residual = rho * cp * dT_dt_scaled + (mdot * cp / A_flow) * dT_ds_scaled - Q_source

    return residual


class LoopCoolantTrainer(BaseTrainer):
    """Trainer for LoopCoolantPINN.

    Uses fine-grid data from LoopPDESolver.
    Physics loss enforces 1D convection PDE + periodic BC.
    """

    def __init__(self, model, config: PinnConfig,
                 checkpoint_manager: CheckpointManager):
        super().__init__(model, config, checkpoint_manager)

        # Physics parameters
        self.L_total = config.physics.get('L_total', 37.0)
        self.t_max = config.training.t_span[1]
        self.rho = config.physics.get('rho', 740.0)
        self.cp = config.physics.get('cp', 5400.0)
        self.v_nom = config.physics.get('v_nom', 3.7)
        self.U_core = config.physics.get('U_core', 50000.0)
        self.U_sg = config.physics.get('U_sg', 50000.0)

        # Derived
        mdot_default = config.physics.get('rho', 740.0) * config.physics.get(
            'A_flow', 0.8) * config.physics.get('v_nom', 3.7)
        self.mdot = config.physics.get('mdot', mdot_default)
        self.A_flow = config.physics.get('A_flow', 0.8)

        self._lambda_pde_init = config.training.lambda_pde_init
        self._lambda_pde_final = config.training.lambda_pde_final
        self._lambda_periodic = config.training.extra.get('lambda_periodic', 0.1)

        # Training data arrays
        self._data_s = None
        self._data_t = None
        self._data_sec = None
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
        """Generate training data from LoopPDESolver.

        Runs the PWR simulator for various transients, then uses
        LoopPDESolver to generate fine-grid T(s,t) along the full loop.
        """
        tc = self.config.training
        n_nodes = tc.extra.get('n_nodes_loop', 120)
        t_span = (tc.t_span[0], tc.t_span[1])
        n_runs = tc.extra.get('n_sim_runs', 8)

        sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
        from pwr_sim import PWRSolver
        from loop_pde_solver import LoopPDESolver

        solver = LoopPDESolver(n_nodes=n_nodes)

        # Perturbation profiles
        def baseline(t):
            return 0.0

        def step_pos(t):
            return 30.0e-5 * (1.0 if 50 < t < 300 else 0.0)

        def step_neg(t):
            return -30.0e-5 * (1.0 if 80 < t < 250 else 0.0)

        def step_flow(t):
            return 0.0  # flow perturbation handled separately

        profiles = [baseline, step_pos, step_neg]

        all_s = []
        all_t = []
        all_sec = []
        all_T = []

        sample_stride = max(1, tc.extra.get('sample_stride', 20))

        for prof_idx, rho_func in enumerate(profiles):
            pwr = PWRSolver()
            df = pwr.simulate(t_span=t_span, dt=0.5, rho_ext_func=rho_func)
            result = solver.generate_from_simulator(df, n_nodes=n_nodes)

            n_t = len(result['t'])
            indices = list(range(0, n_t, sample_stride))
            if len(indices) > 100:
                rng = np.random.RandomState(42 + prof_idx)
                indices = sorted(rng.choice(indices, 100, replace=False))

            for ti in indices:
                t_val = float(result['t'][ti])
                for si in range(0, n_nodes, 2):  # stride to reduce dataset size
                    all_s.append(float(result['s'][si]))
                    all_t.append(t_val)
                    all_sec.append(int(result['section_ids'][si]))
                    all_T.append(float(result['T'][ti, si]))

        self._data_s = np.array(all_s, dtype=np.float32)
        self._data_t = np.array(all_t, dtype=np.float32)
        self._data_sec = np.array(all_sec, dtype=np.int64)
        self._data_T = np.array(all_T, dtype=np.float32)

        print(f"  Generated {len(all_s)} training samples from {len(profiles)} "
              f"simulator runs (t_span={t_span}s, {n_nodes} nodes)")

        return {
            's': self._data_s, 't': self._data_t,
            'section_id': self._data_sec, 'T': self._data_T,
        }, None

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        device = self._device
        batch_size = self.config.training.batch_size
        n_total = len(self._data_s)

        progress = min(epoch / self.config.training.n_epochs, 1.0)
        lambda_pde = (self._lambda_pde_init +
                      (self._lambda_pde_final - self._lambda_pde_init) * progress)

        idx = torch.randperm(n_total)[:batch_size]

        s_batch = torch.tensor(self._data_s[idx], dtype=torch.float32, device=device)
        t_batch = torch.tensor(self._data_t[idx], dtype=torch.float32, device=device)
        sec_batch = torch.tensor(self._data_sec[idx], dtype=torch.long, device=device)
        T_batch = torch.tensor(self._data_T[idx], dtype=torch.float32, device=device)

        s_n = s_batch / self.L_total
        t_n = t_batch / self.t_max
        T_offset = self.model.T_offset
        T_scale = self.model.T_scale
        T_n = (T_batch - T_offset) / T_scale

        self.model.train()
        self.optimizer.zero_grad()

        T_pred = self.model(s_n, t_n, sec_batch)
        loss_data = torch.mean((T_pred - T_batch) ** 2)

        # PDE residual on collocation points (random s, t across all sections)
        s_col = torch.rand(batch_size, device=device)
        t_col = torch.rand(batch_size, device=device)
        sec_col = torch.randint(0, self.model.n_sections, (batch_size,),
                                device=device)

        T_f_val = 900.0
        T_sg_val = 554.0
        T_in_val = 563.0

        residual_pde = compute_loop_pde_residual(
            self.model, s_col, t_col, sec_col,
            self.L_total, self.t_max,
            self.rho, self.cp, self.mdot, self.A_flow,
            self.U_core, self.U_sg, T_f_val, T_sg_val, T_in_val)

        # Periodic BC loss: T(s=0) ≈ T(s=1) ≈ T_in
        s_bc = torch.tensor([0.0, 1.0], device=device)
        t_bc = torch.tensor([0.5, 0.5], device=device)
        sec_core = torch.zeros(2, dtype=torch.long, device=device)
        T_bc = self.model(s_bc, t_bc, sec_core)
        loss_periodic = torch.mean((T_bc - T_in_val) ** 2)

        loss_pde = torch.mean(residual_pde ** 2)
        loss = loss_data + lambda_pde * loss_pde + self._lambda_periodic * loss_periodic

        loss.backward()
        self.optimizer.step()

        return {
            'loss_total': float(loss.item()),
            'loss_data': float(loss_data.item()),
            'loss_pde': float(loss_pde.item()),
            'loss_periodic': float(loss_periodic.item()),
            'lambda_pde': lambda_pde,
        }

    def validate(self) -> Dict[str, float]:
        device = self._device
        if self._data_s is None or len(self._data_s) == 0:
            return {'val_loss': 0.0, 'val_rmse': 0.0, 'val_mae': 0.0}

        self.model.eval()
        with torch.no_grad():
            n_val = min(2000, len(self._data_s))
            idx = np.random.permutation(len(self._data_s))[:n_val]
            s_n = torch.tensor(self._data_s[idx], dtype=torch.float32, device=device) / self.L_total
            t_n = torch.tensor(self._data_t[idx], dtype=torch.float32, device=device) / self.t_max
            sec = torch.tensor(self._data_sec[idx], dtype=torch.long, device=device)
            T_pred = self.model(s_n, t_n, sec).cpu().numpy()

        T_true = self._data_T[idx]
        mse = float(np.mean((T_true - T_pred) ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(T_true - T_pred)))

        return {'val_loss': mse, 'val_rmse': rmse, 'val_mae': mae}

    def get_loss_history(self) -> list:
        return self.metrics_history
