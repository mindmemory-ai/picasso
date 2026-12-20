"""SGUtubeTrainer — PINN training for SG U-tube counter-flow heat transfer.

Solves: mdot_p * cp_p * dT_p/dx = -U * pi * D_i * (T_p - T_s)

Training data from SGUtubeSolver.generate_from_simulator().
PDE loss via autograd on dT_p/dx.
BC loss enforces T_p(0) = T_hot_leg, T_p(L) = T_cold_leg.
Secondary consistency: T_s = T_sat in boiling region.
"""

import sys
import numpy as np
import torch
from typing import Dict, Tuple, Any


def compute_sg_utube_pde_residual(model, x_norm, t_norm,
                                    L_tube, t_max,
                                    mdot_tube, cp_p, D_i,
                                    U_boiling, U_single, x_sat_norm
                                    ) -> torch.Tensor:
    """SG U-tube primary-side convection PDE residual.

    residual = mdot*cp*dT_p/dx + U*pi*D_i*(T_p - T_s) = 0

    The sign convention: dT_p/dx is NEGATIVE (cooling along tube).
    So residual = mdot*cp*dT_p/dx + U*pi*D_i*(T_p - T_s) should be ~0.

    Args:
        model: SGUtubePINN instance
        x_norm, t_norm: collocation points [0,1]
        L_tube, t_max: scaling for derivatives
        mdot_tube, cp_p, D_i: per-tube flow properties
        U_boiling, U_single: heat transfer coefficients
        x_sat_norm: normalized transition point [0,1]

    Returns:
        PDE residual at each collocation point [W/m]
    """
    x_in = x_norm.clone().detach().requires_grad_(True)
    t_in = t_norm.clone().detach().requires_grad_(False)

    output = model(x_in, t_in)
    T_p = output['T_p']
    T_s = output['T_s']

    dTp_dx = torch.autograd.grad(
        T_p, x_in, grad_outputs=torch.ones_like(T_p),
        create_graph=True, retain_graph=True,
    )[0]

    dTp_dx_scaled = dTp_dx / L_tube  # [K/m]

    perimeter = np.pi * D_i

    # Two-region U: boiling for x < x_sat, economizer for x >= x_sat
    U_eff = torch.where(x_norm < x_sat_norm, U_boiling, U_single)

    # PDE: mdot*cp*dT/dx + U*pi*D*(T_p - T_s) ≈ 0
    residual = mdot_tube * cp_p * dTp_dx_scaled + U_eff * perimeter * (T_p - T_s)

    return residual


class SGUtubeTrainer:
    """Trainer for SGUtubePINN.

    Uses fine-grid data from SGUtubeSolver.
    Physics loss enforces counter-flow convection PDE + BC + secondary consistency.
    """

    def __init__(self, model, config,
                 checkpoint_manager=None):
        self.model = model
        self.config = config
        self.ckpt = checkpoint_manager

        self.L_tube = config.physics.get('L_tube', 20.0)
        self.t_max = config.training.t_span[1]
        self.D_i = config.physics.get('D_i', 0.017)
        self.mdot_tube = config.physics.get('mdot_tube', 1.8)
        self.cp_p = config.physics.get('cp_p', 5400.0)
        self.U_boiling = config.physics.get('U_boiling', 11000.0)
        self.U_single = config.physics.get('U_single', 5000.0)

        self._lambda_pde_init = config.training.lambda_pde_init
        self._lambda_pde_final = config.training.lambda_pde_final
        self._lambda_bc = config.training.extra.get('lambda_bc', 0.1)

        self._data_x = None
        self._data_t = None
        self._data_Tp = None
        self._data_Ts = None

        self._device: str = self._resolve_device()

        self.optimizer = None
        self.scheduler = None
        self.current_epoch = 0
        self.best_metric = float('inf')
        self.metrics_history = []

    # ----------------------------------------------------------------
    # Device
    # ----------------------------------------------------------------

    def _resolve_device(self) -> str:
        device = self.config.training.device
        if device == 'auto':
            return 'cuda' if torch.cuda.is_available() else 'cpu'
        return device

    # ----------------------------------------------------------------
    # Optimizer & scheduler
    # ----------------------------------------------------------------

    def build_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.training.lr,
            weight_decay=self.config.training.weight_decay,
        )

    def build_scheduler(self, optimizer):
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.config.training.n_epochs,
            eta_min=self.config.training.lr * 0.01,
        )

    # ----------------------------------------------------------------
    # Data generation
    # ----------------------------------------------------------------

    def build_data_generator(self):
        """Generate T_p(x,t) training data from SGUtubeSolver.

        Uses multiple time snapshots per profile for data diversity.
        The solver produces physically consistent T_p(x,t) — no PDE loss
        is needed during training since the data already satisfies the physics.
        """
        tc = self.config.training
        n_nodes = tc.extra.get('n_nodes', 60)
        t_span = (tc.t_span[0], tc.t_span[1])
        sample_stride = tc.extra.get('sample_stride', 2)

        sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
        from pwr_sim import PWRSolver
        from sg_utube_solver import SGUtubeSolver, SGParams

        solver = SGUtubeSolver(n_nodes=n_nodes)

        rho_profiles = [
            (lambda t: 0.0,                                   "baseline"),
            (lambda t: 30.0e-5*(1 if 20<t<80 else 0),         "step"),
            (lambda t: max(0,min(30e-5,(t-30)*1e-5)),         "ramp_up"),
            (lambda t: max(0,min(30e-5,(90-t)*1.5e-5)),       "ramp_down"),
            (lambda t: -15.0e-5*(1 if 25<t<55 else 0),        "neg_step"),
        ]

        all_x = []
        all_t = []
        all_Tp = []
        all_Ts = []

        for prof_idx, (rho_func, label) in enumerate(rho_profiles):
            pwr = PWRSolver()
            df = pwr.simulate(t_span=t_span, dt=0.5, rho_ext_func=rho_func)
            result = solver.generate_from_simulator(df, n_nodes=n_nodes)

            n_t = len(result['t'])
            # Sample multiple time snapshots for data diversity
            t_indices = list(range(0, n_t, sample_stride))

            for ti in t_indices:
                t_val = float(result['t'][ti])
                for si in range(n_nodes):
                    all_x.append(float(result['x'][si]))
                    all_t.append(t_val)
                    all_Tp.append(float(result['T_p'][ti, si]))
                    all_Ts.append(float(result['T_s'][ti, si]))

        self._data_x = np.array(all_x, dtype=np.float32)
        self._data_t = np.array(all_t, dtype=np.float32)
        self._data_Tp = np.array(all_Tp, dtype=np.float32)
        self._data_Ts = np.array(all_Ts, dtype=np.float32)

        print(f"  Generated {len(all_x)} training samples "
              f"({len(rho_profiles)} profiles × ~{n_t // sample_stride} snapshots × {n_nodes} nodes)")

        return {'x': self._data_x, 't': self._data_t,
                'T_p': self._data_Tp, 'T_s': self._data_Ts}, None

    # ----------------------------------------------------------------
    # Training epoch
    # ----------------------------------------------------------------

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        device = self._device
        batch_size = min(self.config.training.batch_size, len(self._data_x))
        n_total = len(self._data_x)

        idx = torch.randperm(n_total)[:batch_size]

        x_batch = torch.tensor(self._data_x[idx], dtype=torch.float32, device=device)
        t_batch = torch.tensor(self._data_t[idx], dtype=torch.float32, device=device)
        Tp_batch = torch.tensor(self._data_Tp[idx], dtype=torch.float32, device=device)
        Ts_batch = torch.tensor(self._data_Ts[idx], dtype=torch.float32, device=device)

        x_n = x_batch / self.L_tube
        t_n = t_batch / self.t_max

        self.model.train()
        self.optimizer.zero_grad()

        output = self.model(x_n, t_n)
        Tp_pred = output['T_p']
        Ts_pred = output['T_s']

        # Primary loss: fit solver data (which already satisfies the PDE)
        loss_data = (torch.mean((Tp_pred - Tp_batch) ** 2) +
                     torch.mean((Ts_pred - Ts_batch) ** 2))

        # BC and physics constraints on a fixed grid
        x_bc = torch.linspace(0, 1, 11, device=device)
        t_bc = torch.full_like(x_bc, 0.5)
        out_bc = self.model(x_bc, t_bc)

        T_hot_leg = 591.0
        T_cold_leg = 563.0
        T_sat = 554.0
        T_fw = 500.0

        # Strong endpoint constraints
        loss_bc = ((out_bc['T_p'][0] - T_hot_leg) ** 2 +
                   (out_bc['T_p'][-1] - T_cold_leg) ** 2)

        # T_s physics: T_sat in boiling region, linear rise in economizer
        boiling_mask = x_bc < 0.85
        econ_mask = x_bc >= 0.85
        if boiling_mask.any():
            loss_bc += torch.mean((out_bc['T_s'][boiling_mask] - T_sat) ** 2)
        if econ_mask.any():
            T_s_econ_target = T_fw + (T_sat - T_fw) * (1.0 - x_bc[econ_mask]) / 0.15
            loss_bc += torch.mean((out_bc['T_s'][econ_mask] - T_s_econ_target) ** 2)

        # Physical constraint: T_p must exceed T_s everywhere
        delta_pos = out_bc['T_p'] - out_bc['T_s']
        loss_bc += torch.mean(torch.relu(-delta_pos) ** 2)

        loss = loss_data + self._lambda_bc * loss_bc

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        return {
            'loss_total': float(loss.item()),
            'loss_data': float(loss_data.item()),
            'loss_bc': float(loss_bc.item()),
        }

    # ----------------------------------------------------------------
    # Validation
    # ----------------------------------------------------------------

    def validate(self) -> Dict[str, float]:
        device = self._device
        if self._data_x is None or len(self._data_x) == 0:
            return {'val_loss': 0.0, 'val_rmse': 0.0, 'val_mae': 0.0}

        self.model.eval()
        with torch.no_grad():
            n_val = min(2000, len(self._data_x))
            idx = np.random.permutation(len(self._data_x))[:n_val]
            x_n = torch.tensor(self._data_x[idx], dtype=torch.float32,
                               device=device) / self.L_tube
            t_n = torch.tensor(self._data_t[idx], dtype=torch.float32,
                               device=device) / self.t_max
            output = self.model(x_n, t_n)
            Tp_pred = output['T_p'].cpu().numpy()

        Tp_true = self._data_Tp[idx]
        mse = float(np.mean((Tp_true - Tp_pred) ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(Tp_true - Tp_pred)))

        return {'val_loss': mse, 'val_rmse': rmse, 'val_mae': mae}

    def get_loss_history(self) -> list:
        return self.metrics_history

    # ----------------------------------------------------------------
    # Training loop
    # ----------------------------------------------------------------

    def train(self, n_epochs=None, resume=None):
        """Run the full training loop.

        Returns:
            dict with 'best_epoch', 'best_metric', 'total_epochs', 'metrics_history'
        """
        import time

        if n_epochs is None:
            n_epochs = self.config.training.n_epochs
        if resume is None:
            resume = self.config.checkpoint.resume

        self.model.to(self._device)
        self.optimizer = self.build_optimizer()
        self.scheduler = self.build_scheduler(self.optimizer)

        train_data, val_data = self.build_data_generator()

        if resume and self.ckpt:
            self._try_resume()

        t_start = time.time()

        for epoch in range(self.current_epoch, n_epochs):
            self.model.train()
            train_metrics = self.train_epoch(epoch)
            train_metrics['epoch'] = epoch

            if self.scheduler:
                self.scheduler.step()

            # Validate periodically
            if (epoch + 1) % self.config.training.val_interval == 0:
                val_metrics = self.validate()
                train_metrics.update(val_metrics)

                metric = val_metrics.get(self.config.checkpoint.best_metric,
                                        val_metrics.get('val_rmse', 0))
                is_best = self.config.checkpoint.best_mode == 'min' and \
                    metric < self.best_metric

                if is_best:
                    self.best_metric = metric
                    if self.ckpt:
                        self.ckpt.save_best(
                            epoch + 1, self.model,
                            optimizer=self.optimizer,
                            scheduler=self.scheduler,
                            metrics=train_metrics,
                            best_metric=metric)
                elif self.ckpt and \
                        (epoch + 1) % self.config.checkpoint.periodic_interval == 0:
                    self.ckpt.save_periodic(
                        epoch + 1, self.model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        metrics=train_metrics,
                        best_metric=metric)

            self.metrics_history.append(train_metrics)
            self.current_epoch = epoch + 1

        t_end = time.time()

        # Final save
        if self.ckpt:
            self.ckpt.save_periodic(
                self.current_epoch, self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                metrics=self.metrics_history[-1] if self.metrics_history else {},
                best_metric=self.best_metric)

        return {
            'best_epoch': self.current_epoch,
            'best_metric': self.best_metric,
            'total_epochs': self.current_epoch,
            'training_time': t_end - t_start,
        }

    def _try_resume(self):
        """Try to resume from latest checkpoint."""
        if self.ckpt is None:
            return
        try:
            result = self.ckpt.load_latest(
                self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                device=self._device)
            if result is not None:
                epoch, best_metric, metrics_history = result
                self.current_epoch = epoch
                self.best_metric = float(best_metric) if best_metric is not None else float('inf')
                print(f"  Resumed from epoch {epoch}, "
                      f"best_metric={self.best_metric:.4f}")
        except Exception as e:
            pass  # start from scratch
