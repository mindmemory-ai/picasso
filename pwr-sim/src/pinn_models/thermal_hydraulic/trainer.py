"""1D axial transient thermal-hydraulic PINN trainer.

Training loop with:
- PDE residual loss (interior collocation in z,t with T_in, m_dot params)
- Boundary condition loss (Dirichlet inlet at z=0, Neumann outlet at z=H)
- Initial condition loss (linear profile T(z) at t=0)
- Checkpoint/resume via CheckpointManager
- Mixed precision (AMP) on CUDA
- Cosine annealing LR schedule

Quality: file+console logging, NaN detection, grad monitoring, GPU tracking,
periodic metrics dump, emergency save on exception.
"""

import json
import logging
import math
import os
import signal
import sys
import time
import traceback
from datetime import datetime
from typing import Dict, Optional, Tuple

import torch

from pinn_models.checkpoint import CheckpointManager

LOG_DIR = os.path.expanduser("~/picasso_expriments/logs")


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logger(name: str, log_dir: str = LOG_DIR) -> logging.Logger:
    """Dual output: console (INFO+) + file (DEBUG+)."""
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"{name}_{ts}.log")

    logger = logging.getLogger(f"{name}_{ts}")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%H:%M:%S"
    )

    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    logger.info("Log file: %s", log_path)
    return logger


# ---------------------------------------------------------------------------
# 1D axial + time collocation sampling
# ---------------------------------------------------------------------------

def sample_line(n: int, z_max: float, t_max: float) -> torch.Tensor:
    """Sample n points in [0, z_max] × [0, t_max].

    Returns (N, 6) tensor: (z, t, T_in, m_dot, q_wall, F_z) — raw physical values.
    Model normalizes internally.
    """
    pts = torch.rand(n, 6)
    pts[:, 0] *= z_max   # z
    pts[:, 1] *= t_max   # t
    # T_in ∈ [540, 580] K
    pts[:, 2] = 540.0 + pts[:, 2] * 40.0
    # m_dot ∈ [10000, 20000] kg/s
    pts[:, 3] = 10000.0 + pts[:, 3] * 10000.0
    # q_wall ∈ [0.3, 1.0] MW/m²
    pts[:, 4] = 0.3 + pts[:, 4] * 0.7
    # F_z ∈ [1.2, 2.0]
    pts[:, 5] = 1.2 + pts[:, 5] * 0.8
    return pts


def sample_boundary_inlet(n: int, t_max: float) -> torch.Tensor:
    """Sample n points at z=0 (inlet boundary), t ∈ [0, T_max].

    Returns (N, 6) tensor — raw physical values (model normalizes internally).
    """
    pts = torch.rand(n, 6)
    pts[:, 0] = 0.0
    pts[:, 1] *= t_max
    pts[:, 2] = 540.0 + pts[:, 2] * 40.0
    pts[:, 3] = 10000.0 + pts[:, 3] * 10000.0
    pts[:, 4] = 0.3 + pts[:, 4] * 0.7       # q_wall [MW/m²]
    pts[:, 5] = 1.2 + pts[:, 5] * 0.8        # F_z
    return pts


def sample_boundary_outlet(n: int, z_max: float, t_max: float) -> torch.Tensor:
    """Sample n points at z=z_max (outlet boundary), t ∈ [0, T_max].

    Returns (N, 6) tensor — raw physical values (model normalizes internally).
    """
    pts = torch.rand(n, 6)
    pts[:, 0] = z_max
    pts[:, 1] *= t_max
    pts[:, 2] = 540.0 + pts[:, 2] * 40.0
    pts[:, 3] = 10000.0 + pts[:, 3] * 10000.0
    pts[:, 4] = 0.3 + pts[:, 4] * 0.7       # q_wall [MW/m²]
    pts[:, 5] = 1.2 + pts[:, 5] * 0.8        # F_z
    return pts


def sample_initial(n: int, z_max: float) -> torch.Tensor:
    """Sample n points at t=0: z ∈ [0, z_max].

    Returns (N, 6) tensor — raw physical values (model normalizes internally).
    """
    pts = torch.rand(n, 6)
    pts[:, 0] *= z_max
    pts[:, 1] = 0.0
    pts[:, 2] = 540.0 + pts[:, 2] * 40.0
    pts[:, 3] = 10000.0 + pts[:, 3] * 10000.0
    pts[:, 4] = 0.3 + pts[:, 4] * 0.7       # q_wall [MW/m²]
    pts[:, 5] = 1.2 + pts[:, 5] * 0.8        # F_z
    return pts


def add_params(zt: torch.Tensor, T_in: float, m_dot: float,
               q_wall: float = 0.65, F_z: float = 1.55) -> torch.Tensor:
    """Add physical param columns to (z, t) points → (N, 6) with raw physical values.

    Model normalizes internally.
    """
    n = zt.shape[0]
    return torch.cat([
        zt,
        torch.full((n, 1), T_in, dtype=zt.dtype, device=zt.device),
        torch.full((n, 1), m_dot, dtype=zt.dtype, device=zt.device),
        torch.full((n, 1), q_wall, dtype=zt.dtype, device=zt.device),
        torch.full((n, 1), F_z, dtype=zt.dtype, device=zt.device),
    ], dim=1)


def sample_param_range(n: int, param_spec: Tuple[float, float]) -> torch.Tensor:
    """Sample n values uniformly in [low, high]."""
    return torch.rand(n) * (param_spec[1] - param_spec[0]) + param_spec[0]


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class ThermalHydraulicTrainer:
    """Training loop for 1D axial transient thermal-hydraulic PINN."""

    def __init__(
        self,
        model: torch.nn.Module,
        pde,  # ThermalHydraulicPDE
        config: dict,
        device: str = "auto",
        log_dir: str = LOG_DIR,
    ):
        self.model = model
        self.pde = pde
        self.config = config

        # ---- Device ----
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.model = self.model.to(self.device)

        # ---- Logger ----
        model_name = config.get("model", {}).get("name", "thermal_hydraulic")
        self.log = setup_logger(model_name, log_dir)
        self.log_dir = log_dir

        # ---- Training config ----
        tc = config.get("training", {})
        self.n_epochs = tc.get("n_epochs", 100)
        self.lr = tc.get("lr", 0.001)
        self.weight_decay = tc.get("weight_decay", 1e-5)
        self.lambda_pde = tc.get("lambda_pde", 1.0)
        self.lambda_bc = tc.get("lambda_bc", 100.0)
        self.lambda_ic = tc.get("lambda_ic", 50.0)
        self.lambda_data = tc.get("lambda_data", 0.0)
        self.val_interval = tc.get("val_interval", 20)
        self.log_interval = tc.get("log_interval", 5)
        self.metrics_dump_interval = tc.get("metrics_dump_interval", 50)
        self.grad_clip_norm = tc.get("grad_clip_norm", None)
        self.use_amp = tc.get("use_amp", True) and self.device.type == "cuda"

        # Collocation counts
        self.n_interior = tc.get("n_collocation", 2048)
        self.n_boundary = tc.get("n_boundary", 256)
        self.n_ic = tc.get("n_ic", 256)
        self.n_val = tc.get("n_val", 512)

        # Time domain
        self.T_max = config.get("physics", {}).get("T_max", 10.0)

        # ---- Parameter ranges for training ----
        self.T_in_range = (540.0, 580.0)     # K
        self.m_dot_range = (10000.0, 20000.0)  # kg/s

        # ---- Optimizer ----
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        # ---- LR scheduler ----
        lr_cfg = tc.get("lr_schedule_params", {})
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=lr_cfg.get("T_max", self.n_epochs),
            eta_min=lr_cfg.get("eta_min", 1e-6),
        )

        # ---- Checkpoint ----
        ckpt_cfg = config.get("checkpoint", {})
        save_dir = os.path.expanduser(
            ckpt_cfg.get("save_dir", "checkpoints/thermal_hydraulic")
        )
        self.ckpt = CheckpointManager(
            save_dir=save_dir,
            best_metric_name=ckpt_cfg.get("best_metric", "val_loss"),
            best_mode=ckpt_cfg.get("best_mode", "min"),
            periodic_interval=ckpt_cfg.get("periodic_interval", 50),
            keep_last_n=ckpt_cfg.get("keep_last_n", 3),
        )

        self.start_epoch = 0
        self.metrics_history: list = []
        self.best_metric = float("inf")
        self.scaler = torch.amp.GradScaler(str(self.device)) if self.use_amp else None

        # ---- Validation set ----
        self._z_val_int: Optional[torch.Tensor] = None
        self._z_val_inlet: Optional[torch.Tensor] = None
        self._z_val_outlet: Optional[torch.Tensor] = None
        self._z_val_ic: Optional[torch.Tensor] = None
        self._prep_validation_set()

        # ---- Resume ----
        if ckpt_cfg.get("resume", True):
            self._try_resume()

        # ---- Interrupt handler ----
        self._interrupted = False
        self._prev_handler = signal.signal(signal.SIGINT, self._signal_handler)

        # ---- Log setup ----
        self._log_setup()
        self._dump_config_json()

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _prep_validation_set(self):
        """Generate fixed validation point sets with nominal params."""
        torch.manual_seed(999)
        z_max = self.pde.H_active
        t_max = self.T_max
        T_in_val = self.pde.T_in_nom
        m_dot_val = self.pde.m_dot_nom

        zt_int = sample_line(self.n_val, z_max, t_max)
        self._z_val_int = add_params(zt_int[:, 0:2], T_in_val, m_dot_val).to(self.device)

        n_bc = max(32, self.n_boundary // 2)
        zt_in = sample_boundary_inlet(n_bc, t_max)
        self._z_val_inlet = add_params(zt_in[:, 0:2], T_in_val, m_dot_val).to(self.device)

        zt_out = sample_boundary_outlet(n_bc, z_max, t_max)
        self._z_val_outlet = add_params(zt_out[:, 0:2], T_in_val, m_dot_val).to(self.device)

        zt_ic = sample_initial(n_bc, z_max)
        self._z_val_ic = add_params(zt_ic[:, 0:2], T_in_val, m_dot_val).to(self.device)

        torch.manual_seed(int(time.time() * 1000) % (2**31))

    def _log_setup(self):
        self.log.info("=" * 60)
        self.log.info("Training Setup — %s",
                      self.config.get("model", {}).get("name", "unknown"))
        self.log.info("=" * 60)
        self.log.info("Device:    %s", self.device)
        self.log.info("AMP:       %s", self.use_amp)
        self.log.info("Params:    %s", f"{self.model.get_num_params():,}")
        self.log.info("H_active:  %.2f m", self.pde.H_active)
        self.log.info("T_max:     %.1f s", self.T_max)
        self.log.info("rho_M:     %.1f kg/m³", self.pde.rho_M)
        self.log.info("c_pM:      %.1f J/(kg·K)", self.pde.c_pM)
        self.log.info("k_eff:     %.1f W/(m·K)", self.pde.k_eff)
        self.log.info("u_nom:     %.2f m/s", self.pde.u_nom)
        self.log.info("T_in_nom:  %.1f K", self.pde.T_in_nom)
        self.log.info("T_out_nom: %.1f K", self.pde.T_out_nom)
        self.log.info("m_dot_nom: %.0f kg/s", self.pde.m_dot_nom)
        self.log.info("P_h:       %.0f m", self.pde.P_h)
        self.log.info("A_flow:    %.2f m²", self.pde.A_flow)
        self.log.info("")
        self.log.info("Hyperparameters:")
        self.log.info("  n_epochs:      %d", self.n_epochs)
        self.log.info("  lr:            %.1e", self.lr)
        self.log.info("  lambda_pde:    %.1f", self.lambda_pde)
        self.log.info("  lambda_bc:     %.1f", self.lambda_bc)
        self.log.info("  lambda_ic:     %.1f", self.lambda_ic)
        self.log.info("")
        self.log.info("Collocation: %d interior + %d×2 boundary + %d IC",
                      self.n_interior, self.n_boundary, self.n_ic)
        self.log.info("Checkpoint:  %s", self.ckpt.save_dir)
        if self.start_epoch > 0:
            self.log.info("Resumed from epoch %d", self.start_epoch - 1)
        if self.device.type == "cuda":
            self.log.info("GPU: %s (%.1f GB)",
                          torch.cuda.get_device_name(0),
                          torch.cuda.get_device_properties(0).total_memory / 1e9)
        self.log.info("=" * 60)

    def _dump_config_json(self):
        summary = self.summary()
        config_path = os.path.join(self.ckpt.save_dir, "train_config.json")
        os.makedirs(self.ckpt.save_dir, exist_ok=True)
        with open(config_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        self.log.debug("Config saved to %s", config_path)

    def summary(self) -> dict:
        return {
            "model_name": self.config.get("model", {}).get("name", "unknown"),
            "pde": self.config.get("model", {}).get("pde_name", "unknown"),
            "device": str(self.device),
            "use_amp": self.use_amp,
            "n_params": self.model.get_num_params(),
            "hyperparameters": {
                "n_epochs": self.n_epochs,
                "lr": self.lr,
                "weight_decay": self.weight_decay,
                "lambda_pde": self.lambda_pde,
                "lambda_bc": self.lambda_bc,
                "lambda_ic": self.lambda_ic,
            },
            "physics": {
                "H_active_m": self.pde.H_active,
                "T_max_s": self.T_max,
                "rho_M_kg_per_m3": self.pde.rho_M,
                "c_pM_J_per_kgK": self.pde.c_pM,
                "k_eff_W_per_mK": self.pde.k_eff,
                "u_nom_m_per_s": self.pde.u_nom,
                "T_in_nom_K": self.pde.T_in_nom,
                "T_out_nom_K": self.pde.T_out_nom,
            },
            "collocation": {
                "n_interior": self.n_interior,
                "n_boundary_per_type": self.n_boundary,
                "n_ic": self.n_ic,
                "n_val": self.n_val,
            },
            "checkpoint_dir": self.ckpt.save_dir,
            "log_dir": self.log_dir,
            "start_epoch": self.start_epoch,
        }

    # ------------------------------------------------------------------
    # Signal handling
    # ------------------------------------------------------------------

    def _signal_handler(self, signum, frame):
        self.log.warning("SIGINT received — saving after current epoch")
        self._interrupted = True

    # ------------------------------------------------------------------
    # Checkpoint / Resume
    # ------------------------------------------------------------------

    def _try_resume(self):
        try:
            result = self.ckpt.load_latest(
                self.model, self.optimizer, self.scheduler, str(self.device)
            )
        except Exception as e:
            self.log.error("Failed to load checkpoint: %s — starting fresh", e)
            return
        if result is not None:
            epoch, best_metric, history = result
            self.start_epoch = epoch + 1
            self.best_metric = float(best_metric) if best_metric is not None else float("inf")
            if history:
                self.metrics_history = history
            self.log.info("Resumed from epoch %d (best_metric=%.4e)", epoch, self.best_metric)

    def _emergency_save(self, epoch: int, exc_info: str = ""):
        save_path = os.path.join(self.ckpt.save_dir, f"emergency_epoch_{epoch}.pth")
        os.makedirs(self.ckpt.save_dir, exist_ok=True)
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_metric": self.best_metric,
            "metrics_history": self.metrics_history,
            "exception": exc_info,
            "timestamp": datetime.now().isoformat(),
        }, save_path)
        self.log.info("Emergency checkpoint saved to %s", save_path)

        if self.metrics_history:
            json_path = os.path.join(self.ckpt.save_dir, f"metrics_dump_{epoch}.json")
            try:
                with open(json_path, "w") as f:
                    json.dump(self.metrics_history, f, indent=2)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Core training
    # ------------------------------------------------------------------

    def _compute_loss(
        self,
        zt_int: torch.Tensor,
        zt_inlet: torch.Tensor,
        zt_outlet: torch.Tensor,
        zt_ic: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute total loss: PDE + BC + IC."""
        # PDE residual
        residuals, pde_components = self.pde.residual(self.model, zt_int)
        loss_pde = residuals.pow(2).mean()

        # BC: inlet (Dirichlet) + outlet (Neumann)
        loss_bc, bc_components = self.pde.boundary_residual(
            self.model, zt_inlet, zt_outlet
        )

        # IC: linear temperature profile at t=0
        loss_ic = self.pde.initial_condition(self.model, zt_ic)

        total = (
            self.lambda_pde * loss_pde
            + self.lambda_bc * loss_bc
            + self.lambda_ic * loss_ic
        )

        components = {
            "loss_total": total.item(),
            "loss_pde": loss_pde.item(),
            "loss_bc": loss_bc.item(),
            "loss_bc_inlet": bc_components["loss_bc_inlet"].item(),
            "loss_bc_outlet": bc_components["loss_bc_outlet"].item(),
            "loss_ic": loss_ic.item(),
        }

        return total, components

    def _compute_grad_norm(self) -> float:
        total_norm_sq = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                total_norm_sq += p.grad.data.norm(2).item() ** 2
        return math.sqrt(total_norm_sq)

    def _check_nan(self, components: dict, epoch: int) -> bool:
        for k, v in components.items():
            if not math.isfinite(v):
                self.log.error("Epoch %d: %s = %s — NaN/Inf!", epoch, k, v)
                return True
        return False

    def _get_gpu_mem_mb(self) -> Optional[float]:
        if self.device.type != "cuda":
            return None
        return torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)

    def _dump_metrics_json(self):
        json_path = os.path.join(self.ckpt.save_dir, "metrics_history.json")
        try:
            with open(json_path, "w") as f:
                json.dump(self.metrics_history, f, indent=2)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self, data_loader=None) -> list:
        """Run full training loop."""
        self.model.train()

        # Pre-generate training collocation (all 6-column tensors)
        torch.manual_seed(42)
        z_max = self.pde.H_active
        t_max = self.T_max

        zt_int = sample_line(self.n_interior, z_max, t_max).to(self.device)
        zt_inlet = sample_boundary_inlet(self.n_boundary, t_max).to(self.device)
        zt_outlet = sample_boundary_outlet(self.n_boundary, z_max, t_max).to(self.device)
        zt_ic = sample_initial(self.n_ic, z_max).to(self.device)

        torch.manual_seed(int(time.time() * 1000) % (2**31))

        self.log.info("Training points: %d interior + %d inlet + %d outlet + %d IC",
                      zt_int.shape[0], zt_inlet.shape[0],
                      zt_outlet.shape[0], zt_ic.shape[0])

        t_start = time.perf_counter()
        last_metrics_dump = 0

        try:
            for epoch in range(self.start_epoch, self.n_epochs):
                if self._interrupted:
                    self._emergency_save(epoch, "KeyboardInterrupt")
                    self.log.info("Training stopped by user at epoch %d.", epoch)
                    break

                t0 = time.perf_counter()

                # Training step
                self.optimizer.zero_grad()
                if self.use_amp:
                    with torch.amp.autocast("cuda"):
                        loss, components = self._compute_loss(
                            zt_int, zt_inlet, zt_outlet, zt_ic)
                    self.scaler.scale(loss).backward()
                    if self.grad_clip_norm:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.grad_clip_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss, components = self._compute_loss(
                        zt_int, zt_inlet, zt_outlet, zt_ic)
                    loss.backward()
                    if self.grad_clip_norm:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.grad_clip_norm)
                    self.optimizer.step()

                # NaN check
                if self._check_nan(components, epoch):
                    self._emergency_save(epoch, f"NaN at epoch {epoch}")
                    raise RuntimeError(
                        f"Loss diverged at epoch {epoch}. "
                        f"Emergency checkpoint saved to {self.ckpt.save_dir}"
                    )

                grad_norm = self._compute_grad_norm()
                self.scheduler.step()
                dt = time.perf_counter() - t0

                # Record
                lr = self.optimizer.param_groups[0]["lr"]
                components["epoch"] = epoch
                components["lr"] = lr
                components["dt_s"] = dt
                components["grad_norm"] = grad_norm
                gpu_mem = self._get_gpu_mem_mb()
                if gpu_mem is not None:
                    components["gpu_mem_mb"] = gpu_mem
                self.metrics_history.append(components)

                # Log
                if epoch % self.log_interval == 0 or epoch < 5:
                    gpu_str = f" | GPU={gpu_mem:.0f}MB" if gpu_mem else ""
                    self.log.info(
                        "Epoch %4d/%d | loss=%6.4f | PDE=%6.4f | BC=%6.4f | "
                        "IC=%6.4f | grad=%5.1f | lr=%.1e | %.2fs%s",
                        epoch, self.n_epochs, components["loss_total"],
                        components["loss_pde"], components["loss_bc"],
                        components["loss_ic"], grad_norm, lr, dt, gpu_str,
                    )

                self.log.debug(
                    "epoch=%d loss=%.4e pde=%.4e bc=%.4e(inlet=%.4e outlet=%.4e) "
                    "ic=%.4e grad=%.2f lr=%.2e",
                    epoch, components["loss_total"], components["loss_pde"],
                    components["loss_bc"], components["loss_bc_inlet"],
                    components["loss_bc_outlet"], components["loss_ic"],
                    grad_norm, lr,
                )

                # Grad warnings
                if grad_norm > 100:
                    self.log.warning("Epoch %d: large grad_norm=%.1f", epoch, grad_norm)
                elif grad_norm < 1e-8 and epoch > 10:
                    self.log.warning("Epoch %d: tiny grad_norm=%.2e", epoch, grad_norm)

                # Validation
                if epoch % self.val_interval == 0 and epoch > 0:
                    val_loss = self.validate(
                        self._z_val_int, self._z_val_inlet,
                        self._z_val_outlet, self._z_val_ic)
                    components["val_loss"] = val_loss
                    self.log.info("  → Val loss=%.4e (best=%.4e)", val_loss, self.best_metric)

                    if val_loss < self.best_metric:
                        self.best_metric = val_loss
                        self.ckpt.save_best(
                            epoch, self.model, self.optimizer, self.scheduler,
                            metrics={"val_loss": val_loss}, best_metric=val_loss,
                            metrics_history=self.metrics_history)
                        self.log.info("  → Best model saved")

                # Periodic checkpoint
                self.ckpt.save_periodic(
                    epoch, self.model, self.optimizer, self.scheduler,
                    metrics=components, best_metric=self.best_metric,
                    metrics_history=self.metrics_history)

                # Periodic metrics dump
                if epoch - last_metrics_dump >= self.metrics_dump_interval:
                    self._dump_metrics_json()
                    last_metrics_dump = epoch

        except torch.cuda.OutOfMemoryError as e:
            current = self.start_epoch + len(self.metrics_history)
            self.log.error("CUDA OOM at epoch %d!", current)
            self.log.error(traceback.format_exc())
            self._emergency_save(current, f"CUDA OOM: {e}")
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            raise

        except Exception as e:
            current = self.start_epoch + len(self.metrics_history)
            self.log.error("Exception at epoch %d: %s", current, e)
            self.log.error(traceback.format_exc())
            self._emergency_save(current, traceback.format_exc())
            raise

        finally:
            self._dump_metrics_json()

        total_time = time.perf_counter() - t_start
        self.log.info("=" * 60)
        self.log.info("Training complete: %d epochs in %.1f min (%.2f s/epoch)",
                      len(self.metrics_history), total_time / 60,
                      total_time / max(1, len(self.metrics_history)))
        self.log.info("Best val_loss: %.4e", self.best_metric)
        self.log.info("=" * 60)

        return self.metrics_history

    def validate(
        self,
        zt_int: torch.Tensor,
        zt_inlet: torch.Tensor,
        zt_outlet: torch.Tensor,
        zt_ic: torch.Tensor,
    ) -> float:
        """Compute validation loss."""
        was_training = self.model.training
        self.model.eval()
        try:
            residuals, _ = self.pde.residual(self.model, zt_int)
            val_pde = residuals.pow(2).mean().item()
            val_bc, _ = self.pde.boundary_residual(self.model, zt_inlet, zt_outlet)
            val_ic = self.pde.initial_condition(self.model, zt_ic)
        finally:
            if was_training:
                self.model.train()
        return val_pde + self.lambda_bc * val_bc.item() + self.lambda_ic * val_ic.item()

    def save_checkpoint(self, path: str):
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_metric": self.best_metric,
            "metrics_history": self.metrics_history,
        }, path)
        self.log.info("Checkpoint saved to %s", path)

    def load_checkpoint(self, path: str) -> Optional[int]:
        try:
            checkpoint = torch.load(path, map_location=str(self.device), weights_only=True)
        except Exception as e:
            self.log.error("Failed to load checkpoint %s: %s", path, e)
            return None
        self.model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            try:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            except Exception:
                self.log.warning("Optimizer state load failed — using fresh")
        if "scheduler_state_dict" in checkpoint:
            try:
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            except Exception:
                self.log.warning("Scheduler state load failed — using fresh")
        return checkpoint.get("epoch", 0)

    def export_onnx(self, path: str, sample_input: torch.Tensor):
        self.model.eval()
        sample_input = sample_input.to(self.device)
        torch.onnx.export(
            self.model, sample_input, path,
            input_names=["z", "t", "T_in", "m_dot", "q_wall_norm", "F_z"],
            output_names=["T_M"],
        )
        self.log.info("ONNX exported to %s", path)
