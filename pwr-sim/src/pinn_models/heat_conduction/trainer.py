"""2D axisymmetric transient heat conduction PINN trainer.

Full training loop with:
- PDE residual loss (interior collocation in r,z,t)
- Boundary condition loss (Dirichlet at r=R, Neumann at r=0, z=0, z=H)
- Initial condition loss (T = T_init at t=0)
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
# 2D axisymmetric + time collocation sampling
# ---------------------------------------------------------------------------

def _append_params(rzt: torch.Tensor, nominal: bool = False) -> torch.Tensor:
    """Append (q_vol, T_clad) columns to (r,z,t) coordinates.

    Passes raw physical values — model normalizes internally.

    Returns (N, 5) tensor.
    """
    n = rzt.shape[0]
    if nominal:
        q_vol = torch.full((n, 1), 100.0)          # W/cm³
        T_clad = torch.full((n, 1), 600.0)          # K
    else:
        q_vol = 50.0 + torch.rand(n, 1) * 100.0     # [50, 150] W/cm³
        T_clad = 550.0 + torch.rand(n, 1) * 100.0   # [550, 650] K
    return torch.cat([rzt, q_vol, T_clad], dim=1)


def sample_rectangle(n: int, r_max: float, z_max: float, t_max: float) -> torch.Tensor:
    """Sample n points uniformly in the rectangular domain [0,r_max]×[0,z_max]×[0,t_max].

    Returns (N, 5) tensor: (r, z, t, q_vol, T_clad) — raw physical values.
    """
    pts = torch.rand(n, 3)
    pts[:, 0] *= r_max   # r
    pts[:, 1] *= z_max   # z
    pts[:, 2] *= t_max   # t
    return _append_params(pts, nominal=False)


def sample_boundary_wall(n: int, z_max: float, t_max: float, r_wall: float) -> torch.Tensor:
    """Sample n points on the wall boundary: r = R_pellet, z ∈ [0, H], t ∈ [0, T_max]."""
    pts = torch.rand(n, 3)
    pts[:, 0] = r_wall
    pts[:, 1] *= z_max
    pts[:, 2] *= t_max
    return _append_params(pts, nominal=False)


def sample_boundary_axis(n: int, z_max: float, t_max: float) -> torch.Tensor:
    """Sample n points on the axis: r = 0, z ∈ [0, H], t ∈ [0, T_max]."""
    pts = torch.rand(n, 3)
    pts[:, 0] = 0.0
    pts[:, 1] *= z_max
    pts[:, 2] *= t_max
    return _append_params(pts, nominal=False)


def sample_boundary_z(n: int, r_max: float, t_max: float, z_val: float) -> torch.Tensor:
    """Sample n points on the z=0 or z=H boundary."""
    pts = torch.rand(n, 3)
    pts[:, 0] *= r_max
    pts[:, 1] = z_val
    pts[:, 2] *= t_max
    return _append_params(pts, nominal=False)


def sample_initial(n: int, r_max: float, z_max: float) -> torch.Tensor:
    """Sample n points at t=0: r ∈ [0, R], z ∈ [0, H]."""
    pts = torch.rand(n, 3)
    pts[:, 0] *= r_max
    pts[:, 1] *= z_max
    pts[:, 2] = 0.0
    return _append_params(pts, nominal=False)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class HeatConductionTrainer:
    """Training loop for 2D axisymmetric transient heat conduction PINN.

    Meets quality standard: file+console logging, NaN detection, grad monitoring,
    GPU tracking, periodic metrics dump, emergency save on exception.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        pde,  # HeatConductionPDE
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
        model_name = config.get("model", {}).get("name", "heat_conduction")
        self.log = setup_logger(model_name, log_dir)
        self.log_dir = log_dir

        # ---- Training config ----
        tc = config.get("training", {})
        self.n_epochs = tc.get("n_epochs", 100)
        self.lr = tc.get("lr", 1e-3)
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
            ckpt_cfg.get("save_dir", "checkpoints/heat_conduction")
        )
        self.ckpt = CheckpointManager(
            save_dir=save_dir,
            best_metric_name=ckpt_cfg.get("best_metric", "val_loss"),
            best_mode=ckpt_cfg.get("best_mode", "min"),
            periodic_interval=ckpt_cfg.get("periodic_interval", 100),
            keep_last_n=ckpt_cfg.get("keep_last_n", 3),
        )

        self.start_epoch = 0
        self.metrics_history: list = []
        self.best_metric = float("inf")
        self.scaler = torch.amp.GradScaler(str(self.device)) if self.use_amp else None

        # ---- Validation set ----
        self._rzt_val_int: Optional[torch.Tensor] = None
        self._rzt_val_wall: Optional[torch.Tensor] = None
        self._rzt_val_axis: Optional[torch.Tensor] = None
        self._rzt_val_top: Optional[torch.Tensor] = None
        self._rzt_val_bot: Optional[torch.Tensor] = None
        self._rz_val_ic: Optional[torch.Tensor] = None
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
        r_max = self.pde.R_pellet
        z_max = self.pde.H_active
        t_max = self.T_max

        self._rzt_val_int = sample_rectangle(self.n_val, r_max, z_max, t_max).to(self.device)
        n_bc = max(32, self.n_boundary // 4)
        self._rzt_val_wall = sample_boundary_wall(n_bc, z_max, t_max, r_max).to(self.device)
        self._rzt_val_axis = sample_boundary_axis(n_bc, z_max, t_max).to(self.device)
        self._rzt_val_top = sample_boundary_z(n_bc, r_max, t_max, z_max).to(self.device)
        self._rzt_val_bot = sample_boundary_z(n_bc, r_max, t_max, 0.0).to(self.device)
        self._rz_val_ic = sample_initial(n_bc, r_max, z_max).to(self.device)
        torch.manual_seed(int(time.time() * 1000) % (2**31))

    def _log_setup(self):
        self.log.info("=" * 60)
        self.log.info("Training Setup — %s",
                      self.config.get("model", {}).get("name", "unknown"))
        self.log.info("=" * 60)
        self.log.info("Device:    %s", self.device)
        self.log.info("AMP:       %s", self.use_amp)
        self.log.info("Params:    %s", f"{self.model.get_num_params():,}")
        self.log.info("R_pellet:  %.4f cm", self.pde.R_pellet)
        self.log.info("H_active:  %.1f cm", self.pde.H_active)
        self.log.info("T_max:     %.1f s", self.T_max)
        self.log.info("k_F:       %.4f W/(cm·K)", self.pde.k_F_nom)
        self.log.info("T_clad:    %.1f K", self.pde.T_clad)
        self.log.info("q_avg:     %.2f W/cm³", self.pde.q_avg)
        self.log.info("")
        self.log.info("Hyperparameters:")
        self.log.info("  n_epochs:      %d", self.n_epochs)
        self.log.info("  lr:            %.1e", self.lr)
        self.log.info("  lambda_pde:    %.1f", self.lambda_pde)
        self.log.info("  lambda_bc:     %.1f", self.lambda_bc)
        self.log.info("  lambda_ic:     %.1f", self.lambda_ic)
        self.log.info("  lambda_data:   %.1f", self.lambda_data)
        self.log.info("")
        self.log.info("Collocation: %d interior + %d×4 boundary + %d IC",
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
                "lambda_data": self.lambda_data,
                "grad_clip_norm": self.grad_clip_norm,
                "lr_schedule": self.config.get("training", {}).get("lr_schedule"),
            },
            "physics": {
                "R_pellet_cm": self.pde.R_pellet,
                "H_active_cm": self.pde.H_active,
                "T_max_s": self.T_max,
                "k_F_W_per_cmK": self.pde.k_F_nom,
                "rho_F_kg_per_cm3": self.pde.rho_F,
                "c_pF_J_per_kgK": self.pde.c_pF,
                "T_clad_K": self.pde.T_clad,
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
        rzt_int: torch.Tensor,
        rzt_wall: torch.Tensor,
        rzt_axis: torch.Tensor,
        rzt_top: torch.Tensor,
        rzt_bottom: torch.Tensor,
        rz_ic: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute total loss: PDE + BC + IC."""
        # PDE residual
        residuals, pde_components = self.pde.residual(self.model, rzt_int)
        loss_pde = residuals.pow(2).mean()

        # BC: wall (Dirichlet) + axis/top/bottom (Neumann)
        loss_bc, bc_components = self.pde.boundary_residual(
            self.model, rzt_wall, rzt_axis, rzt_top, rzt_bottom
        )

        # IC: T(r,z,0) = T_init
        loss_ic = self.pde.initial_condition(self.model, rz_ic)

        total = (
            self.lambda_pde * loss_pde
            + self.lambda_bc * loss_bc
            + self.lambda_ic * loss_ic
        )

        components = {
            "loss_total": total.item(),
            "loss_pde": loss_pde.item(),
            "loss_bc": loss_bc.item(),
            "loss_bc_dirichlet": bc_components["loss_bc_dirichlet"].item(),
            "loss_bc_axis": bc_components["loss_bc_axis"].item(),
            "loss_bc_bottom": bc_components["loss_bc_bottom"].item(),
            "loss_bc_top": bc_components["loss_bc_top"].item(),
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

    def train(self, data_loader=None) -> Dict[str, list]:
        """Run full training loop."""
        self.model.train()

        # Pre-generate training collocation (fixed for stability)
        torch.manual_seed(42)
        r_max, z_max = self.pde.R_pellet, self.pde.H_active
        t_max = self.T_max

        rzt_int = sample_rectangle(self.n_interior, r_max, z_max, t_max).to(self.device)
        rzt_wall = sample_boundary_wall(self.n_boundary, z_max, t_max, r_max).to(self.device)
        rzt_axis = sample_boundary_axis(self.n_boundary, z_max, t_max).to(self.device)
        rzt_top = sample_boundary_z(self.n_boundary, r_max, t_max, z_max).to(self.device)
        rzt_bottom = sample_boundary_z(self.n_boundary, r_max, t_max, 0.0).to(self.device)
        rz_ic = sample_initial(self.n_ic, r_max, z_max).to(self.device)
        torch.manual_seed(int(time.time() * 1000) % (2**31))

        self.log.info("Training points: %d interior + %d wall + %d axis + %d top + %d bot + %d IC",
                      rzt_int.shape[0], rzt_wall.shape[0], rzt_axis.shape[0],
                      rzt_top.shape[0], rzt_bottom.shape[0], rz_ic.shape[0])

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
                            rzt_int, rzt_wall, rzt_axis,
                            rzt_top, rzt_bottom, rz_ic)
                    self.scaler.scale(loss).backward()
                    if self.grad_clip_norm:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.grad_clip_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss, components = self._compute_loss(
                        rzt_int, rzt_wall, rzt_axis,
                        rzt_top, rzt_bottom, rz_ic)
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
                    "epoch=%d loss=%.4e pde=%.4e bc=%.4e(dir=%.4e axis=%.4e "
                    "bot=%.4e top=%.4e) ic=%.4e grad=%.2f lr=%.2e",
                    epoch, components["loss_total"], components["loss_pde"],
                    components["loss_bc"], components["loss_bc_dirichlet"],
                    components["loss_bc_axis"], components["loss_bc_bottom"],
                    components["loss_bc_top"], components["loss_ic"],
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
                        self._rzt_val_int, self._rzt_val_wall,
                        self._rzt_val_axis, self._rzt_val_top,
                        self._rzt_val_bot, self._rz_val_ic)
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
        rzt_int: torch.Tensor,
        rzt_wall: torch.Tensor,
        rzt_axis: torch.Tensor,
        rzt_top: torch.Tensor,
        rzt_bot: torch.Tensor,
        rz_ic: torch.Tensor,
    ) -> float:
        """Compute validation loss. No @torch.no_grad() — PDE uses autograd."""
        was_training = self.model.training
        self.model.eval()
        try:
            residuals, _ = self.pde.residual(self.model, rzt_int)
            val_pde = residuals.pow(2).mean().item()
            val_bc, _ = self.pde.boundary_residual(
                self.model, rzt_wall, rzt_axis, rzt_top, rzt_bot)
            val_ic = self.pde.initial_condition(self.model, rz_ic)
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
            input_names=["r", "z", "t", "q_norm", "T_clad_norm"],
            output_names=["T_F"],
        )
        self.log.info("ONNX exported to %s", path)
