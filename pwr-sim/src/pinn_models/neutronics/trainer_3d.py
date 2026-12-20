"""3D two-group neutronics PINN trainer.

Full training loop with:
- PDE residual loss (interior collocation)
- Boundary condition loss (φ, C → 0 at extrapolated surface)
- Data anchor loss (optional, for supervised fine-tuning)
- Checkpoint/resume via CheckpointManager
- Mixed precision (AMP) on CUDA
- Cosine annealing LR schedule
- Keyboard interrupt safe (saves checkpoint on Ctrl+C)

Quality: file+console logging, NaN detection, grad monitoring, GPU tracking,
periodic metrics dump, emergency save on exception. See quality standard in
memory: training_code_quality_standard.md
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
from pinn_models.neutronics.pde_3d import Diffusion3DTwoGroup

LOG_DIR = os.path.expanduser("~/picasso_expriments/logs")


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logger(name: str, log_dir: str = LOG_DIR) -> logging.Logger:
    """Create a logger with dual output: console (INFO+) + file (DEBUG+).

    Log file: {log_dir}/{name}_{timestamp}.log
    """
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"{name}_{ts}.log")

    logger = logging.getLogger(f"{name}_{ts}")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False  # don't bubble to root logger

    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s",
                            datefmt="%H:%M:%S")

    # File handler: DEBUG level, full detail
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Console handler: INFO level, less noisy
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    logger.info("Log file: %s", log_path)
    return logger


# ---------------------------------------------------------------------------
# 3D cylinder sampling
# ---------------------------------------------------------------------------

def sample_cylinder(n: int, R: float, H: float) -> torch.Tensor:
    """Sample n points uniformly inside a cylinder (r ≤ R, |z| ≤ H/2).

    Uses rejection sampling (~78.5% efficiency).
    """
    pts = []
    needed = n
    half_h = H / 2.0
    while needed > 0:
        batch = torch.rand(needed * 2, 3)
        batch[:, 0] = (batch[:, 0] * 2 - 1) * R
        batch[:, 1] = (batch[:, 1] * 2 - 1) * R
        batch[:, 2] = (batch[:, 2] - 0.5) * H
        r = torch.sqrt(batch[:, 0] ** 2 + batch[:, 1] ** 2)
        keep = batch[r <= R]
        pts.append(keep)
        needed = n - sum(p.shape[0] for p in pts)
    return torch.cat(pts, dim=0)[:n]


def sample_cylinder_surface(n: int, R: float, H: float) -> torch.Tensor:
    """Sample n points on the extrapolated cylinder surface.

    Distributes: 70% radial boundary (r=R), 15% top (z=+H/2), 15% bottom (z=-H/2).
    """
    n_radial = int(n * 0.7)
    n_top = (n - n_radial) // 2
    n_bottom = n - n_radial - n_top

    pts = []

    theta = torch.rand(n_radial) * 2 * math.pi
    z_radial = (torch.rand(n_radial) - 0.5) * H
    pts.append(torch.stack([R * torch.cos(theta), R * torch.sin(theta), z_radial], dim=1))

    r_top = R * torch.sqrt(torch.rand(n_top))
    theta_top = torch.rand(n_top) * 2 * math.pi
    pts.append(torch.stack([r_top * torch.cos(theta_top), r_top * torch.sin(theta_top),
                            torch.full((n_top,), H / 2)], dim=1))

    r_bot = R * torch.sqrt(torch.rand(n_bottom))
    theta_bot = torch.rand(n_bottom) * 2 * math.pi
    pts.append(torch.stack([r_bot * torch.cos(theta_bot), r_bot * torch.sin(theta_bot),
                            torch.full((n_bottom,), -H / 2)], dim=1))

    return torch.cat(pts, dim=0)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Neutronics3DTrainer:
    """Training loop for 3D two-group neutronics PINN.

    Meets quality standard: file+console logging, NaN detection, grad monitoring,
    GPU tracking, periodic metrics dump, emergency save on exception.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        pde: Diffusion3DTwoGroup,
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
        model_name = config.get("model", {}).get("name", "neutronics_3d")
        self.log = setup_logger(model_name, log_dir)
        self.log_dir = log_dir

        # ---- Training config ----
        tc = config.get("training", {})
        self.n_epochs = tc.get("n_epochs", 100)
        self.lr = tc.get("lr", 1e-3)
        self.weight_decay = tc.get("weight_decay", 1e-5)
        self.lambda_pde = tc.get("lambda_pde", 1.0)
        self.lambda_bc = tc.get("lambda_bc", 10.0)
        self.lambda_data = tc.get("lambda_data", 0.1)
        self.val_interval = tc.get("val_interval", 20)
        self.log_interval = tc.get("log_interval", max(1, self.val_interval // 5))
        self.metrics_dump_interval = tc.get("metrics_dump_interval", 50)
        self.grad_clip_norm = tc.get("grad_clip_norm", None)
        self.use_amp = tc.get("use_amp", True) and self.device.type == "cuda"

        # Collocation point counts
        self.n_interior = tc.get("n_collocation", 4096)
        self.n_boundary = tc.get("n_boundary", 512)
        self.n_val = tc.get("n_val", self.n_interior // 4)
        self.n_data = tc.get("n_data", 0)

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
        save_dir = os.path.expanduser(ckpt_cfg.get("save_dir", "checkpoints/neutronics_3d"))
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

        # ---- Validation point set (fixed, separate from training) ----
        self._xyz_val_int: Optional[torch.Tensor] = None
        self._xyz_val_bc: Optional[torch.Tensor] = None
        self._prep_validation_set()

        # ---- Resume ----
        if ckpt_cfg.get("resume", True):
            self._try_resume()

        # ---- Interrupt handler ----
        self._interrupted = False
        self._prev_handler = signal.signal(signal.SIGINT, self._signal_handler)

        # ---- Log setup summary ----
        self._log_setup()

        # ---- Dump config JSON ----
        self._dump_config_json()

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _prep_validation_set(self):
        """Generate a fixed validation point set with nominal control params."""
        torch.manual_seed(999)
        R, H = self.pde.R_extrap, self.pde.H_extrap
        inputs_int = sample_cylinder(self.n_val, R, H)
        inputs_bc = sample_cylinder_surface(max(32, self.n_boundary // 4), R, H)
        self._xyz_val_int = self._append_control_params(inputs_int, nominal=True).to(self.device)
        self._xyz_val_bc = self._append_control_params(inputs_bc, nominal=True).to(self.device)
        torch.manual_seed(int(time.time() * 1000) % (2**31))

    @staticmethod
    def _append_control_params(xyz: torch.Tensor, nominal: bool = False) -> torch.Tensor:
        """Append (t, rod, C_B, T_F, T_M) columns to spatial coordinates.

        Args:
            xyz: (N, 3) spatial coordinates
            nominal: if True, use nominal values; else random uniform sampling

        Returns:
            (N, 8) tensor
        """
        n = xyz.shape[0]
        t_col = torch.rand(n, 1) * 10.0  # t ∈ [0, 10]
        if nominal:
            rod_col = torch.full((n, 1), 180.0)
            cb_col = torch.full((n, 1), 1200.0)
            tf_col = torch.full((n, 1), 900.0)
            tm_col = torch.full((n, 1), 583.0)
        else:
            rod_col = torch.rand(n, 1) * 228.0       # [0, 228]
            cb_col = torch.rand(n, 1) * 2500.0        # [0, 2500]
            tf_col = 600.0 + torch.rand(n, 1) * 900.0  # [600, 1500]
            tm_col = 400.0 + torch.rand(n, 1) * 250.0  # [400, 650]
        return torch.cat([xyz, t_col, rod_col, cb_col, tf_col, tm_col], dim=1)

    def _log_setup(self):
        """Log full training configuration."""
        self.log.info("=" * 60)
        self.log.info("Training Setup")
        self.log.info("=" * 60)
        self.log.info("Model: %s", self.config.get("model", {}).get("name", "unknown"))
        self.log.info("Device: %s", self.device)
        self.log.info("AMP: %s", self.use_amp)
        self.log.info("Parameters: %s", f"{self.model.get_num_params():,}")
        self.log.info("")
        self.log.info("Hyperparameters:")
        self.log.info("  n_epochs:     %d", self.n_epochs)
        self.log.info("  lr:           %.1e", self.lr)
        self.log.info("  weight_decay: %.1e", self.weight_decay)
        self.log.info("  lambda_pde:   %.1f", self.lambda_pde)
        self.log.info("  lambda_bc:    %.1f", self.lambda_bc)
        self.log.info("  lambda_data:  %.1f", self.lambda_data)
        self.log.info("  grad_clip:    %s", self.grad_clip_norm or "none")
        self.log.info("")
        self.log.info("Collocation: %d interior + %d boundary", self.n_interior, self.n_boundary)
        self.log.info("Validation:  %d interior + %d boundary", self.n_val, self._xyz_val_bc.shape[0])
        self.log.info("Checkpoint dir: %s", self.ckpt.save_dir)
        self.log.info("Log dir:        %s", self.log_dir)
        if self.start_epoch > 0:
            self.log.info("Resumed from epoch %d (best_metric=%.4e)", self.start_epoch - 1, self.best_metric)
        if self.device.type == "cuda":
            self.log.info("GPU: %s (%.1f GB total)",
                          torch.cuda.get_device_name(0),
                          torch.cuda.get_device_properties(0).total_memory / 1e9)
        self.log.info("=" * 60)

    def _dump_config_json(self):
        """Save full trainer config as JSON for reproducibility."""
        summary = self.summary()
        config_path = os.path.join(self.ckpt.save_dir, "train_config.json")
        os.makedirs(self.ckpt.save_dir, exist_ok=True)
        with open(config_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        self.log.debug("Config saved to %s", config_path)

    def summary(self) -> dict:
        """Return dict summarizing trainer configuration."""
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
                "lambda_data": self.lambda_data,
                "grad_clip_norm": self.grad_clip_norm,
                "lr_schedule": self.config.get("training", {}).get("lr_schedule", "cosine"),
                "activation": self.config.get("training", {}).get("activation", "silu"),
            },
            "collocation": {
                "n_interior": self.n_interior,
                "n_boundary": self.n_boundary,
                "n_val": self.n_val,
            },
            "checkpoint_dir": self.ckpt.save_dir,
            "log_dir": self.log_dir,
            "start_epoch": self.start_epoch,
            "pde_params": {
                "D1": self.pde.D1, "D2": self.pde.D2,
                "Sigma_a1_ref": self.pde.Sigma_a1_ref,
                "Sigma_a2_ref": self.pde.Sigma_a2_ref,
                "nuSigma_f1": self.pde.nuSigma_f1,
                "nuSigma_f2": self.pde.nuSigma_f2,
                "Sigma_s12": self.pde.Sigma_s12,
                "beta_total": self.pde.beta_total,
                "alpha_D": self.pde.ALPHA_D,
                "beta_M": self.pde.BETA_M,
                "gamma_B": self.pde.GAMMA_B,
                "R_extrap": self.pde.R_extrap,
                "H_extrap": self.pde.H_extrap,
            },
        }

    # ------------------------------------------------------------------
    # Signal handling
    # ------------------------------------------------------------------

    def _signal_handler(self, signum, frame):
        self.log.warning("SIGINT received — will save checkpoint and exit after current epoch")
        self._interrupted = True
        # Restore original handler so a second Ctrl+C hard-kills
        signal.signal(signal.SIGINT, self._prev_handler if self._prev_handler else signal.SIG_DFL)

    # ------------------------------------------------------------------
    # Checkpoint / Resume
    # ------------------------------------------------------------------

    def _try_resume(self):
        """Load latest checkpoint if available. Handles corrupt checkpoints."""
        try:
            result = self.ckpt.load_latest(
                self.model, self.optimizer, self.scheduler, str(self.device)
            )
        except Exception as e:
            self.log.error("Failed to load checkpoint (corrupt/missing): %s", e)
            self.log.error("Starting from scratch — previous training progress lost.")
            return

        if result is not None:
            epoch, best_metric, history = result
            self.start_epoch = epoch + 1
            self.best_metric = float(best_metric) if best_metric is not None else float("inf")
            if history:
                self.metrics_history = history
            self.log.info("Resumed from epoch %d (best_metric=%.4e, %d history entries)",
                          epoch, self.best_metric, len(self.metrics_history))

    def _emergency_save(self, epoch: int, exc_info: str = ""):
        """Save checkpoint on crash/interrupt with full diagnostics."""
        save_path = os.path.join(self.ckpt.save_dir, f"emergency_epoch_{epoch}.pth")
        os.makedirs(self.ckpt.save_dir, exist_ok=True)
        payload = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_metric": self.best_metric,
            "metrics_history": self.metrics_history,
            "exception": exc_info,
            "timestamp": datetime.now().isoformat(),
        }
        torch.save(payload, save_path)
        self.log.info("Emergency checkpoint saved to %s", save_path)

        # Also dump metrics history as JSON
        if self.metrics_history:
            json_path = os.path.join(self.ckpt.save_dir, f"metrics_dump_epoch_{epoch}.json")
            try:
                with open(json_path, "w") as f:
                    json.dump(self.metrics_history, f, indent=2)
                self.log.info("Metrics history dumped to %s", json_path)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Core training
    # ------------------------------------------------------------------

    def _compute_loss(
        self, inputs_int: torch.Tensor, inputs_bc: torch.Tensor,
        data_xy: Optional[torch.Tensor] = None,
        data_target: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute total loss and component breakdown.

        PDE residual is MSE over all 8 outputs equally: [φ₁, φ₂, C₁..C₆].
        The 6 precursor groups each get the same weight as each flux group,
        so precursors collectively contribute 75% of the PDE loss. This is
        intentional — precursor equations are algebraic constraints that must
        be satisfied simultaneously with the flux PDEs.
        """
        residuals, pde_components = self.pde.residual(self.model, inputs_int)
        loss_pde = residuals.pow(2).mean()

        loss_bc = self.pde.boundary_residual(self.model, inputs_bc)

        loss_data = torch.tensor(0.0, device=self.device)
        if data_xy is not None and data_target is not None:
            loss_data = self.pde.data_loss(self.model, data_xy, data_target)

        total = (
            self.lambda_pde * loss_pde
            + self.lambda_bc * loss_bc
            + self.lambda_data * loss_data
        )

        components = {
            "loss_total": total.item(),
            "loss_pde": loss_pde.item(),
            "loss_pde_fast": pde_components["loss_pde_fast"].item(),
            "loss_pde_thermal": pde_components["loss_pde_thermal"].item(),
            "loss_pde_precursors": pde_components["loss_pde_precursors"].item(),
            "loss_bc": loss_bc.item(),
            "loss_data": loss_data.item() if data_xy is not None else 0.0,
        }

        return total, components

    def _compute_grad_norm(self) -> float:
        """Compute total gradient L2 norm across all parameters."""
        total_norm_sq = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                total_norm_sq += p.grad.data.norm(2).item() ** 2
        return math.sqrt(total_norm_sq)

    def _check_nan(self, components: dict, epoch: int) -> bool:
        """Return True if any loss component is NaN/Inf."""
        for k, v in components.items():
            if not math.isfinite(v):
                self.log.error("Epoch %d: %s = %s — loss diverged!", epoch, k, v)
                return True
        return False

    def _get_gpu_mem_mb(self) -> Optional[float]:
        """Return current GPU memory usage in MB, or None if not CUDA."""
        if self.device.type != "cuda":
            return None
        return torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)

    def _dump_metrics_json(self):
        """Periodically flush metrics history to disk."""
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
        """Run full training loop.

        Returns metrics_history. On exception, saves emergency checkpoint then re-raises.
        """
        self.model.train()

        # Pre-generate training collocation (fixed for stability)
        inputs_int, inputs_bc = self._sample_collocation()
        self.log.info("Training points: %d interior + %d boundary", inputs_int.shape[0], inputs_bc.shape[0])

        t_start = time.perf_counter()
        last_metrics_dump = 0

        try:
            for epoch in range(self.start_epoch, self.n_epochs):
                if self._interrupted:
                    self._emergency_save(epoch, "KeyboardInterrupt")
                    self.log.info("Training stopped by user at epoch %d.", epoch)
                    break

                t0 = time.perf_counter()

                # ---- Training step: PDE + BC (+ optional data) ----
                if data_loader is not None:
                    # Supervised + PDE: one optimizer step per data batch
                    for batch_xy, batch_target in data_loader:
                        data_xy = batch_xy.to(self.device)
                        data_target = batch_target.to(self.device)
                        self.optimizer.zero_grad()
                        if self.use_amp:
                            with torch.amp.autocast("cuda"):
                                loss, components = self._compute_loss(
                                    inputs_int, inputs_bc, data_xy, data_target)
                            self.scaler.scale(loss).backward()
                            if self.grad_clip_norm:
                                self.scaler.unscale_(self.optimizer)
                                torch.nn.utils.clip_grad_norm_(
                                    self.model.parameters(), self.grad_clip_norm)
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                        else:
                            loss, components = self._compute_loss(
                                inputs_int, inputs_bc, data_xy, data_target)
                            loss.backward()
                            if self.grad_clip_norm:
                                torch.nn.utils.clip_grad_norm_(
                                    self.model.parameters(), self.grad_clip_norm)
                            self.optimizer.step()
                else:
                    # Pure PDE: single optimizer step per epoch
                    self.optimizer.zero_grad()
                    if self.use_amp:
                        with torch.amp.autocast("cuda"):
                            loss, components = self._compute_loss(inputs_int, inputs_bc)
                        self.scaler.scale(loss).backward()
                        if self.grad_clip_norm:
                            self.scaler.unscale_(self.optimizer)
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.grad_clip_norm)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        loss, components = self._compute_loss(inputs_int, inputs_bc)
                        loss.backward()
                        if self.grad_clip_norm:
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.grad_clip_norm)
                        self.optimizer.step()

                # ---- NaN check ----
                if self._check_nan(components, epoch):
                    self._emergency_save(epoch, f"NaN divergence at epoch {epoch}")
                    raise RuntimeError(
                        f"Loss diverged at epoch {epoch}. "
                        f"Emergency checkpoint saved to {self.ckpt.save_dir}"
                    )

                # ---- Gradient norm ----
                grad_norm = self._compute_grad_norm()

                self.scheduler.step()
                dt = time.perf_counter() - t0

                # ---- Record metrics ----
                lr = self.optimizer.param_groups[0]["lr"]
                components["epoch"] = epoch
                components["lr"] = lr
                components["dt_s"] = dt
                components["grad_norm"] = grad_norm
                gpu_mem = self._get_gpu_mem_mb()
                if gpu_mem is not None:
                    components["gpu_mem_mb"] = gpu_mem
                self.metrics_history.append(components)

                # ---- Console log ----
                if epoch % self.log_interval == 0 or epoch < 5:
                    gpu_str = f" | GPU={gpu_mem:.0f}MB" if gpu_mem else ""
                    self.log.info(
                        "Epoch %4d/%d | loss=%6.4f | PDE=%6.4f | BC=%6.4f | "
                        "grad=%5.1f | lr=%.1e | %.2fs%s",
                        epoch, self.n_epochs, components["loss_total"],
                        components["loss_pde"], components["loss_bc"],
                        grad_norm, lr, dt, gpu_str,
                    )

                # ---- File-level detail (DEBUG) ----
                self.log.debug(
                    "epoch=%d loss_total=%.4e pde=%.4e (fast=%.4e th=%.4e prec=%.4e) "
                    "bc=%.4e data=%.4e grad=%.2f lr=%.2e dt=%.3f",
                    epoch, components["loss_total"], components["loss_pde"],
                    components["loss_pde_fast"], components["loss_pde_thermal"],
                    components["loss_pde_precursors"],
                    components["loss_bc"], components["loss_data"],
                    grad_norm, lr, dt,
                )

                # ---- Grad warning ----
                if grad_norm > 100:
                    self.log.warning("Epoch %d: large grad_norm=%.1f (possible explosion)", epoch, grad_norm)
                elif grad_norm < 1e-8 and epoch > 10:
                    self.log.warning("Epoch %d: tiny grad_norm=%.2e (possible vanishing)", epoch, grad_norm)

                # ---- Validation ----
                if epoch % self.val_interval == 0 and epoch > 0:
                    assert self._xyz_val_int is not None and self._xyz_val_bc is not None
                    val_loss = self.validate(self._xyz_val_int, self._xyz_val_bc)
                    components["val_loss"] = val_loss
                    self.log.info("  → Val loss=%.4e (best=%.4e)", val_loss, self.best_metric)

                    if val_loss < self.best_metric:
                        self.best_metric = val_loss
                        self.ckpt.save_best(
                            epoch, self.model, self.optimizer, self.scheduler,
                            metrics={"val_loss": val_loss}, best_metric=val_loss,
                            metrics_history=self.metrics_history,
                        )
                        self.log.info("  → Best model saved")

                # ---- Periodic checkpoint ----
                self.ckpt.save_periodic(
                    epoch, self.model, self.optimizer, self.scheduler,
                    metrics=components, best_metric=self.best_metric,
                    metrics_history=self.metrics_history,
                )

                # ---- Periodic metrics JSON dump ----
                if epoch - last_metrics_dump >= self.metrics_dump_interval:
                    self._dump_metrics_json()
                    last_metrics_dump = epoch

        except torch.cuda.OutOfMemoryError as e:
            self.log.error("CUDA OOM at epoch %d!", self.start_epoch + len(self.metrics_history))
            self.log.error(traceback.format_exc())
            self._emergency_save(self.start_epoch + len(self.metrics_history), f"CUDA OOM: {e}")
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
            # Always flush metrics on exit
            self._dump_metrics_json()

        # ---- Finished ----
        total_time = time.perf_counter() - t_start
        self.log.info("=" * 60)
        self.log.info("Training complete: %d epochs in %.1f min (%.2f s/epoch)",
                      len(self.metrics_history), total_time / 60,
                      total_time / max(1, len(self.metrics_history)))
        self.log.info("Best val_loss: %.4e", self.best_metric)
        self.log.info("Metrics saved to %s", os.path.join(self.ckpt.save_dir, "metrics_history.json"))
        self.log.info("=" * 60)

        return self.metrics_history

    def validate(self, inputs_int: torch.Tensor, inputs_bc: torch.Tensor) -> float:
        """Compute validation PDE loss on fixed validation set.

        NOTE: cannot use @torch.no_grad() because pde.residual() internally
        calls torch.autograd.grad() which requires grad tracking. The autograd
        graph is created and discarded (not backpropagated), so this is safe
        for periodic validation.
        """
        was_training = self.model.training
        self.model.eval()
        try:
            residuals, _ = self.pde.residual(self.model, inputs_int)
            val_pde = residuals.pow(2).mean().item()
            val_bc = self.pde.boundary_residual(self.model, inputs_bc).item()
        finally:
            if was_training:
                self.model.train()
        return val_pde + self.lambda_bc * val_bc

    def _sample_collocation(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate interior and boundary collocation points with random control params.

        Uses a fixed seed (42) so repeated train() calls are reproducible.
        Returns (N, 8) tensors: [x, y, z, t, rod_steps, C_B, T_F, T_M].
        """
        torch.manual_seed(42)
        R, H = self.pde.R_extrap, self.pde.H_extrap
        inputs_int = sample_cylinder(self.n_interior, R, H)
        inputs_bc = sample_cylinder_surface(self.n_boundary, R, H)
        inputs_int = self._append_control_params(inputs_int, nominal=False).to(self.device)
        inputs_bc = self._append_control_params(inputs_bc, nominal=False).to(self.device)
        torch.manual_seed(int(time.time() * 1000) % (2**31))
        return inputs_int, inputs_bc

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
                self.log.warning("Optimizer state load failed — using fresh optimizer")
        if "scheduler_state_dict" in checkpoint:
            try:
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            except Exception:
                self.log.warning("Scheduler state load failed — using fresh scheduler")
        return checkpoint.get("epoch", 0)

    def export_onnx(self, path: str, sample_input: torch.Tensor):
        self.model.eval()
        sample_input = sample_input.to(self.device)
        torch.onnx.export(self.model, sample_input, path,
                         input_names=["x", "y", "z", "t", "rod", "C_B", "T_F", "T_M"],
                         output_names=["phi_fast", "phi_thermal",
                                      "C1", "C2", "C3", "C4", "C5", "C6"])
        self.log.info("ONNX exported to %s", path)
