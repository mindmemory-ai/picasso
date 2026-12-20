"""Turbine 0D transient PINN trainer.

Training loop with:
- PDE residual loss (first-order rotor dynamics ODE)
- Initial condition loss (steady-state power at t=0)
- Checkpoint/resume via CheckpointManager
- Mixed precision (AMP) on CUDA

Quality: dual logging, NaN detection, grad monitoring, GPU tracking,
emergency save on exception.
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
from typing import Optional

import torch

from pinn_models.checkpoint import CheckpointManager

LOG_DIR = os.path.expanduser("~/picasso_expriments/logs")


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logger(name: str, log_dir: str = LOG_DIR) -> logging.Logger:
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
# 0D time sampling (no spatial coordinate)
# ---------------------------------------------------------------------------

def sample_time(n: int, t_max: float) -> torch.Tensor:
    """Sample random time points in [0, t_max). Returns (N, 1)."""
    return torch.rand(n, 1) * t_max


def sample_initial(n: int) -> torch.Tensor:
    """Sample points at t=0. Returns (N, 1)."""
    return torch.zeros(n, 1)


def add_params(t: torch.Tensor, P_in: float, T_in: float, valve: float,
               P_cond: float, m_dot: float) -> torch.Tensor:
    """Add parameter columns to (t,) → (t,P_in,T_in,valve,P_cond,m_dot)."""
    n = t.shape[0]
    return torch.cat([
        t,
        torch.full((n, 1), P_in, dtype=t.dtype, device=t.device),
        torch.full((n, 1), T_in, dtype=t.dtype, device=t.device),
        torch.full((n, 1), valve, dtype=t.dtype, device=t.device),
        torch.full((n, 1), P_cond, dtype=t.dtype, device=t.device),
        torch.full((n, 1), m_dot, dtype=t.dtype, device=t.device),
    ], dim=1)


def sample_param_range(n: int, low: float, high: float) -> torch.Tensor:
    return torch.rand(n) * (high - low) + low


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class TurbineTrainer:
    """Training loop for 0D turbine rotor dynamics PINN."""

    def __init__(
        self,
        model: torch.nn.Module,
        pde,  # TurbinePDE
        config: dict,
        device: str = "auto",
        log_dir: str = LOG_DIR,
    ):
        self.model = model
        self.pde = pde
        self.config = config

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.model = self.model.to(self.device)

        model_name = config.get("model", {}).get("name", "turbine")
        self.log = setup_logger(model_name, log_dir)
        self.log_dir = log_dir

        tc = config.get("training", {})
        self.n_epochs = tc.get("n_epochs", 100)
        self.lr = tc.get("lr", 0.001)
        self.weight_decay = tc.get("weight_decay", 0.00001)
        self.lambda_pde = tc.get("lambda_pde", 1.0)
        self.lambda_ic = tc.get("lambda_ic", 50.0)
        self.val_interval = tc.get("val_interval", 20)
        self.log_interval = tc.get("log_interval", 5)
        self.metrics_dump_interval = tc.get("metrics_dump_interval", 50)
        self.grad_clip_norm = tc.get("grad_clip_norm", None)
        self.use_amp = tc.get("use_amp", True) and self.device.type == "cuda"

        self.n_interior = tc.get("n_collocation", 2048)
        self.n_ic = tc.get("n_ic", 256)
        self.n_val = tc.get("n_val", 512)
        self.T_max = config.get("physics", {}).get("T_max", 10.0)

        # Parameter ranges for training
        self.P_in_range = (5.0, 8.0)
        self.T_in_range = (530.0, 600.0)
        self.valve_range = (0.5, 1.0)
        self.P_cond_range = (5.0, 15.0)
        self.m_dot_range = (1000.0, 2000.0)

        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        lr_cfg = tc.get("lr_schedule_params", {})
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=lr_cfg.get("T_max", self.n_epochs),
            eta_min=lr_cfg.get("eta_min", 0.000001),
        )

        ckpt_cfg = config.get("checkpoint", {})
        save_dir = os.path.expanduser(
            ckpt_cfg.get("save_dir", "checkpoints/turbine"))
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

        self._prep_validation_set()

        if ckpt_cfg.get("resume", True):
            self._try_resume()

        self._interrupted = False
        self._prev_handler = signal.signal(signal.SIGINT, self._signal_handler)

        self._log_setup()
        self._dump_config_json()

    def _prep_validation_set(self):
        torch.manual_seed(999)
        t_max = self.T_max

        P_in_nom = 6.5  # MPa — P_SG nominal not in PDE, use design value

        self._t_val_int = add_params(
            sample_time(self.n_val, t_max), P_in_nom,
            float(self.pde.T_in_nom), float(self.pde.valve_nom),
            float(self.pde.P_cond_nom), float(self.pde.m_dot_nom)).to(self.device)
        self._t_val_ic = add_params(
            sample_initial(self.n_val), P_in_nom,
            float(self.pde.T_in_nom), float(self.pde.valve_nom),
            float(self.pde.P_cond_nom), float(self.pde.m_dot_nom)).to(self.device)

        torch.manual_seed(int(time.time() * 1000) % (2**31))

    def _log_setup(self):
        self.log.info("=" * 60)
        self.log.info("Training Setup — %s",
                      self.config.get("model", {}).get("name", "unknown"))
        self.log.info("=" * 60)
        self.log.info("Device:    %s", self.device)
        self.log.info("AMP:       %s", self.use_amp)
        self.log.info("Params:    %s", f"{self.model.get_num_params():,}")
        self.log.info("T_max:     %.1f s", self.T_max)
        self.log.info("tau_rotor: %.1f s", self.pde.tau_rotor)
        self.log.info("eta_overall: %.3f", self.pde.eta_overall)
        self.log.info("P_elec_nom: %.0f MW", self.pde.P_elec_nom)
        self.log.info("")
        self.log.info("Hyperparameters:")
        self.log.info("  n_epochs:      %d", self.n_epochs)
        self.log.info("  lr:            %.1e", self.lr)
        self.log.info("  lambda_pde:    %.1f", self.lambda_pde)
        self.log.info("  lambda_ic:     %.1f", self.lambda_ic)
        if self.device.type == "cuda":
            self.log.info("GPU: %s (%.1f GB)",
                          torch.cuda.get_device_name(0),
                          torch.cuda.get_device_properties(0).total_memory / 1e9)
        self.log.info("=" * 60)

    def _dump_config_json(self):
        config_path = os.path.join(self.ckpt.save_dir, "train_config.json")
        os.makedirs(self.ckpt.save_dir, exist_ok=True)
        with open(config_path, "w") as f:
            json.dump({
                "model_name": self.config.get("model", {}).get("name"),
                "device": str(self.device),
                "use_amp": self.use_amp,
                "n_params": self.model.get_num_params(),
                "hyperparameters": {
                    "n_epochs": self.n_epochs, "lr": self.lr,
                },
                "physics": {
                    "tau_rotor_s": self.pde.tau_rotor,
                    "eta_overall": self.pde.eta_overall,
                    "P_elec_nom_MW": self.pde.P_elec_nom,
                },
            }, f, indent=2, default=str)
        self.log.debug("Config saved to %s", config_path)

    def _signal_handler(self, signum, frame):
        self.log.warning("SIGINT received — saving after current epoch")
        self._interrupted = True

    def _try_resume(self):
        try:
            result = self.ckpt.load_latest(
                self.model, self.optimizer, self.scheduler, str(self.device))
        except Exception as e:
            self.log.error("Failed to load checkpoint: %s — starting fresh", e)
            return
        if result is not None:
            epoch, best_metric, history = result
            self.start_epoch = epoch + 1
            self.best_metric = float(best_metric) if best_metric is not None else float("inf")
            if history:
                self.metrics_history = history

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

    def _compute_loss(self, t_int, t_ic):
        residuals, _ = self.pde.residual(self.model, t_int)
        loss_pde = residuals.pow(2).mean()
        loss_ic = self.pde.initial_condition(self.model, t_ic)
        total = self.lambda_pde * loss_pde + self.lambda_ic * loss_ic
        return total, {
            "loss_total": total.item(),
            "loss_pde": loss_pde.item(),
            "loss_ic": loss_ic.item(),
        }

    def _compute_grad_norm(self) -> float:
        total = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                total += p.grad.data.norm(2).item() ** 2
        return math.sqrt(total)

    def _check_nan(self, components, epoch):
        for k, v in components.items():
            if not math.isfinite(v):
                self.log.error("Epoch %d: %s = %s — NaN/Inf!", epoch, k, v)
                return True
        return False

    def _get_gpu_mem_mb(self):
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
        self.model.train()
        torch.manual_seed(42)
        t_max = self.T_max

        def _sample_params(n):
            return (
                sample_param_range(n, *self.P_in_range).unsqueeze(1),
                sample_param_range(n, *self.T_in_range).unsqueeze(1),
                sample_param_range(n, *self.valve_range).unsqueeze(1),
                sample_param_range(n, *self.P_cond_range).unsqueeze(1),
                sample_param_range(n, *self.m_dot_range).unsqueeze(1),
            )

        t_int = torch.cat([
            sample_time(self.n_interior, t_max),
            *_sample_params(self.n_interior),
        ], dim=1).to(self.device)

        t_ic = torch.cat([
            sample_initial(self.n_ic),
            *_sample_params(self.n_ic),
        ], dim=1).to(self.device)

        torch.manual_seed(int(time.time() * 1000) % (2**31))

        self.log.info("Training points: %d interior + %d IC",
                      t_int.shape[0], t_ic.shape[0])

        t_start = time.perf_counter()
        last_metrics_dump = 0

        try:
            for epoch in range(self.start_epoch, self.n_epochs):
                if self._interrupted:
                    self._emergency_save(epoch, "KeyboardInterrupt")
                    break

                t0 = time.perf_counter()
                self.optimizer.zero_grad()

                if self.use_amp:
                    with torch.amp.autocast("cuda"):
                        loss, comps = self._compute_loss(t_int, t_ic)
                    self.scaler.scale(loss).backward()
                    if self.grad_clip_norm:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss, comps = self._compute_loss(t_int, t_ic)
                    loss.backward()
                    if self.grad_clip_norm:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                    self.optimizer.step()

                if self._check_nan(comps, epoch):
                    self._emergency_save(epoch, f"NaN at epoch {epoch}")
                    raise RuntimeError(f"Loss diverged at epoch {epoch}")

                grad_norm = self._compute_grad_norm()
                self.scheduler.step()
                dt = time.perf_counter() - t0

                lr = self.optimizer.param_groups[0]["lr"]
                comps["epoch"] = epoch
                comps["lr"] = lr
                comps["dt_s"] = dt
                comps["grad_norm"] = grad_norm
                gpu_mem = self._get_gpu_mem_mb()
                if gpu_mem is not None:
                    comps["gpu_mem_mb"] = gpu_mem
                self.metrics_history.append(comps)

                if epoch % self.log_interval == 0 or epoch < 5:
                    gpu_str = f" | GPU={gpu_mem:.0f}MB" if gpu_mem else ""
                    self.log.info(
                        "Epoch %4d/%d | loss=%6.4f | PDE=%6.4f | IC=%6.4f | "
                        "grad=%5.1f | lr=%.1e | %.2fs%s",
                        epoch, self.n_epochs, comps["loss_total"], comps["loss_pde"],
                        comps["loss_ic"], grad_norm, lr, dt, gpu_str)

                if grad_norm > 100:
                    self.log.warning("Epoch %d: large grad_norm=%.1f", epoch, grad_norm)

                if epoch % self.val_interval == 0 and epoch > 0:
                    val_loss = self.validate(self._t_val_int, self._t_val_ic)
                    comps["val_loss"] = val_loss
                    self.log.info("  → Val loss=%.4e (best=%.4e)", val_loss, self.best_metric)
                    if val_loss < self.best_metric:
                        self.best_metric = val_loss
                        self.ckpt.save_best(epoch, self.model, self.optimizer,
                                            self.scheduler,
                                            metrics={"val_loss": val_loss},
                                            best_metric=val_loss,
                                            metrics_history=self.metrics_history)
                        self.log.info("  → Best model saved")

                self.ckpt.save_periodic(epoch, self.model, self.optimizer,
                                        self.scheduler, metrics=comps,
                                        best_metric=self.best_metric,
                                        metrics_history=self.metrics_history)

                if epoch - last_metrics_dump >= self.metrics_dump_interval:
                    self._dump_metrics_json()
                    last_metrics_dump = epoch

        except torch.cuda.OutOfMemoryError as e:
            current = self.start_epoch + len(self.metrics_history)
            self.log.error("CUDA OOM at epoch %d!", current)
            self._emergency_save(current, f"CUDA OOM: {e}")
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            raise
        except Exception as e:
            current = self.start_epoch + len(self.metrics_history)
            self.log.error("Exception at epoch %d: %s", current, e)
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

    def validate(self, t_int, t_ic) -> float:
        was_training = self.model.training
        self.model.eval()
        try:
            residuals, _ = self.pde.residual(self.model, t_int)
            val_pde = residuals.pow(2).mean().item()
            val_ic = self.pde.initial_condition(self.model, t_ic)
        finally:
            if was_training:
                self.model.train()
        return val_pde + self.lambda_ic * val_ic.item()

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
            ckpt = torch.load(path, map_location=str(self.device), weights_only=True)
        except Exception as e:
            self.log.error("Failed to load checkpoint %s: %s", path, e)
            return None
        self.model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception:
                self.log.warning("Optimizer state load failed — using fresh")
        if "scheduler_state_dict" in ckpt:
            try:
                self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            except Exception:
                self.log.warning("Scheduler state load failed — using fresh")
        return ckpt.get("epoch", 0)

    def export_onnx(self, path: str, sample_input: torch.Tensor):
        self.model.eval()
        sample_input = sample_input.to(self.device)
        torch.onnx.export(
            self.model, sample_input, path,
            input_names=["t", "P_in", "T_in", "valve_opening", "P_condenser", "m_dot"],
            output_names=["P_elec"],
        )
        self.log.info("ONNX exported to %s", path)
