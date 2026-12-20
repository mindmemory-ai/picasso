"""
CheckpointManager — Dual-mode model persistence (best + periodic).

Ported from pwr-verify/src/pinn_framework/checkpoint.py.
"""
import os
import glob
import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple, List
from datetime import datetime


class CheckpointManager:
    """Manages model checkpoints with best + periodic modes and resume support.

    Best model is saved as both ``best_model.pth`` (for orchestrator
    compatibility) and ``best_model_epoch{N}_{timestamp}.pth`` (immutable
    timestamped snapshot so new training runs never overwrite old best).
    """

    def __init__(self, save_dir: str = "checkpoints",
                 best_metric_name: str = "val_loss",
                 best_mode: str = "min",
                 periodic_interval: int = 500,
                 keep_last_n: int = 3):
        self.save_dir = save_dir
        self.best_metric_name = best_metric_name
        self.best_mode = best_mode
        self.periodic_interval = periodic_interval
        self.keep_last_n = keep_last_n
        os.makedirs(save_dir, exist_ok=True)
        self._current_best: float = float('inf') if best_mode == 'min' else float('-inf')

    def save_best(self, epoch: int, model: nn.Module,
                  optimizer=None, scheduler=None,
                  metrics: Optional[Dict] = None,
                  best_metric: Optional[float] = None,
                  metrics_history: Optional[List[Dict]] = None):
        if best_metric is None:
            return
        improved = False
        if self.best_mode == 'min' and best_metric < self._current_best:
            improved = True
        elif self.best_mode == 'max' and best_metric > self._current_best:
            improved = True
        if not improved:
            return
        self._current_best = best_metric

        # Always write best_model.pth for orchestrator / inference compatibility
        compat_path = os.path.join(self.save_dir, 'best_model.pth')
        self._save(compat_path, epoch, model, optimizer, scheduler,
                   metrics, self._current_best, metrics_history)

        # Also write an immutable timestamped snapshot
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        snapshot_path = os.path.join(
            self.save_dir, f'best_model_epoch{epoch}_{ts}.pth')
        self._save(snapshot_path, epoch, model, optimizer, scheduler,
                   metrics, self._current_best, metrics_history)

    def save_periodic(self, epoch: int, model: nn.Module,
                      optimizer=None, scheduler=None,
                      metrics: Optional[Dict] = None,
                      best_metric: Optional[float] = None,
                      metrics_history: Optional[List[Dict]] = None):
        if epoch % self.periodic_interval != 0:
            return
        path = os.path.join(self.save_dir, f'ckpt_epoch_{epoch}.pth')
        self._save(path, epoch, model, optimizer, scheduler,
                   metrics, best_metric, metrics_history)
        self._prune_old(epoch)

    def load_best(self, model: nn.Module, device: str = 'cpu') -> Optional[int]:
        path = os.path.join(self.save_dir, 'best_model.pth')
        if not os.path.exists(path):
            return None
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        return checkpoint.get('epoch', 0)

    def load_latest(self, model: nn.Module, optimizer=None, scheduler=None,
                    device: str = 'cpu') -> Optional[Tuple[int, float, List[Dict]]]:
        path = self._find_latest()
        if path is None:
            return None
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            try:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            except Exception:
                pass
        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            try:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            except Exception:
                pass
        self._current_best = checkpoint.get('best_metric', self._current_best)
        return (checkpoint.get('epoch', 0),
                checkpoint.get('best_metric', self._current_best),
                checkpoint.get('metrics_history', []))

    def list_checkpoints(self) -> List[str]:
        patterns = [os.path.join(self.save_dir, 'best_model*.pth'),
                    os.path.join(self.save_dir, 'ckpt_epoch_*.pth')]
        files = []
        for pat in patterns:
            files.extend(glob.glob(pat))
        return sorted(files)

    def _save(self, path, epoch, model, optimizer, scheduler, metrics,
              best_metric, metrics_history=None):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict() if optimizer else None,
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'metrics': metrics or {},
            'metrics_history': metrics_history if metrics_history is not None else [],
            'best_metric': best_metric if best_metric is not None else self._current_best,
            'timestamp': datetime.now().isoformat(),
        }
        torch.save(checkpoint, path)

    def _find_latest(self) -> Optional[str]:
        pattern = os.path.join(self.save_dir, 'ckpt_epoch_*.pth')
        periodics = glob.glob(pattern)
        if periodics:
            periodics.sort(
                key=lambda p: int(p.rsplit('_', 1)[-1].split('.')[0]))
            return periodics[-1]
        best_path = os.path.join(self.save_dir, 'best_model.pth')
        if os.path.exists(best_path):
            return best_path
        return None

    def _prune_old(self, current_epoch: int):
        pattern = os.path.join(self.save_dir, 'ckpt_epoch_*.pth')
        files = sorted(glob.glob(pattern),
                       key=lambda p: int(p.rsplit('_', 1)[-1].split('.')[0]))
        if len(files) > self.keep_last_n:
            for f in files[:-self.keep_last_n]:
                try:
                    os.remove(f)
                except OSError:
                    pass
