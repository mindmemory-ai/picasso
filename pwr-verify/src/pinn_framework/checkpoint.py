"""
CheckpointManager — Dual-mode model persistence.

Two save modes:
  1. Best save: triggered when monitored metric improves.
     Single file: {save_dir}/best_model.pth
  2. Periodic save: triggered every N epochs.
     Files: {save_dir}/ckpt_epoch_{epoch}.pth, keeps last K.

Resume: finds latest periodic checkpoint; falls back to best model.
"""

import os
import glob
import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple, List
from datetime import datetime


class CheckpointManager:
    """Manages model checkpoints with best + periodic modes and resume support.

    Checkpoint format:
        {
            'epoch': int,
            'model_state_dict': OrderedDict,
            'optimizer_state_dict': dict | None,
            'scheduler_state_dict': dict | None,
            'metrics': dict,
            'best_metric': float,
            'config_dict': dict,
            'timestamp': str,
        }
    """

    def __init__(self,
                 save_dir: str = "checkpoints",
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

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save_best(self, epoch: int, model: nn.Module,
                  optimizer: Optional[torch.optim.Optimizer] = None,
                  scheduler: Optional[object] = None,
                  metrics: Optional[Dict] = None,
                  best_metric: Optional[float] = None):
        """Save best model checkpoint. Skips if metric did not improve."""
        if best_metric is None:
            best_metric = self._current_best

        # Check improvement
        improved = False
        if self._current_best is None:
            improved = True
        elif self.best_mode == 'min' and best_metric < self._current_best:
            improved = True
        elif self.best_mode == 'max' and best_metric > self._current_best:
            improved = True

        if not improved:
            return

        self._current_best = best_metric
        path = os.path.join(self.save_dir, 'best_model.pth')
        self._save(path, epoch, model, optimizer, scheduler, metrics,
                   self._current_best)

    def save_periodic(self, epoch: int, model: nn.Module,
                      optimizer: Optional[torch.optim.Optimizer] = None,
                      scheduler: Optional[object] = None,
                      metrics: Optional[Dict] = None,
                      best_metric: Optional[float] = None):
        """Save a periodic checkpoint (every periodic_interval) and prune old ones."""
        if epoch % self.periodic_interval != 0:
            return
        path = os.path.join(self.save_dir, f'ckpt_epoch_{epoch}.pth')
        self._save(path, epoch, model, optimizer, scheduler, metrics, best_metric)
        self._prune_old(epoch)

    def load_best(self, model: nn.Module,
                  device: str = 'cpu') -> Optional[int]:
        """Load best model weights for inference.

        Returns:
            epoch number if loaded, None if no checkpoint found
        """
        path = os.path.join(self.save_dir, 'best_model.pth')
        if not os.path.exists(path):
            return None

        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        return checkpoint.get('epoch', 0)

    def load_latest(self, model: nn.Module,
                    optimizer: Optional[torch.optim.Optimizer] = None,
                    scheduler: Optional[object] = None,
                    device: str = 'cpu'
                    ) -> Optional[Tuple[int, float, List[Dict]]]:
        """Load latest checkpoint for training resume.

        Priority: latest periodic > best model.

        Returns:
            (epoch, best_metric, metrics_history) if found, None otherwise
        """
        path = self._find_latest()

        if path is None:
            return None

        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])

        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            try:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            except Exception:
                pass  # optimizer state may be incompatible

        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            try:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            except Exception:
                pass

        self._current_best = checkpoint.get('best_metric', self._current_best)
        return (
            checkpoint.get('epoch', 0),
            checkpoint.get('best_metric', self._current_best),
            checkpoint.get('metrics_history', []),
        )

    def list_checkpoints(self) -> List[str]:
        """List all checkpoint paths in save_dir, sorted by epoch."""
        patterns = [
            os.path.join(self.save_dir, 'best_model.pth'),
            os.path.join(self.save_dir, 'ckpt_epoch_*.pth'),
        ]
        files = []
        for pat in patterns:
            files.extend(glob.glob(pat))
        files = [f for f in files if 'best_model.pth' not in f or 'best_model.pth' in f]
        return sorted(files)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _save(self, path: str, epoch: int, model: nn.Module,
              optimizer, scheduler, metrics, best_metric):
        """Write checkpoint to disk."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict() if optimizer else None,
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'metrics': metrics if metrics else {},
            'metrics_history': [],  # full history not stored in single checkpoint
            'best_metric': best_metric if best_metric is not None else self._current_best,
            'timestamp': datetime.now().isoformat(),
        }
        torch.save(checkpoint, path)

    def _find_latest(self) -> Optional[str]:
        """Find latest periodic checkpoint, falling back to best_model.pth."""
        pattern = os.path.join(self.save_dir, 'ckpt_epoch_*.pth')
        periodics = glob.glob(pattern)
        # Sort by epoch number (extracted from filename), not alphabetically
        periodics.sort(key=lambda p: int(p.rsplit('_', 1)[-1].split('.')[0]))

        if periodics:
            return periodics[-1]

        best_path = os.path.join(self.save_dir, 'best_model.pth')
        if os.path.exists(best_path):
            return best_path

        return None

    def _prune_old(self, current_epoch: int):
        """Remove old periodic checkpoints beyond keep_last_n."""
        pattern = os.path.join(self.save_dir, 'ckpt_epoch_*.pth')
        files = sorted(glob.glob(pattern),
                       key=lambda p: int(p.rsplit('_', 1)[-1].split('.')[0]))

        if len(files) > self.keep_last_n:
            for f in files[:-self.keep_last_n]:
                os.remove(f)
