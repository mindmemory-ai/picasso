"""
BaseTrainer — Abstract training loop with checkpoint integration.

Every PINN model has a corresponding Trainer class that inherits from BaseTrainer
and implements model-specific training logic (data generation, epoch loop, validation).

The base class handles:
  - Training orchestration (epoch loop, validation scheduling)
  - Checkpoint integration (auto-save best + periodic)
  - Resume and continue-training logic
  - Device management
"""

from abc import ABC, abstractmethod
import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Tuple
from datetime import datetime

from .config import PinnConfig
from .checkpoint import CheckpointManager


class BaseTrainer(ABC):
    """Standardized training loop for PINN models.

    Subclasses implement:
      - build_optimizer() → optimizer
      - build_scheduler(optimizer) → scheduler
      - build_data_generator() → (train_loader, val_loader)
      - train_epoch(epoch) → metrics_dict
      - validate() → metrics_dict
    """

    def __init__(self, model: nn.Module, config: PinnConfig,
                 checkpoint_manager: Optional[CheckpointManager] = None):
        self.model = model
        self.config = config
        self.ckpt = checkpoint_manager or self._default_ckpt()

        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None

        self.current_epoch: int = 0
        self.best_metric: float = float('inf')
        self.metrics_history: list = []

        self._device: str = self._resolve_device()

    # ------------------------------------------------------------------
    # Abstract methods — subclasses MUST implement
    # ------------------------------------------------------------------

    @abstractmethod
    def build_optimizer(self) -> torch.optim.Optimizer:
        """Create and return the optimizer."""
        ...

    @abstractmethod
    def build_scheduler(self, optimizer: torch.optim.Optimizer
                        ) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
        """Create and return the LR scheduler (or None)."""
        ...

    @abstractmethod
    def build_data_generator(self) -> Tuple[Any, Any]:
        """Create training and validation data loaders.

        Returns:
            (train_loader, val_loader) — format varies by model
        """
        ...

    @abstractmethod
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train one epoch. Return metrics dict (e.g., {'loss': 0.01})."""
        ...

    @abstractmethod
    def validate(self) -> Dict[str, float]:
        """Run validation. Return metrics dict.

        Must include the key used as best_metric (e.g., 'val_loss').
        """
        ...

    # ------------------------------------------------------------------
    # Training orchestration — called by user scripts
    # ------------------------------------------------------------------

    def train(self, n_epochs: Optional[int] = None, resume: Optional[bool] = None
              ) -> Dict[str, Any]:
        """Full training loop.

        Args:
            n_epochs: total epochs to train (default: from config)
            resume: whether to try resume from checkpoint (default: from config)

        Returns:
            dict with 'final_epoch', 'best_metric', 'metrics_history', 'training_time'
        """
        import time

        if n_epochs is None:
            n_epochs = self.config.training.n_epochs
        if resume is None:
            resume = self.config.checkpoint.resume

        # Setup
        self.model.to_device(self._device)
        self.optimizer = self.build_optimizer()
        self.scheduler = self.build_scheduler(self.optimizer)

        train_loader, val_loader = self.build_data_generator()

        # Resume if requested
        if resume:
            self._try_resume()

        t_start = time.time()
        best_mode = self.config.checkpoint.best_mode

        for epoch in range(self.current_epoch, n_epochs):
            # Train
            self.model.train()
            train_metrics = self.train_epoch(epoch)
            train_metrics['epoch'] = epoch

            # Step scheduler
            if self.scheduler is not None:
                self.scheduler.step()

            # Validate periodically
            if (epoch + 1) % self.config.training.val_interval == 0 or epoch == n_epochs - 1:
                self.model.eval()
                with torch.no_grad():
                    val_metrics = self.validate()
            else:
                val_metrics = {}

            metrics = {**train_metrics, **val_metrics}

            # Periodic checkpoint
            if self.ckpt.periodic_interval > 0 and \
               (epoch + 1) % self.ckpt.periodic_interval == 0:
                self.ckpt.save_periodic(
                    epoch + 1, self.model, self.optimizer, self.scheduler,
                    metrics, self.best_metric)

            # Best checkpoint
            monitor_key = self.config.checkpoint.best_metric
            if monitor_key in metrics and self._is_better(
                    metrics[monitor_key], self.best_metric, best_mode):
                self.best_metric = metrics[monitor_key]
                self.ckpt.save_best(
                    epoch + 1, self.model, self.optimizer, self.scheduler,
                    metrics, self.best_metric)

            # Track history
            epoch_summary = {k: v for k, v in metrics.items()
                             if isinstance(v, (int, float))}
            self.metrics_history.append(epoch_summary)
            self.current_epoch = epoch + 1

        training_time = time.time() - t_start

        return {
            'final_epoch': self.current_epoch,
            'best_metric': self.best_metric,
            'metrics_history': self.metrics_history,
            'training_time': training_time,
        }

    def continue_training(self, additional_epochs: int,
                          load_best: bool = False) -> Dict[str, Any]:
        """Continue training from a loaded checkpoint.

        Args:
            additional_epochs: number of additional epochs to train
            load_best: if True, start from best model; else from latest

        Returns:
            Same as train()
        """
        if load_best:
            self.ckpt.load_best(self.model)
        # Set resume=False so we don't reload
        return self.train(n_epochs=self.current_epoch + additional_epochs,
                         resume=False)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _default_ckpt(self) -> CheckpointManager:
        """Create a default checkpoint manager from config."""
        cc = self.config.checkpoint
        return CheckpointManager(
            save_dir=cc.save_dir,
            best_metric_name=cc.best_metric,
            best_mode=cc.best_mode,
            periodic_interval=cc.periodic_interval,
            keep_last_n=cc.keep_last_n,
        )

    def _try_resume(self):
        """Attempt to resume from latest checkpoint."""
        result = self.ckpt.load_latest(self.model, self.optimizer, self.scheduler)
        if result is not None:
            epoch, best_metric, history = result
            self.current_epoch = epoch
            self.best_metric = best_metric
            if history and isinstance(history, list):
                self.metrics_history = history

    def _resolve_device(self) -> str:
        """Resolve device string."""
        dev = self.config.training.device
        if dev == 'auto':
            return 'cuda' if torch.cuda.is_available() else 'cpu'
        return dev

    @staticmethod
    def _is_better(new: float, current: float, mode: str) -> bool:
        """Check if new metric value is better than current."""
        if mode == 'min':
            return new < current
        elif mode == 'max':
            return new > current
        else:
            raise ValueError(f"Unknown mode '{mode}', use 'min' or 'max'")
