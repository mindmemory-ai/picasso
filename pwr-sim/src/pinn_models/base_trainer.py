"""
BaseTrainer — Abstract base class for all PINN trainers.

Ported from pwr-verify/src/pinn_framework/base_trainer.py.
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import torch


class BaseTrainer(ABC):
    """Abstract base for PINN training orchestration.

    Subclasses implement train(), validate(), save(), load(), export_onnx().
    """

    def __init__(self, model: torch.nn.Module, config: Any):
        self.model = model
        self.config = config

    @abstractmethod
    def train(self) -> Dict[str, Any]:
        """Run full training loop. Returns training metrics dict."""
        ...

    @abstractmethod
    def validate(self) -> Dict[str, float]:
        """Run validation. Returns dict of metric_name → value."""
        ...

    @abstractmethod
    def save_checkpoint(self, path: str):
        """Save training state to path."""
        ...

    @abstractmethod
    def load_checkpoint(self, path: str) -> Optional[int]:
        """Load training state from path. Returns epoch number."""
        ...

    @abstractmethod
    def export_onnx(self, path: str, sample_input: torch.Tensor):
        """Export trained model to ONNX format."""
        ...
