"""
BasePINN — Abstract base class for all PINN models.

Every PINN model in the framework must inherit from BasePINN and implement:
  - forward(): model forward pass
  - get_input_spec(): describe expected inputs
  - get_output_spec(): describe outputs
"""

from abc import ABC, abstractmethod
from typing import Dict, Any
import torch
import torch.nn as nn


class BasePINN(nn.Module, ABC):
    """Abstract base for all PINN models.

    Subclasses must implement forward(), get_input_spec(), get_output_spec().
    """

    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(self, *args, **kwargs):
        """Forward pass. Signature varies by model."""
        ...

    @abstractmethod
    def get_input_spec(self) -> Dict[str, Any]:
        """Return input specification.

        Returns:
            dict with keys:
              - 'variables': list of input variable names
              - 'shapes': dict mapping variable → expected shape
              - 'description': human-readable description
        """
        ...

    @abstractmethod
    def get_output_spec(self) -> Dict[str, Any]:
        """Return output specification.

        Returns:
            dict with keys:
              - 'variables': list of output variable names
              - 'shapes': dict mapping variable → output shape
              - 'description': human-readable description
        """
        ...

    def get_num_params(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_device(self) -> torch.device:
        """Return the device the model is on."""
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device('cpu')

    def to_device(self, device: str):
        """Move model to specified device ('auto' → best available)."""
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        return self.to(device)
