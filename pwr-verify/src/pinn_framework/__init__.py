"""
Picasso PINN Framework — Multi-model management system for Physics-Informed
Neural Networks across the nuclear power plant physical process.

Modules:
  - config: YAML configuration management
  - base_model: BasePINN abstract class
  - base_trainer: BaseTrainer with checkpoint-integrated training loop
  - checkpoint: Dual-mode checkpoint manager (best + periodic)
  - registry: Model discovery and factory
  - adapter: Engine integration (evaluate() contract)
"""

from .config import PinnConfig, ModelConfig, PhysicsConfig, TrainingConfig, CheckpointConfig
from .base_model import BasePINN
from .base_trainer import BaseTrainer
from .checkpoint import CheckpointManager
from .registry import ModelRegistry, register_model
from .adapter import PinnEngineAdapter
from . import models  # trigger all model registrations

__all__ = [
    'PinnConfig', 'ModelConfig', 'PhysicsConfig', 'TrainingConfig', 'CheckpointConfig',
    'BasePINN', 'BaseTrainer', 'CheckpointManager',
    'ModelRegistry', 'register_model', 'PinnEngineAdapter',
]
