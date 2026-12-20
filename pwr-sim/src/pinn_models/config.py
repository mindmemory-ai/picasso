"""
Configuration management for PINN models.

Each model has a YAML config file defining model, physics, training, checkpoint.
Ported from pwr-verify/src/pinn_framework/config.py.
"""
import os
import yaml
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple, Optional, Any


@dataclass
class ModelConfig:
    name: str = ""
    description: str = ""
    pde_name: str = ""
    domain: str = ""
    stage: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> 'ModelConfig':
        return cls(
            name=d.get('name', ''),
            description=d.get('description', ''),
            pde_name=d.get('pde_name', ''),
            domain=d.get('domain', ''),
            stage=d.get('stage', ''),
        )


@dataclass
class PhysicsConfig:
    extra: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> 'PhysicsConfig':
        return cls(extra={k: float(v) for k, v in d.items()
                          if k not in ('input_dim', 'output_dim')})

    def get(self, key: str, default: float = 0.0) -> float:
        return self.extra.get(key, default)

    def to_dict(self) -> dict:
        return dict(self.extra)


@dataclass
class TrainingConfig:
    n_nodes_pde: int = 80
    dt_eval: float = 0.5
    t_span: Tuple[float, float] = (0.0, 60.0)
    n_frequencies: int = 6
    hidden_dim: int = 128
    n_layers: int = 8
    n_epochs: int = 20000
    batch_size: int = 2000
    lr: float = 1e-3
    weight_decay: float = 1e-5
    lr_schedule: str = 'cosine'
    lr_schedule_params: Dict[str, Any] = field(default_factory=dict)
    lambda_pde_init: float = 0.01
    lambda_pde_final: float = 1.0
    val_split: float = 0.1
    val_interval: int = 500
    device: str = 'auto'
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> 'TrainingConfig':
        known = {'n_nodes_pde', 'dt_eval', 't_span', 'n_frequencies', 'hidden_dim',
                 'n_layers', 'n_epochs', 'batch_size', 'lr', 'weight_decay',
                 'lr_schedule', 'lr_schedule_params', 'lambda_pde_init',
                 'lambda_pde_final', 'val_split', 'val_interval', 'device', 'extra'}
        extra = {k: v for k, v in d.items() if k not in known}
        if 'extra' in d:
            extra.update(d['extra'])
        t_span = tuple(d.get('t_span', [0.0, 60.0]))
        return cls(
            n_nodes_pde=d.get('n_nodes_pde', 80),
            dt_eval=d.get('dt_eval', 0.5), t_span=t_span,
            n_frequencies=d.get('n_frequencies', 6),
            hidden_dim=d.get('hidden_dim', 128), n_layers=d.get('n_layers', 8),
            n_epochs=d.get('n_epochs', 20000), batch_size=d.get('batch_size', 2000),
            lr=d.get('lr', 1e-3), weight_decay=d.get('weight_decay', 1e-5),
            lr_schedule=d.get('lr_schedule', 'cosine'),
            lr_schedule_params=d.get('lr_schedule_params', {}),
            lambda_pde_init=d.get('lambda_pde_init', 0.01),
            lambda_pde_final=d.get('lambda_pde_final', 1.0),
            val_split=d.get('val_split', 0.1), val_interval=d.get('val_interval', 500),
            device=d.get('device', 'auto'), extra=extra,
        )


@dataclass
class CheckpointConfig:
    save_dir: str = "checkpoints"
    best_metric: str = "val_loss"
    best_mode: str = "min"
    periodic_interval: int = 500
    keep_last_n: int = 3
    resume: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> 'CheckpointConfig':
        return cls(
            save_dir=d.get('save_dir', 'checkpoints'),
            best_metric=d.get('best_metric', 'val_loss'),
            best_mode=d.get('best_mode', 'min'),
            periodic_interval=d.get('periodic_interval', 500),
            keep_last_n=d.get('keep_last_n', 3),
            resume=d.get('resume', True),
        )


@dataclass
class PinnConfig:
    """Complete configuration for a single PINN model."""
    model: ModelConfig = field(default_factory=ModelConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    _source_path: Optional[str] = None

    @classmethod
    def from_dict(cls, d: dict) -> 'PinnConfig':
        return cls(
            model=ModelConfig.from_dict(d.get('model', {})),
            physics=PhysicsConfig.from_dict(d.get('physics', {})),
            training=TrainingConfig.from_dict(d.get('training', {})),
            checkpoint=CheckpointConfig.from_dict(d.get('checkpoint', {})),
        )

    def to_dict(self) -> dict:
        d = {
            'model': asdict(self.model),
            'physics': self.physics.to_dict(),
            'training': _training_to_dict(self.training),
            'checkpoint': asdict(self.checkpoint),
        }
        return d


def _training_to_dict(tc: TrainingConfig) -> dict:
    d = asdict(tc)
    d['t_span'] = list(tc.t_span)
    return d


def load_config(path: str) -> PinnConfig:
    """Load and validate a YAML configuration file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, 'r', encoding='utf-8') as f:
        raw = yaml.safe_load(f)
    if raw is None:
        raise ValueError(f"Empty config file: {path}")
    for section in ['model', 'training', 'checkpoint']:
        if section not in raw:
            raise ValueError(f"Missing required section '{section}' in {path}")
    config = PinnConfig.from_dict(raw)
    config._source_path = path
    return config
