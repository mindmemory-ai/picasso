"""
ModelRegistry — Discovery and factory for all PINN models.

Models register themselves via the @register_model decorator.
The registry enables:
  - Listing all available models
  - Creating model instances from config
  - Discovery by the dashboard and engines
"""

import os
from typing import Dict, List, Optional, Type, Tuple, Any


class ModelRegistry:
    """Central registry for all PINN models in the framework.

    Usage:
        @register_model("coolant_pinn")
        class CoolantTrainer(BaseTrainer):
            ...
    """

    _entries: Dict[str, dict] = {}

    @classmethod
    def register(cls, name: str, model_cls: Type,
                 trainer_cls: Type = None,
                 description: str = "",
                 config_path: str = "",
                 doc_path: str = ""):
        """Register a model in the registry.

        Args:
            name: unique model identifier (e.g., 'coolant_pinn')
            model_cls: BasePINN subclass
            trainer_cls: BaseTrainer subclass (optional)
            description: one-line summary
            config_path: path to default YAML config
            doc_path: path to README.md
        """
        cls._entries[name] = {
            'name': name,
            'model_cls': model_cls,
            'trainer_cls': trainer_cls,
            'description': description,
            'config_path': config_path,
            'doc_path': doc_path,
        }

    @classmethod
    def list_models(cls) -> List[dict]:
        """Return all registered models with metadata.

        Returns:
            List of dicts with keys: name, description, model_cls, has_trainer
        """
        return [
            {
                'name': entry['name'],
                'description': entry['description'],
                'model_cls': entry['model_cls'].__name__,
                'has_trainer': entry['trainer_cls'] is not None,
                'config_path': entry['config_path'],
                'doc_path': entry['doc_path'],
            }
            for entry in cls._entries.values()
        ]

    @classmethod
    def get(cls, name: str) -> Optional[dict]:
        """Get registry entry for a model."""
        return cls._entries.get(name)

    @classmethod
    def get_model_class(cls, name: str) -> Optional[Type]:
        """Get model class by name."""
        entry = cls._entries.get(name)
        return entry['model_cls'] if entry else None

    @classmethod
    def get_trainer_class(cls, name: str) -> Optional[Type]:
        """Get trainer class by name."""
        entry = cls._entries.get(name)
        return entry['trainer_cls'] if entry else None

    @classmethod
    def create(cls, name: str, config_path: Optional[str] = None,
               **overrides) -> Tuple[Any, Any, Any]:
        """Factory: create (model, trainer, config) from registry.

        Args:
            name: model name
            config_path: override config path (default: registered path)
            **overrides: config overrides merged into loaded config

        Returns:
            (model_instance, trainer_instance, config)

        Raises:
            KeyError: if model not registered
            FileNotFoundError: if config file missing
        """
        entry = cls._entries.get(name)
        if entry is None:
            raise KeyError(f"Model '{name}' not found in registry. "
                           f"Available: {[e['name'] for e in cls.list_models()]}")

        from .config import load_config

        cfg_path = config_path or entry['config_path']
        if not cfg_path or not os.path.exists(cfg_path):
            raise FileNotFoundError(f"Config not found: {cfg_path}")

        config = load_config(cfg_path)

        # Apply overrides
        for key, value in overrides.items():
            if hasattr(config.training, key):
                setattr(config.training, key, value)

        # Create model
        model = _instantiate(entry['model_cls'], config)

        # Create trainer (if available)
        trainer = None
        if entry['trainer_cls']:
            from .checkpoint import CheckpointManager
            from .config import CheckpointConfig

            cc = config.checkpoint
            # Resolve relative save_dir to model's config directory
            if not os.path.isabs(cc.save_dir):
                cc.save_dir = os.path.join(os.path.dirname(os.path.abspath(cfg_path)), cc.save_dir)
            ckpt = CheckpointManager(
                save_dir=cc.save_dir,
                best_metric_name=cc.best_metric,
                best_mode=cc.best_mode,
                periodic_interval=cc.periodic_interval,
                keep_last_n=cc.keep_last_n,
            )
            trainer = entry['trainer_cls'](model, config, ckpt)

        return model, trainer, config


def register_model(name: str, description: str = ""):
    """Decorator to register a model module.

    Usage:
        @register_model("coolant_pinn", "1D coolant convection PINN")
        def register():
            from .model import CoolantPINN
            from .trainer import CoolantTrainer
            return {
                'model_cls': CoolantPINN,
                'trainer_cls': CoolantTrainer,
                'description': "1D coolant convection heat transfer PINN",
                'config_path': os.path.join(os.path.dirname(__file__), 'config.yaml'),
                'doc_path': os.path.join(os.path.dirname(__file__), 'README.md'),
            }
    """
    def decorator(func):
        result = func()
        result.setdefault('description', description or result.get('description', name))
        result.setdefault('config_path', '')
        result.setdefault('doc_path', '')

        ModelRegistry.register(
            name=name,
            model_cls=result['model_cls'],
            trainer_cls=result.get('trainer_cls'),
            description=result['description'],
            config_path=result['config_path'],
            doc_path=result['doc_path'],
        )
        return func
    return decorator


def _instantiate(model_cls: Type, config) -> Any:
    """Create a model instance from its class and config.

    Tries common constructor patterns:
      1. model_cls(config.training.n_frequencies, config.training.hidden_dim, ...)
      2. model_cls(config=config)
      3. model_cls()
    """
    import inspect

    tc = config.training
    sig = inspect.signature(model_cls.__init__)

    # Pattern 1: explicit arch params
    if 'n_frequencies' in sig.parameters:
        kwargs = {'n_frequencies': tc.n_frequencies,
                  'hidden_dim': tc.hidden_dim,
                  'n_layers': tc.n_layers}
        # Add model-specific params from config if present
        for key in ['T_scale', 'input_dim', 'output_dim']:
            if key in sig.parameters and hasattr(tc, key):
                kwargs[key] = getattr(tc, key)
        return model_cls(**kwargs)

    # Pattern 2: config-driven
    if 'config' in sig.parameters:
        return model_cls(config=config)

    # Pattern 3: no-arg default
    return model_cls()
