"""
BackendRegistry — Discovery and factory for all simulation backends.

Mirrors the ModelRegistry pattern from src/pinn_framework/registry.py.
Backends register themselves and the registry provides factory creation
from YAML config files.
"""

import os
from typing import Dict, List, Optional, Type, Any

from .base import BackendAdapter


class BackendRegistry:
    """Central registry for all simulation backends.

    Usage:
        BackendRegistry.register('py_rk', PyRKAdapter,
                                 description='Lumped-parameter PWR ODE solver')
        adapter = BackendRegistry.create('py_rk', 'config.yaml')
        sv = adapter.extract(adapter.generate())
    """

    _entries: Dict[str, dict] = {}

    @classmethod
    def register(cls, name: str, adapter_cls: Type[BackendAdapter],
                 description: str = "", config_path: str = ""):
        """Register a backend adapter.

        Args:
            name: unique backend identifier (e.g., 'py_rk', 'openmc')
            adapter_cls: BackendAdapter subclass
            description: one-line summary for UI
            config_path: path to default YAML config
        """
        cls._entries[name] = {
            'name': name,
            'adapter_cls': adapter_cls,
            'description': description,
            'config_path': config_path,
        }

    @classmethod
    def list_backends(cls) -> List[dict]:
        """Return all registered backends with metadata."""
        return [
            {
                'name': entry['name'],
                'description': entry['description'],
                'adapter_cls': entry['adapter_cls'].__name__,
                'config_path': entry['config_path'],
            }
            for entry in cls._entries.values()
        ]

    @classmethod
    def get(cls, name: str) -> Optional[dict]:
        """Get registry entry for a backend."""
        return cls._entries.get(name)

    @classmethod
    def get_adapter_class(cls, name: str) -> Optional[Type[BackendAdapter]]:
        """Get adapter class by name."""
        entry = cls._entries.get(name)
        return entry['adapter_cls'] if entry else None

    @classmethod
    def create(cls, name: str, config_path: Optional[str] = None,
               **overrides) -> BackendAdapter:
        """Factory: create a BackendAdapter instance from registry.

        Args:
            name: backend name
            config_path: override config path (default: registered path)
            **overrides: config overrides

        Returns:
            BackendAdapter instance

        Raises:
            KeyError: if backend not registered
        """
        entry = cls._entries.get(name)
        if entry is None:
            raise KeyError(
                f"Backend '{name}' not found in registry. "
                f"Available: {[e['name'] for e in cls.list_backends()]}"
            )

        # Load YAML config if provided
        cfg = {}
        cfg_path = config_path or entry['config_path']
        if cfg_path and os.path.exists(cfg_path):
            from .loader import load_backend_config
            cfg = load_backend_config(cfg_path)

        cfg.update(overrides)

        adapter_cls = entry['adapter_cls']
        return adapter_cls(name=name, config=cfg)
