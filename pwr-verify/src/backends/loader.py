"""
Backend Config Loader — YAML config parsing with 3-layer variable transformation.

Layer 1: Pure rename + unit conversion (scale/offset in YAML)
Layer 2: Built-in transforms (difference, sum, ratio, product)
Layer 3: Complex derived variables via importlib (func: "module.path:func_name")

Function contract for Layer 3:
    func(native_data, params) -> float | np.ndarray
    where params is the dict from the YAML config entry.

Accessor grammar for native data:
    row['key']  — pandas DataFrame row access
    ds.path     — HDF5/xarray dataset path
    col(idx)    — positional column access
    derived:key — chain to another derived variable
"""

import importlib
import os
from typing import Any, Callable, Dict, List, Optional, Union

import yaml


def load_backend_config(path: str) -> Dict:
    """Load a backend YAML config file.

    Args:
        path: path to config.yaml

    Returns:
        Parsed config dict

    Raises:
        FileNotFoundError: if config doesn't exist
        ValueError: if required sections missing
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Backend config not found: {path}")

    with open(path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    if cfg is None:
        raise ValueError(f"Empty config file: {path}")

    for section in ['name', 'mappings']:
        if section not in cfg:
            raise ValueError(f"Missing required section '{section}' in {path}")

    return cfg


class VariableMapper:
    """Maps native backend variables to canonical sv keys.

    Parses a YAML config 'mappings' section and applies the 3-layer
    transformation pipeline to produce a canonical sv dict.
    """

    def __init__(self, mappings: List[Dict], derived_funcs: Optional[Dict[str, Callable]] = None):
        """
        Args:
            mappings: list of mapping entries from YAML config
            derived_funcs: pre-loaded derived variable functions, keyed by name
        """
        self._mappings = mappings
        self._derived_funcs = derived_funcs or {}
        self._validate()

    def _validate(self):
        """Check mapping entries have required fields."""
        for i, entry in enumerate(self._mappings):
            if 'sv_key' not in entry:
                raise ValueError(f"Mapping entry {i} missing 'sv_key': {entry}")
            if 'source' not in entry:
                raise ValueError(f"Mapping entry {i} ({entry['sv_key']}) missing 'source'")

    def extract(self, native_data: Any) -> Dict[str, float]:
        """Apply all mappings to native data, producing the canonical sv dict.

        Processing order:
          1. Layer 1: direct mappings (rename + scale/offset)
          2. Layer 2: built-in transforms
          3. Layer 3: derived variable functions

        Args:
            native_data: output from backend.generate() (DataFrame row, dict, etc.)

        Returns:
            State vector dict {canonical_key: float_value}
        """
        sv: Dict[str, float] = {}

        for entry in self._mappings:
            sv_key = entry['sv_key']
            source = entry['source']

            try:
                value = self._resolve(source, native_data, entry)
                if value is not None:
                    sv[sv_key] = float(value)
                elif 'fallback' in entry:
                    sv[sv_key] = float(entry['fallback'])
            except (KeyError, IndexError, TypeError, ValueError) as e:
                # Missing key in native data — skip with default if specified
                if 'fallback' in entry:
                    sv[sv_key] = float(entry['fallback'])
                # else: silently skip — engines handle missing keys with defaults

        return sv

    def _resolve(self, source: str, native_data: Any, entry: Dict) -> Optional[float]:
        """Resolve a source specification to a float value.

        Supports:
          - row['key']  : pandas DataFrame row
          - ds.path     : nested dict access via dot-separated path
          - col(idx)    : positional column (DataFrame)
          - derived:key : chain to a derived variable function
          - plain key   : direct dict lookup
        """
        # Layer 3: derived variable function
        if source.startswith('derived:'):
            func_name = source.split(':', 1)[1]
            func = self._derived_funcs.get(func_name)
            if func is None:
                raise ValueError(f"Derived function '{func_name}' not loaded")
            params = entry.get('params', {})
            return func(native_data, params)

        # Layer 1: direct accessors
        if source.startswith("row['") and source.endswith("']"):
            key = source[5:-2]
            return self._extract_value(getattr(native_data, key, None)
                                       if hasattr(native_data, '__getitem__')
                                       else native_data.get(key))

        if source.startswith('col(') and source.endswith(')'):
            idx = int(source[4:-1])
            if hasattr(native_data, 'iloc'):
                return self._extract_value(native_data.iloc[idx])
            if isinstance(native_data, (list, tuple)):
                return self._extract_value(native_data[idx])
            return None

        # Layer 1: dot-separated nested dict path
        if '.' in source:
            value = native_data
            for part in source.split('.'):
                if isinstance(value, dict):
                    value = value.get(part)
                elif hasattr(value, part):
                    value = getattr(value, part)
                else:
                    return None
            return self._extract_value(value)

        # Layer 1: plain key lookup
        if isinstance(native_data, dict):
            value = native_data.get(source)
        elif hasattr(native_data, '__getitem__'):
            try:
                value = native_data[source]
            except (KeyError, IndexError):
                value = None
        else:
            value = getattr(native_data, source, None)

        # Layer 1: apply scale/offset
        value = self._extract_value(value)
        if value is not None:
            scale = entry.get('scale', 1.0)
            offset = entry.get('offset', 0.0)
            value = value * scale + offset

        # Layer 2: built-in transforms
        transform = entry.get('transform')
        if transform and value is not None:
            value = self._apply_transform(transform, value, native_data, entry)

        return value

    @staticmethod
    def _extract_value(value: Any) -> Optional[float]:
        """Extract a scalar float from various container types."""
        if value is None:
            return None
        if hasattr(value, 'item'):
            return float(value.item())
        if hasattr(value, '__float__'):
            return float(value)
        if isinstance(value, (int, float)):
            return float(value)
        if hasattr(value, 'values') and hasattr(value.values, '__iter__'):
            # pandas Series
            try:
                return float(value.values[0])
            except (IndexError, TypeError):
                return None
        return None

    def _apply_transform(self, transform: str, value: float,
                         native_data: Any, entry: Dict) -> float:
        """Apply a Layer-2 built-in transform.

        Supported transforms:
          - difference: subtract another source value
          - sum: add another source value
          - ratio: divide by another source value
          - product: multiply by another source value
        """
        other_source = entry.get('transform_source')
        if other_source is None:
            return value

        # Resolve the other operand
        other_entry = {'sv_key': '_tmp', 'source': other_source}
        other = self._resolve(other_source, native_data, other_entry)
        if other is None:
            return value

        if transform == 'difference':
            return value - other
        elif transform == 'sum':
            return value + other
        elif transform == 'ratio':
            return value / max(other, 1e-15)
        elif transform == 'product':
            return value * other
        return value


def load_derived_function(func_path: str) -> Callable:
    """Load a derived variable function from its module path string.

    Args:
        func_path: "module.path:function_name"
                   e.g., "src.backends.openmc.extractors:compute_axial_flux"

    Returns:
        Callable with signature func(native_data, params) -> float | np.ndarray
    """
    if ':' not in func_path:
        raise ValueError(f"Invalid func_path '{func_path}': expected 'module:function'")

    module_path, func_name = func_path.split(':', 1)
    try:
        module = importlib.import_module(module_path)
        func = getattr(module, func_name, None)
        if func is None:
            raise AttributeError(f"Function '{func_name}' not found in {module_path}")
        if not callable(func):
            raise TypeError(f"'{func_path}' is not callable")
        return func
    except (ImportError, AttributeError, TypeError) as e:
        raise ImportError(f"Failed to load derived function '{func_path}': {e}") from e


def load_derived_functions(func_paths: Dict[str, str]) -> Dict[str, Callable]:
    """Load multiple derived variable functions.

    Args:
        func_paths: dict of {name: "module:function"} entries from YAML config

    Returns:
        dict of {name: callable}
    """
    funcs = {}
    for name, path in func_paths.items():
        try:
            funcs[name] = load_derived_function(path)
        except ImportError as e:
            import warnings
            warnings.warn(f"Skipping derived function '{name}': {e}")
    return funcs
