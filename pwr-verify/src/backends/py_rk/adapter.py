"""
PyRKAdapter — Wraps existing PWRSolver as a BackendAdapter.

This is the reference implementation proving the adapter pattern.
All 33 canonical keys are provided (full lumped ODE + spatial + equipment).
"""

import sys
from typing import Any, Dict, Optional, Set

from ..base import BackendAdapter, CANONICAL_SV_KEYS
from ..loader import VariableMapper


class PyRKAdapter(BackendAdapter):
    """Adapter for the PWR lumped-parameter ODE solver.

    Wraps PWRSolver.simulate() -> DataFrame -> extract row -> sv dict.

    Capabilities: ALL canonical keys (full physics model).
    """

    def __init__(self, name: str = "py_rk", config: Optional[Dict] = None):
        super().__init__(name=name, config=config)

        # Lazy imports to avoid circular dependencies
        sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
        from pwr_sim import PWRSolver
        self._solver = PWRSolver()
        self._df = None
        self._current_idx = 0

        # Build mapper from config
        mappings = config.get('mappings', []) if config else []
        if not mappings:
            mappings = self._default_mappings()
        self._mapper = VariableMapper(mappings)

    @staticmethod
    def _default_mappings() -> list:
        """Return default 1:1 mappings matching the canonical keys."""
        return [{'sv_key': k, 'source': k} for k in sorted(CANONICAL_SV_KEYS)]

    def generate(self, t_span=(0, 100), dt=0.01, **kwargs) -> Any:
        """Run the PWRSolver simulation.

        Returns:
            pandas DataFrame with all sensor variables
        """
        self._df = self._solver.simulate(t_span=t_span, dt=dt, **kwargs)
        self._current_idx = 0
        return self._df

    def extract(self, native_data: Any) -> Dict[str, float]:
        """Extract a single row from the DataFrame as canonical sv dict.

        Args:
            native_data: DataFrame row (pd.Series) or a DataFrame with index

        Returns:
            sv dict with all canonical keys populated
        """
        return self._mapper.extract(native_data)

    def extract_at(self, idx: int) -> Dict[str, float]:
        """Extract a specific timestep from the cached simulation DataFrame."""
        if self._df is None:
            raise RuntimeError("No simulation data. Call generate() first.")
        if idx < 0 or idx >= len(self._df):
            raise IndexError(f"Timestep {idx} out of range [0, {len(self._df)})")
        self._current_idx = idx
        row = self._df.iloc[idx]
        return self.extract(row)

    def get_capabilities(self) -> Set[str]:
        """PyRK provides ALL canonical keys (full physics)."""
        return CANONICAL_SV_KEYS.copy()

    @property
    def dataframe(self):
        """Access the cached simulation DataFrame."""
        return self._df

    @property
    def current_index(self) -> int:
        return self._current_idx

    def __len__(self) -> int:
        return len(self._df) if self._df is not None else 0
