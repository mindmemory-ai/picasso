"""
BackendAdapter — Abstract base class for all simulation backends.

Every backend must implement:
  - generate(**kwargs) -> native_data
  - extract(native_data) -> Dict[str, float]
  - get_capabilities() -> Set[str]
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Set, Optional


# Complete set of canonical state vector keys consumed by the 5 detection engines.
# Each backend declares which subset it can provide via get_capabilities().
CANONICAL_SV_KEYS: Set[str] = {
    # Core thermal-hydraulics (ResidualEngine, DynamicResponseEngine)
    'time', 'P_th', 'T_f', 'T_m', 'T_in', 'T_out',
    'mdot_M', 'mdot_steam', 'mdot_fw', 'P_elec',
    # SG
    'P_sg', 'T_sat',
    # Reactivity
    'rho_ext',
    # Pressurizer
    'P_rcp', 'T_l', 'M_l', 'L_pzr',
    # Xenon
    'I_135', 'Xe_135',
    # Spatial (SpatialCouplingEngine)
    'T_cold_leg', 'T_hot_leg',
    'T_m_bottom', 'T_m_mid', 'T_m_top',
    'T_f_bottom', 'T_f_mid', 'T_f_top',
    'P_pump_discharge', 'P_pump_suction',
    'P_core_inlet', 'P_core_outlet', 'P_sg_inlet',
    # Equipment
    'pump_head',
}


class BackendAdapter(ABC):
    """Abstract base for all simulation backends.

    Each backend translates native simulation output into the canonical
    state vector dict consumed by the 5 detection engines.

    Subclasses:
        PyRKAdapter   — wraps PWRSolver (lumped ODE, all 32 keys)
        OpenMCAdapter — Monte Carlo neutron transport (neutron field keys only)
    """

    def __init__(self, name: str, config: Optional[Dict] = None):
        self._name = name
        self._config = config or {}

    @property
    def name(self) -> str:
        return self._name

    @abstractmethod
    def generate(self, **kwargs) -> Any:
        """Run the native simulation and return raw data.

        Returns:
            Native data object (DataFrame, HDF5 path, dict, etc.)
        """

    @abstractmethod
    def extract(self, native_data: Any) -> Dict[str, float]:
        """Convert native simulation output into the canonical sv dict.

        This is the critical translation layer. Every backend must map its
        native variable names and units to the 32 canonical keys.

        Args:
            native_data: output from generate() or load()

        Returns:
            State vector dict with canonical keys -> float values
        """

    @abstractmethod
    def get_capabilities(self) -> Set[str]:
        """Return the set of canonical keys this backend can provide.

        Engines use this to gate residuals: if a residual requires a key
        the backend cannot provide, that residual is automatically disabled.
        """

    def get_enabled_residuals(self, all_residuals: Dict[str, Set[str]]) -> Set[str]:
        """Determine which residuals can be evaluated given this backend's capabilities.

        Args:
            all_residuals: dict mapping residual_name -> set of required sv keys

        Returns:
            Set of residual names that have all required keys available
        """
        caps = self.get_capabilities()
        enabled = set()
        for rn, required_keys in all_residuals.items():
            if required_keys.issubset(caps):
                enabled.add(rn)
        return enabled

    def get_info(self) -> Dict[str, Any]:
        """Return metadata about this backend for UI display."""
        return {
            'name': self._name,
            'capabilities': sorted(self.get_capabilities()),
            'n_capabilities': len(self.get_capabilities()),
            'config': self._config,
        }
