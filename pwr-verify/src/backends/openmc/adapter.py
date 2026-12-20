"""
OpenMCAdapter — Connects OpenMC Monte Carlo output to canonical sv dict.

OpenMC provides neutron field data (3D flux, power distribution, k-eff)
for OFFLINE PINN training. It does NOT provide real-time thermal-hydraulic
data — capability gating auto-disables TH-only residuals.

Capabilities (11 canonical keys):
  time, P_th, rho_ext, Xe_135, I_135,
  T_f_bottom, T_f_mid, T_f_top
"""

import os
from typing import Any, Dict, Optional, Set

from ..base import BackendAdapter
from ..loader import VariableMapper, load_backend_config, load_derived_functions


# Canonical keys that OpenMC CAN provide
OPENMC_CAPABILITIES: Set[str] = {
    'time', 'P_th', 'rho_ext', 'Xe_135', 'I_135',
    'T_f_bottom', 'T_f_mid', 'T_f_top',
}


class OpenMCAdapter(BackendAdapter):
    """Adapter for OpenMC Monte Carlo neutron transport data.

    Translates parsed statepoint HDF5 data into the canonical sv dict.
    Only provides neutron physics keys — TH residuals are auto-gated.

    The data flow:
      1. OpenMCJobManager.submit(config) → runs Monte Carlo simulation
      2. OpenMCJobManager.results(job_id) → parsed statepoint data
      3. OpenMCAdapter.extract(results) → canonical sv dict
      4. sv dict → 5 detection engines (TH residuals auto-disabled)
    """

    def __init__(self, name: str = "openmc", config: Optional[Dict] = None):
        super().__init__(name=name, config=config)

        # Build mapper from config
        if config and 'mappings' in config:
            mappings = config['mappings']
            func_paths = config.get('derived_functions', {})
            derived_funcs = load_derived_functions(func_paths)
        else:
            # Load default config
            cfg_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
            if os.path.exists(cfg_path):
                cfg = load_backend_config(cfg_path)
                mappings = cfg['mappings']
                func_paths = cfg.get('derived_functions', {})
                derived_funcs = load_derived_functions(func_paths)
            else:
                mappings = []
                derived_funcs = {}

        self._mapper = VariableMapper(mappings, derived_funcs=derived_funcs)
        self._current_native = None

    def generate(self, job_config: Optional[Dict] = None, **kwargs) -> Any:
        """Submit and run an OpenMC job (offline, long-running).

        This is a convenience wrapper around OpenMCJobManager.
        For production use, call the job manager directly.

        Args:
            job_config: dict with n_particles, n_batches, power_mw, etc.

        Returns:
            native_data dict with statepoint_result and metadata
        """
        from .manager import OpenMCJobManager

        mgr = OpenMCJobManager()
        config = job_config or {}
        config.update(kwargs)

        job_id = mgr.submit(config)
        print(f"OpenMC job submitted: {job_id}")
        print(f"  Particles: {config.get('n_particles', 100000)}")
        print(f"  Batches: {config.get('n_batches', 200)}")

        # Note: OpenMC jobs take minutes to hours.
        # The caller should poll mgr.status(job_id) or use the dashboard.
        self._native_data = {
            'job_id': job_id,
            'manager': mgr,
            'status': 'submitted',
        }
        return self._native_data

    def extract(self, native_data: Any) -> Dict[str, float]:
        """Extract canonical sv dict from parsed statepoint results.

        Args:
            native_data: dict with 'statepoint_result' key (from OpenMCJobManager.results())

        Returns:
            sv dict with OpenMC-provided canonical keys
        """
        return self._mapper.extract(native_data)

    def get_capabilities(self) -> Set[str]:
        """OpenMC provides neutron field keys only."""
        return OPENMC_CAPABILITIES.copy()

    def load_results(self, job_id: str, work_root: str = None) -> Dict[str, Any]:
        """Load completed OpenMC job results.

        Args:
            job_id: job identifier
            work_root: override job manager work root

        Returns:
            Parsed results dict ready for extract()
        """
        from .manager import OpenMCJobManager

        mgr = OpenMCJobManager(work_root=work_root)
        results = mgr.results(job_id)
        if results is None:
            status = mgr.status(job_id)
            raise RuntimeError(f"Job {job_id} not done (status: {status})")
        return results

    def load_statepoint(self, filepath: str) -> Dict[str, float]:
        """Load and extract a statepoint HDF5 file directly.

        Args:
            filepath: path to statepoint.*.h5

        Returns:
            sv dict with the extracted canonical keys
        """
        from .parser import parse_statepoint

        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Statepoint file not found: {filepath}")

        result = parse_statepoint(filepath)
        native = {'statepoint_result': result}
        return self.extract(native)
