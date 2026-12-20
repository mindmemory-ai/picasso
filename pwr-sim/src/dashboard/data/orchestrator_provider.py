"""Real Orchestrator data provider for dashboard.

Replaces MockProvider when PINN models are available.
API matches MockProvider exactly for drop-in replacement.
"""
import os
import sys

_src_root = os.path.join(os.path.dirname(__file__), "..", "..")
_proj_root = os.path.join(os.path.dirname(__file__), "..", "..", "..")
if _src_root not in sys.path:
    sys.path.insert(0, _src_root)

from state_snapshot import StateSnapshot


class OrchestratorProvider:
    """Wraps Orchestrator with the same get_snapshot/apply_control API as MockProvider."""

    def __init__(self, config_path: str = None, device: str = "cpu"):
        if config_path is None:
            config_path = os.path.join(_proj_root, "configs", "default.yaml")

        from orchestrator import Orchestrator
        self._orch = Orchestrator(config_path, device=device)
        self._dt = self._orch.dt
        self._step_count = 0
        self._snapshot_cache = self._orch.get_snapshot()

    def get_snapshot(self) -> StateSnapshot:
        """Step the orchestrator and return current state."""
        self._step_count += 1
        snap = self._orch.step()
        # Override t with step-based time for consistent UI display.
        # Use from_dict→copy to avoid mutating the orchestrator's internal object.
        snap_dict = snap.to_dict()
        snap_dict["t"] = self._step_count * self._dt
        self._snapshot_cache = StateSnapshot.from_dict(snap_dict)
        return self._snapshot_cache

    def apply_control(self, rod=None, boron=None, pump=None,
                      feedwater=None, power_sp=None, valve=None):
        """Map named parameters to Modbus registers."""
        if rod is not None:
            self._orch.set_control(40001, float(rod))
        if boron is not None:
            self._orch.set_control(40002, float(boron))
        if pump is not None:
            self._orch.set_control(40003, float(pump))
        if feedwater is not None:
            self._orch.set_control(40005, float(feedwater))
        if power_sp is not None:
            self._orch.set_control(40006, float(power_sp))
        if valve is not None:
            self._orch.set_control(40004, float(valve))

    def trigger_scram(self):
        self._orch.trigger_scram()

    def reset_scram(self):
        self._orch.reset()
        self._step_count = 0

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def is_real(self) -> bool:
        """True if using real orchestrator (not mock)."""
        return True
