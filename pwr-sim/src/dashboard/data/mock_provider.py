"""Mock StateSnapshot provider for dashboard development.

Replace with OrchestratorProvider when PINN models are ready.
Set PWR_USE_REAL=1 to switch.
"""
import sys
import os
import math
import random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from state_snapshot import StateSnapshot


class MockProvider:
    """Generates plausible mock StateSnapshot values around a steady-state
    operating point with small random walk perturbations.

    Uses step_count * dt for simulation time, not wall clock, so outputs
    are deterministic given a fixed seed.
    """

    def __init__(self, seed: int = 42, dt: float = 0.1):
        self._rng = random.Random(seed)
        self._dt = dt
        self._base = StateSnapshot()
        self._step_count = 0

    def get_snapshot(self) -> StateSnapshot:
        """Return current mock state with small random perturbations."""
        self._step_count += 1
        t = self._step_count * self._dt

        snap = StateSnapshot()
        snap.t = t
        snap.converged = True
        snap.iter_count = 1

        # ~1% random walk around nominal values
        noise = lambda scale: self._rng.gauss(0, scale)
        snap.P_th = self._base.P_th + noise(15) + 10 * math.sin(self._step_count * 0.05)
        snap.T_F_avg = self._base.T_F_avg + noise(3)
        snap.T_F_peak = self._base.T_F_peak + noise(5)
        snap.T_M_avg = self._base.T_M_avg + noise(1.5)
        snap.T_out = self._base.T_out + noise(1.5)
        snap.P_SG = self._base.P_SG + noise(0.05)
        snap.m_dot_steam = self._base.m_dot_steam + noise(10)
        snap.P_elec = self._base.P_elec + noise(8)

        # Pass through control inputs
        snap.rod_position = self._base.rod_position
        snap.boron_ppm = self._base.boron_ppm
        snap.pump_speed = self._base.pump_speed
        snap.feedwater_flow = self._base.feedwater_flow
        snap.power_setpoint = self._base.power_setpoint
        snap.valve_opening = self._base.valve_opening
        snap.scram_active = self._base.scram_active

        return snap

    def apply_control(self, rod=None, boron=None, pump=None,
                      feedwater=None, power_sp=None, valve=None):
        """Update control setpoints (simulates writing to Modbus registers)."""
        if rod is not None:
            self._base.rod_position = max(0, min(228, int(rod)))
        if boron is not None:
            self._base.boron_ppm = max(0, min(2500, float(boron)))
        if pump is not None:
            self._base.pump_speed = max(0, min(1.0, float(pump)))
        if feedwater is not None:
            self._base.feedwater_flow = max(0, min(2500, float(feedwater)))
        if power_sp is not None:
            self._base.power_setpoint = max(0, min(100, float(power_sp)))
        if valve is not None:
            self._base.valve_opening = max(0, min(1.0, float(valve)))

    def trigger_scram(self):
        """Activate SCRAM."""
        self._base.scram_active = True
        self._base.rod_position = 0

    def reset_scram(self):
        """Reset SCRAM and restore normal control positions."""
        self._base.scram_active = False
        self._base.rod_position = 180

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def is_real(self) -> bool:
        return False
