"""AttackInjector — tampers with orchestrator registers to simulate cyberattacks.

Wraps an Orchestrator and applies tamper functions (freeze, offset, ramp,
noise, replay, override) to control registers (40001-40006) or monitor
registers (30001-30012).

Works at the orchestrator API level — same layer as the dashboard — so
the full attack→simulation→visualization loop is in-process.
"""
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from attack.tamper import Freeze, Offset, Ramp, Noise, Replay, Override

logger = logging.getLogger(__name__)


@dataclass
class ActiveTamper:
    """A tamper actively applied to a register."""
    register: int      # Modbus register address
    tamper: object     # Freeze/Offset/Ramp/Noise/Replay/Override instance
    t_start: float     # simulation time when tamper was activated
    label: str = ""    # human-readable description


class AttackInjector:
    """Manages active tampers and applies them during orchestrator stepping.

    Usage:
        orch = Orchestrator("configs/default.yaml")
        inj = AttackInjector(orch)
        inj.freeze(40001)              # freeze rod position at current value
        orch.step()                    # tamper takes effect
        snap = orch.get_snapshot()     # see the consequences

        # Or run a full scenario:
        results = inj.run_scenario("configs/attacks/rod_ramp.yaml")
    """

    def __init__(self, orchestrator):
        self._orch = orchestrator
        self._active: Dict[int, ActiveTamper] = {}   # register → tamper
        self._history: List[dict] = []                # [(t, action, ...)]
        self._t = 0.0

    # ------------------------------------------------------------------
    # Tamper API
    # ------------------------------------------------------------------

    def freeze(self, register: int, value: Optional[float] = None) -> str:
        """Freeze a register at its current (or specified) value.

        Args:
            register: Modbus register (40001-40006 for control, 30001+ for monitor)
            value: If None, freezes at the current snapshot value.

        Returns a label string for logging.
        """
        if value is None:
            value = self._read_register(register)
        self._active[register] = ActiveTamper(
            register=register, tamper=Freeze(value),
            t_start=self._t, label=f"freeze({register})={value:.2f}")
        self._log(f"FREEZE register {register} at {value:.2f}")
        return f"freeze({register})"

    def offset(self, register: int, bias: float) -> str:
        """Add a fixed bias to a register's value."""
        self._active[register] = ActiveTamper(
            register=register, tamper=Offset(bias),
            t_start=self._t, label=f"offset({register}, bias={bias:.2f})")
        self._log(f"OFFSET register {register} by {bias:+.2f}")
        return f"offset({register})"

    def ramp(self, register: int, rate: float) -> str:
        """Linearly ramp a register value (units/sec)."""
        self._active[register] = ActiveTamper(
            register=register, tamper=Ramp(rate, t_start=self._t),
            t_start=self._t, label=f"ramp({register}, rate={rate:.2f}/s)")
        self._log(f"RAMP register {register} at {rate:.2f}/s")
        return f"ramp({register})"

    def noise(self, register: int, std: float, seed: int = 42) -> str:
        """Add Gaussian noise to a register."""
        self._active[register] = ActiveTamper(
            register=register, tamper=Noise(std, seed),
            t_start=self._t, label=f"noise({register}, σ={std:.2f})")
        self._log(f"NOISE register {register} σ={std:.2f}")
        return f"noise({register})"

    def override(self, register: int, value: float) -> str:
        """Completely override a register value."""
        self._active[register] = ActiveTamper(
            register=register, tamper=Override(value),
            t_start=self._t, label=f"override({register})={value:.2f}")
        self._log(f"OVERRIDE register {register} → {value:.2f}")
        return f"override({register})"

    def replay(self, register: int, sequence: List[Tuple[float, float]]) -> str:
        """Replay a pre-recorded (time, value) sequence."""
        self._active[register] = ActiveTamper(
            register=register, tamper=Replay(sequence),
            t_start=self._t, label=f"replay({register}, n={len(sequence)})")
        self._log(f"REPLAY register {register} ({len(sequence)} points)")
        return f"replay({register})"

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------

    def clear(self, register: Optional[int] = None) -> int:
        """Remove active tampers. If register is None, clear all.

        Returns the number of tampers removed.
        """
        if register is None:
            n = len(self._active)
            self._active.clear()
            self._log(f"CLEAR all ({n} tampers)")
            return n
        if register in self._active:
            del self._active[register]
            self._log(f"CLEAR register {register}")
            return 1
        return 0

    def list_active(self) -> List[dict]:
        """Return list of active tampers for inspection."""
        return [{
            "register": at.register,
            "label": at.label,
            "t_start": at.t_start,
            "type": type(at.tamper).__name__,
        } for at in self._active.values()]

    @property
    def active_count(self) -> int:
        return len(self._active)

    # ------------------------------------------------------------------
    # Stepping
    # ------------------------------------------------------------------

    def step(self) -> dict:
        """Step the orchestrator, applying all active tampers.

        Control registers: tamper applied BEFORE orchestrator.step() so
        downstream physics sees it, then re-applied AFTER so the tampered
        value is the final word (survives SCRAM, feedback, etc.).
        Monitor registers: tamper applied AFTER only (record only).
        """
        self._t += self._orch.dt

        # Apply control-register tampers before step
        for reg, at in list(self._active.items()):
            if reg >= 40000 and reg < 50000:
                current = self._read_register(reg)
                tampered = at.tamper.apply(self._t, current)
                self._orch.set_control(reg, tampered)

        # Step the simulation
        snap = self._orch.step()

        # Re-apply control tampers post-step so frozen/overridden values
        # survive any internal resets (e.g. SCRAM zeroing rod position)
        for reg, at in list(self._active.items()):
            if reg >= 40000 and reg < 50000:
                current = self._read_register(reg)
                tampered = at.tamper.apply(self._t, current)
                self._orch.set_control(reg, tampered)

        # Apply monitor-register tampers (record only — can't change physics)
        monitor_overrides = {}
        for reg, at in list(self._active.items()):
            if reg >= 30000 and reg < 40000:
                current = self._read_register(reg)
                monitor_overrides[reg] = at.tamper.apply(self._t, current)

        return {
            "t": self._t,
            "snapshot": snap.to_dict(),
            "monitor_overrides": monitor_overrides,
            "active_tampers": self.list_active(),
        }

    # ------------------------------------------------------------------
    # Scenario runner
    # ------------------------------------------------------------------

    def run(self, steps: int, log_interval: int = 0) -> List[dict]:
        """Run N steps, returning a list of per-step results."""
        results = []
        for i in range(steps):
            result = self.step()
            if log_interval and i % log_interval == 0:
                snap = self._orch.get_snapshot()
                self._log(f"t={self._t:.1f}s P_th={snap.P_th:.0f}MW "
                          f"P_elec={snap.P_elec:.0f}MWe "
                          f"T_F={snap.T_F_avg:.0f}K tampers={self.active_count}")
            results.append(result)
        return results

    # ------------------------------------------------------------------
    # Scenario YAML runner
    # ------------------------------------------------------------------

    def run_scenario(self, scenario_path: str) -> List[dict]:
        """Parse and execute a YAML attack scenario file.

        Returns list of per-step result dicts.
        """
        from attack.scenario import ScenarioRunner
        runner = ScenarioRunner(self)
        return runner.run(scenario_path)

    # ------------------------------------------------------------------
    # Snapshot access (for convenience)
    # ------------------------------------------------------------------

    @property
    def snapshot(self):
        return self._orch.get_snapshot()

    def trigger_scram(self):
        self._orch.trigger_scram()
        self._log("SCRAM triggered")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _read_register(self, register: int) -> float:
        """Read a register's current physical value."""
        snap = self._orch.get_snapshot()
        if register >= 40000 and register < 50000:
            # Control register — read from current snapshot
            field_map = {
                40001: "rod_position",
                40002: "boron_ppm",
                40003: "pump_speed",
                40004: "valve_opening",
                40005: "feedwater_flow",
                40006: "power_setpoint",
            }
            name = field_map.get(register)
            if name:
                return getattr(snap, name, 0.0)
        elif register >= 30000 and register < 40000:
            # Monitor register — read from snapshot
            field_map = {
                30001: "P_th",
                30002: "T_F_avg",
                30003: "T_M_avg",
                30004: "T_out",
                30005: "P_SG",
                30006: "P_elec",
                30007: "m_dot_steam",
                30008: "m_dot_primary",
                30009: "p_primary",
                30010: "alpha_sg",
                30011: "omega",
                30012: "k_eff",
            }
            name = field_map.get(register)
            if name:
                return getattr(snap, name, 0.0)
        return 0.0

    def _log(self, msg: str):
        self._history.append({"t": self._t, "action": msg})
        logger.info("[AttackInjector t=%.1f] %s", self._t, msg)
