"""Attack scenario parser and runner.

Scenarios are YAML files defining a timeline of attack actions.
Each action specifies:
  - time: when to apply (seconds from scenario start)
  - action: freeze / offset / ramp / noise / override / replay / scram / set_control
  - register: Modbus register address
  - params: action-specific parameters

Example YAML:
    name: "控制棒异常提升"
    description: "攻击者缓慢提升控制棒，引发功率异常上升"
    duration: 60.0
    initial:
      40001: 180     # rod at nominal
      40002: 1200    # boron nominal
    steps:
      - time: 5.0
        action: ramp
        register: 40001
        rate: 10.0      # steps per second
      - time: 20.0
        action: freeze
        register: 40001
"""
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)


class ScenarioRunner:
    """Parse and execute a YAML attack scenario."""

    def __init__(self, injector):
        self._inj = injector
        self._pending: List[dict] = []    # sorted by time
        self._next_idx: int = 0
        self._results: List[dict] = []

    def run(self, path: str) -> List[dict]:
        """Execute a scenario file. Returns per-step results."""
        scenario = yaml.safe_load(open(path))
        name = scenario.get("name", Path(path).stem)
        desc = scenario.get("description", "")
        duration = float(scenario.get("duration", 30.0))
        log_interval = int(scenario.get("log_interval", 5))

        logger.info("=== Scenario: %s ===", name)
        logger.info("Description: %s", desc)
        logger.info("Duration: %.0f s", duration)

        # Apply initial conditions
        initial = scenario.get("initial", {})
        for reg_str, val in initial.items():
            reg = int(reg_str)
            self._inj.override(reg, float(val))

        # Parse timeline
        self._pending = []
        for step in scenario.get("steps", []):
            self._pending.append({
                "time": float(step["time"]),
                "action": step["action"],
                "register": int(step.get("register", 0)),
                "params": {k: v for k, v in step.items()
                           if k not in ("time", "action", "register")},
            })
        self._pending.sort(key=lambda s: s["time"])
        self._next_idx = 0

        # Run the timeline
        dt = self._inj._orch.dt
        total_steps = int(duration / dt)
        self._results = []

        for i in range(total_steps):
            t_now = i * dt

            # Apply any pending actions at or before this time
            while (self._next_idx < len(self._pending)
                   and self._pending[self._next_idx]["time"] <= t_now):
                self._apply_action(self._pending[self._next_idx])
                self._next_idx += 1

            result = self._inj.step()
            self._results.append(result)

            if log_interval and i % log_interval == 0:
                snap = self._inj.snapshot
                logger.info(
                    "t=%.1f P_th=%.0fMW P_elec=%.0fMWe T_F=%.0fK "
                    "tampers=%d", t_now, snap.P_th, snap.P_elec,
                    snap.T_F_avg, self._inj.active_count)

        # Clear all tampers at end
        self._inj.clear()
        logger.info("Scenario '%s' complete: %d steps", name, len(self._results))
        return self._results

    def _apply_action(self, step: dict):
        """Execute a single action from the timeline."""
        action = step["action"]
        reg = step["register"]
        params = step["params"]
        t = step["time"]

        if action == "freeze":
            val = params.get("value")
            self._inj.freeze(reg, val)
        elif action == "offset":
            self._inj.offset(reg, float(params.get("bias", 0)))
        elif action == "ramp":
            self._inj.ramp(reg, float(params.get("rate", 1.0)))
        elif action == "noise":
            self._inj.noise(reg, float(params.get("std", 0.1)),
                            int(params.get("seed", 42)))
        elif action == "override":
            self._inj.override(reg, float(params.get("value", 0)))
        elif action == "replay":
            seq = params.get("sequence", [])
            self._inj.replay(reg, [(float(p[0]), float(p[1])) for p in seq])
        elif action == "scram":
            self._inj.trigger_scram()
        elif action == "set_control":
            self._inj.override(reg, float(params.get("value", 0)))
        elif action == "clear":
            self._inj.clear(reg if reg else None)
        else:
            logger.warning("Unknown action: %s", action)

        logger.info("t=%.1f: %s register=%d", t, action, reg)
