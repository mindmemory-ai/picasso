"""Tests for attack injection module.

Verifies tamper functions, AttackInjector operations, and scenario execution.
"""
import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from attack.tamper import Freeze, Offset, Ramp, Noise, Replay, Override


# ---------------------------------------------------------------------------
# Tamper function unit tests
# ---------------------------------------------------------------------------

class TestTamperFunctions:
    def test_freeze_holds_value(self):
        f = Freeze(100.0)
        assert f.apply(0, 50) == 100.0
        assert f.apply(10, 200) == 100.0
        assert f.apply(999, 0) == 100.0

    def test_offset_adds_bias(self):
        o = Offset(5.0)
        assert o.apply(0, 100) == 105.0
        o2 = Offset(-10.0)
        assert o2.apply(0, 100) == 90.0

    def test_ramp_linear(self):
        r = Ramp(rate=10.0, t_start=0.0)
        assert r.apply(0, 100) == 100.0
        assert r.apply(5, 100) == 150.0
        assert r.apply(10, 100) == 200.0

    def test_ramp_with_t_start(self):
        r = Ramp(rate=10.0, t_start=5.0)
        assert r.apply(0, 100) == 100.0
        assert r.apply(5, 100) == 100.0
        assert r.apply(10, 100) == 150.0

    def test_ramp_total_delta(self):
        r = Ramp(rate=10.0, t_start=2.0)
        assert r.total_delta(7.0) == 50.0

    def test_noise_seed_deterministic(self):
        n1 = Noise(std=1.0, seed=42)
        n2 = Noise(std=1.0, seed=42)
        v1 = n1.apply(1.0, 100.0)
        v2 = n2.apply(1.0, 100.0)
        assert v1 == v2  # same seed, same time → same output

    def test_noise_different_time_different_value(self):
        n = Noise(std=10.0, seed=42)
        vals = [n.apply(float(t), 100.0) for t in range(100)]
        # With σ=10, most values should differ (probabilistic)
        unique = len(set(round(v, 6) for v in vals))
        assert unique > 1

    def test_replay_sequence(self):
        r = Replay([(0, 10), (5, 20), (10, 30)])
        assert r.apply(0, 0) == 10
        assert r.apply(3, 0) == 10  # last value at or before t=3
        assert r.apply(5, 0) == 20
        assert r.apply(7, 0) == 20
        assert r.apply(10, 0) == 30
        assert r.apply(100, 0) == 30

    def test_replay_empty(self):
        r = Replay([])
        assert r.apply(0, 99) == 99  # returns current

    def test_override(self):
        o = Override(42.0)
        assert o.apply(0, 0) == 42.0
        assert o.apply(100, 999) == 42.0


# ---------------------------------------------------------------------------
# AttackInjector tests
# ---------------------------------------------------------------------------

@pytest.fixture
def orch():
    """Create an orchestrator for attack testing."""
    proj = os.path.join(os.path.dirname(__file__), "..")
    cfg = os.path.join(proj, "configs", "default.yaml")
    from orchestrator import Orchestrator
    return Orchestrator(cfg, device="cpu")


@pytest.fixture
def injector(orch):
    from attack.injector import AttackInjector
    return AttackInjector(orch)


class TestAttackInjector:
    def test_import(self):
        from attack.injector import AttackInjector
        assert AttackInjector is not None

    def test_freeze_register(self, injector):
        label = injector.freeze(40001, value=100.0)
        assert "freeze" in label
        assert injector.active_count == 1

    def test_offset_register(self, injector):
        injector.offset(40002, bias=-200.0)
        assert injector.active_count == 1

    def test_ramp_register(self, injector):
        injector.ramp(40001, rate=5.0)
        assert injector.active_count == 1

    def test_noise_register(self, injector):
        injector.noise(40006, std=1.0)
        assert injector.active_count == 1

    def test_override_register(self, injector):
        injector.override(40003, 0.95)
        assert injector.active_count == 1

    def test_clear_single(self, injector):
        injector.freeze(40001)
        injector.freeze(40002)
        assert injector.active_count == 2
        n = injector.clear(40001)
        assert n == 1
        assert injector.active_count == 1

    def test_clear_all(self, injector):
        injector.freeze(40001)
        injector.offset(40002, 100)
        injector.ramp(40003, 1.0)
        assert injector.active_count == 3
        n = injector.clear()
        assert n == 3
        assert injector.active_count == 0
        assert injector.list_active() == []

    def test_list_active(self, injector):
        injector.freeze(40001, value=180.0)
        active = injector.list_active()
        assert len(active) == 1
        assert active[0]["register"] == 40001
        assert active[0]["type"] == "Freeze"

    def test_step_runs_without_crashing(self, injector):
        """A single step with no active tampers should work."""
        injector.clear()
        result = injector.step()
        assert "t" in result
        assert "snapshot" in result
        assert result["t"] > 0

    def test_step_with_frozen_control(self, injector):
        """Freezing a control register applies before step."""
        injector.clear()
        # Freeze rod at fully withdrawn
        injector.freeze(40001, value=0.0)
        result = injector.step()
        assert result["active_tampers"][0]["type"] == "Freeze"
        # Rod should be 0 after freeze
        assert injector.snapshot.rod_position == 0.0

    def test_multiple_steps(self, injector):
        injector.clear()
        results = injector.run(5)
        assert len(results) == 5
        for r in results:
            assert r["t"] > 0

    def test_trigger_scram(self, injector):
        injector.trigger_scram()
        assert injector.snapshot.scram_active

    def test_scram_suppress_with_freeze(self, injector):
        """Freeze rod at 180, trigger SCRAM — rod stays frozen."""
        injector.clear()
        injector.freeze(40001, value=180.0)
        injector.trigger_scram()
        injector.step()
        # SCRAM is active but rod position is frozen
        snap = injector.snapshot
        assert snap.scram_active is True
        assert snap.rod_position == 180.0  # Frozen!


# ---------------------------------------------------------------------------
# Scenario runner tests
# ---------------------------------------------------------------------------

class TestScenarioRunner:
    def test_scenario_import(self):
        from attack.scenario import ScenarioRunner
        assert ScenarioRunner is not None

    def test_run_scenario_file(self, injector):
        """Run the rod_ramp scenario and verify it doesn't crash."""
        proj = os.path.join(os.path.dirname(__file__), "..")
        path = os.path.join(proj, "configs", "attacks", "rod_ramp.yaml")
        if not os.path.exists(path):
            pytest.skip("rod_ramp.yaml not found")

        injector.clear()
        results = injector.run_scenario(path)
        assert len(results) > 0
        # All results should have expected keys
        for r in results:
            assert "t" in r
            assert "snapshot" in r
            assert "P_th" in r["snapshot"]

    def test_all_scenarios_exist(self):
        """Verify all 7 attack scenario files exist and are valid YAML."""
        import yaml
        proj = os.path.join(os.path.dirname(__file__), "..")
        attacks_dir = os.path.join(proj, "configs", "attacks")
        assert os.path.isdir(attacks_dir)

        yamls = list(
            f for f in os.listdir(attacks_dir) if f.endswith(".yaml"))
        assert len(yamls) >= 6, f"Expected >=6 scenarios, got {len(yamls)}"

        for yf in yamls:
            path = os.path.join(attacks_dir, yf)
            cfg = yaml.safe_load(open(path))
            assert "name" in cfg, f"{yf}: missing 'name'"
            assert "duration" in cfg, f"{yf}: missing 'duration'"
            assert "steps" in cfg, f"{yf}: missing 'steps'"
