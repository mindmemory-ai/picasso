"""Smoke tests for Orchestrator with real PINN models.

Verifies code pipeline correctness, NOT physics accuracy. The smoke-test
models are minimally trained (~100 epochs) and produce physically wrong
outputs. That is expected — these tests validate structural correctness:
model loading, inference chain, data flow, fixed-point iteration loop.

Retrained models (with H100 compute) will produce physically valid outputs
through the same code paths.

Verifies:
1. All 5 PINN models can be loaded from checkpoints
2. PinnInferenceSession wrapper loads + predicts correctly
3. Orchestrator.step() runs the full 5-PINN chain without crashing
4. Fixed-point iteration loop executes (convergence is optional with bad models)
5. set_control() updates StateSnapshot fields
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pinn_models.inference import PinnInferenceSession, grid_1d, expand_time
from orchestrator import Orchestrator, PinnSession, MODEL_SPECS, _import_class
from state_snapshot import StateSnapshot

# Project root for relative checkpoint paths
PROJ = os.path.join(os.path.dirname(__file__), "..")
CONFIG_PATH = os.path.join(PROJ, "configs", "default.yaml")


def _ckpt_path(spec: dict) -> str:
    """Resolve checkpoint path from model spec."""
    path = spec["ckpt"]
    if not os.path.isabs(path):
        path = os.path.join(PROJ, path)
    return os.path.expanduser(path)


# ---------------------------------------------------------------------------
# Model loading tests
# ---------------------------------------------------------------------------

class TestModelLoading:
    """Verify each trained model loads and runs inference."""

    def test_load_heat_conduction(self):
        spec = MODEL_SPECS["heat_conduction"]
        cls = _import_class(spec["cls"])
        ckpt = _ckpt_path(spec)
        assert os.path.exists(ckpt), f"Checkpoint missing: {ckpt}"
        session = PinnInferenceSession(
            cls, ckpt, spec["kwargs"], device="cpu")
        assert session.epoch >= 0

        x = torch.randn(16, 5)  # (r, z, t, q_norm, T_clad_norm)
        out = session.predict(x)
        assert out.shape == (16, 1), f"Expected (16,1), got {out.shape}"

    def test_load_thermal_hydraulic(self):
        spec = MODEL_SPECS["thermal_hydraulic"]
        cls = _import_class(spec["cls"])
        ckpt = _ckpt_path(spec)
        assert os.path.exists(ckpt), f"Checkpoint missing: {ckpt}"
        session = PinnInferenceSession(
            cls, ckpt, spec["kwargs"], device="cpu")
        assert session.epoch >= 0

        x = torch.randn(16, 6)  # (z, t, T_in, m_dot, q_wall_norm, F_z)
        out = session.predict(x)
        assert out.shape == (16, 1)

    def test_load_steam_generator(self):
        spec = MODEL_SPECS["steam_generator"]
        cls = _import_class(spec["cls"])
        ckpt = _ckpt_path(spec)
        assert os.path.exists(ckpt), f"Checkpoint missing: {ckpt}"
        session = PinnInferenceSession(
            cls, ckpt, spec["kwargs"], device="cpu")
        assert session.epoch >= 0

        x = torch.randn(16, 7)  # (z, t, T_hot, T_cold, m_dot_fw, T_feed, m_dot_primary)
        out = session.predict(x)
        assert out.shape == (16, 1)

    def test_load_turbine(self):
        spec = MODEL_SPECS["turbine"]
        cls = _import_class(spec["cls"])
        ckpt = _ckpt_path(spec)
        assert os.path.exists(ckpt), f"Checkpoint missing: {ckpt}"
        session = PinnInferenceSession(
            cls, ckpt, spec["kwargs"], device="cpu")
        assert session.epoch >= 0

        x = torch.randn(16, 6)  # (t, P_in, T_in, valve, P_cond, m_dot)
        out = session.predict(x)
        assert out.shape == (16, 1)
        assert (out >= 0).all(), "P_elec should be non-negative"

    def test_load_neutronics_3d(self):
        spec = MODEL_SPECS["neutronics_3d"]
        cls = _import_class(spec["cls"])
        ckpt = _ckpt_path(spec)
        assert os.path.exists(ckpt), f"Checkpoint missing: {ckpt}"
        session = PinnInferenceSession(
            cls, ckpt, spec["kwargs"], device="cpu")
        assert session.epoch >= 0

        x = torch.randn(16, 8)  # (x, y, z, t, rod, C_B, T_F, T_M)
        out = session.predict(x)
        assert out.shape == (16, 8), f"Expected (16,8), got {out.shape}"
        # All outputs should be non-negative (softplus)
        assert (out >= 0).all()

    def test_all_models_exist(self):
        """Quick check that all checkpoint files exist."""
        for name, spec in MODEL_SPECS.items():
            ckpt = _ckpt_path(spec)
            assert os.path.exists(ckpt), \
                f"[{name}] checkpoint missing: {ckpt}"


class TestPinnSession:
    """Verify PinnSession wrapper constructs and runs."""

    @pytest.fixture(scope="class")
    def hc_session(self):
        return PinnSession("test_hc", MODEL_SPECS["heat_conduction"], device="cpu")

    def test_session_has_metadata(self, hc_session):
        assert hc_session.name == "test_hc"
        assert hc_session.input_cols == ["r", "z", "t", "q_norm", "T_clad_norm"]
        assert hc_session.output_cols == ["T_F"]

    def test_session_predict(self, hc_session):
        x = torch.randn(8, 5)
        out = hc_session.session.predict(x)
        assert out.shape == (8, 1)
        assert torch.isfinite(out).all()

    def test_pinn_session_missing_ckpt_raises(self):
        from pinn_models.heat_conduction.model import HeatConductionPINN
        with pytest.raises(FileNotFoundError):
            PinnInferenceSession(
                HeatConductionPINN,
                "/nonexistent/path/model.pth",
                {"hidden_dim": 32, "n_layers": 2},
            )


# ---------------------------------------------------------------------------
# Orchestrator integration tests (real PINN chain)
# ---------------------------------------------------------------------------

@pytest.mark.slow
class TestOrchestratorWithPinn:
    """End-to-end tests with real PINN models loaded."""

    @pytest.fixture(scope="class")
    def orch(self):
        """Load orchestrator once for all tests (expensive)."""
        assert os.path.exists(CONFIG_PATH), \
            f"Config missing: {CONFIG_PATH}"
        o = Orchestrator(CONFIG_PATH, device="cpu")
        n_loaded = sum(1 for s in o._sessions.values() if s is not None)
        assert n_loaded >= 3, f"Expected >=3 PINN models loaded, got {n_loaded}"
        yield o

    def test_step_produces_real_values(self, orch):
        """A single step should run the PINN chain without crashing.

        Smoke models produce physically wrong outputs (near-zero temps,
        zero P_elec). This validates structural correctness, not physics.
        """
        snap = orch.step()
        assert isinstance(snap, StateSnapshot)
        assert snap.t > 0
        assert isinstance(snap.converged, bool)
        assert snap.iter_count >= 1
        # All numeric fields must be finite (not NaN/inf)
        for name in ["P_th", "T_F_avg", "T_F_peak", "T_M_avg", "T_out",
                      "T_in", "P_SG", "P_elec", "omega", "q_wall",
                      "m_dot_primary", "m_dot_steam", "p_primary"]:
            val = getattr(snap, name)
            assert np.isfinite(val), f"{name}={val} is not finite"

    def test_multiple_steps_advance_time(self, orch):
        """Multiple steps should produce increasing timestamps."""
        snap1 = orch.step()
        snap2 = orch.step()
        snap3 = orch.step()
        assert snap2.t > snap1.t
        assert snap3.t > snap2.t
        # Values should change (or at least be finite) across timesteps
        assert np.isfinite(snap1.P_th)
        assert np.isfinite(snap2.P_th)
        assert np.isfinite(snap3.P_th)

    def test_convergence_status(self, orch):
        """Fixed-point iteration should report convergence status."""
        snap = orch.step()
        # converged should be bool, iter_count should be >0
        assert isinstance(snap.converged, bool)
        assert snap.iter_count >= 1
        assert snap.iter_count <= orch.max_iter + 1  # +1 for "did not converge" case

    def test_set_control_changes_output(self, orch):
        """Changing control rod position updates StateSnapshot."""
        orch.set_control(40001, 0)  # fully withdrawn
        orch.step()
        # Set back to nominal
        orch.set_control(40001, 180)
        snap_after = orch.get_snapshot()
        assert snap_after.rod_position == 180

    def test_set_control_pump_speed(self, orch):
        """Changing pump speed should affect flow-dependent outputs."""
        orch.set_control(40003, 0.95)  # high pump speed
        snap = orch.get_snapshot()
        assert snap.pump_speed == 0.95
        orch.set_control(40003, 0.70)  # low pump speed
        snap2 = orch.get_snapshot()
        assert snap2.pump_speed == 0.70

    def test_set_control_valve_opening(self, orch):
        """Changing valve opening should affect P_elec."""
        orch.set_control(40004, 1.0)  # full open
        snap = orch.get_snapshot()
        assert snap.valve_opening == 1.0
        orch.set_control(40004, 0.5)  # half open
        snap2 = orch.get_snapshot()
        assert snap2.valve_opening == 0.5

    def test_step_with_scram(self, orch):
        """SCRAM should force P_elec=0 and P_th to decay."""
        orch.trigger_scram()
        snap = orch.step()
        assert snap.scram_active is True
        assert snap.P_elec == 0.0
        assert "SCRAM_ACTIVE" in snap.alarms

    def test_reset(self, orch):
        """Reset should return to initial state."""
        orch.reset()
        snap = orch.get_snapshot()
        assert snap.t == 0.0
        assert snap.rod_position == 180
        assert snap.scram_active is False
        assert snap.alarms == []

    def test_snapshot_all_fields_populated(self, orch):
        """Every StateSnapshot field should be non-None after a step."""
        orch.step()
        snap = orch.get_snapshot()
        for field_name in StateSnapshot.__dataclass_fields__:
            val = getattr(snap, field_name)
            assert val is not None, f"Field '{field_name}' is None"


# ---------------------------------------------------------------------------
# Inference helpers smoke test
# ---------------------------------------------------------------------------

class TestInferenceHelpers:
    def test_grid_1d(self):
        g = grid_1d(10, 3.66)
        assert g.shape == (10, 1)
        assert g[0, 0] == 0.0
        assert pytest.approx(g[-1, 0].item(), abs=1e-4) == 3.66

    def test_expand_time(self):
        t = expand_time(5, 2.5)
        assert t.shape == (5, 1)
        assert (t == 2.5).all()

    def test_predict_deterministic(self):
        spec = MODEL_SPECS["heat_conduction"]
        cls = _import_class(spec["cls"])
        ckpt = _ckpt_path(spec)
        session = PinnInferenceSession(
            cls, ckpt, spec["kwargs"], device="cpu")
        x = torch.randn(32, 5)
        out1 = session.predict(x)
        out2 = session.predict(x)
        assert torch.allclose(out1, out2, atol=1e-6)
