"""Tests for Orchestrator — see api-spec.md §二."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import yaml
import tempfile
import numpy as np
from orchestrator import Orchestrator
from state_snapshot import StateSnapshot


def _make_config() -> str:
    """Create a minimal temporary config file for testing."""
    cfg = {
        'simulation': {'dt': 0.1, 'max_time': 10.0, 'convergence_tol': 1e-4,
                       'abs_tol': 0.5, 'relax': 0.7, 'max_iter': 5},
        'geometry': {'core_nx': 16, 'core_ny': 16, 'core_nz': 10},
        'initial_conditions': {'rod_position': 180, 'boron_ppm': 1200.0,
                               'pump_speed': 0.9, 'valve_opening': 0.85,
                               'feedwater_flow': 1640.0, 'power_setpoint': 100.0},
        'modbus': {'host': '0.0.0.0', 'port': 5020},
    }
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(cfg, f)
        return f.name


def test_init_with_config():
    path = _make_config()
    orch = Orchestrator(path)
    assert orch.dt == 0.1
    snap = orch.get_snapshot()
    assert snap.rod_position == 180
    assert snap.boron_ppm == 1200.0
    os.unlink(path)


def test_step_returns_snapshot():
    path = _make_config()
    orch = Orchestrator(path)
    snap = orch.step()
    assert isinstance(snap, StateSnapshot)
    assert snap.t > 0
    assert isinstance(snap.converged, bool)
    assert np.isfinite(snap.P_th)
    assert np.isfinite(snap.P_elec)
    os.unlink(path)


def test_step_increments_time():
    path = _make_config()
    orch = Orchestrator(path)
    snap1 = orch.step()
    snap2 = orch.step()
    assert snap2.t > snap1.t
    os.unlink(path)


def test_set_control_updates_snapshot():
    path = _make_config()
    orch = Orchestrator(path)
    orch.set_control(40001, 100)
    snap = orch.get_snapshot()
    assert snap.rod_position == 100
    os.unlink(path)


def test_set_control_all_registers():
    path = _make_config()
    orch = Orchestrator(path)
    orch.set_control(40001, 150)
    orch.set_control(40002, 800.0)
    orch.set_control(40003, 0.75)
    orch.set_control(40004, 0.60)
    orch.set_control(40005, 1200.0)
    orch.set_control(40006, 80.0)
    snap = orch.get_snapshot()
    assert snap.rod_position == 150
    assert snap.boron_ppm == 800.0
    assert snap.pump_speed == 0.75
    assert snap.valve_opening == 0.60
    assert snap.feedwater_flow == 1200.0
    assert snap.power_setpoint == 80.0
    os.unlink(path)


def test_start_pause_reset():
    path = _make_config()
    orch = Orchestrator(path)
    assert orch.is_running is False
    orch.start()
    assert orch.is_running is True
    orch.pause()
    assert orch.is_running is False
    orch.reset()
    snap = orch.get_snapshot()
    assert snap.t == 0.0
    assert snap.rod_position == 180  # back to initial
    os.unlink(path)


def test_step_with_scram():
    path = _make_config()
    orch = Orchestrator(path)
    orch.trigger_scram()
    orch.step()
    snap2 = orch.get_snapshot()
    assert snap2.scram_active is True
    assert snap2.rod_position == 0
    assert snap2.P_elec == 0.0
    assert "SCRAM_ACTIVE" in snap2.alarms
    os.unlink(path)


def test_snapshot_fields_not_none():
    path = _make_config()
    orch = Orchestrator(path)
    orch.step()
    snap = orch.get_snapshot()
    assert snap.P_th is not None
    assert snap.T_F_avg is not None
    assert snap.T_M_avg is not None
    assert snap.T_out is not None
    assert snap.P_SG is not None
    assert snap.P_elec is not None
    assert snap.omega is not None
    os.unlink(path)


def test_max_time_property():
    path = _make_config()
    orch = Orchestrator(path)
    assert orch.max_time == 10.0
    os.unlink(path)


def test_modbus_config_property():
    path = _make_config()
    orch = Orchestrator(path)
    cfg = orch.modbus_config
    assert cfg['host'] == '0.0.0.0'
    assert cfg['port'] == 5020
    os.unlink(path)


def test_control_mapper_property():
    path = _make_config()
    orch = Orchestrator(path)
    mapper = orch.control_mapper
    assert mapper.register_to_physics(40001, 100) == 100.0
    os.unlink(path)


def test_trigger_scram_method():
    path = _make_config()
    orch = Orchestrator(path)
    orch.trigger_scram()
    snap = orch.get_snapshot()
    assert snap.scram_active is True
    os.unlink(path)


def test_set_control_clamps_out_of_range():
    path = _make_config()
    orch = Orchestrator(path)
    orch.set_control(40001, 999)   # rod max=228
    snap = orch.get_snapshot()
    assert snap.rod_position == 228
    orch.set_control(40003, -0.5)  # pump min=0
    assert orch.get_snapshot().pump_speed == 0.0
    os.unlink(path)


def test_set_control_unknown_register_ignored():
    path = _make_config()
    orch = Orchestrator(path)
    orch.set_control(49999, 999)  # should not raise
    os.unlink(path)
