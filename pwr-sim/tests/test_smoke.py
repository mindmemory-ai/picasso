"""Smoke tests — verify all core modules import and basic functionality works.

Run: pytest tests/test_smoke.py -v
Expected: all pass in < 1s (no GPU needed for Phase 0)
"""
import sys
import os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


def test_import_state_snapshot():
    from state_snapshot import StateSnapshot
    snap = StateSnapshot()
    assert snap.P_th == 3000.0


def test_import_config():
    from pinn_models.config import PinnConfig, load_config
    assert PinnConfig is not None
    assert load_config is not None


def test_import_base_pinn():
    from pinn_models.base_pinn import BasePINN
    assert BasePINN is not None


def test_import_base_trainer():
    from pinn_models.base_trainer import BaseTrainer
    assert BaseTrainer is not None


def test_import_checkpoint():
    from pinn_models.checkpoint import CheckpointManager
    mgr = CheckpointManager(save_dir='/tmp/test_smoke_ckpt')
    assert mgr.save_dir == '/tmp/test_smoke_ckpt'


def test_import_control_mapper():
    from control_mapper import ControlMapper
    mapper = ControlMapper()
    assert mapper.register_to_physics(40001, 180) == 180.0


def test_import_register_map():
    from bridge.register_map import REGISTER_ZONES, HOLDING_REGISTER_MAP
    assert len(REGISTER_ZONES) == 4
    assert 40001 in HOLDING_REGISTER_MAP


def test_import_orchestrator():
    from orchestrator import Orchestrator
    assert Orchestrator is not None


def test_import_iapws():
    from utils.iapws_wrapper import IAPWSWrapper
    try:
        wrapper = IAPWSWrapper()
        assert wrapper is not None
    except ImportError:
        pass  # iapws not installed is OK for smoke test


def test_mock_forward():
    """Full orchestration: config → orchestrator → step → snapshot."""
    import yaml
    import tempfile
    from orchestrator import Orchestrator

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
        path = f.name

    orch = Orchestrator(path)
    snap = orch.step()
    assert np.isfinite(snap.P_th)
    assert np.isfinite(snap.P_elec)
    assert isinstance(snap.converged, bool)
    os.unlink(path)


def test_config_default_yaml():
    """configs/default.yaml should be parseable."""
    import yaml
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'default.yaml')
    assert os.path.exists(config_path), f"configs/default.yaml not found at {config_path}"
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    assert 'simulation' in cfg
    assert 'initial_conditions' in cfg
    assert 'modbus' in cfg
    assert 'output' in cfg
