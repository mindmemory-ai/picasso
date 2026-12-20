"""Tests for configuration loading and validation."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import yaml
import tempfile
from pinn_models.config import (
    load_config, PinnConfig, ModelConfig, TrainingConfig, CheckpointConfig
)


def _make_pinn_config() -> str:
    cfg = {
        'model': {
            'name': 'test_pinn',
            'description': 'Test config',
            'pde_name': 'test_pde',
            'domain': 'test_domain',
            'stage': '堆芯',
        },
        'training': {
            'n_epochs': 100,
            'batch_size': 500,
            'lr': 1e-3,
            'hidden_dim': 64,
            'n_layers': 4,
            'device': 'cpu',
        },
        'checkpoint': {
            'save_dir': '/tmp/test_ckpt',
            'best_metric': 'val_loss',
            'best_mode': 'min',
            'periodic_interval': 50,
            'keep_last_n': 2,
        },
    }
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(cfg, f)
        return f.name


def test_load_config():
    path = _make_pinn_config()
    cfg = load_config(path)
    assert isinstance(cfg, PinnConfig)
    assert cfg.model.name == 'test_pinn'
    assert cfg.training.n_epochs == 100
    assert cfg.checkpoint.best_metric == 'val_loss'
    os.unlink(path)


def test_load_config_missing_model_raises():
    cfg = {'training': {}, 'checkpoint': {}}
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(cfg, f)
        path = f.name
    try:
        load_config(path)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    os.unlink(path)


def test_load_config_file_not_found():
    try:
        load_config('/tmp/nonexistent_config_12345.yaml')
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        pass


def test_config_to_dict():
    path = _make_pinn_config()
    cfg = load_config(path)
    d = cfg.to_dict()
    assert 'model' in d
    assert 'training' in d
    assert 'checkpoint' in d
    assert d['model']['name'] == 'test_pinn'
    os.unlink(path)


def test_default_config():
    """Default YAML config should be loadable."""
    import os as _os
    default_path = _os.path.join(
        _os.path.dirname(__file__), '..', 'configs', 'default.yaml')
    if _os.path.exists(default_path):
        with open(default_path, 'r') as f:
            cfg = yaml.safe_load(f)
        assert 'simulation' in cfg
        assert 'geometry' in cfg
        assert 'initial_conditions' in cfg
