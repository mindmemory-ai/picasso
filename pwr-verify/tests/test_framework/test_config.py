"""
Test PinnConfig YAML loading, validation, and serialization.
"""
import os
import sys
import tempfile
import pytest

sys.path.insert(0, '/mnt/d/workspace/picasso/src')
from pinn_framework.config import (
    PinnConfig, ModelConfig, PhysicsConfig, TrainingConfig, CheckpointConfig,
    load_config, save_config,
)


class TestConfigLoading:
    """YAML config loading and parsing."""

    def test_load_coolant_config(self):
        """Load the real coolant config and verify parsed values."""
        path = '/mnt/d/workspace/picasso/src/pinn_framework/models/coolant/config.yaml'
        config = load_config(path)

        assert config.model.name == 'coolant_pinn'
        assert config.physics.get('H') == 4.0
        assert config.training.hidden_dim == 128
        assert config.training.n_layers == 8
        assert config.checkpoint.best_metric == 'val_rmse'
        assert config.checkpoint.best_mode == 'min'

    def test_load_axial_power_config(self):
        """Load axial power config."""
        path = '/mnt/d/workspace/picasso/src/pinn_framework/models/axial_power/config.yaml'
        config = load_config(path)

        assert config.model.name == 'axial_power_pinn'
        assert config.training.n_layers == 6
        assert config.physics.get('H') == 4.0

    def test_load_fuel_radial_config(self):
        """Load fuel radial config."""
        path = '/mnt/d/workspace/picasso/src/pinn_framework/models/fuel_radial/config.yaml'
        config = load_config(path)

        assert config.model.name == 'fuel_radial_pinn'
        assert float(config.physics.get('R_pellet')) == 0.0041

    def test_missing_section_raises(self):
        """Config must have model, training, checkpoint sections."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("model:\n  name: test\n")
            f.flush()
            with pytest.raises(ValueError):
                load_config(f.name)
        os.unlink(f.name)

    def test_config_round_trip(self):
        """Save config, reload, verify values preserved."""
        path = '/mnt/d/workspace/picasso/src/pinn_framework/models/coolant/config.yaml'
        config = load_config(path)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            save_config(config, f.name)
            f.flush()
            reloaded = load_config(f.name)

        assert reloaded.model.name == config.model.name
        assert reloaded.training.hidden_dim == config.training.hidden_dim
        assert reloaded.checkpoint.periodic_interval == config.checkpoint.periodic_interval
        os.unlink(f.name)


class TestPhysicsConfig:
    """Test PhysicsConfig with float values from YAML."""

    def test_float_conversion(self):
        """Values from YAML should be accessible as float."""
        path = '/mnt/d/workspace/picasso/src/pinn_framework/models/coolant/config.yaml'
        config = load_config(path)

        h = float(config.physics.get('H', 4.0))
        v = float(config.physics.get('v', 3.7))
        assert h == 4.0
        assert v == 3.7
        assert isinstance(h, float)
