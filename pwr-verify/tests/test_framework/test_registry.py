"""
Test ModelRegistry — registration, listing, factory creation.
"""
import os
import sys
import pytest

sys.path.insert(0, '/mnt/d/workspace/picasso/src')
from pinn_framework.registry import ModelRegistry, register_model


class TestModelRegistry:
    """Test model registration and discovery."""

    def test_all_three_models_registered(self):
        """All five PINN models should be auto-registered."""
        models = ModelRegistry.list_models()
        names = {m['name'] for m in models}
        assert 'coolant_pinn' in names
        assert 'axial_power_pinn' in names
        assert 'fuel_radial_pinn' in names
        assert 'loop_coolant_pinn' in names
        assert 'sg_utube_pinn' in names
        assert len(models) == 5

    def test_list_models_has_required_keys(self):
        """Each model entry must have required metadata keys."""
        models = ModelRegistry.list_models()
        for m in models:
            assert 'name' in m
            assert 'description' in m
            assert 'model_cls' in m
            assert 'has_trainer' in m
            assert m['has_trainer'] is True

    def test_create_coolant_model(self):
        """Factory creates CoolantPINN model and trainer."""
        model, trainer, config = ModelRegistry.create('coolant_pinn')
        from pinn_framework.base_model import BasePINN
        from pinn_framework.base_trainer import BaseTrainer

        assert isinstance(model, BasePINN)
        assert isinstance(trainer, BaseTrainer)
        assert config.model.name == 'coolant_pinn'
        assert model.get_num_params() > 0

    def test_create_axial_power_model(self):
        """Factory creates AxialPowerPINN model."""
        model, trainer, config = ModelRegistry.create('axial_power_pinn')
        assert model.get_num_params() > 0
        assert config.model.name == 'axial_power_pinn'

    def test_create_fuel_radial_model(self):
        """Factory creates FuelRadialPINN model."""
        model, trainer, config = ModelRegistry.create('fuel_radial_pinn')
        assert model.get_num_params() > 0
        assert config.model.name == 'fuel_radial_pinn'

    def test_create_unknown_model_raises(self):
        """Creating an unregistered model should raise KeyError."""
        with pytest.raises((KeyError, FileNotFoundError)):
            ModelRegistry.create('nonexistent_model')

    def test_get_model_class(self):
        """get_model_class returns correct class."""
        cls = ModelRegistry.get_model_class('coolant_pinn')
        from pinn_framework.models.coolant.model import CoolantPINN
        assert cls is CoolantPINN

    def test_checkpoint_path_resolved(self):
        """Each model's checkpoint save_dir is resolved to absolute path."""
        for name in ['coolant_pinn', 'axial_power_pinn', 'fuel_radial_pinn']:
            _, _, config = ModelRegistry.create(name)
            save_dir = config.checkpoint.save_dir
            assert os.path.isabs(save_dir), f"{name} save_dir should be absolute"
            assert 'checkpoints' in save_dir


class TestManualRegistration:
    """Test the register_model decorator directly."""

    def test_manual_register(self):
        import torch.nn as nn
        from pinn_framework.base_model import BasePINN

        class DummyModel(BasePINN):
            def forward(self, *args, **kwargs):
                pass
            def get_input_spec(self):
                return {}
            def get_output_spec(self):
                return {}

        @register_model("test_dummy")
        def _reg():
            return {
                'model_cls': DummyModel,
                'trainer_cls': None,
                'description': 'dummy',
            }

        cls = ModelRegistry.get_model_class('test_dummy')
        assert cls is DummyModel

        # Clean up
        del ModelRegistry._entries['test_dummy']
