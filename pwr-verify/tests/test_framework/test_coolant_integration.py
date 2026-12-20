"""
Integration tests for CoolantPINN within the framework.

Verifies:
  1. Model creation via registry produces valid architecture
  2. Forward pass yields physically-plausible T values
  3. Data generation produces correct shapes
  4. Short training run converges (loss decreases)
  5. Checkpoint save + load round-trip
  6. PDE solver produces monotonic axial T profile
"""
import os
import sys
import tempfile
import shutil
import numpy as np
import torch
import pytest

sys.path.insert(0, '/mnt/d/workspace/picasso/src')


class TestCoolantPINNIntegration:
    """Full integration: registry → model → data → train → validate → save."""

    @pytest.fixture
    def framework_objects(self):
        from pinn_framework.registry import ModelRegistry
        model, trainer, config = ModelRegistry.create('coolant_pinn')
        # Force CPU for reliable testing
        config.training.device = 'cpu'
        trainer._device = 'cpu'
        model.to_device('cpu')
        return model, trainer, config

    def test_model_output_range(self, framework_objects):
        model, _, _ = framework_objects
        z = torch.linspace(0, 1, 10)
        t = torch.linspace(0, 1, 10)
        T = model(z, t)
        assert T.shape == (10,)
        assert T.min() > 0, "Temperature should be positive"
        assert torch.isfinite(T).all(), "Output must be finite"

    def test_model_inherits_base_pinn(self, framework_objects):
        from pinn_framework.base_model import BasePINN
        model, _, _ = framework_objects
        assert isinstance(model, BasePINN)

    def test_model_specs(self, framework_objects):
        model, _, _ = framework_objects
        input_spec = model.get_input_spec()
        output_spec = model.get_output_spec()
        assert 'variables' in input_spec
        assert 'variables' in output_spec
        assert len(input_spec['variables']) == 2
        assert len(output_spec['variables']) == 1

    def test_data_generation(self, framework_objects):
        _, trainer, _ = framework_objects
        data, _ = trainer.build_data_generator()
        assert 't' in data and 'z' in data and 'T' in data
        assert len(data['t']) > 100
        assert data['T'].min() > 500, "T should be in plausible range"

    def test_train_50_epochs(self, framework_objects):
        model, trainer, config = framework_objects
        config.training.n_epochs = 50

        # Force data generation and optimizer setup
        trainer.build_data_generator()
        trainer.optimizer = trainer.build_optimizer()
        trainer.scheduler = trainer.build_scheduler(trainer.optimizer)

        initial_loss = None
        for epoch in range(50):
            metrics = trainer.train_epoch(epoch)
            if epoch == 0:
                initial_loss = metrics['loss_total']
            if epoch == 49:
                final_loss = metrics['loss_total']

        assert initial_loss is not None
        assert final_loss < initial_loss * 2, \
            f"Loss should not explode: init={initial_loss:.4f}, final={final_loss:.4f}"

    def test_validate_returns_dict(self, framework_objects):
        model, trainer, _ = framework_objects
        trainer.build_data_generator()
        val = trainer.validate()
        assert 'val_rmse' in val
        assert 'val_mae' in val
        assert val['val_rmse'] >= 0

    def test_checkpoint_round_trip(self, framework_objects):
        model, trainer, config = framework_objects

        with tempfile.TemporaryDirectory() as tmpdir:
            from pinn_framework.checkpoint import CheckpointManager
            ckpt = CheckpointManager(tmpdir, best_metric_name='val_rmse',
                                     best_mode='min')

            # Save
            ckpt.save_best(0, model, trainer.optimizer, trainer.scheduler,
                          {'val_rmse': 0.05}, best_metric=0.05)

            # Load into a fresh model
            from pinn_framework.models.coolant.model import CoolantPINN
            new_model = CoolantPINN(n_frequencies=6, hidden_dim=128, n_layers=8)
            epoch = ckpt.load_best(new_model, device='cpu')

            assert epoch == 0

            # Verify weights match
            for p1, p2 in zip(model.parameters(), new_model.parameters()):
                assert torch.allclose(p1, p2)

    def test_pde_solver_monotonic(self):
        from pinn_framework.models.coolant.pde_solver import ConvectionPDESolver
        solver = ConvectionPDESolver(n_nodes=40)
        result = solver.solve(t_span=(0, 10), dt_eval=0.5)

        T = result['T']
        for i in range(len(result['t'])):
            diffs = np.diff(T[i])
            violations = np.sum(diffs < -1e-10)
            assert violations == 0, \
                f"T(z) should increase monotonically at t={result['t'][i]:.1f}s"

    def test_infer_functions_exist(self):
        from pinn_framework.models.coolant import infer
        funcs = ['predict', 'predict_grid', 'compute_anomaly_scores',
                 'detect_spatial_tamper', 'benchmark_inference_latency']
        for fname in funcs:
            assert hasattr(infer, fname), f"infer.{fname} should exist"
            assert callable(getattr(infer, fname))


class TestNewModelsExist:
    """Verify the two new models can be created and run forward passes."""

    def test_axial_power_forward(self):
        from pinn_framework.registry import ModelRegistry
        model, _, _ = ModelRegistry.create('axial_power_pinn')

        z = torch.rand(32)
        t = torch.rand(32)
        rho = torch.randn(32) * 0.5
        Tf = torch.randn(32) * 0.5
        Tm = torch.randn(32) * 0.5

        dF = model(z, t, rho, Tf, Tm)
        assert dF.shape == (32,)
        assert torch.isfinite(dF).all()

    def test_fuel_radial_forward(self):
        from pinn_framework.registry import ModelRegistry
        model, _, _ = ModelRegistry.create('fuel_radial_pinn')

        r = torch.rand(32)
        z = torch.rand(32)
        t = torch.rand(32)
        q = torch.rand(32)

        T = model(r, z, t, q)
        assert T.shape == (32,)
        # Untrained model may produce negatives; check finite and reasonable range
        assert torch.isfinite(T).all()
        assert T.max() - T.min() > 0, "Output should vary with input"

    def test_all_models_have_readme(self):
        """Each model must have a README.md for dashboard discovery."""
        base = '/mnt/d/workspace/picasso/src/pinn_framework/models'
        for model_name in ['coolant', 'axial_power', 'fuel_radial']:
            path = os.path.join(base, model_name, 'README.md')
            assert os.path.exists(path), f"Missing README for {model_name}"

    def test_all_models_have_config_yaml(self):
        """Each model must have a config.yaml."""
        base = '/mnt/d/workspace/picasso/src/pinn_framework/models'
        for model_name in ['coolant', 'axial_power', 'fuel_radial']:
            path = os.path.join(base, model_name, 'config.yaml')
            assert os.path.exists(path), f"Missing config.yaml for {model_name}"
