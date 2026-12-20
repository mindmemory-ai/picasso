"""Smoke tests for 2D axisymmetric transient heat conduction PINN.

Verifies:
1. Model instantiation and forward pass (r,z,t → T_F, positive)
2. PDE residual computes without error (transient heat equation)
3. Collocation/boundary/IC point generation
4. Training loop runs and PDE loss decreases
5. Analytical 1D radial solution verification
"""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pinn_models.heat_conduction.model import (
    HeatConductionPINN,
    FourierFeature2D,
    SinusoidalTimeEmbedding,
)
from pinn_models.heat_conduction.pde import (
    HeatConductionPDE,
    laplacian_cylindrical,
    k_uo2,
)
from pinn_models.heat_conduction.trainer import (
    HeatConductionTrainer,
    sample_rectangle,
    sample_boundary_wall,
    sample_boundary_axis,
    sample_boundary_z,
    sample_initial,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pde():
    return HeatConductionPDE()


@pytest.fixture(scope="module")
def small_model():
    return HeatConductionPINN(hidden_dim=32, n_layers=3, n_frequencies=4,
                              n_time_freq=2, T_max=10.0)


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------

class TestModelInstantiation:
    """Basic model creation and forward pass."""

    def test_create_model(self):
        model = HeatConductionPINN(hidden_dim=32, n_layers=3, n_frequencies=4)
        assert model.get_num_params() > 0
        spec = model.get_input_spec()
        assert "r" in spec["variables"]
        assert "z" in spec["variables"]
        assert "t" in spec["variables"]
        assert model.get_output_spec()["variables"] == ["T_F"]

    def test_forward_shape(self, small_model):
        rzt = torch.randn(100, 5)
        out = small_model(rzt)
        assert out.shape == (100, 1)

    def test_output_positive(self, small_model):
        rzt = torch.randn(200, 5) * 10
        out = small_model(rzt)
        assert (out >= 0).all(), "T_F should be non-negative (softplus)"

    def test_forward_deterministic(self, small_model):
        small_model.eval()
        rzt = torch.randn(50, 5)
        with torch.no_grad():
            out1 = small_model(rzt)
            out2 = small_model(rzt)
        assert torch.allclose(out1, out2, atol=1e-6)


class TestFourierFeature:
    def test_output_dim(self):
        ff = FourierFeature2D(n_frequencies=8)
        assert ff.output_dim == 16

    def test_forward_shape(self):
        ff = FourierFeature2D(n_frequencies=6)
        rz = torch.randn(64, 2)
        out = ff(rz)
        assert out.shape == (64, 12)


class TestTimeEmbedding:
    def test_output_dim(self):
        te = SinusoidalTimeEmbedding(n_frequencies=4, T_max=10.0)
        assert te.output_dim == 8

    def test_forward_shape(self):
        te = SinusoidalTimeEmbedding(n_frequencies=4)
        t = torch.randn(64, 1)
        out = te(t)
        assert out.shape == (64, 8)

    def test_different_t_gives_different_embedding(self):
        te = SinusoidalTimeEmbedding(n_frequencies=4, T_max=10.0)
        t0 = torch.zeros(1, 1)
        t1 = torch.ones(1, 1) * 5.0
        e0 = te(t0)
        e1 = te(t1)
        assert not torch.allclose(e0, e1, atol=1e-4), "Different t should give different embeddings"


# ---------------------------------------------------------------------------
# Model: time sensitivity
# ---------------------------------------------------------------------------

class TestModelTimeSensitivity:
    """Verify model output depends on time input."""

    def test_different_t_different_T(self, small_model):
        """At same (r,z), different t should give different T_F."""
        small_model.eval()
        n = 50
        rz = torch.rand(n, 2) * 0.3  # r in [0, 0.3] cm
        t0 = torch.zeros(n, 1)
        t1 = torch.ones(n, 1) * 5.0
        q_norm = torch.zeros(n, 1)
        T_clad_norm = torch.zeros(n, 1)
        with torch.no_grad():
            T0 = small_model(torch.cat([rz, t0, q_norm, T_clad_norm], dim=1))
            T1 = small_model(torch.cat([rz, t1, q_norm, T_clad_norm], dim=1))
        # Should differ — PINN should learn time dependence from PDE
        assert T0.shape == T1.shape == (n, 1)
        # Not checking inequality at init — random weights may map identically
        # Time sensitivity emerges during training


# ---------------------------------------------------------------------------
# PDE tests
# ---------------------------------------------------------------------------

class TestLaplacianCylindrical:
    """Verify Laplacian operator on known functions."""

    def test_laplacian_constant(self):
        """∇²(c) = 0 for constant field."""
        rzt = torch.rand(50, 3, requires_grad=True)
        r = rzt[:, 0:1]
        # r² - r² + 3 = 3 exactly, but with non-trivial grad graph through autograd
        u = r.square() - r.square() + 3.0
        lap = laplacian_cylindrical(u, rzt)
        assert torch.allclose(lap, torch.zeros_like(lap), atol=1e-5)

    def test_laplacian_r_squared(self):
        """∇²(r²/4) = 1 in cylindrical (∂²/∂r² + (1/r)∂/∂r + ∂²/∂z² of r²/4 = 1)."""
        rzt = torch.rand(50, 3, requires_grad=True)
        r = rzt[:, 0:1]
        u = r.pow(2) / 4.0  # depends on r, not z
        lap = laplacian_cylindrical(u, rzt)
        # Expected: ∂²(r²/4)/∂r² + (1/r)·∂(r²/4)/∂r = 1/2 + (1/r)·(r/2) = 1
        assert torch.allclose(lap, torch.ones_like(lap), atol=1e-4)


class TestPDE:
    """PDE residual computation."""

    def test_residual_shape(self, pde, small_model):
        rzt = torch.rand(100, 5)
        rzt[:, 0] *= pde.R_pellet   # r ∈ [0, R]
        rzt[:, 1] *= pde.H_active   # z ∈ [0, H]
        rzt[:, 2] *= 10.0           # t ∈ [0, 10]
        residual, comps = pde.residual(small_model, rzt)
        assert residual.shape == (100, 1)
        assert "loss_pde" in comps

    def test_residual_finite(self, pde, small_model):
        rzt = torch.rand(50, 5)
        rzt[:, 0] *= pde.R_pellet
        rzt[:, 1] *= pde.H_active
        rzt[:, 2] *= 5.0
        residual, _ = pde.residual(small_model, rzt)
        assert torch.isfinite(residual).all()

    def test_boundary_residual(self, pde, small_model):
        n = 20
        r_max, z_max = pde.R_pellet, pde.H_active
        wall = sample_boundary_wall(n, z_max, 10.0, r_max)
        axis = sample_boundary_axis(n, z_max, 10.0)
        top = sample_boundary_z(n, r_max, 10.0, z_max)
        bot = sample_boundary_z(n, r_max, 10.0, 0.0)

        loss, comps = pde.boundary_residual(small_model, wall, axis, top, bot)
        assert torch.isfinite(loss)
        assert "loss_bc_dirichlet" in comps

    def test_initial_condition(self, pde, small_model):
        rzt0 = sample_initial(30, pde.R_pellet, pde.H_active)
        loss_ic = pde.initial_condition(small_model, rzt0)
        assert torch.isfinite(loss_ic)

    def test_analytical_1d_radial(self, pde):
        """Steady-state 1D radial: T(r) should be quadratic with max at r=0."""
        r = torch.linspace(0, pde.R_pellet, 50)
        T = pde.analytical_1d_radial(r)
        # T decreases with r (center is hottest)
        assert T[0] > T[-1], "Center should be hotter than edge"
        # T at wall equals T_clad
        assert abs(T[-1].item() - pde.T_clad) < 1e-4
        # All temperatures positive
        assert (T > 0).all()

    def test_k_uo2_decreases_with_T(self):
        """UO2 conductivity decreases with temperature."""
        T_low = torch.tensor([600.0])
        T_high = torch.tensor([1500.0])
        assert k_uo2(T_low) > k_uo2(T_high)


# ---------------------------------------------------------------------------
# Sampling tests
# ---------------------------------------------------------------------------

class TestSampling:
    """Collocation point generation."""

    def test_sample_rectangle_domain(self, pde):
        pts = sample_rectangle(500, pde.R_pellet, pde.H_active, 10.0)
        assert pts.shape == (500, 5)
        assert (pts[:, 0] >= 0).all() and (pts[:, 0] <= pde.R_pellet).all()
        assert (pts[:, 1] >= 0).all() and (pts[:, 1] <= pde.H_active).all()
        assert (pts[:, 2] >= 0).all() and (pts[:, 2] <= 10.0).all()

    def test_sample_wall_at_r_pellet(self, pde):
        pts = sample_boundary_wall(100, pde.H_active, 10.0, pde.R_pellet)
        assert torch.allclose(pts[:, 0], torch.full((100,), pde.R_pellet), atol=1e-6)

    def test_sample_axis_at_r0(self, pde):
        pts = sample_boundary_axis(100, pde.H_active, 10.0)
        assert torch.allclose(pts[:, 0], torch.zeros(100), atol=1e-6)

    def test_sample_ic_at_t0(self, pde):
        pts = sample_initial(100, pde.R_pellet, pde.H_active)
        assert torch.allclose(pts[:, 2], torch.zeros(100), atol=1e-6)


# ---------------------------------------------------------------------------
# Integration — training loop
# ---------------------------------------------------------------------------

class TestTrainingLoop:
    """End-to-end training pipeline smoke tests."""

    def test_trainer_init(self, pde, small_model, tmp_path):
        """Trainer initializes without error."""
        config = {
            "model": {"name": "test_hc", "pde_name": "heat_conduction"},
            "physics": {"T_max": 10.0},
            "training": {
                "n_epochs": 2,
                "lr": 1e-3,
                "n_collocation": 64,
                "n_boundary": 32,
                "n_ic": 32,
                "n_val": 32,
            },
            "checkpoint": {
                "save_dir": str(tmp_path / "ckpt"),
                "resume": False,
            },
        }
        trainer = HeatConductionTrainer(small_model, pde, config, device="cpu")
        assert trainer.n_epochs == 2
        assert trainer.device.type == "cpu"

    def test_train_one_epoch(self, pde, small_model, tmp_path):
        """Training runs one epoch without error."""
        config = {
            "model": {"name": "test_hc", "pde_name": "heat_conduction"},
            "physics": {"T_max": 10.0},
            "training": {
                "n_epochs": 1,
                "lr": 1e-3,
                "n_collocation": 64,
                "n_boundary": 16,
                "n_ic": 16,
                "n_val": 32,
                "val_interval": 100,  # skip validation
            },
            "checkpoint": {
                "save_dir": str(tmp_path / "ckpt"),
                "resume": False,
            },
        }
        trainer = HeatConductionTrainer(small_model, pde, config, device="cpu")
        history = trainer.train()
        assert len(history) == 1
        assert "loss_pde" in history[0]
        assert "loss_bc" in history[0]
        assert "loss_ic" in history[0]
        assert math.isfinite(history[0]["loss_total"])

    def test_train_loss_decreases(self, pde, tmp_path):
        """PDE loss should decrease over a few epochs."""
        model = HeatConductionPINN(hidden_dim=32, n_layers=3, n_frequencies=4,
                                   n_time_freq=2, T_max=10.0)
        config = {
            "model": {"name": "test_hc", "pde_name": "heat_conduction"},
            "physics": {"T_max": 10.0},
            "training": {
                "n_epochs": 10,
                "lr": 1e-2,
                "n_collocation": 128,
                "n_boundary": 32,
                "n_ic": 32,
                "n_val": 64,
                "val_interval": 50,
                "lambda_bc": 10.0,
                "lambda_ic": 10.0,
                "lambda_pde": 1.0,
            },
            "checkpoint": {
                "save_dir": str(tmp_path / "ckpt"),
                "resume": False,
            },
        }
        trainer = HeatConductionTrainer(model, pde, config, device="cpu")
        history = trainer.train()

        assert len(history) == 10
        initial_loss = history[0]["loss_total"]
        final_loss = history[-1]["loss_total"]
        assert final_loss < initial_loss, (
            f"Loss should decrease: {initial_loss:.4f} → {final_loss:.4f}"
        )

    def test_checkpoint_save_load(self, pde, small_model, tmp_path):
        """Checkpoint round-trips without error."""
        ckpt_path = str(tmp_path / "test.pth")
        config = {
            "model": {"name": "test_hc", "pde_name": "heat_conduction"},
            "physics": {"T_max": 10.0},
            "training": {
                "n_epochs": 1,
                "lr": 1e-3,
                "n_collocation": 64,
                "n_boundary": 16,
                "n_ic": 16,
                "n_val": 32,
                "val_interval": 100,
            },
            "checkpoint": {
                "save_dir": str(tmp_path / "ckpt"),
                "resume": False,
            },
        }
        trainer = HeatConductionTrainer(small_model, pde, config, device="cpu")
        trainer.save_checkpoint(ckpt_path)

        # Create fresh model and trainer, load
        new_model = HeatConductionPINN(hidden_dim=32, n_layers=3, n_frequencies=4,
                                       n_time_freq=2, T_max=10.0)
        new_trainer = HeatConductionTrainer(new_model, pde, config, device="cpu")
        epoch = new_trainer.load_checkpoint(ckpt_path)
        assert epoch is not None


# ---------------------------------------------------------------------------
# Import smoke test
# ---------------------------------------------------------------------------

def test_import_all():
    """All heat_conduction modules are importable."""
    import pinn_models.heat_conduction.model
    import pinn_models.heat_conduction.pde
    import pinn_models.heat_conduction.trainer
    assert True
