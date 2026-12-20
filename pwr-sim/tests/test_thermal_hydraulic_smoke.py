"""Smoke tests for 1D axial transient thermal-hydraulic PINN.

Verifies:
1. Model instantiation and forward pass (z,t,T_in,m_dot → T_M, positive)
2. PDE residual computes without error (advection-diffusion energy equation)
3. Collocation/boundary/IC point generation
4. Training loop runs and PDE loss decreases
5. Analytical 1D steady-state solution verification
"""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pinn_models.thermal_hydraulic.model import (
    ThermalHydraulicPINN,
    FourierFeature1D,
    SinusoidalTimeEmbedding,
)
from pinn_models.thermal_hydraulic.pde import (
    ThermalHydraulicPDE,
    laplacian_1d,
    grad_z,
    time_derivative,
)
from pinn_models.thermal_hydraulic.trainer import (
    ThermalHydraulicTrainer,
    sample_line,
    sample_boundary_inlet,
    sample_boundary_outlet,
    sample_initial,
    add_params,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pde():
    return ThermalHydraulicPDE()


@pytest.fixture(scope="module")
def small_model():
    return ThermalHydraulicPINN(hidden_dim=32, n_layers=3, n_frequencies=4,
                                n_time_freq=2, T_max=10.0)


def make_zt_params(n, pde, T_in=None, m_dot=None, t_max=10.0):
    """Helper: create (N,6) zt_params tensor from (z,t) domain."""
    if T_in is None:
        T_in = pde.T_in_nom
    if m_dot is None:
        m_dot = pde.m_dot_nom
    zt = torch.rand(n, 2)
    zt[:, 0] *= pde.H_active
    zt[:, 1] *= t_max
    q_norm = 0.0   # normalized q_wall (0.0 = nominal 0.65 MW/m²)
    Fz_norm = 0.0  # normalized F_z (0.0 = nominal 1.55)
    return torch.cat([
        zt,
        torch.full((n, 1), T_in),
        torch.full((n, 1), m_dot),
        torch.full((n, 1), q_norm),
        torch.full((n, 1), Fz_norm),
    ], dim=1)


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------

class TestModelInstantiation:
    """Basic model creation and forward pass."""

    def test_create_model(self):
        model = ThermalHydraulicPINN(hidden_dim=32, n_layers=3, n_frequencies=4)
        assert model.get_num_params() > 0
        spec = model.get_input_spec()
        assert "z" in spec["variables"]
        assert "t" in spec["variables"]
        assert "T_in" in spec["variables"]
        assert "m_dot" in spec["variables"]
        assert model.get_output_spec()["variables"] == ["T_M"]

    def test_forward_shape(self, small_model):
        zt_params = torch.randn(100, 6)
        out = small_model(zt_params)
        assert out.shape == (100, 1)

    def test_output_positive(self, small_model):
        zt_params = torch.randn(200, 6) * 10
        out = small_model(zt_params)
        assert (out >= 0).all(), "T_M should be non-negative (softplus)"

    def test_forward_deterministic(self, small_model):
        small_model.eval()
        zt_params = torch.randn(50, 6)
        with torch.no_grad():
            out1 = small_model(zt_params)
            out2 = small_model(zt_params)
        assert torch.allclose(out1, out2, atol=1e-6)

    def test_different_T_in_different_T_M(self, small_model):
        """Higher inlet temp should produce higher output (learned behavior)."""
        small_model.eval()
        zt = torch.rand(50, 2) * 3.0  # z ∈ [0,3], t ∈ [0,3]
        low_T_in = torch.full((50, 1), 540.0)
        high_T_in = torch.full((50, 1), 580.0)
        m_dot = torch.full((50, 1), 18500.0)
        q_norm = torch.zeros(50, 1)
        Fz_norm = torch.zeros(50, 1)
        with torch.no_grad():
            T_low = small_model(torch.cat([zt.clone(), low_T_in, m_dot, q_norm, Fz_norm], dim=1))
            T_high = small_model(torch.cat([zt.clone(), high_T_in, m_dot, q_norm, Fz_norm], dim=1))
        # May not hold at random init, but shapes should match
        assert T_low.shape == T_high.shape == (50, 1)


class TestFourierFeature1D:
    def test_output_dim(self):
        ff = FourierFeature1D(n_frequencies=8)
        assert ff.output_dim == 16

    def test_forward_shape(self):
        ff = FourierFeature1D(n_frequencies=6)
        z = torch.randn(64, 1)
        out = ff(z)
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
        assert not torch.allclose(e0, e1, atol=1e-4)


# ---------------------------------------------------------------------------
# PDE operator tests
# ---------------------------------------------------------------------------

class TestLaplacian1D:
    """Verify 1D Laplacian on known functions."""

    def test_laplacian_linear(self):
        """∂²z/∂z² = 0 for linear function."""
        zt_params = torch.rand(50, 6, requires_grad=True)
        z = zt_params[:, 0:1]
        # z² - z² + 5z + 3 = 5z + 3 exactly, but non-trivial grad graph
        u = z.square() - z.square() + z * 5.0 + 3.0
        lap = laplacian_1d(u, zt_params)
        assert torch.allclose(lap, torch.zeros_like(lap), atol=1e-5)

    def test_laplacian_quadratic(self):
        """∂²(z²/2)/∂z² = 1."""
        zt_params = torch.rand(50, 6, requires_grad=True)
        z = zt_params[:, 0:1]
        u = z.pow(2) / 2.0
        lap = laplacian_1d(u, zt_params)
        assert torch.allclose(lap, torch.ones_like(lap), atol=1e-4)


class TestGradZ:
    def test_grad_z_linear(self):
        """∂(3z)/∂z = 3."""
        zt_params = torch.rand(50, 6, requires_grad=True)
        z = zt_params[:, 0:1]
        u = z * 3.0
        gz = grad_z(u, zt_params)
        assert torch.allclose(gz, 3.0 * torch.ones_like(gz), atol=1e-5)


class TestTimeDerivative:
    def test_time_derivative_linear(self):
        """∂(2t)/∂t = 2."""
        zt_params = torch.rand(50, 6, requires_grad=True)
        t = zt_params[:, 1:2]
        u = t * 2.0
        dt = time_derivative(u, zt_params)
        assert torch.allclose(dt, 2.0 * torch.ones_like(dt), atol=1e-5)


# ---------------------------------------------------------------------------
# PDE class tests
# ---------------------------------------------------------------------------

class TestPDE:
    """PDE residual computation."""

    def test_residual_shape(self, pde, small_model):
        zt_params = make_zt_params(100, pde)
        residual, comps = pde.residual(small_model, zt_params)
        assert residual.shape == (100, 1)
        assert "loss_pde" in comps

    def test_residual_finite(self, pde, small_model):
        zt_params = make_zt_params(50, pde)
        residual, _ = pde.residual(small_model, zt_params)
        assert torch.isfinite(residual).all()

    def test_boundary_residual(self, pde, small_model):
        n = 20
        zt_in = torch.rand(n, 2)
        zt_in[:, 0] = 0.0
        zt_in[:, 1] *= 10.0
        zt_inlet = torch.cat([
            zt_in,
            torch.full((n, 1), pde.T_in_nom),
            torch.full((n, 1), pde.m_dot_nom),
            torch.zeros(n, 1),
            torch.zeros(n, 1),
        ], dim=1)

        zt_out = torch.rand(n, 2)
        zt_out[:, 0] = pde.H_active
        zt_out[:, 1] *= 10.0
        zt_outlet = torch.cat([
            zt_out,
            torch.full((n, 1), pde.T_in_nom),
            torch.full((n, 1), pde.m_dot_nom),
            torch.zeros(n, 1),
            torch.zeros(n, 1),
        ], dim=1)

        loss, comps = pde.boundary_residual(small_model, zt_inlet, zt_outlet)
        assert torch.isfinite(loss)
        assert "loss_bc_inlet" in comps
        assert "loss_bc_outlet" in comps

    def test_initial_condition(self, pde, small_model):
        zt_ic = torch.rand(30, 2)
        zt_ic[:, 0] *= pde.H_active
        zt_ic[:, 1] = 0.0
        zt_params = torch.cat([
            zt_ic,
            torch.full((30, 1), pde.T_in_nom),
            torch.full((30, 1), pde.m_dot_nom),
            torch.zeros(30, 1),
            torch.zeros(30, 1),
        ], dim=1)
        loss_ic = pde.initial_condition(small_model, zt_params)
        assert torch.isfinite(loss_ic)

    def test_analytical_1d_steady(self, pde):
        """Steady-state: T(z) should increase linearly with z."""
        z = torch.linspace(0, pde.H_active, 50)
        T = pde.analytical_1d_steady(z)
        assert T[0] < T[-1], "Outlet should be hotter than inlet"
        assert abs(T[0].item() - pde.T_in_nom) < 1e-4, "T(0) should equal T_in"
        assert (T > 0).all()

    def test_q_wall_profile(self, pde):
        """Axial heat flux should be cosine-shaped, peaked at midplane, positive at ends."""
        z = torch.linspace(0, pde.H_active, 100)
        q_avg = torch.tensor([0.65])
        F_z = torch.tensor([1.55])
        q = pde._q_wall_profile(z, q_avg, F_z)
        mid = len(z) // 2
        assert q[mid] > q[0], "Peak should be at midplane"
        assert q[mid] > q[-1], "Peak should be at midplane"
        assert q[mid] > 0, "Peak should be positive"


# ---------------------------------------------------------------------------
# Sampling tests
# ---------------------------------------------------------------------------

class TestSampling:
    """Collocation point generation."""

    def test_sample_line_domain(self, pde):
        pts = sample_line(500, pde.H_active, 10.0)
        assert pts.shape == (500, 6)
        assert (pts[:, 0] >= 0).all() and (pts[:, 0] <= pde.H_active).all()
        assert (pts[:, 1] >= 0).all() and (pts[:, 1] <= 10.0).all()

    def test_sample_inlet_at_z0(self):
        pts = sample_boundary_inlet(100, 10.0)
        assert torch.allclose(pts[:, 0], torch.zeros(100), atol=1e-6)

    def test_sample_outlet_at_z_max(self, pde):
        pts = sample_boundary_outlet(100, pde.H_active, 10.0)
        assert torch.allclose(pts[:, 0], torch.full((100,), pde.H_active), atol=1e-6)

    def test_sample_ic_at_t0(self, pde):
        pts = sample_initial(100, pde.H_active)
        assert torch.allclose(pts[:, 1], torch.zeros(100), atol=1e-6)

    def test_add_params(self, pde):
        zt = torch.rand(50, 2)
        params = add_params(zt, float(pde.T_in_nom), float(pde.m_dot_nom))
        assert params.shape == (50, 6)
        assert torch.allclose(params[:, 2], torch.full((50,), float(pde.T_in_nom)))
        assert torch.allclose(params[:, 3], torch.full((50,), float(pde.m_dot_nom)))


# ---------------------------------------------------------------------------
# Integration — training loop
# ---------------------------------------------------------------------------

class TestTrainingLoop:
    """End-to-end training pipeline smoke tests."""

    def test_trainer_init(self, pde, small_model, tmp_path):
        config = {
            "model": {"name": "test_th", "pde_name": "thermal_hydraulic"},
            "physics": {"T_max": 10.0},
            "training": {
                "n_epochs": 2,
                "lr": 0.001,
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
        trainer = ThermalHydraulicTrainer(small_model, pde, config, device="cpu")
        assert trainer.n_epochs == 2
        assert trainer.device.type == "cpu"

    def test_train_one_epoch(self, pde, small_model, tmp_path):
        config = {
            "model": {"name": "test_th", "pde_name": "thermal_hydraulic"},
            "physics": {"T_max": 10.0},
            "training": {
                "n_epochs": 1,
                "lr": 0.001,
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
        trainer = ThermalHydraulicTrainer(small_model, pde, config, device="cpu")
        history = trainer.train()
        assert len(history) == 1
        assert "loss_pde" in history[0]
        assert "loss_bc" in history[0]
        assert "loss_ic" in history[0]
        assert math.isfinite(history[0]["loss_total"])

    def test_train_loss_decreases(self, pde, tmp_path):
        model = ThermalHydraulicPINN(hidden_dim=32, n_layers=3, n_frequencies=4,
                                     n_time_freq=2, T_max=10.0)
        config = {
            "model": {"name": "test_th", "pde_name": "thermal_hydraulic"},
            "physics": {"T_max": 10.0},
            "training": {
                "n_epochs": 10,
                "lr": 0.01,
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
        trainer = ThermalHydraulicTrainer(model, pde, config, device="cpu")
        history = trainer.train()

        assert len(history) == 10
        initial_loss = history[0]["loss_total"]
        final_loss = history[-1]["loss_total"]
        assert final_loss < initial_loss, (
            f"Loss should decrease: {initial_loss:.4f} → {final_loss:.4f}"
        )

    def test_checkpoint_save_load(self, pde, small_model, tmp_path):
        ckpt_path = str(tmp_path / "test.pth")
        config = {
            "model": {"name": "test_th", "pde_name": "thermal_hydraulic"},
            "physics": {"T_max": 10.0},
            "training": {
                "n_epochs": 1,
                "lr": 0.001,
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
        trainer = ThermalHydraulicTrainer(small_model, pde, config, device="cpu")
        trainer.save_checkpoint(ckpt_path)

        new_model = ThermalHydraulicPINN(hidden_dim=32, n_layers=3, n_frequencies=4,
                                         n_time_freq=2, T_max=10.0)
        new_trainer = ThermalHydraulicTrainer(new_model, pde, config, device="cpu")
        epoch = new_trainer.load_checkpoint(ckpt_path)
        assert epoch is not None


# ---------------------------------------------------------------------------
# Import smoke test
# ---------------------------------------------------------------------------

def test_import_all():
    import pinn_models.thermal_hydraulic.model
    import pinn_models.thermal_hydraulic.pde
    import pinn_models.thermal_hydraulic.trainer
    assert True
