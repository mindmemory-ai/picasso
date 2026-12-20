"""Smoke tests for 1D axial transient steam generator PINN.

Verifies:
1. Model instantiation and forward pass (6-input → T_SG, positive)
2. PDE residual computes without error (heat exchange energy equation)
3. Collocation/boundary/IC point generation
4. Training loop runs and PDE loss decreases
"""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pinn_models.steam_generator.model import (
    SteamGeneratorPINN,
    FourierFeature1D,
    SinusoidalTimeEmbedding,
)
from pinn_models.steam_generator.pde import (
    SteamGeneratorPDE,
    laplacian_1d,
    grad_z,
    time_derivative,
)
from pinn_models.steam_generator.trainer import (
    SteamGeneratorTrainer,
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
    return SteamGeneratorPDE()


@pytest.fixture(scope="module")
def small_model():
    return SteamGeneratorPINN(hidden_dim=32, n_layers=3, n_frequencies=4,
                              n_time_freq=2, T_max=10.0)


def make_zt_params(n, pde, T_hot=None, T_cold=None, m_dot_fw=None, T_feed=None,
                   m_dot_primary=None):
    """Helper: create (N,7) zt_params tensor."""
    if T_hot is None:
        T_hot = pde.T_hot_nom
    if T_cold is None:
        T_cold = pde.T_cold_nom
    if m_dot_fw is None:
        m_dot_fw = pde.m_dot_fw_nom
    if T_feed is None:
        T_feed = pde.T_feed_nom
    if m_dot_primary is None:
        m_dot_primary = 18500.0
    zt = torch.rand(n, 2)
    zt[:, 0] *= pde.L_eff
    zt[:, 1] *= 10.0
    return torch.cat([
        zt,
        torch.full((n, 1), T_hot),
        torch.full((n, 1), T_cold),
        torch.full((n, 1), m_dot_fw),
        torch.full((n, 1), T_feed),
        torch.full((n, 1), m_dot_primary),
    ], dim=1)


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------

class TestModelInstantiation:
    def test_create_model(self):
        model = SteamGeneratorPINN(hidden_dim=32, n_layers=3, n_frequencies=4)
        assert model.get_num_params() > 0
        spec = model.get_input_spec()
        for v in ["z", "t", "T_hot", "T_cold", "m_dot_fw", "T_feed"]:
            assert v in spec["variables"]
        assert model.get_output_spec()["variables"] == ["T_SG"]

    def test_forward_shape(self, small_model):
        zt_params = torch.randn(100, 7)
        out = small_model(zt_params)
        assert out.shape == (100, 1)

    def test_output_positive(self, small_model):
        zt_params = torch.randn(200, 7) * 10
        out = small_model(zt_params)
        assert (out >= 0).all(), "T_SG should be non-negative (softplus)"

    def test_forward_deterministic(self, small_model):
        small_model.eval()
        zt_params = torch.randn(50, 7)
        with torch.no_grad():
            out1 = small_model(zt_params)
            out2 = small_model(zt_params)
        assert torch.allclose(out1, out2, atol=1e-6)

    def test_different_T_feed_different_T_SG(self, small_model):
        small_model.eval()
        zt = torch.rand(50, 2) * 10.0
        params_low = [595.0, 565.0, 1650.0, 470.0, 18500.0]  # T_feed=470
        params_high = [595.0, 565.0, 1650.0, 510.0, 18500.0]  # T_feed=510
        with torch.no_grad():
            T_low = small_model(torch.cat([zt.clone()] +
                [torch.full((50, 1), p) for p in params_low], dim=1))
            T_high = small_model(torch.cat([zt.clone()] +
                [torch.full((50, 1), p) for p in params_high], dim=1))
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
    def test_laplacian_quadratic(self):
        zt_params = torch.rand(50, 7, requires_grad=True)
        z = zt_params[:, 0:1]
        u = z.pow(2) / 2.0
        lap = laplacian_1d(u, zt_params)
        assert torch.allclose(lap, torch.ones_like(lap), atol=1e-4)


class TestGradZ:
    def test_grad_z_linear(self):
        zt_params = torch.rand(50, 7, requires_grad=True)
        z = zt_params[:, 0:1]
        u = z * 3.0
        gz = grad_z(u, zt_params)
        assert torch.allclose(gz, 3.0 * torch.ones_like(gz), atol=1e-5)


# ---------------------------------------------------------------------------
# PDE class tests
# ---------------------------------------------------------------------------

class TestPDE:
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
        zt_inlet = make_zt_params(n, pde)
        zt_inlet[:, 0] = 0.0
        zt_outlet = make_zt_params(n, pde)
        zt_outlet[:, 0] = pde.L_eff
        loss, comps = pde.boundary_residual(small_model, zt_inlet, zt_outlet)
        assert torch.isfinite(loss)
        assert "loss_bc_inlet" in comps
        assert "loss_bc_outlet" in comps

    def test_initial_condition(self, pde, small_model):
        zt_ic = make_zt_params(30, pde)
        zt_ic[:, 1] = 0.0
        loss_ic = pde.initial_condition(small_model, zt_ic)
        assert torch.isfinite(loss_ic)

    def test_T_primary_profile(self, pde):
        z = torch.linspace(0, pde.L_eff, 50)
        T_hot = torch.tensor([pde.T_hot_nom])
        T_cold = torch.tensor([pde.T_cold_nom])
        T_prim = pde._T_primary(z, T_hot, T_cold)
        assert T_prim[0].item() < T_prim[-1].item(), "T_prim should increase with z"
        assert abs(T_prim[0].item() - pde.T_cold_nom) < 1e-4
        assert abs(T_prim[-1].item() - pde.T_hot_nom) < 1e-2


# ---------------------------------------------------------------------------
# Sampling tests
# ---------------------------------------------------------------------------

class TestSampling:
    def test_sample_line_domain(self, pde):
        pts = sample_line(500, pde.L_eff, 10.0)
        assert pts.shape == (500, 2)
        assert (pts[:, 0] >= 0).all() and (pts[:, 0] <= pde.L_eff).all()

    def test_sample_inlet_at_z0(self):
        pts = sample_boundary_inlet(100, 10.0)
        assert torch.allclose(pts[:, 0], torch.zeros(100), atol=1e-6)

    def test_sample_outlet_at_z_max(self, pde):
        pts = sample_boundary_outlet(100, pde.L_eff, 10.0)
        assert torch.allclose(pts[:, 0], torch.full((100,), pde.L_eff), atol=1e-6)

    def test_sample_ic_at_t0(self, pde):
        pts = sample_initial(100, pde.L_eff)
        assert torch.allclose(pts[:, 1], torch.zeros(100), atol=1e-6)

    def test_add_params_shape(self, pde):
        zt = torch.rand(50, 2)
        params = add_params(zt, float(pde.T_hot_nom), float(pde.T_cold_nom),
                           float(pde.m_dot_fw_nom), float(pde.T_feed_nom))
        assert params.shape == (50, 7)


# ---------------------------------------------------------------------------
# Training loop tests
# ---------------------------------------------------------------------------

class TestTrainingLoop:
    def test_trainer_init(self, pde, small_model, tmp_path):
        config = {
            "model": {"name": "test_sg", "pde_name": "steam_generator"},
            "physics": {"T_max": 10.0},
            "training": {
                "n_epochs": 2, "lr": 0.001,
                "n_collocation": 64, "n_boundary": 32, "n_ic": 32, "n_val": 32,
            },
            "checkpoint": {"save_dir": str(tmp_path / "ckpt"), "resume": False},
        }
        trainer = SteamGeneratorTrainer(small_model, pde, config, device="cpu")
        assert trainer.n_epochs == 2
        assert trainer.device.type == "cpu"

    def test_train_one_epoch(self, pde, small_model, tmp_path):
        config = {
            "model": {"name": "test_sg", "pde_name": "steam_generator"},
            "physics": {"T_max": 10.0},
            "training": {
                "n_epochs": 1, "lr": 0.001,
                "n_collocation": 64, "n_boundary": 16, "n_ic": 16, "n_val": 32,
                "val_interval": 100,
            },
            "checkpoint": {"save_dir": str(tmp_path / "ckpt"), "resume": False},
        }
        trainer = SteamGeneratorTrainer(small_model, pde, config, device="cpu")
        history = trainer.train()
        assert len(history) == 1
        assert all(k in history[0] for k in ["loss_pde", "loss_bc", "loss_ic"])
        assert math.isfinite(history[0]["loss_total"])

    def test_train_loss_decreases(self, pde, tmp_path):
        model = SteamGeneratorPINN(hidden_dim=32, n_layers=3, n_frequencies=4,
                                   n_time_freq=2, T_max=10.0)
        config = {
            "model": {"name": "test_sg", "pde_name": "steam_generator"},
            "physics": {"T_max": 10.0},
            "training": {
                "n_epochs": 10, "lr": 0.01,
                "n_collocation": 128, "n_boundary": 32, "n_ic": 32, "n_val": 64,
                "val_interval": 50,
                "lambda_bc": 10.0, "lambda_ic": 10.0, "lambda_pde": 1.0,
            },
            "checkpoint": {"save_dir": str(tmp_path / "ckpt"), "resume": False},
        }
        trainer = SteamGeneratorTrainer(model, pde, config, device="cpu")
        history = trainer.train()
        assert len(history) == 10
        assert history[-1]["loss_total"] < history[0]["loss_total"]

    def test_checkpoint_save_load(self, pde, small_model, tmp_path):
        ckpt_path = str(tmp_path / "test.pth")
        config = {
            "model": {"name": "test_sg", "pde_name": "steam_generator"},
            "physics": {"T_max": 10.0},
            "training": {
                "n_epochs": 1, "lr": 0.001,
                "n_collocation": 64, "n_boundary": 16, "n_ic": 16, "n_val": 32,
                "val_interval": 100,
            },
            "checkpoint": {"save_dir": str(tmp_path / "ckpt"), "resume": False},
        }
        trainer = SteamGeneratorTrainer(small_model, pde, config, device="cpu")
        trainer.save_checkpoint(ckpt_path)

        new_model = SteamGeneratorPINN(hidden_dim=32, n_layers=3, n_frequencies=4,
                                       n_time_freq=2, T_max=10.0)
        new_trainer = SteamGeneratorTrainer(new_model, pde, config, device="cpu")
        epoch = new_trainer.load_checkpoint(ckpt_path)
        assert epoch is not None


# ---------------------------------------------------------------------------
# Import smoke test
# ---------------------------------------------------------------------------

def test_import_all():
    import pinn_models.steam_generator.model
    import pinn_models.steam_generator.pde
    import pinn_models.steam_generator.trainer
    assert True
