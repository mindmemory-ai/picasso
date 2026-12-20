"""Smoke tests for 0D transient turbine PINN.

Verifies:
1. Model instantiation and forward pass (6-input → P_elec, positive)
2. PDE residual computes without error (rotor dynamics ODE)
3. Collocation/IC point generation
4. Training loop runs and PDE loss decreases
"""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pinn_models.turbine.model import (
    TurbinePINN,
    SinusoidalTimeEmbedding,
)
from pinn_models.turbine.pde import (
    TurbinePDE,
    time_derivative,
)
from pinn_models.turbine.trainer import (
    TurbineTrainer,
    sample_time,
    sample_initial,
    add_params,
    sample_param_range,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pde():
    return TurbinePDE()


@pytest.fixture(scope="module")
def small_model():
    return TurbinePINN(hidden_dim=32, n_layers=3, n_time_freq=2, T_max=10.0)


def make_t_params(n, pde, P_in=None, T_in=None, valve=None, P_cond=None, m_dot=None):
    """Helper: create (N,6) t_params tensor."""
    if P_in is None:
        P_in = 6.5
    if T_in is None:
        T_in = pde.T_in_nom
    if valve is None:
        valve = pde.valve_nom
    if P_cond is None:
        P_cond = pde.P_cond_nom
    if m_dot is None:
        m_dot = pde.m_dot_nom
    t = torch.rand(n, 1) * 10.0
    return torch.cat([
        t,
        torch.full((n, 1), P_in),
        torch.full((n, 1), T_in),
        torch.full((n, 1), valve),
        torch.full((n, 1), P_cond),
        torch.full((n, 1), m_dot),
    ], dim=1)


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------

class TestModelInstantiation:
    def test_create_model(self):
        model = TurbinePINN(hidden_dim=32, n_layers=3, n_time_freq=4)
        assert model.get_num_params() > 0
        spec = model.get_input_spec()
        for v in ["t", "P_in", "T_in", "valve_opening", "P_condenser", "m_dot"]:
            assert v in spec["variables"]
        assert model.get_output_spec()["variables"] == ["P_elec"]

    def test_forward_shape(self, small_model):
        t_params = torch.randn(100, 6)
        out = small_model(t_params)
        assert out.shape == (100, 1)

    def test_output_positive(self, small_model):
        t_params = torch.randn(200, 6) * 10
        out = small_model(t_params)
        assert (out >= 0).all(), "P_elec should be non-negative (softplus)"

    def test_forward_deterministic(self, small_model):
        small_model.eval()
        t_params = torch.randn(50, 6)
        with torch.no_grad():
            out1 = small_model(t_params)
            out2 = small_model(t_params)
        assert torch.allclose(out1, out2, atol=1e-6)

    def test_different_m_dot_different_P_elec(self, small_model):
        small_model.eval()
        t = torch.rand(50, 1) * 10.0
        params_low = [6.5, 595.0, 0.85, 7.5, 1000.0]
        params_high = [6.5, 595.0, 0.85, 7.5, 2000.0]
        with torch.no_grad():
            P_low = small_model(torch.cat([t.clone()] +
                [torch.full((50, 1), p) for p in params_low], dim=1))
            P_high = small_model(torch.cat([t.clone()] +
                [torch.full((50, 1), p) for p in params_high], dim=1))
        assert P_low.shape == P_high.shape == (50, 1)
        assert not torch.allclose(P_low, P_high, atol=1e-4), \
            "different m_dot should yield different P_elec"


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

class TestTimeDerivative:
    def test_dt_linear(self):
        t_params = torch.rand(50, 6, requires_grad=True)
        t = t_params[:, 0:1]
        u = t * 4.0 + 2.0
        dt = time_derivative(u, t_params)
        assert torch.allclose(dt, 4.0 * torch.ones_like(dt), atol=1e-5)


# ---------------------------------------------------------------------------
# PDE class tests
# ---------------------------------------------------------------------------

class TestPDE:
    def test_residual_shape(self, pde, small_model):
        t_params = make_t_params(100, pde)
        residual, comps = pde.residual(small_model, t_params)
        assert residual.shape == (100, 1)
        assert "loss_pde" in comps

    def test_residual_finite(self, pde, small_model):
        t_params = make_t_params(50, pde)
        residual, _ = pde.residual(small_model, t_params)
        assert torch.isfinite(residual).all()

    def test_initial_condition(self, pde, small_model):
        t_ic = make_t_params(30, pde)
        t_ic[:, 0] = 0.0
        loss_ic = pde.initial_condition(small_model, t_ic)
        assert torch.isfinite(loss_ic)

    def test_P_ss_increases_with_m_dot(self, pde):
        P_in = torch.tensor([[6.5]])
        m1 = torch.tensor([[1000.0]])
        m2 = torch.tensor([[2000.0]])
        T_in = torch.tensor([[595.0]])
        valve = torch.tensor([[0.85]])
        P_cond = torch.tensor([[7.5]])
        assert pde._P_ss(P_in, m1, T_in, valve, P_cond) < pde._P_ss(P_in, m2, T_in, valve, P_cond)

    def test_P_ss_increases_with_valve(self, pde):
        P_in = torch.tensor([[6.5]])
        m_dot = torch.tensor([[1650.0]])
        T_in = torch.tensor([[595.0]])
        v1 = torch.tensor([[0.5]])
        v2 = torch.tensor([[1.0]])
        P_cond = torch.tensor([[7.5]])
        assert pde._P_ss(P_in, m_dot, T_in, v1, P_cond) < pde._P_ss(P_in, m_dot, T_in, v2, P_cond)


# ---------------------------------------------------------------------------
# Sampling tests
# ---------------------------------------------------------------------------

class TestSampling:
    def test_sample_time_domain(self):
        pts = sample_time(500, 10.0)
        assert pts.shape == (500, 1)
        assert (pts >= 0).all() and (pts <= 10.0).all()

    def test_sample_ic_at_t0(self):
        pts = sample_initial(100)
        assert pts.shape == (100, 1)
        assert torch.allclose(pts, torch.zeros(100, 1), atol=1e-6)

    def test_add_params_shape(self, pde):
        t = torch.rand(50, 1)
        params = add_params(t, 6.5, float(pde.T_in_nom), float(pde.valve_nom),
                           float(pde.P_cond_nom), float(pde.m_dot_nom))
        assert params.shape == (50, 6)

    def test_sample_param_range(self):
        vals = sample_param_range(1000, 5.0, 8.0)
        assert (vals >= 5.0).all() and (vals <= 8.0).all()


# ---------------------------------------------------------------------------
# Training loop tests
# ---------------------------------------------------------------------------

class TestTrainingLoop:
    def test_trainer_init(self, pde, small_model, tmp_path):
        config = {
            "model": {"name": "test_turbine", "pde_name": "turbine"},
            "physics": {"T_max": 10.0},
            "training": {
                "n_epochs": 2, "lr": 0.001,
                "n_collocation": 64, "n_ic": 32, "n_val": 32,
            },
            "checkpoint": {"save_dir": str(tmp_path / "ckpt"), "resume": False},
        }
        trainer = TurbineTrainer(small_model, pde, config, device="cpu")
        assert trainer.n_epochs == 2
        assert trainer.device.type == "cpu"

    def test_train_one_epoch(self, pde, small_model, tmp_path):
        config = {
            "model": {"name": "test_turbine", "pde_name": "turbine"},
            "physics": {"T_max": 10.0},
            "training": {
                "n_epochs": 1, "lr": 0.001,
                "n_collocation": 64, "n_ic": 16, "n_val": 32,
                "val_interval": 100,
            },
            "checkpoint": {"save_dir": str(tmp_path / "ckpt"), "resume": False},
        }
        trainer = TurbineTrainer(small_model, pde, config, device="cpu")
        history = trainer.train()
        assert len(history) == 1
        assert all(k in history[0] for k in ["loss_pde", "loss_ic"])
        assert math.isfinite(history[0]["loss_total"])

    def test_train_loss_decreases(self, pde, tmp_path):
        model = TurbinePINN(hidden_dim=32, n_layers=3, n_time_freq=2, T_max=10.0)
        config = {
            "model": {"name": "test_turbine", "pde_name": "turbine"},
            "physics": {"T_max": 10.0},
            "training": {
                "n_epochs": 10, "lr": 0.01,
                "n_collocation": 128, "n_ic": 32, "n_val": 64,
                "val_interval": 50,
                "lambda_ic": 10.0, "lambda_pde": 1.0,
            },
            "checkpoint": {"save_dir": str(tmp_path / "ckpt"), "resume": False},
        }
        trainer = TurbineTrainer(model, pde, config, device="cpu")
        history = trainer.train()
        assert len(history) == 10
        assert history[-1]["loss_total"] < history[0]["loss_total"]

    def test_checkpoint_save_load(self, pde, small_model, tmp_path):
        ckpt_path = str(tmp_path / "test.pth")
        config = {
            "model": {"name": "test_turbine", "pde_name": "turbine"},
            "physics": {"T_max": 10.0},
            "training": {
                "n_epochs": 1, "lr": 0.001,
                "n_collocation": 64, "n_ic": 16, "n_val": 32,
                "val_interval": 100,
            },
            "checkpoint": {"save_dir": str(tmp_path / "ckpt"), "resume": False},
        }
        trainer = TurbineTrainer(small_model, pde, config, device="cpu")
        trainer.save_checkpoint(ckpt_path)

        new_model = TurbinePINN(hidden_dim=32, n_layers=3, n_time_freq=2, T_max=10.0)
        new_trainer = TurbineTrainer(new_model, pde, config, device="cpu")
        epoch = new_trainer.load_checkpoint(ckpt_path)
        assert epoch is not None


# ---------------------------------------------------------------------------
# Import smoke test
# ---------------------------------------------------------------------------

def test_import_all():
    import pinn_models.turbine.model
    import pinn_models.turbine.pde
    import pinn_models.turbine.trainer
    assert True
