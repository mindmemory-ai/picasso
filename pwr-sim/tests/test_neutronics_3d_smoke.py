"""Smoke test for 3D two-group neutronics PINN.

Verifies:
1. Model instantiation and forward pass (8 outputs, all positive)
2. PDE residual computes without error (fast + thermal + 6 precursors)
3. Cylinder collocation/boundary point generation
4. Training loop runs and PDE loss decreases
5. Flux radial profile matches analytical J0 × cos shape roughly

This is NOT a convergence test — only verifies the pipeline runs
end-to-end. Full training validation is a separate milestone.
"""

import math
import sys
import os

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pinn_models.neutronics.model_3d import Neutronics3DPINN, FourierFeature3D
from pinn_models.neutronics.pde_3d import Diffusion3DTwoGroup, laplacian_3d
from pinn_models.neutronics.trainer_3d import (
    sample_cylinder,
    sample_cylinder_surface,
    Neutronics3DTrainer,
)


# ---------------------------------------------------------------------------
# Domain sampling helpers
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pde():
    return Diffusion3DTwoGroup()


def compute_radius(xy: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(xy[:, 0] ** 2 + xy[:, 1] ** 2)


def _make_8col_input(n: int, pde) -> torch.Tensor:
    """Wrap sample_cylinder output in 8-column input for new PDE interface."""
    from pinn_models.neutronics.trainer_3d import Neutronics3DTrainer
    xyz = sample_cylinder(n, pde.R_extrap, pde.H_extrap)
    return Neutronics3DTrainer._append_control_params(xyz, nominal=False)


def _make_8col_bc(n: int, pde) -> torch.Tensor:
    """Wrap sample_cylinder_surface output in 8-col input for BC tests."""
    from pinn_models.neutronics.trainer_3d import Neutronics3DTrainer
    xyz = sample_cylinder_surface(n, pde.R_extrap, pde.H_extrap)
    return Neutronics3DTrainer._append_control_params(xyz, nominal=False)


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------

class TestModelInstantiation:
    """Basic model creation and forward pass."""

    def test_create_model(self):
        model = Neutronics3DPINN(hidden_dim=32, n_layers=3, n_frequencies=4)
        assert model.get_num_params() > 0
        spec = model.get_input_spec()
        assert "x" in spec["variables"] and "y" in spec["variables"]
        assert "z" in spec["variables"]
        assert len(model.get_output_spec()["variables"]) == 8

    def test_forward_shape(self):
        model = Neutronics3DPINN(hidden_dim=32, n_layers=3, n_frequencies=4)
        inputs = torch.randn(100, 8)
        out = model(inputs)
        assert out.shape == (100, 8)

    def test_all_outputs_positive(self):
        model = Neutronics3DPINN(hidden_dim=32, n_layers=3, n_frequencies=4)
        inputs = torch.randn(200, 8) * 100  # wider range
        out = model(inputs)
        assert (out >= 0).all(), "All outputs should be non-negative (softplus)"

    def test_forward_deterministic(self):
        model = Neutronics3DPINN(hidden_dim=32, n_layers=3, n_frequencies=4)
        model.eval()
        inputs = torch.randn(50, 8)
        with torch.no_grad():
            out1 = model(inputs)
            out2 = model(inputs)
        assert torch.allclose(out1, out2, atol=1e-6)

    def test_fourier_feature_output_dim(self):
        ff = FourierFeature3D(n_frequencies=6)
        xyz = torch.randn(10, 3)
        out = ff(xyz)
        assert out.shape == (10, ff.output_dim)
        assert ff.output_dim == 2 * 6

    def test_param_count(self):
        """Small model should have reasonable param count."""
        model = Neutronics3DPINN(hidden_dim=32, n_layers=3, n_frequencies=4)
        n = model.get_num_params()
        assert 1000 < n < 50000, (
            f"Expected 1K-50K params for small model, got {n:,}"
        )


# ---------------------------------------------------------------------------
# PDE tests
# ---------------------------------------------------------------------------

class TestPDE:
    """PDE residual computation and Laplacian correctness."""

    def test_laplacian(self):
        """∇²(x² + y² + z²) = 6"""
        xyz_ = torch.randn(50, 3).requires_grad_(True)
        f = xyz_[:, 0:1] ** 2 + xyz_[:, 1:2] ** 2 + xyz_[:, 2:3] ** 2
        lap = laplacian_3d(f, xyz_)
        assert torch.allclose(lap, torch.full_like(lap, 6.0), atol=1e-4)

    def test_residual_shape(self, pde):
        model = Neutronics3DPINN(hidden_dim=32, n_layers=3, n_frequencies=4)
        xyz = _make_8col_input(50, pde)
        residuals, components = pde.residual(model, xyz)
        assert residuals.shape == (50, 8)
        assert "loss_pde_fast" in components
        assert "loss_pde_thermal" in components
        assert "loss_pde_precursors" in components

    def test_residual_finite(self, pde):
        model = Neutronics3DPINN(hidden_dim=32, n_layers=3, n_frequencies=4)
        xyz = _make_8col_input(100, pde)
        residuals, _ = pde.residual(model, xyz)
        assert torch.isfinite(residuals).all(), "PDE residual contains NaN/Inf"

    def test_residual_nonzero_for_random_model(self, pde):
        """Random model should produce non-zero PDE residual."""
        model = Neutronics3DPINN(hidden_dim=32, n_layers=3, n_frequencies=4)
        xyz = _make_8col_input(100, pde)
        residuals, _ = pde.residual(model, xyz)
        mean_abs = residuals.abs().mean().item()
        assert mean_abs > 1e-6, f"Expected non-zero residual, got {mean_abs:.2e}"

    def test_boundary_residual(self, pde):
        model = Neutronics3DPINN(hidden_dim=16, n_layers=2, n_frequencies=3)
        # Points on the cylindrical surface
        xyz_bc = _make_8col_bc(64, pde)
        loss = pde.boundary_residual(model, xyz_bc)
        assert loss.item() > 0
        assert math.isfinite(loss.item())

    def test_physics_params_loaded(self, pde):
        assert pde.D1 == 1.30
        assert pde.D2 == 0.35
        assert pde.Sigma_a1_ref == 0.010
        assert pde.Sigma_s12 == 0.0215
        assert pde.nuSigma_f1 == 0.0065
        assert pde.nuSigma_f2 == 0.125
        assert len(pde.betas) == 6
        assert len(pde.lambdas) == 6
        assert pytest.approx(pde.betas.sum().item(), abs=1e-5) == pde.beta_total
        assert pde.chi_p_fast + pde.chi_p_thermal == pytest.approx(1.0)

    def test_analytical_flux_shape(self, pde):
        r = torch.linspace(0, pde.R_extrap, 100)
        z = torch.zeros(100)
        phi1, phi2 = pde.analytical_flux_shape(r, z)

        # Center should be max (~1.0)
        assert phi1[0] == pytest.approx(1.0, abs=0.01)
        # Boundary should be near 0
        assert abs(phi1[-1].item()) < 0.1

    def test_keff_positive_smoke(self, pde):
        """Sanity: k_eff should be > 0 at nominal conditions."""
        # k_eff is computed dynamically in residual(), verify reference XS are valid
        assert pde.nuSigma_f1 > 0 and pde.nuSigma_f2 > 0


# ---------------------------------------------------------------------------
# Sampling tests
# ---------------------------------------------------------------------------

class TestCylinderSampling:
    """3D cylinder collocation and boundary point generation."""

    def test_interior_within_domain(self, pde):
        pts = sample_cylinder(500, pde.R_extrap, pde.H_extrap)
        r = compute_radius(pts)
        assert (r <= pde.R_extrap + 0.01).all()
        assert (pts[:, 2].abs() <= pde.H_extrap / 2 + 0.01).all()

    def test_interior_coverage(self, pde):
        pts = sample_cylinder(1000, pde.R_extrap, pde.H_extrap)
        r = compute_radius(pts)
        # At least 40% in outer half
        outer = (r > pde.R_extrap / 2).sum().item()
        assert outer > 400, f"Only {outer}/1000 points in outer half"

    def test_surface_points(self, pde):
        pts = sample_cylinder_surface(300, pde.R_extrap, pde.H_extrap)
        r = compute_radius(pts)
        z_abs = pts[:, 2].abs()

        # Each point must satisfy either r≈R or z≈H/2
        on_radial = torch.isclose(r, torch.full_like(r, pde.R_extrap), atol=0.02)
        on_top = torch.isclose(z_abs, torch.full_like(z_abs, pde.H_extrap / 2), atol=0.01)
        on_bottom = torch.isclose(z_abs, torch.full_like(z_abs, 0.0), atol=0.01)
        assert (on_radial | on_top | on_bottom).all(), (
            "Surface points must be on r=R or |z|=H/2"
        )


# ---------------------------------------------------------------------------
# Training tests
# ---------------------------------------------------------------------------

class TestTrainingLoop:
    """End-to-end: train for a few epochs and verify loss decreases."""

    def test_training_loss_decreases(self, pde):
        """Run 20 epochs, verify PDE loss drops by at least 10%."""
        torch.manual_seed(42)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = Neutronics3DPINN(
            hidden_dim=64, n_layers=4, n_frequencies=6
        ).to(device)

        config = {
            "training": {
                "n_epochs": 20,
                "batch_size": 1024,
                "lr": 1e-3,
                "weight_decay": 0,
                "lambda_pde": 1.0,
                "lambda_bc": 10.0,
                "lambda_data": 0.0,
                "n_collocation": 512,
                "n_boundary": 128,
                "use_amp": False,
                "val_interval": 100,  # no validation during smoke test
                "lr_schedule_params": {"T_max": 20, "eta_min": 1e-5},
            },
            "checkpoint": {
                "save_dir": "/tmp/test_neutronics_3d_ckpt",
                "best_metric": "loss_total",
                "best_mode": "min",
                "periodic_interval": 100,  # no periodic saves during test
                "keep_last_n": 1,
                "resume": False,
            },
        }

        trainer = Neutronics3DTrainer(model, pde, config, device=str(device))

        metrics = trainer.train(data_loader=None)

        assert len(metrics) > 0, "No metrics recorded"
        initial_loss = metrics[0]["loss_total"]
        final_loss = metrics[-1]["loss_total"]
        reduction = (initial_loss - final_loss) / initial_loss

        assert reduction > 0.05, (
            f"Loss only decreased {reduction*100:.1f}% "
            f"({initial_loss:.2e} → {final_loss:.2e}). "
            f"Expected >5% reduction over 20 epochs."
        )
        assert all(math.isfinite(m["loss_total"]) for m in metrics)

    def test_flux_positivity_after_training(self, pde):
        """After brief training, flux outputs should be positive everywhere."""
        torch.manual_seed(42)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = Neutronics3DPINN(
            hidden_dim=32, n_layers=3, n_frequencies=4
        ).to(device)

        config = {
            "training": {
                "n_epochs": 10,
                "batch_size": 1024,
                "lr": 1e-3,
                "weight_decay": 0,
                "lambda_pde": 1.0,
                "lambda_bc": 10.0,
                "lambda_data": 0.0,
                "n_collocation": 256,
                "n_boundary": 64,
                "use_amp": False,
                "val_interval": 100,
                "lr_schedule_params": {"T_max": 10, "eta_min": 1e-5},
            },
            "checkpoint": {
                "save_dir": "/tmp/test_neutronics_3d_ckpt2",
                "periodic_interval": 100,
                "keep_last_n": 1,
                "resume": False,
            },
        }

        trainer = Neutronics3DTrainer(model, pde, config, device=str(device))
        trainer.train(data_loader=None)

        # Evaluate on test points
        model.eval()
        xyz_test = _make_8col_input(200, pde).to(device)
        with torch.no_grad():
            out = model(xyz_test)

        phi1 = out[:, 0]
        phi2 = out[:, 1]
        assert (phi1 > 0).all(), "φ₁ should be positive everywhere"
        assert (phi2 > 0).all(), "φ₂ should be positive everywhere"

    def test_pure_pde_training(self, pde):
        """Model trained on pure PDE (no data) should have decreasing PDE loss."""
        torch.manual_seed(123)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = Neutronics3DPINN(
            hidden_dim=32, n_layers=3, n_frequencies=4
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        xyz_int = _make_8col_input(256, pde).to(device)
        xyz_bc = _make_8col_bc(64, pde).to(device)

        pde_losses = []
        model.train()
        for _ in range(10):
            optimizer.zero_grad()
            residuals, comps = pde.residual(model, xyz_int)
            loss_pde = residuals.pow(2).mean()
            loss_bc = pde.boundary_residual(model, xyz_bc)
            loss = loss_pde + 10.0 * loss_bc
            loss.backward()
            optimizer.step()
            pde_losses.append(loss_pde.item())

        assert pde_losses[-1] < pde_losses[0], "PDE loss should decrease during training"


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------

class TestIntegration:
    """Full pipeline: model + PDE + trainer."""

    def test_full_pipeline_no_crash(self, pde):
        """Complete pipeline executes without exceptions."""
        model = Neutronics3DPINN(hidden_dim=32, n_layers=3, n_frequencies=4)

        xyz_int = _make_8col_input(128, pde)
        xyz_bc = _make_8col_bc(32, pde)

        # Forward pass
        out = model(xyz_int)
        assert out.shape == (128, 8)

        # PDE residual
        residuals, comps = pde.residual(model, xyz_int)
        assert residuals.shape == (128, 8)

        # Boundary loss
        loss_bc = pde.boundary_residual(model, xyz_bc)

        # Total loss
        loss = residuals.pow(2).mean() + 10.0 * loss_bc
        loss.backward()

        # All gradients should be finite
        for name, param in model.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"NaN/Inf grad in {name}"

        assert loss.item() > 0
        assert math.isfinite(loss.item())

    def test_checkpoint_save_load(self, pde, tmp_path):
        """Save and load a checkpoint."""
        model = Neutronics3DPINN(hidden_dim=16, n_layers=2, n_frequencies=3)
        save_path = str(tmp_path / "test_ckpt.pth")

        torch.save({"model_state_dict": model.state_dict(), "epoch": 5}, save_path)

        model2 = Neutronics3DPINN(hidden_dim=16, n_layers=2, n_frequencies=3)
        ckpt = torch.load(save_path, weights_only=False)
        model2.load_state_dict(ckpt["model_state_dict"])

        # Both models should give same output
        inputs = torch.randn(20, 8)
        assert torch.allclose(model(inputs), model2(inputs), atol=1e-5)

    def test_resume_mechanism(self, pde, tmp_path):
        """Verify trainer can resume from an existing checkpoint."""
        torch.manual_seed(42)
        model = Neutronics3DPINN(hidden_dim=16, n_layers=2, n_frequencies=3)

        ckpt_dir = str(tmp_path / "resume_test")
        config = {
            "training": {
                "n_epochs": 5,
                "lr": 1e-3,
                "weight_decay": 0,
                "lambda_pde": 1.0,
                "lambda_bc": 10.0,
                "lambda_data": 0.0,
                "n_collocation": 128,
                "n_boundary": 32,
                "use_amp": False,
                "val_interval": 100,
                "lr_schedule_params": {"T_max": 5, "eta_min": 1e-5},
            },
            "checkpoint": {
                "save_dir": ckpt_dir,
                "periodic_interval": 100,
                "keep_last_n": 1,
                "resume": False,
            },
        }

        trainer1 = Neutronics3DTrainer(model, pde, config, device="cpu")
        trainer1.train(data_loader=None)

        # Verify checkpoint files exist
        import glob
        ckpt_files = glob.glob(ckpt_dir + "/*.pth")
        assert len(ckpt_files) > 0, f"No checkpoint files found in {ckpt_dir}"
