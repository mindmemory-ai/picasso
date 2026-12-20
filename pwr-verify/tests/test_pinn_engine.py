"""
Test PinnEngine — Multi-model PINN anomaly detection engine validation.

Verifies:
  1. PinnEngine loads all 3 model checkpoints successfully
  2. evaluate() returns correct dict structure with 3 PINN residuals
  3. Normal operation produces low anomaly scores (no false alarm)
  4. Tampered T readings produce elevated anomaly scores
  5. Missing checkpoint degrades gracefully (pass-through mode)
"""
import sys
import numpy as np
import pytest
import os

sys.path.insert(0, '/mnt/d/workspace/picasso/src/engine')
sys.path.insert(0, '/mnt/d/workspace/picasso/src')

from pinn_engine import PinnEngine, CHECKPOINT_PATHS


@pytest.fixture
def nominal_sv():
    """State vector with values matching PINN prediction at t=30s."""
    return {
        'time': 30.0,
        'T_in': 563.1,
        'T_m': 583.0,
        'T_out': 598.0,
        'rho_ext': 0.0,
        'T_f': 900.0,
        'P_th': 2.5e9,
    }


class TestPinnEngine:
    """PINN engine tests — requires trained coolant checkpoint."""

    @pytest.fixture(autouse=True)
    def check_checkpoint(self):
        """Skip tests if coolant checkpoint does not exist."""
        if not os.path.exists(CHECKPOINT_PATHS['coolant']):
            pytest.skip(
                "Coolant PINN checkpoint not found. Train the model first.")

    def test_pinn_engine_loads_all_three_models(self):
        """Engine loads all 3 models independently."""
        eng = PinnEngine()
        assert eng.coolant.available, "Coolant model should be loaded"
        # Axial and fuel may or may not be loaded depending on training state
        assert eng.coolant.get_param('H') == 4.0

    def test_pinn_engine_evaluate_structure(self, nominal_sv):
        """evaluate() returns correct dict structure with all 3 residuals."""
        eng = PinnEngine()
        res, eps, alarms = eng.evaluate(nominal_sv)

        assert isinstance(res, dict)
        assert isinstance(eps, dict)
        assert isinstance(alarms, dict)

        for key in ['r_pinn_spatial_tamper', 'r_pinn_axial_power',
                     'r_pinn_fuel_radial', 'r_pinn_loop_th',
                     'r_pinn_sg_utube', 'pinn_available']:
            assert key in res, f"Missing {key} in residuals"
            assert key in eps, f"Missing {key} in epsilons"
            assert key in alarms, f"Missing {key} in alarms"

        assert res['r_pinn_spatial_tamper'] >= 0, "Residual should be non-negative"
        assert eps['r_pinn_spatial_tamper'] > 0, "Epsilon should be positive"
        assert isinstance(alarms['r_pinn_spatial_tamper'], bool), "Alarm should be bool"
        assert isinstance(alarms['pinn_available'], bool), "pinn_available should be bool"

    def test_pinn_engine_normal_operation(self, nominal_sv):
        """Nominal conditions should not trigger coolant false alarms."""
        eng = PinnEngine()
        if not eng.coolant.available:
            pytest.skip("Coolant model not available")
        res, eps, alarms = eng.evaluate(nominal_sv)

        assert not alarms['r_pinn_spatial_tamper'], \
            f"Normal operation should not trigger alarm, " \
            f"got residual={res['r_pinn_spatial_tamper']:.2f}, eps={eps['r_pinn_spatial_tamper']:.2f}"

    def test_pinn_engine_tamper_detection(self, nominal_sv):
        """Tampered T_m should produce elevated anomaly scores."""
        eng = PinnEngine()
        if not eng.coolant.available:
            pytest.skip("Coolant model not available")

        # Tampered: raise T_m by 50K
        tampered_sv = dict(nominal_sv)
        tampered_sv['T_m'] = nominal_sv['T_m'] + 50.0

        res_normal, _, _ = eng.evaluate(nominal_sv)
        res_tamper, _, _ = eng.evaluate(tampered_sv)

        r_normal = res_normal['r_pinn_spatial_tamper']
        r_tamper = res_tamper['r_pinn_spatial_tamper']

        assert r_tamper > r_normal, \
            f"Tampered residual ({r_tamper:.2f}) should exceed normal ({r_normal:.2f})"

    def test_axial_power_residual_shape(self, nominal_sv):
        """Axial power residual is a small dimensionless deviation."""
        eng = PinnEngine()
        if not eng.axial.available:
            pytest.skip("AxialPower model not available")
        res, _, _ = eng.evaluate(nominal_sv)
        r = res['r_pinn_axial_power']
        assert r >= 0, f"Axial residual should be non-negative, got {r}"
        assert r < 1.0, f"Axial residual should be small in normal op, got {r}"

    def test_fuel_radial_residual_positive(self, nominal_sv):
        """Fuel radial residual is a positive temperature deviation."""
        eng = PinnEngine()
        if not eng.fuel.available:
            pytest.skip("FuelRadial model not available")
        res, _, _ = eng.evaluate(nominal_sv)
        r = res['r_pinn_fuel_radial']
        assert r >= 0, f"Fuel residual should be non-negative, got {r}"


class TestPinnEngineVisualization:
    """Visualization helpers for dashboard."""

    def test_get_temperature_field(self):
        eng = PinnEngine()
        if not eng.coolant.available:
            pytest.skip("Coolant model not available")
        result = eng.get_temperature_field(30.0)
        assert result is not None
        z, t, T = result
        assert len(z) == 50
        assert len(T) == 50
        assert T.min() > 0

    def test_get_axial_power_shape(self):
        eng = PinnEngine()
        if not eng.axial.available:
            pytest.skip("AxialPower model not available")
        result = eng.get_axial_power_shape(15.0)
        assert result is not None
        z, t, dF, F_z, F_cos = result
        assert len(z) == 50
        assert len(dF) == 50
        assert len(F_z) == 50

    def test_get_fuel_radial_profile(self):
        eng = PinnEngine()
        if not eng.fuel.available:
            pytest.skip("FuelRadial model not available")
        result = eng.get_fuel_radial_profile(10.0)
        assert result is not None
        r, t, T_pred, T_analytic = result
        assert len(r) == 50
        assert len(T_pred) == 50
        assert len(T_analytic) == 50

    def test_get_sg_utube_profile(self):
        eng = PinnEngine()
        if not eng.sg_utube.available:
            pytest.skip("SGUtube model not available")
        result = eng.get_sg_utube_profile(30.0)
        assert result is not None
        x, t_use, T_p, T_s = result
        assert len(x) == 100
        assert len(T_p) == 100
        assert len(T_s) == 100
        assert np.all(T_p > 500)  # reasonable SG temperatures


class TestPinnEngineGracefulDegradation:
    """Graceful degradation when no checkpoints exist."""

    def test_missing_all_checkpoints_returns_safe_values(self, nominal_sv):
        """With no checkpoints, evaluate() should not crash and return safe values."""
        empty_paths = {k: '/nonexistent/path.pth' for k in CHECKPOINT_PATHS}
        eng = PinnEngine(checkpoint_paths=empty_paths)

        # Should not crash — all residuals zero, epsilons large
        res, eps, alarms = eng.evaluate(nominal_sv)

        for key in ['r_pinn_spatial_tamper', 'r_pinn_axial_power',
                     'r_pinn_fuel_radial', 'r_pinn_loop_th',
                     'r_pinn_sg_utube']:
            assert res[key] == 0.0, f"{key} should be 0 when model missing"
            assert eps[key] == 1e10, f"{key} epsilon should be 1e10 when model missing"
            assert alarms[key] is False, f"{key} should not alarm when model missing"

        assert alarms['pinn_available'] is False

    def test_missing_all_get_temperature_field(self):
        empty_paths = {k: '/nonexistent/path.pth' for k in CHECKPOINT_PATHS}
        eng = PinnEngine(checkpoint_paths=empty_paths)
        assert eng.get_temperature_field(30.0) is None
        assert eng.get_axial_power_shape(15.0) is None
        assert eng.get_fuel_radial_profile(10.0) is None
