"""
Test Backend Adapter Framework — Core contract, loader, registry, and PyRK integration.

Verifies:
  1. BackendAdapter ABC contract enforcement
  2. VariableMapper with all 3 transform layers
  3. BackendRegistry register/create/list/get
  4. Capability-based residual gating
  5. PyRKAdapter produces valid sv dict matching engine expectations
  6. YAML config loading and validation
"""
import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'simulator'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'backends'))

from backends.base import BackendAdapter, CANONICAL_SV_KEYS
from backends.loader import VariableMapper, load_backend_config, load_derived_function
from backends.registry import BackendRegistry
from backends.py_rk import PyRKAdapter


# ============================================================
# Test 1: ABC contract enforcement
# ============================================================
def test_abc_contract():
    """BackendAdapter requires generate/extract/get_capabilities."""
    print("\n--- Test 1: ABC Contract ---")

    try:
        class IncompleteAdapter(BackendAdapter):
            pass
        IncompleteAdapter(name="bad")
        assert False, "Should have raised TypeError"
    except TypeError:
        print("  PASS: Incomplete adapter raises TypeError")

    # Verify CANONICAL_SV_KEYS contains expected core keys
    core_keys = {'time', 'P_th', 'T_f', 'T_m', 'T_in', 'T_out',
                 'mdot_M', 'mdot_steam', 'P_elec', 'P_sg', 'T_sat',
                 'P_rcp', 'T_cold_leg', 'T_hot_leg', 'pump_head'}
    assert core_keys.issubset(CANONICAL_SV_KEYS), \
        f"Missing core keys: {core_keys - CANONICAL_SV_KEYS}"
    print(f"  PASS: CANONICAL_SV_KEYS has {len(CANONICAL_SV_KEYS)} keys "
          f"including {len(core_keys)} core keys")


# ============================================================
# Test 2: VariableMapper — Layer 1 (rename + scale/offset)
# ============================================================
def test_variable_mapper_layer1():
    """Direct key mapping with scale/offset."""
    print("\n--- Test 2: VariableMapper Layer 1 ---")

    mappings = [
        {'sv_key': 'T_m', 'source': 'temp_moderator', 'scale': 1.0, 'offset': 0.0},
        {'sv_key': 'P_th', 'source': 'power_th', 'scale': 1e-6, 'offset': 0.0},
        {'sv_key': 'T_celsius', 'source': 'temp_kelvin', 'scale': 1.0, 'offset': -273.15},
        {'sv_key': 'with_fallback', 'source': 'nonexistent', 'fallback': 42.0},
    ]

    mapper = VariableMapper(mappings)
    native = {'temp_moderator': 583.0, 'power_th': 2775e6, 'temp_kelvin': 583.0}
    sv = mapper.extract(native)

    assert sv['T_m'] == 583.0, f"Expected 583.0, got {sv['T_m']}"
    assert sv['P_th'] == 2775.0, f"Expected 2775.0, got {sv['P_th']}"
    assert sv['T_celsius'] == pytest.approx(309.85, abs=0.1), \
        f"Expected ~309.85, got {sv['T_celsius']}"
    assert sv['with_fallback'] == 42.0, "Fallback should be used"
    print(f"  PASS: T_m={sv['T_m']}, P_th={sv['P_th']}, T_celsius={sv['T_celsius']:.1f}, "
          f"fallback={sv['with_fallback']}")


# ============================================================
# Test 3: VariableMapper — Layer 2 (built-in transforms)
# ============================================================
def test_variable_mapper_layer2():
    """Built-in transforms: difference, sum, ratio, product."""
    print("\n--- Test 3: VariableMapper Layer 2 — Transforms ---")

    mappings = [
        {'sv_key': 'dT', 'source': 'T_out', 'transform': 'difference',
         'transform_source': 'T_in'},
        {'sv_key': 'total_mdot', 'source': 'mdot_M', 'transform': 'sum',
         'transform_source': 'mdot_steam'},
    ]

    mapper = VariableMapper(mappings)
    native = {'T_out': 591.0, 'T_in': 563.0, 'mdot_M': 18000.0, 'mdot_steam': 1850.0}
    sv = mapper.extract(native)

    assert sv['dT'] == pytest.approx(28.0, abs=0.1), f"Expected dT=28, got {sv['dT']}"
    assert sv['total_mdot'] == pytest.approx(19850.0, abs=1.0), \
        f"Expected 19850, got {sv['total_mdot']}"
    print(f"  PASS: dT={sv['dT']}, total_mdot={sv['total_mdot']}")


# ============================================================
# Test 4: VariableMapper — Layer 3 (derived functions)
# ============================================================
def test_variable_mapper_layer3():
    """Derived variable functions loaded via importlib."""
    print("\n--- Test 4: VariableMapper Layer 3 — Derived Functions ---")

    def compute_dT(native_data, params):
        return native_data['T_out'] - native_data['T_in']

    def compute_power_density(native_data, params):
        P_th = native_data.get('P_th', 2775e6)
        volume = params.get('core_volume', 30.0)
        return P_th / volume

    mappings = [
        {'sv_key': 'dT_core', 'source': 'derived:compute_dT'},
        {'sv_key': 'power_density', 'source': 'derived:compute_power_density',
         'params': {'core_volume': 30.0}},
    ]

    derived_funcs = {
        'compute_dT': compute_dT,
        'compute_power_density': compute_power_density,
    }

    mapper = VariableMapper(mappings, derived_funcs=derived_funcs)
    native = {'T_out': 591.0, 'T_in': 563.0, 'P_th': 2775e6}
    sv = mapper.extract(native)

    assert sv['dT_core'] == pytest.approx(28.0, abs=0.1)
    assert sv['power_density'] == pytest.approx(92.5e6, abs=0.1e6), \
        f"Expected ~92.5e6, got {sv['power_density']}"
    print(f"  PASS: dT_core={sv['dT_core']}, power_density={sv['power_density']:.2e}")


# ============================================================
# Test 5: BackendRegistry
# ============================================================
def test_registry():
    """Register, create, list, get, and error handling."""
    print("\n--- Test 5: BackendRegistry ---")

    # Clear any prior registrations
    BackendRegistry._entries.clear()

    BackendRegistry.register('py_rk', PyRKAdapter,
                             description='Test PWR solver',
                             config_path='src/backends/py_rk/config.yaml')

    assert len(BackendRegistry.list_backends()) == 1
    assert BackendRegistry.get('py_rk') is not None
    assert BackendRegistry.get('nonexistent') is None
    assert BackendRegistry.get_adapter_class('py_rk') is PyRKAdapter

    # Create instance
    adapter = BackendRegistry.create('py_rk')
    assert isinstance(adapter, PyRKAdapter)
    assert adapter.name == 'py_rk'

    # Error: unknown backend
    try:
        BackendRegistry.create('nonexistent')
        assert False, "Should raise KeyError"
    except KeyError as e:
        assert 'nonexistent' in str(e)

    print(f"  PASS: {BackendRegistry.list_backends()}, adapter created, KeyError works")


# ============================================================
# Test 6: Capability-based residual gating
# ============================================================
def test_capability_gating():
    """Backend declares capabilities; residuals without required keys are disabled."""
    print("\n--- Test 6: Capability Gating ---")

    all_residuals = {
        'r_mass': {'mdot_fw', 'mdot_steam'},
        'r_core': {'P_th', 'T_f', 'T_m'},
        'r_cool': {'P_th', 'mdot_M', 'T_out', 'T_in'},
        'r_T_axial': {'T_f_bottom', 'T_f_mid', 'T_f_top', 'T_m'},
        'r_pump': {'pump_head', 'mdot_M'},
    }

    # Full backend (PyRK) — all enabled
    full_adapter = PyRKAdapter(name="test_full")
    enabled = full_adapter.get_enabled_residuals(all_residuals)
    assert enabled == set(all_residuals.keys()), \
        f"Full backend should enable all residuals, missing: {set(all_residuals.keys()) - enabled}"
    print(f"  Full backend: {len(enabled)}/{len(all_residuals)} residuals enabled")

    # Neutron-only backend — only residuals needing P_th + T_f + T_m
    class NeutronOnlyAdapter(BackendAdapter):
        def generate(self, **kw): return {}
        def extract(self, d): return d
        def get_capabilities(self): return {'P_th', 'T_f', 'T_m', 'time'}

    neutron = NeutronOnlyAdapter(name="neutron_only")
    enabled_n = neutron.get_enabled_residuals(all_residuals)
    assert 'r_core' in enabled_n, "r_core should be enabled (has P_th,T_f,T_m)"
    assert 'r_mass' not in enabled_n, "r_mass should be disabled (missing mdot_fw,mdot_steam)"
    assert 'r_cool' not in enabled_n, "r_cool should be disabled (missing mdot_M,T_out,T_in)"
    print(f"  Neutron-only backend: {len(enabled_n)}/{len(all_residuals)} residuals enabled")
    print(f"  Enabled: {sorted(enabled_n)}")
    print("  PASS: Capability gating works correctly")


# ============================================================
# Test 7: PyRKAdapter sv dict validity
# ============================================================
def test_pyrk_adapter_sv_validity():
    """PyRKAdapter produces sv dict that matches engine expectations."""
    print("\n--- Test 7: PyRKAdapter sv Dict Validity ---")

    adapter = PyRKAdapter(name="test_pyrk")
    df = adapter.generate(t_span=(0, 10), dt=0.01)

    # Test multiple timesteps
    for idx in [0, 100, 500]:
        sv = adapter.extract_at(idx)

        # All values must be numeric
        for key, val in sv.items():
            assert isinstance(val, (int, float)), \
                f"Key '{key}' has non-numeric value: {type(val)}"
            assert np.isfinite(val), f"Key '{key}' has non-finite value: {val}"

        # Core engine requirements
        assert sv['P_th'] > 0, f"P_th must be positive: {sv['P_th']}"
        assert sv['T_f'] > sv['T_m'], f"T_f ({sv['T_f']}) > T_m ({sv['T_m']})"
        assert sv['T_out'] > sv['T_in'], f"T_out ({sv['T_out']}) > T_in ({sv['T_in']})"
        assert sv['mdot_M'] > 0, f"mdot_M must be positive: {sv['mdot_M']}"
        assert sv['T_cold_leg'] < sv['T_hot_leg'], \
            f"T_cold_leg ({sv['T_cold_leg']}) < T_hot_leg ({sv['T_hot_leg']})"

    print(f"  PASS: All sv values numeric and physically valid at 3 timesteps")
    print(f"  Timestep 100: P_th={sv['P_th']:.2e}, T_m={sv['T_m']:.1f}, "
          f"T_out={sv['T_out']:.1f}")


# ============================================================
# Test 8: YAML config loading
# ============================================================
def test_yaml_config_loading():
    """Backend config YAML loads correctly with mappings."""
    print("\n--- Test 8: YAML Config Loading ---")

    config_path = os.path.join(os.path.dirname(__file__), '..', 'src',
                               'backends', 'py_rk', 'config.yaml')

    if not os.path.exists(config_path):
        print(f"  SKIP: config not found at {config_path}")
        return

    cfg = load_backend_config(config_path)
    assert cfg['name'] == 'py_rk'
    assert 'mappings' in cfg
    assert len(cfg['mappings']) >= 30, \
        f"Expected >=30 mappings, got {len(cfg['mappings'])}"

    # Verify each mapping has sv_key and source
    for entry in cfg['mappings']:
        assert 'sv_key' in entry, f"Missing sv_key in {entry}"
        assert 'source' in entry, f"Missing source in {entry}"

    print(f"  PASS: Config '{cfg['name']}' with {len(cfg['mappings'])} mappings")


# ============================================================
# Test 9: Engine integration — residuals on adapter sv
# ============================================================
def test_engine_integration():
    """All 4 core engines accept PyRKAdapter sv dict without errors."""
    print("\n--- Test 9: Engine Integration ---")

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'engine'))
    from residual_engine import ResidualEngine
    from dynamic_response import DynamicResponseEngine
    from spatial_coupling import SpatialCouplingEngine
    from equipment import EquipmentEngine

    adapter = PyRKAdapter(name="test_engine")
    adapter.generate(t_span=(0, 10), dt=0.01)

    eng = ResidualEngine()
    dyn_eng = DynamicResponseEngine()
    spat_eng = SpatialCouplingEngine()
    equip_eng = EquipmentEngine()

    prev_sv = None
    for idx in range(50, 200):
        sv = adapter.extract_at(idx)
        dt = 0.01

        # Each engine must not raise
        r1, e1, a1 = eng.evaluate(sv)
        if prev_sv:
            r2, e2, a2 = dyn_eng.evaluate(sv, prev_sv, dt)
        r3, e3, a3 = spat_eng.evaluate(sv)
        r4, e4, a4 = equip_eng.evaluate(sv)
        prev_sv = sv

    # Verify some residuals are nonzero (physical residuals should have small values)
    assert r1['r_mass'] < 1e6, f"r_mass too large: {r1['r_mass']}"
    assert r1['r_core'] < 1e9, f"r_core too large: {r1['r_core']}"

    print(f"  PASS: All 4 engines processed 150 timesteps without errors")
    print(f"  Sample residuals: r_mass={r1['r_mass']:.2e}, r_core={r1['r_core']:.2e}, "
          f"r_cool={r1['r_cool']:.2e}")


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Backend Adapter — Test Suite")
    print("=" * 60)
    test_abc_contract()
    test_variable_mapper_layer1()
    test_variable_mapper_layer2()
    test_variable_mapper_layer3()
    test_registry()
    test_capability_gating()
    test_pyrk_adapter_sv_validity()
    test_yaml_config_loading()
    test_engine_integration()
    print("\n" + "=" * 60)
    print("All tests passed.")
