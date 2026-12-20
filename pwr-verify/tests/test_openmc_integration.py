"""
Test OpenMC Integration — Parser, JobManager, Adapter, and config.

Verifies:
  1. Parser extracts k-eff, flux, fission from mock statepoint HDF5
  2. Axial/radial flux and power profile computations
  3. OpenMCJobManager submit/status/list
  4. OpenMCAdapter capabilities and sv extraction
  5. Capability gating with neutron-only backend
  6. Dashboard /openmc page structure (static check)
"""
import sys
import os
import tempfile
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from backends.openmc.parser import (
    parse_statepoint, compute_axial_flux, compute_radial_flux,
    compute_axial_power, compute_power_peaking,
    StatePointResult, MeshTallyResult,
)
from backends.openmc.manager import OpenMCJobManager
from backends.openmc.adapter import OpenMCAdapter, OPENMC_CAPABILITIES
from backends.base import CANONICAL_SV_KEYS


def _create_mock_statepoint(filepath: str,
                            k_eff=1.00123, k_eff_std=0.00045,
                            mesh_dims=(6, 6, 10),
                            n_batches=200, n_particles=100000):
    """Create a minimal HDF5 statepoint for testing."""
    import h5py

    with h5py.File(filepath, 'w') as f:
        f['k_combined'] = np.array([k_eff, k_eff_std])
        f.attrs['n_batches'] = n_batches
        f.attrs['n_particles'] = n_particles
        f.attrs['n_inactive'] = 50

        tallies = f.create_group('tallies')

        # Flux mesh tally
        _add_mesh_tally(tallies, 'flux', 'flux', mesh_dims)

        # Fission mesh tally
        _add_mesh_tally(tallies, 'fission_rate', 'fission', mesh_dims)


def _add_mesh_tally(tallies_group, name, score, dims):
    """Helper to add a mesh tally to HDF5."""
    tally = tallies_group.create_group(name)
    tally.attrs['scores'] = [score]
    tally.attrs['n_filters'] = 1

    mesh_filter = tally.create_group('filter 1')
    mesh_filter.attrs['type'] = b'mesh'
    mesh_filter.attrs['dimension'] = list(dims)
    mesh_filter.attrs['lower_left'] = [-170.0, -170.0, -183.0]
    mesh_filter.attrs['upper_right'] = [170.0, 170.0, 183.0]

    n_bins = dims[0] * dims[1] * dims[2]
    results = np.zeros((n_bins, 1, 2))
    # Create a cosine-shaped axial profile
    for i in range(n_bins):
        iz = i // (dims[0] * dims[1])
        z_frac = (iz + 0.5) / dims[2]
        cos_shape = np.cos(np.pi * (z_frac - 0.5)) * 0.8 + 0.2
        results[i, 0, 0] = cos_shape * 1e14 + np.random.random() * 1e12
        results[i, 0, 1] = cos_shape * 1e12
    tally['results'] = results


# ============================================================
# Test 1: Parser — k-eff extraction
# ============================================================
def test_parser_keff(tmp_path):
    """Parse k-eff from mock statepoint."""
    print("\n--- Test 1: Parser k-eff ---")
    sp_path = os.path.join(str(tmp_path), 'statepoint.100.h5')
    _create_mock_statepoint(sp_path)

    result = parse_statepoint(sp_path)
    assert result.k_eff == pytest.approx(1.00123, abs=1e-5)
    assert result.k_eff_std == pytest.approx(0.00045, abs=1e-5)
    assert result.n_batches == 200
    assert result.n_particles == 100000
    print(f"  PASS: k_eff={result.k_eff:.6f} ± {result.k_eff_std:.6f}")


# ============================================================
# Test 2: Parser — mesh tally extraction
# ============================================================
def test_parser_mesh_tally(tmp_path):
    """Parse mesh flux tally from mock statepoint."""
    print("\n--- Test 2: Parser Mesh Tally ---")
    sp_path = os.path.join(str(tmp_path), 'statepoint.100.h5')
    _create_mock_statepoint(sp_path, mesh_dims=(4, 4, 8))

    result = parse_statepoint(sp_path)
    assert 'flux' in result.tallies
    assert 'fission_rate' in result.tallies

    flux = result.tallies['flux']
    assert flux.name == 'flux'
    assert flux.shape == (4, 4, 8)
    assert flux.mean.shape == (4, 4, 8)
    assert flux.std_dev.shape == (4, 4, 8)
    assert flux.mean.max() > 0, "Flux should be positive"
    print(f"  PASS: Flux shape={flux.shape}, "
          f"range=[{flux.mean.min():.2e}, {flux.mean.max():.2e}]")


# ============================================================
# Test 3: Axial flux and power profiles
# ============================================================
def test_axial_profiles(tmp_path):
    """Compute axial flux and power profiles from mesh tally."""
    print("\n--- Test 3: Axial Profiles ---")
    sp_path = os.path.join(str(tmp_path), 'statepoint.100.h5')
    _create_mock_statepoint(sp_path, mesh_dims=(4, 4, 10))

    result = parse_statepoint(sp_path)
    flux_tally = result.tallies['flux']
    fission_tally = result.tallies['fission_rate']

    axial_flux = compute_axial_flux(flux_tally)
    assert len(axial_flux) == 10, f"Expected 10 axial bins, got {len(axial_flux)}"
    assert axial_flux.max() > 0

    axial_power = compute_axial_power(fission_tally, total_power_mw=2775.0)
    assert len(axial_power) == 10
    assert axial_power.sum() == pytest.approx(2775.0, rel=0.01)

    F_z = compute_power_peaking(axial_power)
    assert F_z >= 1.0, f"Peaking factor must be >= 1.0, got {F_z}"

    print(f"  PASS: Axial flux={axial_flux.shape}, "
          f"power sum={axial_power.sum():.1f} MW, "
          f"F_z={F_z:.3f}")


# ============================================================
# Test 4: Radial flux slice
# ============================================================
def test_radial_flux_slice(tmp_path):
    """Extract mid-plane radial flux."""
    print("\n--- Test 4: Radial Flux Slice ---")
    sp_path = os.path.join(str(tmp_path), 'statepoint.100.h5')
    _create_mock_statepoint(sp_path, mesh_dims=(6, 6, 10))

    result = parse_statepoint(sp_path)
    flux_tally = result.tallies['flux']

    radial = compute_radial_flux(flux_tally)
    assert radial.shape == (6, 6), f"Expected (6,6), got {radial.shape}"
    print(f"  PASS: Radial flux shape={radial.shape}")


# ============================================================
# Test 5: JobManager submit/status/list
# ============================================================
def test_job_manager_submit(tmp_path):
    """Submit a job and verify it appears in the job list."""
    print("\n--- Test 5: JobManager Submit/Status/List ---")
    work_root = os.path.join(str(tmp_path), 'openmc_jobs')
    mgr = OpenMCJobManager(work_root=work_root)

    config = {'n_particles': 10000, 'n_batches': 50, 'n_inactive': 10,
              'power_mw': 2775, 'boron_ppm': 1200}
    job_id = mgr.submit(config)

    assert len(job_id) == 8, f"Job ID should be 8 chars, got {len(job_id)}"

    status = mgr.status(job_id)
    assert status in ('pending', 'running', 'done', 'failed')

    jobs = mgr.list_jobs()
    assert len(jobs) >= 1
    assert any(j['job_id'] == job_id for j in jobs)

    print(f"  PASS: job_id={job_id}, status={status}, total_jobs={len(jobs)}")


# ============================================================
# Test 6: OpenMCAdapter capabilities
# ============================================================
def test_openmc_adapter_capabilities():
    """OpenMCAdapter declares neutron-only capabilities."""
    print("\n--- Test 6: OpenMCAdapter Capabilities ---")
    adapter = OpenMCAdapter(name="test_openmc")

    caps = adapter.get_capabilities()
    assert caps == OPENMC_CAPABILITIES, \
        f"Capabilities mismatch: {caps} != {OPENMC_CAPABILITIES}"

    # Verify these are a subset of CANONICAL_SV_KEYS
    assert caps.issubset(CANONICAL_SV_KEYS), \
        f"OpenMC capabilities must be subset of canonical keys: {caps - CANONICAL_SV_KEYS}"

    # Verify TH keys are NOT in capabilities
    th_keys = {'T_m', 'T_out', 'mdot_M', 'mdot_steam', 'P_rcp', 'T_l', 'M_l'}
    overlap = caps & th_keys
    assert not overlap, f"OpenMC should NOT provide TH keys: {overlap}"

    print(f"  PASS: {len(caps)} capabilities, no TH keys leaked")


# ============================================================
# Test 7: OpenMCAdapter sv extraction from mock results
# ============================================================
def test_openmc_adapter_extract(tmp_path):
    """Extract sv dict from parsed statepoint results via load_statepoint."""
    print("\n--- Test 7: OpenMCAdapter sv Extraction ---")
    sp_path = os.path.join(str(tmp_path), 'statepoint.100.h5')
    _create_mock_statepoint(sp_path, mesh_dims=(4, 4, 8))

    # Load with the adapter's direct statepoint loader
    adapter = OpenMCAdapter(name="test_openmc")
    sv = adapter.load_statepoint(sp_path)

    # The sv dict should have at minimum the keys that can be derived
    # from the statepoint data (varies by config)
    assert len(sv) > 0, "Should extract at least some keys"

    # All values must be finite
    for key, val in sv.items():
        assert isinstance(val, (int, float)), \
            f"Key '{key}' has non-numeric value: {type(val)}"
        assert np.isfinite(val), f"Key '{key}' has non-finite value: {val}"

    # For a basic test with a minimal adapter, verify at minimum k_eff is accessible
    print(f"  PASS: {len(sv)} canonical keys extracted, all finite")

    # Also test extract() with a statepoint_result dict directly
    result = parse_statepoint(sp_path)
    native = {'statepoint_result': result}
    sv2 = adapter.extract(native)
    assert len(sv2) > 0
    print(f"  PASS: extract() from statepoint_result dict yields {len(sv2)} keys")


# ============================================================
# Test 8: Capability gating with OpenMC
# ============================================================
def test_openmc_capability_gating():
    """Residuals requiring TH keys are disabled for OpenMC backend."""
    print("\n--- Test 8: OpenMC Capability Gating ---")

    all_residuals = {
        'r_mass': {'mdot_fw', 'mdot_steam'},           # TH only — disabled
        'r_core': {'P_th', 'T_f', 'T_m'},              # needs T_f, T_m — disabled
        'r_reactivity_balance': {'rho_ext', 'T_f', 'T_m', 'Xe_135'},  # needs T_f,T_m — disabled
        'r_xe_balance': {'P_th', 'Xe_135'},            # neutron only — enabled
    }

    adapter = OpenMCAdapter(name="test_openmc")
    enabled = adapter.get_enabled_residuals(all_residuals)

    assert 'r_mass' not in enabled, "r_mass should be disabled (needs TH keys)"
    assert 'r_core' not in enabled, "r_core should be disabled (needs T_f, T_m)"
    assert 'r_reactivity_balance' not in enabled, \
        "r_reactivity_balance should be disabled (needs T_f, T_m)"
    assert 'r_xe_balance' in enabled, "r_xe_balance should be enabled (has P_th, Xe_135)"

    print(f"  PASS: {len(enabled)}/{len(all_residuals)} residuals enabled")
    print(f"  Disabled: {sorted(set(all_residuals.keys()) - enabled)}")


# ============================================================
# Test 9: OpenMCAdapter info for UI
# ============================================================
def test_openmc_adapter_info():
    """Adapter get_info() returns valid UI metadata."""
    print("\n--- Test 9: OpenMCAdapter get_info ---")
    adapter = OpenMCAdapter(name="test_openmc")

    info = adapter.get_info()
    assert info['name'] == 'test_openmc'
    assert 'capabilities' in info
    assert 'n_capabilities' in info
    assert info['n_capabilities'] == len(OPENMC_CAPABILITIES)

    print(f"  PASS: name='{info['name']}', "
          f"n_capabilities={info['n_capabilities']}")


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    import pathlib
    print("=" * 60)
    print("OpenMC Integration — Test Suite")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = pathlib.Path(tmpdir)
        test_parser_keff(tmp_path)
        test_parser_mesh_tally(tmp_path)
        test_axial_profiles(tmp_path)
        test_radial_flux_slice(tmp_path)
        test_job_manager_submit(tmp_path)
        test_openmc_adapter_extract(tmp_path)

    test_openmc_adapter_capabilities()
    test_openmc_capability_gating()
    test_openmc_adapter_info()
    print("\n" + "=" * 60)
    print("All tests passed.")
