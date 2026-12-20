"""
Quantitative Benchmark Tests — Task A.3.

Validates BenchmarkRunner: confusion matrices, coverage matrix,
parameter sweeps, detection boundaries, blind spot analysis.
"""
import sys
import numpy as np
sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
sys.path.insert(0, '/mnt/d/workspace/picasso/src/engine')
sys.path.insert(0, '/mnt/d/workspace/picasso/src/attacks')
sys.path.insert(0, '/mnt/d/workspace/picasso/src/evaluation')

from pwr_sim import PWRSolver
from benchmark import BenchmarkRunner, ProfileMetrics, BenchmarkResult
from attribution import ALL_RESIDUALS


# ============================================================
# Test 1: Baseline zero alarms
# ============================================================
def test_baseline_zero_alarms():
    print("\n--- Test 1: Baseline Zero Alarms ---")
    runner = BenchmarkRunner()
    result_df = runner.run_clean_baseline((0, 10), 0.01)

    n = len(result_df)
    start_idx = n // 10  # skip burn-in
    alarm_cols = [f'alarm_{rn[2:]}' for rn in ALL_RESIDUALS]

    total_alarms = 0
    for col in alarm_cols:
        total_alarms += int(np.sum(result_df[col].values[start_idx:]))

    total_checks = (n - start_idx) * len(ALL_RESIDUALS)
    fpr = total_alarms / max(total_checks, 1)

    assert fpr < 0.05, f"Baseline FPR {fpr:.4f} exceeds 5%"
    print(f"  PASS: Baseline FPR={fpr:.6f} ({total_alarms} alarms / {total_checks} checks)")


# ============================================================
# Test 2: Single attack detection rate > 80%
# ============================================================
def test_single_attack_detection_above_80pct():
    print("\n--- Test 2: Single Attack Detection > 80% ---")
    runner = BenchmarkRunner()
    m = runner.compute_profile_metrics('freeze_T_m', (0, 30), 0.01)

    assert m.tpr > 0.8, f"TPR={m.tpr:.3f} too low for freeze_T_m"
    assert len(m.detection_rates) > 0, "No detection rates computed"
    print(f"  PASS: TPR={m.tpr:.3f}, F1={m.f1:.3f}, "
          f"{len(m.detection_rates)} expected residuals detected")


# ============================================================
# Test 3: Coverage matrix shape and value range
# ============================================================
def test_coverage_matrix_shape_and_range():
    print("\n--- Test 3: Coverage Matrix Shape and Range ---")
    runner = BenchmarkRunner()
    coverage, pnames, rnames = runner.compute_coverage_matrix()

    n_profiles = len(runner._deterministic_profiles)
    assert coverage.shape == (n_profiles, len(ALL_RESIDUALS)), \
        f"Expected ({n_profiles}, {len(ALL_RESIDUALS)}), got {coverage.shape}"
    assert len(pnames) == n_profiles
    assert len(rnames) == len(ALL_RESIDUALS)

    assert coverage.min() >= 0.0, f"Negative coverage value: {coverage.min()}"
    assert coverage.max() <= 1.0, f"Coverage > 1.0: {coverage.max()}"
    print(f"  PASS: shape={coverage.shape}, range=[{coverage.min():.3f}, {coverage.max():.3f}]")


# ============================================================
# Test 4: At least some coverage values > 0
# ============================================================
def test_coverage_some_positive():
    print("\n--- Test 4: Coverage Has Positive Values ---")
    runner = BenchmarkRunner()
    coverage, _, _ = runner.compute_coverage_matrix()

    n_positive = np.sum(coverage > 0.1)
    assert n_positive > 0, "No residuals detected for any profile"
    print(f"  PASS: {n_positive} cells with detection rate > 10%")


# ============================================================
# Test 5: Parameter sweep monotonicity
# ============================================================
def test_parameter_sweep_monotonic():
    print("\n--- Test 5: Parameter Sweep Monotonicity ---")
    runner = BenchmarkRunner()

    # Use offset_steam_flow with delta sweep — larger delta should increase detection
    deltas = [5.0, 20.0, 80.0]
    sweep = runner.sweep_parameter('offset_steam_flow', 'delta', deltas,
                                   t_span=(0, 30), dt=0.01)

    rates = [s['detection_rate'] for s in sweep]
    print(f"  delta={deltas}, detection_rates={[f'{r:.3f}' for r in rates]}")

    # Detection rate should be non-decreasing with delta
    for i in range(len(rates) - 1):
        assert rates[i] <= rates[i + 1] + 0.05, \
            f"Detection rate decreased: {rates[i]:.3f} -> {rates[i+1]:.3f}"
    print("  PASS: Detection rate non-decreasing with attack magnitude")


# ============================================================
# Test 6: Detection boundary existence
# ============================================================
def test_detection_boundary_exists():
    print("\n--- Test 6: Detection Boundary Exists ---")
    runner = BenchmarkRunner()
    boundary = runner.find_detection_boundary(
        'offset_steam_flow', 'delta', (0.5, 200.0), max_iter=10)

    assert 'boundary' in boundary
    assert 'converged' in boundary
    assert boundary['boundary'] < 500.0, \
        f"Boundary at {boundary['boundary']:.1f} — no detection within range"

    detection_ok = boundary['detection_at_boundary'] > 0.4
    print(f"  boundary={boundary['boundary']:.2f}, "
          f"detection={boundary['detection_at_boundary']:.3f}, "
          f"converged={boundary['converged']}")
    assert detection_ok or boundary['converged'], \
        "Detection boundary not found within range"
    print("  PASS: Detection boundary found")


# ============================================================
# Test 7: Transient FPR below 20%
# ============================================================
def test_transient_fpr_below_threshold():
    print("\n--- Test 7: Transient FPR < 20% ---")
    runner = BenchmarkRunner()
    fpr = runner.compute_steady_state_fpr((0, 10), 0.01)

    assert fpr < 0.20, f"Transient FPR {fpr:.4f} >= 20%"
    print(f"  PASS: FPR={fpr:.6f} < 20%")


# ============================================================
# Test 8: Blind spot report structure completeness
# ============================================================
def test_blind_spot_report_structure():
    print("\n--- Test 8: Blind Spot Report Structure Completeness ---")
    runner = BenchmarkRunner()
    bs = runner.generate_blind_spot_report()

    required_keys = ['never_firing_residuals', 'weak_detection_profiles',
                     'narrow_coverage_residuals', 'residual_alert_rates']
    for key in required_keys:
        assert key in bs, f"Missing key '{key}' in blind spot report"

    assert isinstance(bs['never_firing_residuals'], list)
    assert isinstance(bs['weak_detection_profiles'], list)
    assert isinstance(bs['narrow_coverage_residuals'], list)
    assert isinstance(bs['residual_alert_rates'], dict)
    assert len(bs['residual_alert_rates']) == len(ALL_RESIDUALS), \
        f"Expected {len(ALL_RESIDUALS)} residuals in alert rates, got {len(bs['residual_alert_rates'])}"

    for wdp in bs['weak_detection_profiles']:
        assert 'profile' in wdp
        assert 'avg_expected_detection_rate' in wdp
        assert 'expected_residuals' in wdp

    print(f"  never_firing: {len(bs['never_firing_residuals'])}")
    print(f"  weak_profiles: {len(bs['weak_detection_profiles'])}")
    print(f"  narrow_coverage: {len(bs['narrow_coverage_residuals'])}")
    print("  PASS: Blind spot report structure complete")


# ============================================================
# Test 9: End-to-end latency benchmark
# ============================================================
def test_end_to_end_latency():
    print("\n--- Test 9: End-to-End Latency ---")
    runner = BenchmarkRunner()
    result = runner.measure_end_to_end_latency(n_timesteps=100, t_span=(0, 10), dt=0.01)

    assert result['n_timesteps'] == 100, \
        f"Expected 100 timesteps, got {result['n_timesteps']}"
    assert result['n_residuals'] == len(ALL_RESIDUALS), \
        f"Expected {len(ALL_RESIDUALS)} residuals, got {result['n_residuals']}"
    assert result['avg_ms_per_step'] < 500.0, \
        f"Latency {result['avg_ms_per_step']:.1f} ms/step exceeds 500ms"

    print(f"  Total time: {result['total_time_s']:.3f}s")
    print(f"  Avg latency: {result['avg_ms_per_step']:.1f} ms/step")
    print(f"  Throughput: {result['residuals_per_second']:.0f} residuals/s")
    print(f"  PASS: Latency {result['avg_ms_per_step']:.1f} ms < 500 ms")


if __name__ == "__main__":
    print("=" * 60)
    print("Benchmark — Test Suite")
    print("=" * 60)
    test_baseline_zero_alarms()
    test_single_attack_detection_above_80pct()
    test_coverage_matrix_shape_and_range()
    test_coverage_some_positive()
    test_parameter_sweep_monotonic()
    test_detection_boundary_exists()
    test_transient_fpr_below_threshold()
    test_blind_spot_report_structure()
    test_end_to_end_latency()
    print("\n" + "=" * 60)
    print("All tests passed.")
