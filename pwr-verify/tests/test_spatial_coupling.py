"""
Test Spatial Coupling Engine — Module 3 validation.

Verifies:
  1. At steady-state, all spatial residuals are near zero
  2. Temperature reversal attack triggers r_T_mono
  3. Flat axial profile attack triggers r_T_axial
"""
import sys; sys.path.insert(0,'/mnt/d/workspace/picasso/src/simulator'); sys.path.insert(0,'/mnt/d/workspace/picasso/src/engine'); sys.path.insert(0,'/mnt/d/workspace/picasso/src/attacks')
from pwr_sim import PWRSolver, recompute_spatial_columns
from spatial_coupling import SpatialCouplingEngine
from injector import AttackInjector
import numpy as np


def evaluate_over_time(df, engine):
    alarm_count = {}
    for i in range(1, len(df)):
        sv = {col: float(df.iloc[i][col]) for col in df.columns}
        _, _, alms = engine.evaluate(sv)
        for k, v in alms.items():
            alarm_count[k] = alarm_count.get(k, 0) + int(v)
    return alarm_count


def test_steady_state():
    print("\n--- Test 1: Steady-State ---")
    solver = PWRSolver()
    df = solver.simulate(t_span=(0, 10), dt=0.01)
    eng = SpatialCouplingEngine()
    alarms = evaluate_over_time(df, eng)

    n = len(df) - 1
    for name, count in alarms.items():
        rate = count / n * 100
        status = "PASS" if rate < 1.0 else "FAIL"
        print(f"  {name}: {count}/{n} = {rate:.2f}% [{status}]")
        assert rate < 1.0, f"{name} alarm rate too high: {rate:.1f}%"
    print("  PASS: All spatial residuals quiet at steady-state")


def test_reverse_temperature():
    print("\n--- Test 2: Temperature Reversal Attack ---")
    solver = PWRSolver()
    clean_df = solver.simulate(t_span=(0, 20), dt=0.01)
    injector = AttackInjector()
    tainted = injector.apply(clean_df, 'reverse_T_flow')
    prof = injector.get_profile('reverse_T_flow')
    attacked_cols = {a.sensor for a in prof.actions}
    tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

    eng = SpatialCouplingEngine()
    alarms = evaluate_over_time(tainted, eng)

    n = len(tainted) - 1
    for name, count in alarms.items():
        rate = count / n * 100
        print(f"  {name}: {count}/{n} = {rate:.2f}%")
    assert alarms.get('r_T_mono', 0) > 0, "r_T_mono should detect temperature reversal"
    print("  PASS: r_T_mono detected temperature reversal")


def test_flat_axial():
    print("\n--- Test 3: Flat Axial Profile Attack ---")
    solver = PWRSolver()
    clean_df = solver.simulate(t_span=(0, 20), dt=0.01)
    injector = AttackInjector()
    tainted = injector.apply(clean_df, 'flat_axial')
    prof = injector.get_profile('flat_axial')
    attacked_cols = {a.sensor for a in prof.actions}
    tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

    eng = SpatialCouplingEngine()
    alarms = evaluate_over_time(tainted, eng)

    n = len(tainted) - 1
    for name, count in alarms.items():
        rate = count / n * 100
        print(f"  {name}: {count}/{n} = {rate:.2f}%")
    assert alarms.get('r_T_axial', 0) > 0, "r_T_axial should detect flat axial profile"
    print("  PASS: r_T_axial detected flat axial profile")


if __name__ == "__main__":
    print("=" * 60)
    print("Spatial Coupling Engine — Test Suite")
    print("=" * 60)
    test_steady_state()
    test_reverse_temperature()
    test_flat_axial()
    print("\n" + "=" * 60)
    print("All tests passed.")
