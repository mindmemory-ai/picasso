"""
Test Equipment Characteristics Engine — Module 4 validation.

Verifies:
  1. At steady-state, all equipment residuals are near zero
  2. Pump curve violation attack triggers r_pump
  3. SG fouling attack triggers r_U_sg
"""
import sys; sys.path.insert(0,'/mnt/d/workspace/picasso/src/simulator'); sys.path.insert(0,'/mnt/d/workspace/picasso/src/engine'); sys.path.insert(0,'/mnt/d/workspace/picasso/src/attacks')
from pwr_sim import PWRSolver, recompute_spatial_columns
from equipment import EquipmentEngine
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
    eng = EquipmentEngine()
    alarms = evaluate_over_time(df, eng)

    n = len(df) - 1
    for name, count in alarms.items():
        rate = count / n * 100
        status = "PASS" if rate < 1.0 else "FAIL"
        print(f"  {name}: {count}/{n} = {rate:.2f}% [{status}]")
        assert rate < 1.0, f"{name} alarm rate too high: {rate:.1f}%"
    print("  PASS: All equipment residuals quiet at steady-state")


def test_pump_curve():
    print("\n--- Test 2: Pump Curve Violation ---")
    solver = PWRSolver()
    clean_df = solver.simulate(t_span=(0, 20), dt=0.01)
    injector = AttackInjector()
    tainted = injector.apply(clean_df, 'pump_curve_violation')
    prof = injector.get_profile('pump_curve_violation')
    attacked_cols = {a.sensor for a in prof.actions}
    tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

    eng = EquipmentEngine()
    alarms = evaluate_over_time(tainted, eng)

    n = len(tainted) - 1
    for name, count in alarms.items():
        rate = count / n * 100
        print(f"  {name}: {count}/{n} = {rate:.2f}%")
    assert alarms.get('r_pump', 0) > 0, "r_pump should detect pump curve violation"
    print("  PASS: r_pump detected pump curve violation")


def test_sg_fouling():
    print("\n--- Test 3: SG Fouling / Degradation ---")
    solver = PWRSolver()
    clean_df = solver.simulate(t_span=(0, 20), dt=0.01)
    injector = AttackInjector()
    tainted = injector.apply(clean_df, 'sg_fouling')
    prof = injector.get_profile('sg_fouling')
    attacked_cols = {a.sensor for a in prof.actions}
    tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

    eng = EquipmentEngine()
    alarms = evaluate_over_time(tainted, eng)

    n = len(tainted) - 1
    for name, count in alarms.items():
        rate = count / n * 100
        print(f"  {name}: {count}/{n} = {rate:.2f}%")
    assert alarms.get('r_U_sg', 0) > 0, "r_U_sg should detect SG degradation"
    print("  PASS: r_U_sg detected SG heat transfer change")


if __name__ == "__main__":
    print("=" * 60)
    print("Equipment Characteristics Engine — Test Suite")
    print("=" * 60)
    test_steady_state()
    test_pump_curve()
    test_sg_fouling()
    print("\n" + "=" * 60)
    print("All tests passed.")
