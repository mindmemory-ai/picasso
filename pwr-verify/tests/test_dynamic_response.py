"""
Test Dynamic Response Engine — Module 2 validation.

Verifies:
  1. At steady-state, dynamic residuals are near zero
  2. During a ramp attack on P_th, r_dTf_dt fires (rate mismatch)
  3. During a freeze attack on T_m, hard bounds trigger
"""
import sys
import numpy as np
sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
sys.path.insert(0, '/mnt/d/workspace/picasso/src/engine')
sys.path.insert(0, '/mnt/d/workspace/picasso/src/attacks')

from pwr_sim import PWRSolver
from residual_engine import ResidualEngine
from dynamic_response import DynamicResponseEngine
from injector import AttackInjector


def evaluate_over_time(df, static_engine, dyn_engine):
    """Run both engines over an entire DataFrame, return alarm counts."""
    static_alarms = {rn: 0 for rn in ['r_mass', 'r_core', 'r_sg', 'r_sg_steam',
                                        'r_turb', 'r_cool', 'r_equil']}
    dynamic_alarms = {rn: 0 for rn in ['r_dTf_dt', 'r_dTm_dt', 'r_causal']}

    prev_sv = None
    prev_time = 0.0
    n = len(df)

    for i in range(1, n):
        row = df.iloc[i]
        sv = {
            'time': row['time'],
            'P_th': row['P_th'], 'T_f': row['T_f'], 'T_m': row['T_m'],
            'T_in': row['T_in'], 'T_out': row['T_out'],
            'mdot_M': row['mdot_M'], 'mdot_steam': row['mdot_steam'],
            'mdot_fw': row['mdot_fw'], 'P_elec': row['P_elec'],
        }
        dt = row['time'] - prev_time if prev_time > 0 else 0.01
        prev_time = row['time']

        res_s, eps_s, alms_s = static_engine.evaluate(sv, prev_sv)
        res_d, eps_d, alms_d = dyn_engine.evaluate(sv, prev_sv, dt)

        for rn in static_alarms:
            if alms_s[rn]:
                static_alarms[rn] += 1
        for rn in dynamic_alarms:
            if alms_d[rn]:
                dynamic_alarms[rn] += 1

        prev_sv = sv

    return static_alarms, dynamic_alarms


def test_steady_state():
    """At steady-state, dynamic residuals should be near zero (alarm rate < 1%)."""
    print("\n--- Test 1: Steady-State ---")
    solver = PWRSolver()
    df = solver.simulate(t_span=(0, 20), dt=0.01)

    s_eng = ResidualEngine()
    d_eng = DynamicResponseEngine()

    s_alarms, d_alarms = evaluate_over_time(df, s_eng, d_eng)

    n = len(df) - 1
    for name, count in d_alarms.items():
        rate = count / n * 100
        status = "PASS" if rate < 1.0 else "FAIL"
        print(f"  {name}: {count}/{n} = {rate:.2f}% [{status}]")

    assert all(count / n < 0.01 for count in d_alarms.values()), \
        "Dynamic alarm rate too high at steady-state"
    print("  PASS: All dynamic residuals quiet at steady-state")


def test_ramp_attack():
    """Ramp P_th down: r_dTf_dt should fire because dT_f/dt doesn't match."""
    print("\n--- Test 2: Ramp Attack (P_th -5%) ---")
    solver = PWRSolver()
    clean_df = solver.simulate(t_span=(0, 30), dt=0.01)
    injector = AttackInjector()
    tainted = injector.apply(clean_df, 'ramp_power_down')

    s_eng = ResidualEngine()
    d_eng = DynamicResponseEngine()

    s_alarms, d_alarms = evaluate_over_time(tainted, s_eng, d_eng)

    n = len(tainted) - 1
    # Attack starts at t=10s, so about 2/3 of data is under attack
    # r_dTf_dt should have elevated alarm rate after attack starts
    for name, count in d_alarms.items():
        rate = count / n * 100
        print(f"  {name}: {count}/{n} = {rate:.2f}%")

    # r_dTf_dt should fire (rate mismatch from manipulated P_th)
    assert d_alarms['r_dTf_dt'] > 0, \
        "r_dTf_dt should detect ramp attack but found 0 alarms"
    print("  PASS: r_dTf_dt detected ramp power attack")


def test_hard_bounds():
    """Freeze T_m during transient: hard bounds should trigger."""
    print("\n--- Test 3: Freeze Attack (T_m) ---")
    solver = PWRSolver()
    clean_df = solver.simulate(t_span=(0, 30), dt=0.01)
    injector = AttackInjector()
    tainted = injector.apply(clean_df, 'freeze_T_m')

    s_eng = ResidualEngine()
    d_eng = DynamicResponseEngine()

    s_alarms, d_alarms = evaluate_over_time(tainted, s_eng, d_eng)

    n = len(tainted) - 1
    for name, count in d_alarms.items():
        rate = count / n * 100
        print(f"  {name}: {count}/{n} = {rate:.2f}%")

    # r_dTm_dt should fire — freezing T_m causes dT/dt = 0 when it should be changing
    assert d_alarms['r_dTm_dt'] > 0, \
        "r_dTm_dt should detect T_m freeze attack but found 0 alarms"
    print("  PASS: r_dTm_dt detected frozen sensor")


def test_combined_detection():
    """Coordinated attack: static may miss some, but dynamics add coverage."""
    print("\n--- Test 4: Coordinated SG Mask ---")
    solver = PWRSolver()
    clean_df = solver.simulate(t_span=(0, 30), dt=0.01)
    injector = AttackInjector()
    tainted = injector.apply(clean_df, 'coordinated_sg_mask')

    s_eng = ResidualEngine()
    d_eng = DynamicResponseEngine()

    s_alarms, d_alarms = evaluate_over_time(tainted, s_eng, d_eng)

    n = len(tainted) - 1
    print("Static alarms:")
    for name, count in s_alarms.items():
        rate = count / n * 100
        print(f"  {name}: {count}/{n} = {rate:.2f}%")
    print("Dynamic alarms:")
    for name, count in d_alarms.items():
        rate = count / n * 100
        print(f"  {name}: {count}/{n} = {rate:.2f}%")

    # At least one engine should catch something
    total_static = sum(s_alarms.values())
    total_dynamic = sum(d_alarms.values())
    total = total_static + total_dynamic
    assert total > 0, "Neither static nor dynamic engine detected the coordinated attack"
    print(f"  PASS: Combined detection caught attack (static={total_static}, dynamic={total_dynamic})")


if __name__ == "__main__":
    print("=" * 60)
    print("Dynamic Response Engine — Test Suite")
    print("=" * 60)

    test_steady_state()
    test_ramp_attack()
    test_hard_bounds()
    test_combined_detection()

    print("\n" + "=" * 60)
    print("All tests passed.")
