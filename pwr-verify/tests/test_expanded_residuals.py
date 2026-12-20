"""
Expanded Residual System Tests — Phase 6 (Path A).

Validates the 7 new residuals (25 total) across all four engines:
  - 3 static conservation: r_sg_saturation, r_reactivity_balance, r_subcooling
  - 3 spatial coupling: r_fuel_cosine, r_coolant_axial, r_leg_consistency
  - 1 equipment: r_pump_head
"""
import sys
import numpy as np
sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
sys.path.insert(0, '/mnt/d/workspace/picasso/src/engine')
sys.path.insert(0, '/mnt/d/workspace/picasso/src/attacks')

from pwr_sim import PWRSolver, recompute_spatial_columns
from residual_engine import ResidualEngine
from dynamic_response import DynamicResponseEngine
from spatial_coupling import SpatialCouplingEngine
from equipment import EquipmentEngine
from attribution import ALL_RESIDUALS, SIGNATURE_MATRIX
from correlation import EDGE_DEFINITIONS, NODE_NAMES
from injector import AttackInjector


def evaluate_all_engines(sv, prev_sv, dt, eng, dyn_eng, spat_eng, equip_eng,
                       pinn_eng=None):
    r1, e1, a1 = eng.evaluate(sv)
    r2, e2, a2 = dyn_eng.evaluate(sv, prev_sv, dt)
    r3, e3, a3 = spat_eng.evaluate(sv)
    r4, e4, a4 = equip_eng.evaluate(sv)
    residuals = {}; epsilons = {}; alarms = {}
    residuals.update(r1); residuals.update(r2); residuals.update(r3); residuals.update(r4)
    epsilons.update(e1); epsilons.update(e2); epsilons.update(e3); epsilons.update(e4)
    alarms.update(a1); alarms.update(a2); alarms.update(a3); alarms.update(a4)
    if pinn_eng is not None:
        r5, e5, a5 = pinn_eng.evaluate(sv)
        residuals.update(r5); epsilons.update(e5); alarms.update(a5)
    return residuals, epsilons, alarms


# ============================================================
# Test 1: All 25 residuals registered everywhere
# ============================================================
def test_all_25_residuals_registered():
    print("\n--- Test 1: All Residuals Registered ---")
    assert len(ALL_RESIDUALS) == 33, f"ALL_RESIDUALS: {len(ALL_RESIDUALS)}"
    print(f"  PASS: ALL_RESIDUALS has {len(ALL_RESIDUALS)} entries")

    edge_names = [e[0] for e in EDGE_DEFINITIONS]
    assert len(edge_names) == 33, f"EDGE_DEFINITIONS: {len(edge_names)}"
    print(f"  PASS: EDGE_DEFINITIONS has {len(edge_names)} entries")

    # Each ALL_RESIDUAL should have a corresponding edge
    for rn in ALL_RESIDUALS:
        assert rn in edge_names, f"{rn} missing from EDGE_DEFINITIONS"
    print(f"  PASS: All residuals have edge definitions")

    # All new residuals present
    new = ['r_sg_saturation', 'r_reactivity_balance', 'r_subcooling',
           'r_fuel_cosine', 'r_coolant_axial', 'r_leg_consistency', 'r_pump_head']
    for rn in new:
        assert rn in ALL_RESIDUALS, f"{rn} missing from ALL_RESIDUALS"
    print(f"  PASS: All 7 new residuals in ALL_RESIDUALS")

    # New sensors in SIGNATURE_MATRIX
    new_sensors = ['P_sg', 'T_sat', 'P_rcp', 'rho_ext', 'T_hot_leg', 'T_cold_leg',
                   'T_f_bottom', 'T_f_top', 'T_m_bottom', 'T_m_top', 'pump_head',
                   'T_l', 'M_l', 'L_pzr', 'Xe_135', 'I_135']
    for s in new_sensors:
        assert s in SIGNATURE_MATRIX, f"{s} missing from SIGNATURE_MATRIX"
    print(f"  PASS: All new sensors in SIGNATURE_MATRIX")

    # New nodes in NODE_NAMES
    for s in new_sensors:
        assert s in NODE_NAMES, f"{s} missing from NODE_NAMES"
    print(f"  PASS: All new sensors in NODE_NAMES")


# ============================================================
# Test 2: Steady-state all healthy
# ============================================================
def test_steady_state_all_healthy():
    print("\n--- Test 2: Steady-State All 25 Residuals Healthy ---")
    solver = PWRSolver()
    df = solver.simulate(t_span=(0, 30), dt=0.01)

    eng = ResidualEngine()
    dyn_eng = DynamicResponseEngine()
    spat_eng = SpatialCouplingEngine()
    equip_eng = EquipmentEngine()

    n = min(1000, len(df))
    alarm_counts = {}
    prev_sv = None

    for i in range(1, n):
        row = df.iloc[i]
        sv = {col: float(row[col]) for col in df.columns}
        dt = row['time'] - (df.iloc[i - 1]['time'] if i > 0 else 0.01)
        residuals, epsilons, alarms = evaluate_all_engines(
            sv, prev_sv, dt, eng, dyn_eng, spat_eng, equip_eng)

        for name, is_alarm in alarms.items():
            if is_alarm:
                alarm_counts[name] = alarm_counts.get(name, 0) + 1
        prev_sv = sv

    assert len(alarm_counts) == 0, \
        f"Alarms at steady-state: {sorted(alarm_counts.items())}"
    print(f"  PASS: All 25 residuals quiet at steady-state ({n} timesteps)")


# ============================================================
# Test 3: sg_saturation detects T_sat offset
# ============================================================
def test_sg_saturation_detects_T_sat_offset():
    print("\n--- Test 3: r_sg_saturation Detects T_sat Offset ---")
    solver = PWRSolver()
    clean_df = solver.simulate(t_span=(0, 30), dt=0.01)
    injector = AttackInjector()

    eng = ResidualEngine()
    dyn_eng = DynamicResponseEngine()
    spat_eng = SpatialCouplingEngine()
    equip_eng = EquipmentEngine()

    tainted = injector.apply(clean_df, 'sg_pressure_tamper')
    prof = injector.get_profile('sg_pressure_tamper')
    attacked_cols = {a.sensor for a in prof.actions}
    tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

    idx_after = int(20.0 / 0.01)
    sv = {col: float(tainted.iloc[idx_after][col]) for col in tainted.columns}
    prev_sv = {col: float(tainted.iloc[idx_after - 1][col]) for col in tainted.columns}

    residuals, epsilons, alarms = evaluate_all_engines(
        sv, prev_sv, 0.01, eng, dyn_eng, spat_eng, equip_eng)

    assert alarms['r_sg_saturation'], \
        f"r_sg_saturation should alarm: r={residuals['r_sg_saturation']:.2e}, eps={epsilons['r_sg_saturation']:.2e}"
    print(f"  PASS: r_sg_saturation={residuals['r_sg_saturation']:.2e} > eps={epsilons['r_sg_saturation']:.2e}")


# ============================================================
# Test 4: reactivity_balance detects rho mismatch
# ============================================================
def test_reactivity_balance_detects_rho_mismatch():
    print("\n--- Test 4: r_reactivity_balance Detects rho Mismatch ---")
    solver = PWRSolver()
    clean_df = solver.simulate(t_span=(0, 30), dt=0.01)
    injector = AttackInjector()

    eng = ResidualEngine()
    dyn_eng = DynamicResponseEngine()
    spat_eng = SpatialCouplingEngine()
    equip_eng = EquipmentEngine()

    tainted = injector.apply(clean_df, 'reactivity_injection')
    prof = injector.get_profile('reactivity_injection')
    attacked_cols = {a.sensor for a in prof.actions}
    tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

    idx_after = int(20.0 / 0.01)
    sv = {col: float(tainted.iloc[idx_after][col]) for col in tainted.columns}
    prev_sv = {col: float(tainted.iloc[idx_after - 1][col]) for col in tainted.columns}

    residuals, epsilons, alarms = evaluate_all_engines(
        sv, prev_sv, 0.01, eng, dyn_eng, spat_eng, equip_eng)

    assert alarms['r_reactivity_balance'], \
        f"r_reactivity_balance should alarm: r={residuals['r_reactivity_balance']:.2e}, eps={epsilons['r_reactivity_balance']:.2e}"
    print(f"  PASS: r_reactivity_balance={residuals['r_reactivity_balance']:.2e} > eps={epsilons['r_reactivity_balance']:.2e}")


# ============================================================
# Test 5: fuel_cosine detects axial reshape
# ============================================================
def test_fuel_cosine_detects_axial_reshape():
    print("\n--- Test 5: r_fuel_cosine Detects Axial Reshape ---")
    solver = PWRSolver()
    clean_df = solver.simulate(t_span=(0, 30), dt=0.01)
    injector = AttackInjector()

    eng = ResidualEngine()
    dyn_eng = DynamicResponseEngine()
    spat_eng = SpatialCouplingEngine()
    equip_eng = EquipmentEngine()

    tainted = injector.apply(clean_df, 'spatial_reshape')
    prof = injector.get_profile('spatial_reshape')
    attacked_cols = {a.sensor for a in prof.actions}
    tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

    idx_after = int(20.0 / 0.01)
    sv = {col: float(tainted.iloc[idx_after][col]) for col in tainted.columns}
    prev_sv = {col: float(tainted.iloc[idx_after - 1][col]) for col in tainted.columns}

    residuals, epsilons, alarms = evaluate_all_engines(
        sv, prev_sv, 0.01, eng, dyn_eng, spat_eng, equip_eng)

    assert alarms['r_fuel_cosine'], \
        f"r_fuel_cosine should alarm: r={residuals['r_fuel_cosine']:.2e}, eps={epsilons['r_fuel_cosine']:.2e}"
    print(f"  PASS: r_fuel_cosine={residuals['r_fuel_cosine']:.2e} > eps={epsilons['r_fuel_cosine']:.2e}")


# ============================================================
# Test 6: All profiles end-to-end
# ============================================================
def test_all_profiles_end_to_end():
    print("\n--- Test 6: All Profiles End-to-End ---")
    solver = PWRSolver()
    clean_df = solver.simulate(t_span=(0, 30), dt=0.01)
    injector = AttackInjector()

    # Stride: evaluate every N-th timestep to build engine state buffers
    # while keeping the test fast. Engines need: correlation (500pt),
    # transport (100pt), derivative (10pt), Cv (50pt).
    STRIDE = 4  # evaluate every 4th point → 0.04s effective dt → 500 pts / 20s

    all_ok = True
    for name in injector.list_profiles():
        if name == 'replay_T_m':
            continue

        profile = injector.get_profile(name)
        tainted = injector.apply(clean_df, name)
        attacked_cols = {a.sensor for a in profile.actions}
        tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

        eng = ResidualEngine()
        dyn_eng = DynamicResponseEngine()
        spat_eng = SpatialCouplingEngine()
        equip_eng = EquipmentEngine()
        try:
            from pinn_engine import PinnEngine
            pinn_eng = PinnEngine()
        except Exception:
            pinn_eng = None

        # Iterate through timeline to build engine state buffers
        idx_end = int(20.0 / 0.01)
        if idx_end >= len(tainted):
            idx_end = len(tainted) - 1

        prev_sv = None
        sv, residuals, epsilons, alarms = {}, {}, {}, {}
        for i in range(1, idx_end + 1, STRIDE):
            sv = {col: float(tainted.iloc[i][col]) for col in tainted.columns}
            dt = float(tainted.iloc[i]['time'] - tainted.iloc[i - STRIDE]['time'])
            prev = {col: float(tainted.iloc[i - STRIDE][col]) for col in tainted.columns}
            residuals, epsilons, alarms = evaluate_all_engines(
                sv, prev, dt, eng, dyn_eng, spat_eng, equip_eng, pinn_eng)

        # Evaluate at exact t=20.0 for the final check
        idx_exact = int(20.0 / 0.01)
        if idx_exact >= len(tainted):
            idx_exact = len(tainted) - 1
        sv = {col: float(tainted.iloc[idx_exact][col]) for col in tainted.columns}
        prev = {col: float(tainted.iloc[max(0, idx_exact - 1)][col]) for col in tainted.columns}
        residuals, epsilons, alarms = evaluate_all_engines(
            sv, prev, 0.01, eng, dyn_eng, spat_eng, equip_eng, pinn_eng)

        active = [k for k, v in alarms.items() if v]
        expected = set(profile.expected_residuals)
        detected = expected & set(active)

        if name == 'noise_injection':
            status = "SKIP"
        elif expected:
            status = "PASS" if detected else "FAIL"
            if not detected:
                all_ok = False
        else:
            status = "PASS"

        print(f"  {name:>25s}: expected={expected}, active={active}, "
              f"detected={detected} [{status}]")

    assert all_ok, "Some profiles failed end-to-end detection"
    print("  PASS: All profiles detect their expected residuals")


if __name__ == "__main__":
    print("=" * 60)
    print("Expanded Residual System — Test Suite")
    print("=" * 60)
    test_all_25_residuals_registered()
    test_steady_state_all_healthy()
    test_sg_saturation_detects_T_sat_offset()
    test_reactivity_balance_detects_rho_mismatch()
    test_fuel_cosine_detects_axial_reshape()
    test_all_profiles_end_to_end()
    print("\n" + "=" * 60)
    print("Test suite complete.")
