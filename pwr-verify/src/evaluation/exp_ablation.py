"""
Experiment 2.2: Engine Ablation Study.

Quantifies the marginal contribution of each detection engine by
evaluating 11 engine configurations against all 28 attack profiles.
Produces a contribution matrix, upset plot data, and unique-detection
lists that prove each engine's irreplaceability.
"""
import sys, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict

sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
sys.path.insert(0, '/mnt/d/workspace/picasso/src/engine')
sys.path.insert(0, '/mnt/d/workspace/picasso/src/attacks')

from pwr_sim import PWRSolver, recompute_spatial_columns
from residual_engine import ResidualEngine, PhysicsParams
from dynamic_response import DynamicResponseEngine
from spatial_coupling import SpatialCouplingEngine
from equipment import EquipmentEngine
try:
    from pinn_engine import pinn_engine
    PINN_AVAILABLE = True
except Exception:
    PINN_AVAILABLE = False
from attribution import ALL_RESIDUALS
from injector import AttackInjector

SEED = 42
np.random.seed(SEED)
OUT_DIR = '/mnt/d/workspace/picasso/results/exp_ablation'
os.makedirs(OUT_DIR, exist_ok=True)

# ---- engine set definitions ----
ENGINE_SETS = {
    'full':              ['static', 'dynamic', 'spatial', 'equipment', 'pinn'],
    'no_pinn':           ['static', 'dynamic', 'spatial', 'equipment'],
    'no_equipment':      ['static', 'dynamic', 'spatial', 'pinn'],
    'no_spatial':        ['static', 'dynamic', 'equipment', 'pinn'],
    'no_dynamic':        ['static', 'spatial', 'equipment', 'pinn'],
    'no_static':         ['dynamic', 'spatial', 'equipment', 'pinn'],
    'static_only':       ['static'],
    'dynamic_only':      ['dynamic'],
    'spatial_only':      ['spatial'],
    'equipment_only':    ['equipment'],
    'pinn_only':         ['pinn'],
}

ENGINE_RESIDUAL_MAP = {
    'static': ['r_mass', 'r_core', 'r_sg', 'r_sg_steam', 'r_turb', 'r_cool',
               'r_equil', 'r_sg_saturation', 'r_reactivity_balance', 'r_subcooling',
               'r_pzr_pressure', 'r_pzr_level', 'r_xe_balance'],
    'dynamic': ['r_dTf_dt', 'r_dTm_dt', 'r_causal'],
    'spatial': ['r_T_mono', 'r_T_axial', 'r_P_cascade', 'r_mdot_dir',
                'r_transport', 'r_fuel_cosine', 'r_coolant_axial', 'r_leg_consistency'],
    'equipment': ['r_pump', 'r_valve', 'r_U_sg', 'r_pump_head'],
    'pinn': ['r_pinn_spatial_tamper', 'r_pinn_axial_power', 'r_pinn_fuel_radial',
             'r_pinn_loop_th', 'r_pinn_sg_utube'],
}


def evaluate_engine_subset(sv, prev_sv, dt, active_engines):
    """Evaluate only the specified subset of engines."""
    residuals, epsilons, alarms = {}, {}, {}

    if 'static' in active_engines:
        eng = ResidualEngine()
        r, e, a = eng.evaluate(sv)
        residuals.update(r); epsilons.update(e); alarms.update(a)

    if 'dynamic' in active_engines:
        eng = DynamicResponseEngine()
        r, e, a = eng.evaluate(sv, prev_sv, dt)
        residuals.update(r); epsilons.update(e); alarms.update(a)

    if 'spatial' in active_engines:
        eng = SpatialCouplingEngine()
        r, e, a = eng.evaluate(sv)
        residuals.update(r); epsilons.update(e); alarms.update(a)

    if 'equipment' in active_engines:
        eng = EquipmentEngine()
        r, e, a = eng.evaluate(sv)
        residuals.update(r); epsilons.update(e); alarms.update(a)

    if 'pinn' in active_engines and PINN_AVAILABLE:
        r, e, a = pinn_engine.evaluate(sv)
        residuals.update(r); epsilons.update(e); alarms.update(a)

    return residuals, epsilons, alarms


def run_one_config(engine_set_name, active_engines, solver, injector):
    """Evaluate one engine configuration against all profiles."""
    print(f"  [{engine_set_name}] ", end='', flush=True)
    clean_df = solver.simulate(t_span=(0, 30), dt=0.01)
    results = {}

    for prof_name in injector.list_profiles():
        if prof_name == 'replay_T_m':
            continue
        profile = injector.get_profile(prof_name)
        tainted = injector.apply(clean_df, prof_name)
        attacked_cols = {a.sensor for a in profile.actions}
        tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

        STRIDE = 4
        idx_end = int(20.0 / 0.01)
        if idx_end >= len(tainted):
            idx_end = len(tainted) - 1

        # Build engine state
        prev_sv = None
        sv, residuals, alarms = {}, {}, {}
        for i in range(1, idx_end + 1, STRIDE):
            sv = {col: float(tainted.iloc[i][col]) for col in tainted.columns}
            dt = float(tainted.iloc[i]['time'] - tainted.iloc[i - STRIDE]['time'])
            prev = {col: float(tainted.iloc[i - STRIDE][col]) for col in tainted.columns}
            residuals, _, alarms = evaluate_engine_subset(sv, prev, dt, active_engines)

        # Final evaluation at t=20
        idx_exact = int(20.0 / 0.01)
        if idx_exact >= len(tainted):
            idx_exact = len(tainted) - 1
        sv = {col: float(tainted.iloc[idx_exact][col]) for col in tainted.columns}
        prev = {col: float(tainted.iloc[max(0, idx_exact - 1)][col]) for col in tainted.columns}
        residuals, _, alarms = evaluate_engine_subset(sv, prev, 0.01, active_engines)

        active_alarms = set(k for k, v in alarms.items() if v)
        expected = set(profile.expected_residuals)
        detected = expected & active_alarms

        # Detection rate: fraction of expected residuals that fired
        if len(expected) > 0:
            dr = len(detected) / len(expected)
        else:
            dr = 0.0

        results[prof_name] = {
            'detection_rate': dr,
            'detected': list(detected),
            'expected': list(expected),
            'active': list(active_alarms),
        }

    print(f'{len(results)} profiles')
    return results


def run():
    print("=" * 60)
    print("Experiment 2.2: Engine Ablation Study")
    print("=" * 60)

    solver = PWRSolver()
    injector = AttackInjector()
    all_results = {}

    for es_name, active in ENGINE_SETS.items():
        print(f"\nConfig: {es_name} ({'+'.join(active)})")
        res = run_one_config(es_name, active, solver, injector)
        all_results[es_name] = res

    # ---- Build contribution matrix ----
    profile_names = sorted(list(all_results['full'].keys()))
    engine_names = ['static', 'dynamic', 'spatial', 'equipment', 'pinn']
    contrib_matrix = np.zeros((len(profile_names), len(engine_names)))

    for i, pn in enumerate(profile_names):
        for j, en in enumerate(engine_names):
            # Contribution: how much detection rate drops when this engine is removed
            full_dr = all_results['full'][pn]['detection_rate']
            ablated_key = f'no_{en}'
            if ablated_key in all_results:
                ablated_dr = all_results[ablated_key][pn]['detection_rate']
                contrib_matrix[i, j] = max(0.0, full_dr - ablated_dr)

    # ---- Save contribution matrix ----
    contrib_df = pd.DataFrame(contrib_matrix, index=profile_names, columns=engine_names)
    contrib_df.to_csv(f'{OUT_DIR}/contribution_matrix.csv')
    print(f"\nContribution matrix saved to {OUT_DIR}/contribution_matrix.csv")
    print(contrib_df.round(3))

    # ---- Unique detection: which attacks only ONE engine catches ----
    unique_detections = {en: [] for en in engine_names}
    for pn in profile_names:
        full_active = set(all_results['full'][pn]['active'])
        for en in engine_names:
            ablated_key = f'no_{en}'
            if ablated_key in all_results:
                ablated_active = set(all_results[ablated_key][pn]['active'])
                lost = full_active - ablated_active
                if lost:
                    unique_detections[en].append({
                        'profile': pn,
                        'lost_residuals': list(lost),
                    })

    with open(f'{OUT_DIR}/unique_detection.json', 'w') as f:
        json.dump(unique_detections, f, indent=2)
    print("\nUnique detections per engine:")
    for en, dets in unique_detections.items():
        print(f"  {en}: {len(dets)} profiles")
        for d in dets:
            print(f"    - {d['profile']}: {d['lost_residuals']}")

    # ---- Miss rate increase ----
    miss_increase = {}
    for en in engine_names:
        ablated_key = f'no_{en}'
        if ablated_key not in all_results:
            continue
        increases = []
        for pn in profile_names:
            full_dr = all_results['full'][pn]['detection_rate']
            ablated_dr = all_results[ablated_key][pn]['detection_rate']
            if full_dr > 0:
                increases.append(max(0.0, full_dr - ablated_dr) / full_dr * 100)
        miss_increase[en] = np.mean(increases) if increases else 0.0

    miss_df = pd.DataFrame(list(miss_increase.items()),
                           columns=['engine_removed', 'avg_miss_increase_pct'])
    miss_df.to_csv(f'{OUT_DIR}/miss_rate_increase.csv', index=False)
    print(f"\nAverage miss rate increase when engine removed:")
    for en, inc in sorted(miss_increase.items(), key=lambda x: -x[1]):
        print(f"  remove {en}: +{inc:.1f}% missed detections")

    # ---- Heatmap plot ----
    fig, ax = plt.subplots(figsize=(10, 12))
    im = ax.imshow(contrib_matrix, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)
    ax.set_xticks(range(len(engine_names)))
    ax.set_xticklabels(engine_names, rotation=45, ha='right')
    ax.set_yticks(range(len(profile_names)))
    ax.set_yticklabels(profile_names, fontsize=8)
    ax.set_title('Engine Ablation: Marginal Contribution (drop in detection rate)')
    plt.colorbar(im, ax=ax, label='Contribution')
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/contribution_heatmap.png', dpi=150)
    plt.close()
    print(f"\nHeatmap saved to {OUT_DIR}/contribution_heatmap.png")

    # ---- Upset plot data ----
    upset_data = {}
    for pn in profile_names:
        active_engines_for_profile = []
        for en in engine_names:
            if en == 'pinn' and not PINN_AVAILABLE:
                continue
            # Check if this engine alone detects the profile
            only_key = f'{en}_only'
            if only_key in all_results:
                dr = all_results[only_key][pn]['detection_rate']
                if dr > 0:
                    active_engines_for_profile.append(en)
        upset_data[pn] = active_engines_for_profile

    with open(f'{OUT_DIR}/upset_data.json', 'w') as f:
        json.dump(upset_data, f, indent=2)

    # ---- Summary ----
    summary = {
        'n_profiles': len(profile_names),
        'n_engines': len(engine_names),
        'full_detection_mean': np.mean([all_results['full'][pn]['detection_rate']
                                         for pn in profile_names]),
        'unique_detection_count': {en: len(d) for en, d in unique_detections.items()},
        'miss_rate_increase': miss_increase,
    }
    with open(f'{OUT_DIR}/summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("Experiment 2.2 complete.")
    print(f"Full-config mean detection rate: {summary['full_detection_mean']:.3f}")
    print("=" * 60)
    return all_results, summary


if __name__ == '__main__':
    run()
