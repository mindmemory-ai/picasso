"""
Experiment 2.6: Attribution Accuracy Evaluation.

Tests the AttributionEngine's ability to correctly identify compromised
sensors from residual alarm patterns. Evaluates:

1. Top-K accuracy: Top-1, Top-3, Top-5 hit rates
2. Attribution confusion matrix: which sensors are commonly confused
3. Misattribution analysis: patterns of incorrect attributions

Uses the SIGNATURE_MATRIX-based AttributionEngine with greedy set-cover.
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
from injector import AttackInjector
from attribution import AttributionEngine, ALL_RESIDUALS, SIGNATURE_MATRIX

SEED = 42
np.random.seed(SEED)
OUT_DIR = '/mnt/d/workspace/picasso/results/exp_attribution'
os.makedirs(OUT_DIR, exist_ok=True)


def _evaluate_all_engines(sv, prev_sv, dt):
    residuals, epsilons, alarms = {}, {}, {}
    eng = ResidualEngine()
    r, e, a = eng.evaluate(sv)
    residuals.update(r); epsilons.update(e); alarms.update(a)
    dyn_eng = DynamicResponseEngine()
    r, e, a = dyn_eng.evaluate(sv, prev_sv, dt)
    residuals.update(r); epsilons.update(e); alarms.update(a)
    spat_eng = SpatialCouplingEngine()
    r, e, a = spat_eng.evaluate(sv)
    residuals.update(r); epsilons.update(e); alarms.update(a)
    equip_eng = EquipmentEngine()
    r, e, a = equip_eng.evaluate(sv)
    residuals.update(r); epsilons.update(e); alarms.update(a)
    if PINN_AVAILABLE:
        r, e, a = pinn_engine.evaluate(sv)
        residuals.update(r); epsilons.update(e); alarms.update(a)
    return residuals, epsilons, alarms


def run():
    print("=" * 60)
    print("Experiment 2.6: Attribution Accuracy Evaluation")
    print("=" * 60)

    solver = PWRSolver()
    injector = AttackInjector()
    attr_engine = AttributionEngine()

    clean_df = solver.simulate(t_span=(0, 30), dt=0.01)

    profile_names = [n for n in injector.list_profiles() if n != 'replay_T_m']

    all_sensors = sorted(SIGNATURE_MATRIX.keys())
    n_sensors = len(all_sensors)
    sensor_idx = {s: i for i, s in enumerate(all_sensors)}

    # Confusion matrix: true_sensor → predicted_sensor counts
    confusion = np.zeros((n_sensors, n_sensors))

    # Per-profile results
    profile_results = []
    topk_hits = {1: 0, 3: 0, 5: 0}
    total_profiles = 0

    print(f"\nEvaluating {len(profile_names)} attack profiles...")

    for pn in profile_names:
        profile = injector.get_profile(pn)
        true_sensors = set(profile.attacked_sensors)
        expected = set(profile.expected_residuals)

        if not true_sensors:
            continue

        total_profiles += 1

        # Apply attack
        tainted = injector.apply(clean_df, pn)
        attacked_cols = {a.sensor for a in profile.actions}
        tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

        # Evaluate engines through the full simulation to build state
        STRIDE = 4
        idx_end = int(30.0 / 0.01)
        if idx_end >= len(tainted):
            idx_end = len(tainted) - 1

        prev_sv = None
        for i in range(1, idx_end + 1, STRIDE):
            sv = {col: float(tainted.iloc[i][col]) for col in tainted.columns}
            dt_val = float(tainted.iloc[i]['time'] - tainted.iloc[i - STRIDE]['time'])
            prev = {col: float(tainted.iloc[i - STRIDE][col]) for col in tainted.columns}
            _, _, _ = _evaluate_all_engines(sv, prev, dt_val)

        # Final evaluation at end
        sv = {col: float(tainted.iloc[idx_end][col]) for col in tainted.columns}
        prev = {col: float(tainted.iloc[max(0, idx_end - 1)][col]) for col in tainted.columns}
        residuals, epsilons, alarms = _evaluate_all_engines(sv, prev, 0.01)

        active_alarms = {k: v for k, v in alarms.items() if v and isinstance(v, bool)}
        n_active = sum(1 for v in active_alarms.values() if v)

        # Run attribution
        attr_results = attr_engine.evaluate(alarms, residuals, epsilons,
                                           max_suspects=5, use_set_cover=True)

        predicted_sensors = [r.sensor for r in attr_results]
        predicted_top1 = predicted_sensors[:1] if predicted_sensors else []
        predicted_top3 = predicted_sensors[:3] if predicted_sensors else []
        predicted_top5 = predicted_sensors[:5] if predicted_sensors else []

        # Top-K accuracy: did any true sensor appear in top-K?
        hit_1 = int(bool(set(predicted_top1) & true_sensors))
        hit_3 = int(bool(set(predicted_top3) & true_sensors))
        hit_5 = int(bool(set(predicted_top5) & true_sensors))

        topk_hits[1] += hit_1
        topk_hits[3] += hit_3
        topk_hits[5] += hit_5

        # Fill confusion matrix
        for ts in true_sensors:
            if ts in sensor_idx:
                ti = sensor_idx[ts]
                if predicted_sensors:
                    # Increment the most-confident prediction
                    pi = sensor_idx.get(predicted_sensors[0], -1)
                    if pi >= 0:
                        confusion[ti, pi] += 1
                else:
                    confusion[ti, -1] += 1  # if we had a "no prediction" column

        # Which expected residuals fired?
        fired_expected = [rn for rn in expected if alarms.get(rn, False)]
        missed_expected = [rn for rn in expected if not alarms.get(rn, False)]

        profile_results.append({
            'profile': pn,
            'true_sensors': sorted(true_sensors),
            'predicted_top3': predicted_top3,
            'n_active_alarms': n_active,
            'active_alarms': sorted([k for k, v in active_alarms.items() if v]),
            'expected_residuals': sorted(expected),
            'fired_expected': fired_expected,
            'missed_expected': missed_expected,
            'hit_top1': bool(hit_1),
            'hit_top3': bool(hit_3),
            'hit_top5': bool(hit_5),
            'top_results': [{'sensor': r.sensor, 'confidence': r.confidence,
                            'matched_residuals': r.matched_residuals}
                           for r in attr_results[:5]],
        })

        status = 'OK' if hit_3 else 'MISS'
        print(f"  {pn:>30s}: true={sorted(true_sensors)}, "
              f"pred={predicted_top3}, top1={hit_1}, top3={hit_3} [{status}]")

    # ---- Top-K accuracy ----
    topk_accuracy = {
        f'top{k}': topk_hits[k] / max(total_profiles, 1)
        for k in [1, 3, 5]
    }
    print(f"\nTop-K Attribution Accuracy:")
    for k in [1, 3, 5]:
        acc = topk_accuracy[f'top{k}']
        print(f"  Top-{k}: {acc:.1%} ({topk_hits[k]}/{total_profiles})")

    topk_df = pd.DataFrame([
        {'metric': f'Top-{k}', 'accuracy': topk_accuracy[f'top{k}'], 'hits': topk_hits[k],
         'total': total_profiles}
        for k in [1, 3, 5]
    ])
    topk_df.to_csv(f'{OUT_DIR}/topk_accuracy.csv', index=False)

    # ---- Profile results ----
    profile_df = pd.DataFrame(profile_results)
    profile_df.to_csv(f'{OUT_DIR}/attribution_results.csv', index=False)

    # ---- Confusion matrix plot ----
    # Keep only sensors that appear as true or predicted
    active_sensor_indices = set()
    for ti in range(n_sensors):
        for pi in range(n_sensors):
            if confusion[ti, pi] > 0:
                active_sensor_indices.add(ti)
                active_sensor_indices.add(pi)

    active_list = sorted(active_sensor_indices, key=lambda i: -confusion[i, :].sum())
    active_list = active_list[:15]  # top 15 sensors
    n_active = len(active_list)

    if n_active > 0:
        conf_sub = np.zeros((n_active, n_active))
        for ni, ti in enumerate(active_list):
            for nj, pi in enumerate(active_list):
                conf_sub[ni, nj] = confusion[ti, pi]

        fig, ax = plt.subplots(figsize=(10, 9))
        im = ax.imshow(conf_sub, aspect='auto', cmap='YlOrRd')
        ax.set_xticks(range(n_active))
        ax.set_xticklabels([all_sensors[i] for i in active_list],
                          rotation=45, ha='right', fontsize=8)
        ax.set_yticks(range(n_active))
        ax.set_yticklabels([all_sensors[i] for i in active_list], fontsize=8)
        ax.set_xlabel('Predicted Sensor')
        ax.set_ylabel('True Attacked Sensor')
        ax.set_title('Attribution Confusion Matrix (True vs Predicted)')
        plt.colorbar(im, ax=ax, label='Count')
        plt.tight_layout()
        fig.savefig(f'{OUT_DIR}/attribution_confusion.png', dpi=150)
        plt.close()
        print(f"Confusion matrix saved to {OUT_DIR}/attribution_confusion.png")

    # Save full confusion matrix
    confusion_df = pd.DataFrame(confusion, index=all_sensors, columns=all_sensors)
    confusion_df.to_csv(f'{OUT_DIR}/attribution_confusion.csv')

    # ---- Misattribution analysis ----
    misattributions = [r for r in profile_results if not r['hit_top1']]
    miss_df = pd.DataFrame(misattributions)

    with open(f'{OUT_DIR}/misattribution_cases.json', 'w') as f:
        json.dump(misattributions, f, indent=2)

    print(f"\nMisattribution cases: {len(misattributions)}/{total_profiles}")
    for m in misattributions:
        print(f"  {m['profile']}: true={m['true_sensors']}, "
              f"pred={m['predicted_top3']}, "
              f"missed={m['missed_expected']}")

    # ---- Summary ----
    summary = {
        'n_profiles': total_profiles,
        'topk_accuracy': topk_accuracy,
        'n_misattribution_cases': len(misattributions),
        'mean_active_alarms': float(np.mean([r['n_active_alarms']
                                             for r in profile_results])),
        'confusion_matrix_summary': {
            all_sensors[i]: {
                all_sensors[j]: float(confusion[i, j])
                for j in range(n_sensors) if confusion[i, j] > 0
            }
            for i in range(n_sensors) if confusion[i, :].sum() > 0
        },
    }
    with open(f'{OUT_DIR}/summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("Experiment 2.6 complete.")
    print(f"Top-1 accuracy: {topk_accuracy['top1']:.1%}")
    print(f"Top-3 accuracy: {topk_accuracy['top3']:.1%}")
    print(f"Top-5 accuracy: {topk_accuracy['top5']:.1%}")
    print(f"Misattribution rate: {len(misattributions)/max(total_profiles,1):.1%}")
    print("=" * 60)
    return profile_results, summary


if __name__ == '__main__':
    run()
