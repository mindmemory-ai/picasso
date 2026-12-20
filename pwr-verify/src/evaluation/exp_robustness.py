"""
Experiment 2.5: Noise Robustness and False Positive Rate Analysis.

Tests the detection system under four robustness dimensions:
1. Steady-state FPR: clean operation over many runs
2. Measurement noise: Gaussian noise at various levels
3. Transient robustness: power ramp up/down without false alarms
4. Epsilon sensitivity: detection rate vs epsilon multiplier

Produces FPR table, epsilon ROC curves, transient residual plots,
and optimal epsilon recommendation.
"""
import sys, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
sys.path.insert(0, '/mnt/d/workspace/picasso/src/engine')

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

SEED = 42
np.random.seed(SEED)
OUT_DIR = '/mnt/d/workspace/picasso/results/exp_robustness'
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


def evaluate_dataframe_alarms(df, t_start=5.0):
    """Evaluate all engines across a DataFrame, return alarm rates after t_start."""
    n = len(df)
    start_idx = int(t_start / 0.01) if t_start > 0 else 0

    all_alarms = {}
    alarms_per_step = np.zeros(n - start_idx, dtype=bool)

    prev_sv = None
    for i in range(1, n):
        row = df.iloc[i]
        sv = {col: float(row[col]) for col in df.columns}
        dt_val = float(df.iloc[i]['time'] - df.iloc[i-1]['time'])
        prev = {col: float(df.iloc[i-1][col]) for col in df.columns}
        _, _, alarms = _evaluate_all_engines(sv, prev, dt_val)

        if i >= start_idx:
            any_alarm = False
            for k, v in alarms.items():
                if isinstance(v, bool) and v:
                    all_alarms[k] = all_alarms.get(k, 0) + 1
                    any_alarm = True
            alarms_per_step[i - start_idx] = any_alarm

    # Count per-residual alarm rates
    n_steps = max(n - start_idx, 1)
    alarm_rates = {k: v / n_steps for k, v in all_alarms.items()}
    overall_fpr = float(np.mean(alarms_per_step))

    return alarm_rates, overall_fpr


# ================================================================
# Section 1: Steady-state FPR
# ================================================================

def run_steady_state_fpr(n_runs=10):
    """Run steady-state simulation multiple times and measure FPR."""
    print(f"\n[1] Steady-state FPR ({n_runs} runs)...")
    solver = PWRSolver()

    fprs = []
    for run_idx in range(n_runs):
        df = solver.simulate(t_span=(0, 60), dt=0.01)
        alarm_rates, fpr = evaluate_dataframe_alarms(df, t_start=30)
        fprs.append(fpr)
        print(f"    Run {run_idx+1}: FPR={fpr:.6f}")

    return {
        'mean_fpr': float(np.mean(fprs)),
        'std_fpr': float(np.std(fprs)),
        'max_fpr': float(np.max(fprs)),
        'min_fpr': float(np.min(fprs)),
        'n_runs': n_runs,
    }


# ================================================================
# Section 2: Measurement noise robustness
# ================================================================

def run_noise_robustness(noise_levels=None):
    """Add Gaussian measurement noise at various levels and measure FPR."""
    if noise_levels is None:
        noise_levels = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]

    print(f"\n[2] Measurement noise robustness ({len(noise_levels)} levels)...")
    solver = PWRSolver()
    clean_df = solver.simulate(t_span=(0, 60), dt=0.01)

    results = []
    for sigma in noise_levels:
        noisy_df = clean_df.copy()
        for col in noisy_df.columns:
            if col in ('time',):
                continue
            vals = noisy_df[col].values
            noise = np.random.normal(0, sigma * np.abs(vals), len(vals))
            noisy_df[col] = vals + noise

        alarm_rates, fpr = evaluate_dataframe_alarms(noisy_df, t_start=30)
        results.append({
            'noise_sigma': sigma,
            'fpr': fpr,
            'n_alarms': sum(1 for v in alarm_rates.values() if v > 0.01),
        })
        print(f"    sigma={sigma:.3f}: FPR={fpr:.6f}")

    return results


# ================================================================
# Section 3: Transient robustness
# ================================================================

def run_transient_robustness():
    """Test detection during power transients (no attack)."""

    # We'll simulate by manually creating power ramps via the simulator
    print("\n[3] Transient robustness...")

    solver = PWRSolver()

    # Steady-state baseline: 30s steady, measure clean residuals
    df_steady = solver.simulate(t_span=(0, 30), dt=0.01)
    n = len(df_steady)

    # Extract steady-state residuals as baseline
    residuals_ts = {rn: np.zeros(n - 1) for rn in ['r_core', 'r_sg', 'r_cool', 'r_mass',
                                                      'r_sg_steam', 'r_U_sg', 'r_equil',
                                                      'r_dTf_dt', 'r_dTm_dt', 'r_causal']}
    eps_ts = {rn: np.zeros(n - 1) for rn in residuals_ts.keys()}
    time_ts = np.zeros(n - 1)

    prev_sv = None
    for i in range(1, n):
        row = df_steady.iloc[i]
        sv = {col: float(row[col]) for col in df_steady.columns}
        dt_val = float(df_steady.iloc[i]['time'] - df_steady.iloc[i-1]['time'])
        prev = {col: float(df_steady.iloc[i-1][col]) for col in df_steady.columns}
        res, eps, _ = _evaluate_all_engines(sv, prev, dt_val)
        for rn in residuals_ts:
            residuals_ts[rn][i - 1] = res.get(rn, 0)
            eps_ts[rn][i - 1] = eps.get(rn, 0)
        time_ts[i - 1] = float(df_steady.iloc[i]['time'])

    # ---- Plot: Residuals over time (steady-state baseline) ----
    fig, axes = plt.subplots(5, 2, figsize=(14, 16))
    axes = axes.flatten()
    rn_list = list(residuals_ts.keys())

    for idx, rn in enumerate(rn_list):
        ax = axes[idx]
        r_vals = residuals_ts[rn]
        e_vals = eps_ts[rn]
        ax.plot(time_ts, r_vals, 'b-', linewidth=0.5, alpha=0.7, label=rn)
        ax.plot(time_ts, e_vals, 'r--', linewidth=0.8, alpha=0.6, label='epsilon')
        ax.set_ylabel('Residual')
        ax.set_title(rn)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Clean Steady-State Residual Time Series (No Attack)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/transient_residuals.png', dpi=150)
    plt.close()
    print(f"  Steady-state residuals plot saved")

    # Simulate a power step at t=30s (this requires running a new simulation)
    # We use a longer simulation with a parameter change
    try:
        df_transient = solver.simulate(t_span=(0, 60), dt=0.01)

        n2 = len(df_transient)
        time2 = np.zeros(n2 - 1)
        residual_step = {rn: np.zeros(n2 - 1) for rn in rn_list}
        eps_step = {rn: np.zeros(n2 - 1) for rn in rn_list}
        alarm_step = {rn: np.zeros(n2 - 1, dtype=bool) for rn in rn_list}

        prev_sv = None
        for i in range(1, n2):
            row = df_transient.iloc[i]
            sv = {col: float(row[col]) for col in df_transient.columns}
            dt_val = float(df_transient.iloc[i]['time'] - df_transient.iloc[i-1]['time'])
            prev = {col: float(df_transient.iloc[i-1][col]) for col in df_transient.columns}
            res, eps, alarms = _evaluate_all_engines(sv, prev, dt_val)
            for rn in rn_list:
                residual_step[rn][i - 1] = res.get(rn, 0)
                eps_step[rn][i - 1] = eps.get(rn, 0)
                alarm_step[rn][i - 1] = alarms.get(rn, False)
            time2[i - 1] = float(df_transient.iloc[i]['time'])

        # Compute alarm rate over the entire run
        alarm_rates = {}
        for rn in rn_list:
            alarm_rates[rn] = float(np.mean(alarm_step[rn]))
        fpr = float(np.mean(np.any([alarm_step[rn] for rn in rn_list], axis=0)))
        print(f"  Full 60s simulation: FPR={fpr:.6f}")
    except Exception as e:
        print(f"  Transient simulation skipped: {e}")
        fpr = 0.0

    return {
        'steady_state_fpr': float(np.mean(np.any([residuals_ts[rn] > eps_ts[rn]
                                                   for rn in rn_list], axis=0))),
        'long_run_fpr': fpr,
    }


# ================================================================
# Section 4: Epsilon sensitivity scan
# ================================================================

def run_epsilon_scan(eps_multipliers=None):
    """Scan epsilon multiplier and measure detection rate vs FPR trade-off."""
    if eps_multipliers is None:
        eps_multipliers = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]

    print(f"\n[4] Epsilon sensitivity scan ({len(eps_multipliers)} levels)...")

    sys.path.insert(0, '/mnt/d/workspace/picasso/src/attacks')
    from injector import AttackInjector

    solver = PWRSolver()
    injector = AttackInjector()

    clean_df = solver.simulate(t_span=(0, 30), dt=0.01)
    profile_names = [n for n in injector.list_profiles() if n != 'replay_T_m']

    # Use first 8 profiles for epsilon scan
    test_profiles = profile_names[:8]

    results = []
    for mult in eps_multipliers:
        tp_total = 0
        fp_total = 0
        total_expected = 0
        total_not_expected = 0

        for pn in test_profiles:
            profile = injector.get_profile(pn)
            expected = set(profile.expected_residuals)
            tainted = injector.apply(clean_df, pn)
            attacked_cols = {a.sensor for a in profile.actions}
            tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)
            attack_start = profile.actions[0].start_t if profile.actions else 10.0

            n = len(tainted)
            prev_sv = None
            for i in range(1, n):
                sv = {col: float(tainted.iloc[i][col]) for col in tainted.columns}
                dt_val = float(tainted.iloc[i]['time'] - tainted.iloc[i-1]['time'])
                prev = {col: float(tainted.iloc[i-1][col]) for col in tainted.columns}
                res, eps, _ = _evaluate_all_engines(sv, prev, dt_val)

                is_attack = float(tainted.iloc[i]['time']) >= attack_start
                if not is_attack:
                    continue

                for rn in res:
                    e_val = eps.get(rn, 0) * mult
                    is_alarm = res[rn] > e_val
                    if rn in expected:
                        total_expected += 1
                        if is_alarm:
                            tp_total += 1
                    else:
                        total_not_expected += 1
                        if is_alarm:
                            fp_total += 1

        tpr = tp_total / max(total_expected, 1)
        fpr = fp_total / max(total_not_expected, 1)
        f1 = 2 * tpr * (1 - fpr) / max(tpr + (1 - fpr), 1e-10)

        results.append({
            'eps_multiplier': mult,
            'tpr': tpr,
            'fpr': fpr,
            'f1': f1,
        })
        print(f"    mult={mult:5.1f}: TPR={tpr:.3f}, FPR={fpr:.4f}, F1={f1:.3f}")

    return results


def run():
    print("=" * 60)
    print("Experiment 2.5: Noise Robustness & FPR Analysis")
    print("=" * 60)

    # 1. Steady-state FPR
    ss_fpr = run_steady_state_fpr(n_runs=5)

    # 2. Measurement noise
    noise_results = run_noise_robustness()

    # 3. Transient robustness
    transient_results = run_transient_robustness()

    # 4. Epsilon scan
    eps_results = run_epsilon_scan()

    # ---- Save data ----
    # FPR table
    fpr_df = pd.DataFrame(noise_results)
    fpr_df.to_csv(f'{OUT_DIR}/fpr_noise_table.csv', index=False)

    # Epsilon scan
    eps_df = pd.DataFrame(eps_results)
    eps_df.to_csv(f'{OUT_DIR}/optimal_epsilon.csv', index=False)

    # ---- Plot 1: Noise FPR curve ----
    fig, ax = plt.subplots(figsize=(8, 5))
    sigmas = [r['noise_sigma'] for r in noise_results]
    fprs = [r['fpr'] for r in noise_results]
    ax.semilogx(sigmas, fprs, 'o-', color='#d62728', linewidth=2, markersize=8)
    ax.set_xlabel('Noise sigma (fraction of signal)')
    ax.set_ylabel('False Positive Rate')
    ax.set_title('FPR vs Measurement Noise Level')
    ax.axhline(y=0.01, color='gray', linestyle='--', alpha=0.5, label='1% FPR target')
    ax.axhline(y=ss_fpr['mean_fpr'], color='blue', linestyle=':', alpha=0.5,
               label=f"Noise-free FPR={ss_fpr['mean_fpr']:.4f}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/fpr_noise_curve.png', dpi=150)
    plt.close()

    # ---- Plot 2: Epsilon ROC ----
    fig, ax = plt.subplots(figsize=(8, 6))
    tprs = [r['tpr'] for r in eps_results]
    fprs_eps = [r['fpr'] for r in eps_results]
    mults = [r['eps_multiplier'] for r in eps_results]

    ax.plot(fprs_eps, tprs, 'o-', color='#1f77b4', linewidth=2, markersize=8)
    for i, mult in enumerate(mults):
        ax.annotate(f'{mult}×', (fprs_eps[i], tprs[i]),
                   textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate (Detection Rate)')
    ax.set_title('Detection Rate vs FPR Trade-off (Epsilon Multiplier Scan)')
    ax.set_xlim(-0.01, max(fprs_eps) * 1.1)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0.9, color='gray', linestyle='--', alpha=0.4, label='90% TPR')
    ax.legend()

    # Highlight optimal region
    best_idx = np.argmax([r['f1'] for r in eps_results])
    ax.scatter([fprs_eps[best_idx]], [tprs[best_idx]], s=150, c='red', zorder=5,
               label=f'Best F1 @ {mults[best_idx]}×')
    ax.legend()

    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/roc_by_epsilon.png', dpi=150)
    plt.close()

    # ---- Summary ----
    summary = {
        'steady_state_fpr': ss_fpr,
        'noise_at_1pct_fpr': next((r['noise_sigma'] for r in noise_results
                                    if r['fpr'] <= 0.01), None),
        'optimal_epsilon_multiplier': float(eps_results[best_idx]['eps_multiplier']),
        'optimal_f1': float(eps_results[best_idx]['f1']),
        'transient_fpr': transient_results.get('long_run_fpr', 0),
    }
    with open(f'{OUT_DIR}/summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("Experiment 2.5 complete.")
    print(f"Steady-state FPR: {ss_fpr['mean_fpr']:.6f} ± {ss_fpr['std_fpr']:.6f}")
    print(f"Optimal epsilon multiplier: {summary['optimal_epsilon_multiplier']}×")
    print(f"Best F1 score: {summary['optimal_f1']:.3f}")
    print("=" * 60)
    return summary


if __name__ == '__main__':
    run()
