"""
Experiment 2.3: Attack Amplitude Sensitivity (MDA Analysis).

Sweeps attack amplitude parameters to find Minimum Detectable Attack (MDA)
thresholds (MDA_50, MDA_90) for representative attack profiles. Demonstrates
that Picasso detects attacks well below traditional threshold alarm bounds.

Produces MDA curves, MDA summary table, and blind-zone comparison plot.
"""
import sys, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from copy import deepcopy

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
from injector import AttackInjector, AttackProfile, AttackAction

SEED = 42
np.random.seed(SEED)
OUT_DIR = '/mnt/d/workspace/picasso/results/exp_sensitivity'
os.makedirs(OUT_DIR, exist_ok=True)

# ---- Sweep definitions ----
SWEEP_DEFS = [
    {
        'profile': 'freeze_T_m',
        'param': 'target_ratio',
        'range': np.linspace(1.001, 1.08, 20),
        'label': 'T_m ramp ratio',
        'x_label': 'ramp target ratio',
        'traditional_ref': 1.02,
    },
    {
        'profile': 'offset_steam_flow',
        'param': 'delta',
        'range': np.linspace(1.0, 200.0, 20),
        'label': 'Steam flow offset',
        'x_label': 'offset [kg/s]',
        'traditional_ref': 100.0,
    },
    {
        'profile': 'sg_pressure_tamper',
        'param': 'delta',
        'range': np.linspace(0.5, 20.0, 20),
        'label': 'T_sat offset',
        'x_label': 'offset [K]',
        'traditional_ref': 5.0,
    },
    {
        'profile': 'ramp_power_down',
        'param': 'target_ratio',
        'range': np.linspace(0.99, 0.80, 20),
        'label': 'P_th ramp down ratio',
        'x_label': 'ramp target ratio',
        'traditional_ref': 0.95,
    },
    {
        'profile': 'subcooling_violation',
        'param': 'delta',
        'range': np.linspace(-5.0, -80.0, 20),
        'label': 'T_m negative offset (subcooling)',
        'x_label': 'offset [K]',
        'traditional_ref': -10.0,
    },
    {
        'profile': 'pressure_cascade_violation',
        'param': 'delta',
        'range': np.linspace(-0.05e6, -5.0e6, 20),
        'label': 'P_pump_discharge negative offset',
        'x_label': 'offset [Pa]',
        'traditional_ref': -0.5e6,
    },
]


def _evaluate_all_engines(sv, prev_sv, dt):
    """Evaluate all engines and return merged results."""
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


def _clone_profile_with_param(profile, param_name, param_value):
    """Clone an attack profile, modifying one parameter in all actions."""
    new_actions = []
    for action in profile.actions:
        new_params = dict(action.params)
        new_params[param_name] = param_value
        new_actions.append(AttackAction(
            sensor=action.sensor, action=action.action,
            start_t=action.start_t, params=new_params))
    return AttackProfile(
        name=f'{profile.name}_sweep', description=f'Sweep of {profile.name}',
        actions=new_actions, expected_residuals=list(profile.expected_residuals),
        attacked_sensors=list(profile.attacked_sensors))


def _apply_profile(df, profile):
    """Apply an AttackProfile to a DataFrame."""
    tainted = df.copy()
    for action in profile.actions:
        if action.sensor not in tainted.columns:
            continue
        mask = tainted['time'] >= action.start_t
        clean = tainted.loc[mask, action.sensor].values
        n = len(clean)
        if n == 0:
            continue
        if action.action == 'offset':
            tainted.loc[mask, action.sensor] = clean + action.params.get('delta', 0.0)
        elif action.action == 'ramp':
            tr = action.params.get('target_ratio', 1.0)
            rt = action.params.get('ramp_time', 10.0)
            tc = tainted.loc[mask, 'time'].values
            ramp = np.ones(n)
            for i in range(n):
                frac = min((tc[i] - tc[0]) / rt, 1.0)
                ramp[i] = 1.0 + (tr - 1.0) * frac
            tainted.loc[mask, action.sensor] = clean * ramp
        elif action.action == 'freeze':
            tainted.loc[mask, action.sensor] = action.params.get('value', clean[0])
        elif action.action == 'noise':
            sf = action.params.get('std', 0.02)
            tainted.loc[mask, action.sensor] = clean + np.random.normal(0, sf * np.abs(clean), n)
    return tainted


def run_sweep(profile_name, param_name, param_values):
    """Run a parameter sweep and return detection rates."""
    solver = PWRSolver()
    injector = AttackInjector()
    profile = injector.get_profile(profile_name)
    expected = set(profile.expected_residuals)
    attack_start = profile.actions[0].start_t if profile.actions else 10.0

    clean_df = solver.simulate(t_span=(0, 30), dt=0.01)
    detection_rates = []

    for pv in param_values:
        variant = _clone_profile_with_param(profile, param_name, pv)
        tainted = _apply_profile(clean_df, variant)
        attacked_cols = {a.sensor for a in variant.actions}
        tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

        STRIDE = 4
        idx_end = int(30.0 / 0.01)
        if idx_end >= len(tainted):
            idx_end = len(tainted) - 1

        prev_sv = None
        for i in range(1, idx_end + 1, STRIDE):
            sv = {col: float(tainted.iloc[i][col]) for col in tainted.columns}
            dt_val = float(tainted.iloc[i]['time'] - tainted.iloc[i - STRIDE]['time'])
            prev = {col: float(tainted.iloc[i - STRIDE][col]) for col in tainted.columns}
            _, _, alarms = _evaluate_all_engines(sv, prev, dt_val)

        # Final evaluation at t=30
        sv = {col: float(tainted.iloc[idx_end][col]) for col in tainted.columns}
        prev = {col: float(tainted.iloc[max(0, idx_end - 1)][col]) for col in tainted.columns}
        _, _, alarms = _evaluate_all_engines(sv, prev, 0.01)

        active_alarms = set(k for k, v in alarms.items() if v)
        detected = expected & active_alarms
        dr = len(detected) / len(expected) if len(expected) > 0 else 0.0
        detection_rates.append(float(dr))

    return detection_rates


def find_mda(param_values, detection_rates, target_rate):
    """Interpolate MDA value at target detection rate."""
    dr = np.array(detection_rates)
    pv = np.array(param_values)
    if np.max(dr) < target_rate:
        return float('inf')
    if np.min(dr) >= target_rate:
        return float(pv[0])
    above = np.where(dr >= target_rate)[0]
    if len(above) == 0:
        return float('inf')
    idx = above[0]
    if idx == 0:
        return float(pv[0])
    x0, x1 = pv[idx - 1], pv[idx]
    y0, y1 = dr[idx - 1], dr[idx]
    if abs(y1 - y0) < 1e-10:
        return float(x0)
    return float(x0 + (target_rate - y0) * (x1 - x0) / (y1 - y0))


def run():
    print("=" * 60)
    print("Experiment 2.3: Attack Amplitude Sensitivity")
    print("=" * 60)

    all_sweep_results = {}
    mda_table = []

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for idx, sd in enumerate(SWEEP_DEFS):
        print(f"\nSweeping: {sd['label']} ({sd['profile']})")
        param_values = list(sd['range'])
        dr = run_sweep(sd['profile'], sd['param'], param_values)
        print(f"  DR range: {min(dr):.4f} - {max(dr):.4f}")

        all_sweep_results[sd['profile']] = {
            'param_name': sd['param'],
            'param_values': param_values,
            'detection_rates': dr,
        }

        mda_50 = find_mda(param_values, dr, 0.50)
        mda_90 = find_mda(param_values, dr, 0.90)

        def fmt_mda(v):
            if v == float('inf'):
                return 'N/A'
            if sd['param'] == 'delta' and abs(v) > 1e5:
                return f'{v/1e6:.3f} MPa'
            return f'{v:.4f}'

        gain = (sd['traditional_ref'] / mda_50) if (mda_50 != float('inf') and abs(mda_50) > 1e-10) else float('inf')

        mda_table.append({
            'profile': sd['profile'],
            'label': sd['label'],
            'MDA_50': mda_50,
            'MDA_90': mda_90,
            'traditional_ref': sd['traditional_ref'],
            'sensitivity_gain': gain,
        })

        print(f"  MDA_50={fmt_mda(mda_50)}  MDA_90={fmt_mda(mda_90)}  gain={gain:.1f}×")

        ax = axes[idx]
        ax.plot(param_values, dr, 'b-o', markersize=3, linewidth=1.5, label='Detection rate')
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='50% detection')
        ax.axhline(y=0.9, color='gray', linestyle=':', alpha=0.5, label='90% detection')
        if mda_50 != float('inf'):
            ax.axvline(x=mda_50, color='orange', linestyle='--', alpha=0.7, label=f'MDA_50')
        if sd['traditional_ref'] != 0:
            ax.axvline(x=sd['traditional_ref'], color='red', linestyle='-', alpha=0.5,
                       label='Traditional threshold')
        ax.set_xlabel(sd['x_label'])
        ax.set_ylabel('Detection Rate')
        ax.set_title(sd['label'])
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=7, loc='lower right')
        ax.grid(True, alpha=0.3)

    for ax in axes[len(SWEEP_DEFS):]:
        ax.set_visible(False)

    plt.suptitle('Minimum Detectable Attack (MDA) Curves', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/mda_curves.png', dpi=150)
    plt.close()
    print(f"\nMDA curves saved to {OUT_DIR}/mda_curves.png")

    # ---- Save MDA table ----
    mda_df = pd.DataFrame(mda_table)
    mda_df.to_csv(f'{OUT_DIR}/mda_table.csv', index=False)
    print(f"MDA table saved to {OUT_DIR}/mda_table.csv")

    # ---- Blind zone comparison bar chart ----
    fig, ax = plt.subplots(figsize=(10, 6))
    labels = [m['label'] for m in mda_table]
    gains = [max(0, m['sensitivity_gain']) for m in mda_table]

    x_pos = np.arange(len(labels))
    colors = ['#2ca02c' if (g > 1 and g != float('inf')) else '#d62728' for g in gains]
    bars = ax.bar(x_pos, [min(g, 50) if g != float('inf') else 50 for g in gains], color=colors)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('Detection Sensitivity Gain (× over traditional)')
    ax.set_title('Picasso Detection Sensitivity vs Traditional Threshold Alarms')
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.7, label='Traditional baseline')
    ax.legend()

    for bar, gain in zip(bars, gains):
        if gain > 0 and gain != float('inf'):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                    f'{gain:.1f}×', ha='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/blind_zone.png', dpi=150)
    plt.close()
    print(f"Blind zone chart saved to {OUT_DIR}/blind_zone.png")

    # ---- Save raw data ----
    with open(f'{OUT_DIR}/sweep_results.json', 'w') as f:
        json.dump(all_sweep_results, f, indent=2)

    valid_gains = [g for g in gains if g > 0 and g != float('inf')]
    summary = {
        'n_sweeps': len(SWEEP_DEFS),
        'mean_gain': float(np.mean(valid_gains)) if valid_gains else 0.0,
        'mda_table': [{k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                       for k, v in m.items()} for m in mda_table],
    }
    with open(f'{OUT_DIR}/summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("Experiment 2.3 complete.")
    print(f"Mean sensitivity gain over traditional: {summary['mean_gain']:.1f}×")
    print("=" * 60)
    return all_sweep_results, summary


if __name__ == '__main__':
    run()
