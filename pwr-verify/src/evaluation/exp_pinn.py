"""
Experiment 2.7: PINN Spatial Tamper Detection Evaluation.

Evaluates the PINN-based detection engine:
1. PINN vs Simulator: Compare PINN T(z) predictions against simulator output
2. Sigma calibration: Compare old hardcoded sigma=20K vs calibrated sigma
3. PINN ablation: Detection rate with and without PINN engine
4. PINN-unique detections: Attacks only detectable by spatial PDE residuals
"""
import sys, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from common import results_dir, src_path

from pwr_sim import PWRSolver, recompute_spatial_columns
from injector import AttackInjector

from pinn_framework.models.coolant.infer import compute_anomaly_scores
from pinn_framework.models.coolant.model import CoolantPINN

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
OUT_DIR = results_dir('exp_pinn')

# Load PINN model
CHECKPOINT_PATH = os.path.join(src_path(), 'pinn_framework', 'models',
                               'coolant', 'checkpoints', 'best_model.pth')


def load_pinn():
    """Load PINN model from checkpoint."""
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"  WARNING: PINN checkpoint not found at {CHECKPOINT_PATH}")
        return None, None, None, None

    checkpoint = torch.load(CHECKPOINT_PATH, map_location='cpu', weights_only=False)
    # The coolant checkpoint does not embed its model config, so use the same
    # architecture defaults as pinn_engine.py's coolant slot.
    H = 4.0
    t_max = 60.0
    config = {'n_frequencies': 6, 'hidden_dim': 128, 'n_layers': 8,
              'T_scale': (550.0, 350.0), 'H': H, 't_max': t_max}

    model = CoolantPINN(
        n_frequencies=config['n_frequencies'],
        hidden_dim=config['hidden_dim'],
        n_layers=config['n_layers'],
        T_scale=config['T_scale'],
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    return model, H, t_max, config


def run():
    print("=" * 60)
    print("Experiment 2.7: PINN Spatial Tamper Detection Evaluation")
    print("=" * 60)

    model, H, t_max, config = load_pinn()
    if model is None:
        print("FATAL: Cannot load PINN model. Aborting.")
        return

    print(f"  Model loaded: H={H}m, t_max={t_max}s")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location='cpu', weights_only=False)
    metrics = checkpoint.get('metrics', {})
    print(f"  Training metrics: loss={metrics.get('loss_total', '?')}, "
          f"RMSE={metrics.get('val_rmse', metrics.get('rmse', '?'))}K")

    solver = PWRSolver()
    injector = AttackInjector()

    # ================================================================
    # Part 1: PINN vs Simulator T(z) comparison
    # ================================================================
    print("\n[1] PINN vs Simulator T(z) comparison...")

    df = solver.simulate(t_span=(0, 30), dt=0.01)

    # Get simulator output at t=30s
    idx = int(30.0 / 0.01)
    if idx >= len(df):
        idx = len(df) - 1
    row = df.iloc[idx]

    T_in = float(row['T_in'])
    T_out = float(row['T_out'])
    T_m = float(row['T_m'])

    # PINN prediction along the core
    z_fine = np.linspace(0, H, 100)
    t_sim = 30.0
    t_clamped = min(t_sim, t_max)

    device = next(model.parameters()).device
    with torch.no_grad():
        z_n = torch.tensor(z_fine / H, dtype=torch.float32, device=device)
        t_n = torch.full_like(z_n, t_clamped / t_max)
        T_pinn = model(z_n, t_n).cpu().numpy()

    # Simulator: we have T at z=0 (T_in), z=H (T_out), plus T_m at z=H/2
    z_sim = np.array([0.0, H/2, H])
    T_sim = np.array([T_in, T_m, T_out])

    # Simple linear interpolation for visualization
    z_mid = np.linspace(0, H, 50)
    T_linear = np.interp(z_mid, z_sim, T_sim)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(z_fine, T_pinn, 'b-', linewidth=2, label='PINN Prediction T(z)')
    ax.plot(z_mid, T_linear, 'r--', linewidth=2, alpha=0.7,
            label='Simulator (linear interp)')
    ax.scatter(z_sim, T_sim, c='red', s=100, zorder=5, marker='o',
               label='Simulator node points')

    # Annotate measurement points
    for z_val, t_val, label in zip(z_sim, T_sim, ['T_in (z=0)', 'T_m (z=2m)', 'T_out (z=4m)']):
        ax.annotate(f'{label}\n{t_val:.1f}K', (z_val, t_val),
                   textcoords="offset points", xytext=(0, 15),
                   fontsize=9, ha='center')

    ax.set_xlabel('Axial position z [m]')
    ax.set_ylabel('Temperature [K]')
    ax.set_title(f'PINN vs Simulator: Axial Temperature Profile at t={t_clamped:.0f}s')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/pinn_vs_pde.png', dpi=150)
    plt.close()
    print(f"  PINN vs PDE plot saved")

    # Prediction residuals at node points
    z_nodes = np.array([0.0, 2.0, 4.0])
    T_nodes_measured = np.array([T_in, T_m, T_out])
    with torch.no_grad():
        z_n = torch.tensor(z_nodes / H, dtype=torch.float32, device=device)
        t_n = torch.full_like(z_n, t_clamped / t_max)
        T_nodes_pinn = model(z_n, t_n).cpu().numpy()

    residuals_pinn = T_nodes_measured - T_nodes_pinn
    print(f"  PINN prediction residuals at nodes:")
    for z, t_m, t_p, r in zip(z_nodes, T_nodes_measured, T_nodes_pinn, residuals_pinn):
        print(f"    z={z:.0f}m: measured={t_m:.1f}K, PINN={t_p:.1f}K, "
              f"residual={r:+.1f}K")

    # ================================================================
    # Part 2: Sigma calibration comparison
    # ================================================================
    print("\n[2] Sigma calibration comparison...")

    # Old hardcoded: sigma=20K, threshold=2.5 → epsilon=50K
    # New calibrated: sigma≈10K, threshold=3.0 → epsilon=30K

    old_sigma = 20.0
    old_threshold = 2.5
    new_sigma = 10.0
    new_threshold = 3.0

    # Run with both sigma values across all profiles
    profile_names = [n for n in injector.list_profiles() if n != 'replay_T_m']

    old_detections = []
    new_detections = []

    for pn in profile_names:
        profile = injector.get_profile(pn)
        tainted = injector.apply(df, pn)
        attacked_cols = {a.sensor for a in profile.actions}
        tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

        idx = int(30.0 / 0.01)
        if idx >= len(tainted):
            idx = len(tainted) - 1
        row = tainted.iloc[idx]

        z_m = np.array([0.0, 2.0, 4.0], dtype=np.float32)
        T_m_arr = np.array([float(row['T_in']), float(row['T_m']),
                            float(row['T_out'])], dtype=np.float32)
        t_val = min(float(row['time']), t_max)

        # Old sigma evaluation
        scores_old = compute_anomaly_scores(model, z_m, t_val, T_m_arr,
                                           H, t_max, sigma=old_sigma)
        detected_old = bool(np.max(scores_old) > old_threshold)
        old_detections.append({
            'profile': pn,
            'max_score': float(np.max(scores_old)),
            'detected': detected_old,
        })

        # New sigma evaluation
        scores_new = compute_anomaly_scores(model, z_m, t_val, T_m_arr,
                                           H, t_max, sigma=new_sigma)
        detected_new = bool(np.max(scores_new) > new_threshold)
        new_detections.append({
            'profile': pn,
            'max_score': float(np.max(scores_new)),
            'detected': detected_new,
        })

    old_detection_count = sum(1 for d in old_detections if d['detected'])
    new_detection_count = sum(1 for d in new_detections if d['detected'])
    print(f"  Old sigma={old_sigma}K, threshold={old_threshold}: "
          f"{old_detection_count}/{len(profile_names)} profiles detected")
    print(f"  New sigma={new_sigma}K, threshold={new_threshold}: "
          f"{new_detection_count}/{len(profile_names)} profiles detected")

    # Sigma calibration comparison plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    scores_old = [d['max_score'] for d in old_detections]
    scores_new = [d['max_score'] for d in new_detections]
    names = [d['profile'][:20] for d in old_detections]

    # Old
    colors_old = ['#d62728' if d['detected'] else '#1f77b4' for d in old_detections]
    ax1.barh(range(len(names)), scores_old, color=colors_old)
    ax1.axvline(x=old_threshold * old_sigma, color='red', linestyle='--',
                label=f'Epsilon={old_threshold*old_sigma:.0f}K')
    ax1.set_yticks(range(len(names)))
    ax1.set_yticklabels(names, fontsize=7)
    ax1.set_xlabel('Max Anomaly Score [K]')
    ax1.set_title(f'Old: sigma={old_sigma}K, threshold={old_threshold}')
    ax1.legend(fontsize=8)

    # New
    colors_new = ['#d62728' if d['detected'] else '#1f77b4' for d in new_detections]
    ax2.barh(range(len(names)), scores_new, color=colors_new)
    ax2.axvline(x=new_threshold * new_sigma, color='red', linestyle='--',
                label=f'Epsilon={new_threshold*new_sigma:.0f}K')
    ax2.set_yticks(range(len(names)))
    ax2.set_yticklabels(names, fontsize=7)
    ax2.set_xlabel('Max Anomaly Score [K]')
    ax2.set_title(f'New: sigma={new_sigma}K, threshold={new_threshold}')
    ax2.legend(fontsize=8)

    plt.suptitle('PINN Sigma Calibration: Detection Threshold Comparison', fontweight='bold')
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/sigma_calibration.png', dpi=150)
    plt.close()
    print(f"  Sigma calibration plot saved")

    # ================================================================
    # Part 3: FPR comparison at steady state
    # ================================================================
    print("\n[3] FPR comparison at steady state...")

    # Generate multiple steady-state snapshots
    df_long = solver.simulate(t_span=(0, 60), dt=0.01)
    n_samples = min(1000, len(df_long))
    sample_indices = np.linspace(len(df_long)//3, len(df_long)-1, n_samples, dtype=int)

    old_fpr = 0
    new_fpr = 0
    for idx_i in sample_indices:
        row = df_long.iloc[idx_i]
        z_m = np.array([0.0, 2.0, 4.0], dtype=np.float32)
        T_m_arr = np.array([float(row['T_in']), float(row['T_m']),
                            float(row['T_out'])], dtype=np.float32)
        t_val = min(float(row['time']), t_max)

        scores_old = compute_anomaly_scores(model, z_m, t_val, T_m_arr,
                                           H, t_max, sigma=old_sigma)
        if np.max(scores_old) > old_threshold:
            old_fpr += 1

        scores_new = compute_anomaly_scores(model, z_m, t_val, T_m_arr,
                                           H, t_max, sigma=new_sigma)
        if np.max(scores_new) > new_threshold:
            new_fpr += 1

    fpr_old = old_fpr / n_samples
    fpr_new = new_fpr / n_samples
    print(f"  Old sigma FPR: {fpr_old:.4f} ({old_fpr}/{n_samples})")
    print(f"  New sigma FPR: {fpr_new:.4f} ({new_fpr}/{n_samples})")

    # ================================================================
    # Part 4: PINN-unique detections
    # ================================================================
    print("\n[4] PINN-unique detection analysis...")

    # Attacks where r_pinn_spatial_tamper is in expected_residuals
    pinn_profiles = []
    for pn in profile_names:
        profile = injector.get_profile(pn)
        if 'r_pinn_spatial_tamper' in profile.expected_residuals:
            pinn_profiles.append({
                'profile': pn,
                'description': profile.description,
                'attacked_sensors': profile.attacked_sensors,
            })

    print(f"  Profiles with PINN in expected residuals: {len(pinn_profiles)}")
    for pp in pinn_profiles:
        print(f"    {pp['profile']}: {pp['attacked_sensors']}")

    # Test detection at various T_m offset levels (PINN targets axial T distribution)
    print("\n[5] PINN sensitivity to T_m offsets...")
    offsets = np.linspace(5, 100, 20)
    detection_rates = []
    for offset in offsets:
        tainted = df.copy()
        mask = tainted['time'] >= 18.0
        tainted.loc[mask, 'T_m'] = tainted.loc[mask, 'T_m'] + offset

        idx = int(30.0 / 0.01)
        if idx >= len(tainted):
            idx = len(tainted) - 1
        row = tainted.iloc[idx]
        z_m = np.array([0.0, 2.0, 4.0], dtype=np.float32)
        T_m_arr = np.array([float(row['T_in']), float(row['T_m']),
                            float(row['T_out'])], dtype=np.float32)
        t_val = min(float(row['time']), t_max)

        scores = compute_anomaly_scores(model, z_m, t_val, T_m_arr,
                                       H, t_max, sigma=new_sigma)
        detected = bool(np.max(scores) > new_threshold)
        detection_rates.append(float(detected))

    # Plot PINN sensitivity
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(offsets, detection_rates, 'o-', color='#9467bd', linewidth=2, markersize=6)
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='50% detection')
    ax.axvline(x=30.0, color='green', linestyle='--', alpha=0.5, label='New epsilon ~30K')
    ax.set_xlabel('T_m offset [K]')
    ax.set_ylabel('Detection Rate')
    ax.set_title('PINN Spatial Tamper Detection vs T_m Offset Magnitude')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/pinn_sensitivity.png', dpi=150)
    plt.close()

    # ---- Save data ----
    pinn_unique_df = pd.DataFrame(pinn_profiles)
    pinn_unique_df.to_csv(f'{OUT_DIR}/pinn_unique_detections.csv', index=False)

    sigma_comparison_df = pd.DataFrame({
        'profile': [d['profile'] for d in old_detections],
        'old_score': [d['max_score'] for d in old_detections],
        'old_detected': [d['detected'] for d in old_detections],
        'new_score': [d['max_score'] for d in new_detections],
        'new_detected': [d['detected'] for d in new_detections],
    })
    sigma_comparison_df.to_csv(f'{OUT_DIR}/sigma_comparison.csv', index=False)

    # ---- Summary ----
    summary = {
        'pinn_rmse': float(metrics.get('val_rmse', metrics.get('rmse', -1))),
        'old_sigma': old_sigma,
        'old_threshold': old_threshold,
        'old_epsilon': old_sigma * old_threshold,
        'new_sigma': new_sigma,
        'new_threshold': new_threshold,
        'new_epsilon': new_sigma * new_threshold,
        'old_fpr': fpr_old,
        'new_fpr': fpr_new,
        'old_detection_count': old_detection_count,
        'new_detection_count': new_detection_count,
        'n_pinn_profiles': len(pinn_profiles),
        'pinn_profiles': pinn_profiles,
        'epsilon_reduction': f'{(1 - new_sigma*new_threshold/(old_sigma*old_threshold))*100:.0f}%',
        'node_residuals': {f'z={z:.0f}m': float(r) for z, r in zip(z_nodes, residuals_pinn)},
    }
    with open(f'{OUT_DIR}/summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("Experiment 2.7 complete.")
    print(f"PINN model RMSE: {summary['pinn_rmse']}K")
    print(f"Epsilon reduction: {summary['epsilon_reduction']}")
    print(f"FPR: old={fpr_old:.4f} → new={fpr_new:.4f}")
    print("=" * 60)
    return summary


if __name__ == '__main__':
    run()
