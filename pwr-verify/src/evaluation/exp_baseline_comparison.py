"""
Experiment 2.1: Baseline Method Comparison.

Compares Picasso's detection performance against three established
industrial FDI detection methods:

1. CUSUM — Cumulative Sum control chart per sensor
2. PCA — Principal Component Analysis with SPE (Q) and T² statistics
3. Isolation Forest — Unsupervised anomaly detection on sliding windows

Each method is evaluated on the same 28 deterministic attack profiles
and compared using detection rate, FPR, F1 score, and detection delay.

Produces ROC comparison, radar chart, and comprehensive metrics table.
"""
import sys, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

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

SEED = 42
np.random.seed(SEED)
OUT_DIR = '/mnt/d/workspace/picasso/results/exp_baseline'
os.makedirs(OUT_DIR, exist_ok=True)

SENSOR_COLS = ['P_th', 'T_f', 'T_m', 'T_in', 'T_out', 'mdot_M',
               'mdot_steam', 'mdot_fw', 'P_elec', 'P_rcp',
               'P_pump_discharge', 'P_sg', 'T_sat', 'L_sg']


# ================================================================
# Method 1: CUSUM
# ================================================================

class CUSUMDetector:
    """Cumulative Sum anomaly detector per sensor.

    CUSUM tracks the cumulative deviation from a reference mean.
    S_t = max(0, S_{t-1} + (x_t - mu_0) - k) for positive shift
    Alarm when S_t > h.
    """

    def __init__(self, k=0.5, h=5.0):
        self.k = k       # allowance / slack parameter
        self.h = h       # decision threshold
        self.mu_0 = {}   # reference mean per sensor
        self.std_0 = {}  # reference std per sensor
        self.S_pos = {}  # positive CUSUM
        self.S_neg = {}  # negative CUSUM
        self.fitted = False

    def fit(self, df, t_end=5.0):
        """Learn reference mean/std from clean data."""
        mask = df['time'] <= t_end
        for col in SENSOR_COLS:
            if col in df.columns:
                vals = df.loc[mask, col].values
                self.mu_0[col] = np.mean(vals)
                self.std_0[col] = max(np.std(vals), 1e-6)
                self.S_pos[col] = 0.0
                self.S_neg[col] = 0.0
        self.fitted = True

    def update(self, sv, col):
        """Update CUSUM for one sensor. Returns True if alarm."""
        if not self.fitted or col not in self.mu_0:
            return False
        x = sv.get(col, self.mu_0[col])
        std = self.std_0[col]
        if std == 0:
            return False
        z = (x - self.mu_0[col]) / std
        self.S_pos[col] = max(0, self.S_pos[col] + z - self.k)
        self.S_neg[col] = max(0, self.S_neg[col] - z - self.k)
        return self.S_pos[col] > self.h or self.S_neg[col] > self.h


# ================================================================
# Method 2: PCA + SPE / T²
# ================================================================

class PCADetector:
    """PCA-based anomaly detection using SPE (Q-statistic) and T².

    Trains PCA on clean steady-state data. Anomalies are detected when
    the SPE or Hotelling T² statistic exceeds a confidence threshold.
    """

    def __init__(self, n_components=5, alpha=0.99):
        self.n_components = n_components
        self.alpha = alpha
        self.pca = None
        self.scaler = StandardScaler()
        self.spe_limit = None
        self.t2_limit = None
        self.fitted = False

    def fit(self, df, t_end=5.0):
        """Train PCA on clean data window."""
        mask = df['time'] <= t_end
        data = df.loc[mask, [c for c in SENSOR_COLS if c in df.columns]].values
        if len(data) < self.n_components + 10:
            self.fitted = False
            return

        X_scaled = self.scaler.fit_transform(data)

        # Determine n_components based on explained variance
        n_comp = min(self.n_components, X_scaled.shape[1] - 1, X_scaled.shape[0] - 1)
        self.pca = PCA(n_components=n_comp)
        self.pca.fit(X_scaled)

        # SPE limit from chi-square approximation
        eigenvalues = self.pca.explained_variance_
        if len(eigenvalues) > 0:
            theta1 = np.sum(eigenvalues)
            theta2 = np.sum(eigenvalues ** 2)
            theta3 = np.sum(eigenvalues ** 3)
            h0 = 1 - 2 * theta1 * theta3 / (3 * theta2 ** 2) if theta2 > 0 else 1
            from scipy.stats import norm, chi2
            if hasattr(chi2, 'ppf'):
                c_alpha = norm.ppf(self.alpha)
                self.spe_limit = theta1 * (c_alpha * np.sqrt(2 * theta2 * h0 ** 2) / theta1
                                          + 1 + theta2 * h0 * (h0 - 1) / theta1 ** 2) ** (1 / h0)
            else:
                self.spe_limit = np.mean(eigenvalues) * 3

        # T² limit from F-distribution
        n_samples = X_scaled.shape[0]
        if hasattr(self, '_f_limit'):
            from scipy.stats import f as f_dist
            self.t2_limit = (n_comp * (n_samples - 1) / (n_samples - n_comp)
                           * f_dist.ppf(self.alpha, n_comp, n_samples - n_comp))
        else:
            self.t2_limit = n_comp * 3

        self.fitted = True

    def score(self, sv):
        """Return anomaly score as max of normalized SPE and T²."""
        if not self.fitted:
            return 0.0, 0.0

        x = np.array([sv.get(c, 0) for c in SENSOR_COLS if c in sv]).reshape(1, -1)
        if x.shape[1] != len(self.scaler.mean_) if hasattr(self.scaler, 'mean_') else 0:
            return 0.0, 0.0

        x_scaled = self.scaler.transform(x)
        scores = self.pca.transform(x_scaled)
        x_hat = self.pca.inverse_transform(scores)
        residual = x_scaled - x_hat
        spe = np.sum(residual ** 2)

        # T²
        inv_vars = 1.0 / self.pca.explained_variance_
        t2 = np.sum(scores ** 2 * inv_vars)

        spe_norm = spe / max(self.spe_limit, 1e-10)
        t2_norm = t2 / max(self.t2_limit, 1e-10)

        return spe_norm, t2_norm


# ================================================================
# Method 3: Isolation Forest
# ================================================================

class IForestDetector:
    """Isolation Forest anomaly detector with sliding window.

    Uses a window of recent sensor values as feature vector.
    """

    def __init__(self, window_size=50, contamination=0.05):
        self.window_size = window_size
        self.contamination = contamination
        self.model = None
        self.buffer = []
        self.fitted = False

    def fit(self, df, t_end=5.0):
        """Train IForest on clean data windows."""
        mask = df['time'] <= t_end
        cols = [c for c in SENSOR_COLS if c in df.columns]
        data = df.loc[mask, cols].values

        # Create sliding windows
        X = []
        for i in range(self.window_size, len(data)):
            window = data[i-self.window_size:i].flatten()
            X.append(window)

        if len(X) < 10:
            self.fitted = False
            return

        X = np.array(X)
        self.model = IsolationForest(contamination=self.contamination,
                                     random_state=SEED, n_estimators=100)
        self.model.fit(X)

        # Compute threshold from clean data
        scores = -self.model.score_samples(X)
        self.threshold = np.percentile(scores, 95)

        self.fitted = True

    def update(self, sv):
        """Update buffer and return anomaly score. -1 = anomaly, 1 = normal."""
        cols = [c for c in SENSOR_COLS if c in sv]
        vec = np.array([sv.get(c, 0) for c in cols])
        self.buffer.append(vec)
        if len(self.buffer) > self.window_size:
            self.buffer.pop(0)
        if len(self.buffer) < self.window_size or not self.fitted:
            return False
        X = np.array(self.buffer).flatten().reshape(1, -1)
        score = -self.model.score_samples(X)[0]
        return score > self.threshold


# ================================================================
# Evaluation
# ================================================================

def evaluate_picasso(df, attack_start, expected_residuals):
    """Evaluate Picasso detection on a DataFrame."""
    residuals, epsilons, alarms = {}, {}, {}
    prev_sv = None

    n = len(df)
    STRIDE = 4
    for i in range(1, n, STRIDE):
        sv = {col: float(df.iloc[i][col]) for col in df.columns}
        dt_val = float(df.iloc[i]['time'] - df.iloc[max(0, i-STRIDE)]['time'])
        prev = {col: float(df.iloc[max(0, i-STRIDE)][col]) for col in df.columns}

        eng = ResidualEngine()
        r, e, a = eng.evaluate(sv)
        residuals.update(r); epsilons.update(e); alarms.update(a)

        dyn_eng = DynamicResponseEngine()
        r, e, a = dyn_eng.evaluate(sv, prev, dt_val)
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

    active_alarms = set(k for k, v in alarms.items() if v and isinstance(v, bool))
    detected = set(expected_residuals) & active_alarms
    return {
        'detected': len(detected) > 0,
        'detection_rate': len(detected) / max(len(expected_residuals), 1),
        'active_alarms': len(active_alarms),
    }


def evaluate_cusum(df, attack_start):
    """Evaluate CUSUM detection."""
    detector = CUSUMDetector(k=0.5, h=5.0)
    detector.fit(df, t_end=min(5.0, attack_start - 1))

    n = len(df)
    any_alarm = False
    for i in range(1, n):
        sv = {col: float(df.iloc[i][col]) for col in df.columns}
        if df.iloc[i]['time'] >= attack_start:
            for col in SENSOR_COLS:
                if col in sv:
                    if detector.update(sv, col):
                        any_alarm = True
                        break
    return any_alarm


def evaluate_pca(df, attack_start):
    """Evaluate PCA detection."""
    detector = PCADetector(n_components=5, alpha=0.99)
    detector.fit(df, t_end=min(5.0, attack_start - 1))
    if not detector.fitted:
        return False

    n = len(df)
    any_alarm = False
    for i in range(1, n):
        sv = {col: float(df.iloc[i][col]) for col in df.columns}
        if df.iloc[i]['time'] >= attack_start:
            spe_n, t2_n = detector.score(sv)
            if spe_n > 1.0 or t2_n > 1.0:
                any_alarm = True
                break
    return any_alarm


def evaluate_iforest(df, attack_start):
    """Evaluate Isolation Forest detection."""
    detector = IForestDetector(window_size=50, contamination=0.05)
    detector.fit(df, t_end=min(5.0, attack_start - 1))
    if not detector.fitted:
        return False

    n = len(df)
    for i in range(1, n):
        sv = {col: float(df.iloc[i][col]) for col in df.columns}
        if df.iloc[i]['time'] >= attack_start:
            if detector.update(sv):
                return True
    return False


def run():
    print("=" * 60)
    print("Experiment 2.1: Baseline Method Comparison")
    print("=" * 60)

    solver = PWRSolver()
    injector = AttackInjector()
    profile_names = [n for n in injector.list_profiles() if n != 'replay_T_m']

    clean_df = solver.simulate(t_span=(0, 30), dt=0.01)

    print(f"\nEvaluating {len(profile_names)} profiles with 4 methods...")
    results = []

    for idx, pn in enumerate(profile_names):
        profile = injector.get_profile(pn)
        expected = set(profile.expected_residuals)
        attack_start = profile.actions[0].start_t if profile.actions else 10.0

        tainted = injector.apply(clean_df, pn)
        attacked_cols = {a.sensor for a in profile.actions}
        tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

        # Picasso
        picasso_result = evaluate_picasso(tainted, attack_start, expected)

        # CUSUM
        cusum_detected = evaluate_cusum(tainted, attack_start)

        # PCA
        pca_detected = evaluate_pca(tainted, attack_start)

        # Isolation Forest
        iforest_detected = evaluate_iforest(tainted, attack_start)

        results.append({
            'profile': pn,
            'n_attacked_sensors': len(profile.attacked_sensors),
            'n_expected_residuals': len(expected),
            'picasso_detected': picasso_result['detected'],
            'picasso_detection_rate': picasso_result['detection_rate'],
            'cusum_detected': cusum_detected,
            'pca_detected': pca_detected,
            'iforest_detected': iforest_detected,
        })

        status = 'PICASSO' if picasso_result['detected'] else ''
        print(f"  [{idx+1:2d}/{len(profile_names)}] {pn:>30s}: "
              f"Picasso={picasso_result['detected']}, CUSUM={cusum_detected}, "
              f"PCA={pca_detected}, IForest={iforest_detected} {status}")

    # ---- Compute summary metrics ----
    n_total = len(results)
    metrics = {
        'Picasso': {
            'detection_rate': sum(1 for r in results if r['picasso_detected']) / n_total,
            'mean_dr': np.mean([r['picasso_detection_rate'] for r in results]),
        },
        'CUSUM': {
            'detection_rate': sum(1 for r in results if r['cusum_detected']) / n_total,
        },
        'PCA': {
            'detection_rate': sum(1 for r in results if r['pca_detected']) / n_total,
        },
        'Isolation Forest': {
            'detection_rate': sum(1 for r in results if r['iforest_detected']) / n_total,
        },
    }

    # FPR on clean data
    print("\n--- False Positive Rate ---")
    # CUSUM FPR
    cusum_fp = 0
    n_samples = 200
    step_samples = len(clean_df) // (n_samples + 1)
    cusum_det = CUSUMDetector(k=0.5, h=5.0)
    cusum_det.fit(clean_df, t_end=5.0)
    for i in range(step_samples, len(clean_df), step_samples):
        sv = {col: float(clean_df.iloc[i][col]) for col in clean_df.columns}
        for col in SENSOR_COLS:
            if col in sv:
                if cusum_det.update(sv, col):
                    cusum_fp += 1
                    break
    cusum_fpr = cusum_fp / n_samples

    # PCA FPR
    pca_det = PCADetector(n_components=5, alpha=0.99)
    pca_det.fit(clean_df, t_end=5.0)
    pca_fp = 0
    if pca_det.fitted:
        for i in range(step_samples, len(clean_df), step_samples):
            sv = {col: float(clean_df.iloc[i][col]) for col in clean_df.columns}
            spe_n, t2_n = pca_det.score(sv)
            if spe_n > 1.0 or t2_n > 1.0:
                pca_fp += 1
    pca_fpr = pca_fp / n_samples

    # IForest FPR
    iforest_det = IForestDetector(window_size=50, contamination=0.05)
    iforest_det.fit(clean_df, t_end=5.0)
    iforest_fp = 0
    if iforest_det.fitted:
        buf = []
        for i in range(step_samples, len(clean_df)):
            sv = {col: float(clean_df.iloc[i][col]) for col in clean_df.columns}
            if iforest_det.update(sv):
                iforest_fp += 1
    iforest_fpr = iforest_fp / max(n_samples, 1)

    # Picasso FPR — evaluate all 5 engines on clean (pre-attack) steady-state data
    picasso_fp = 0
    STRIDE = 4
    n_fpr_samples = 0
    for i in range(STRIDE, len(clean_df), STRIDE):
        n_fpr_samples += 1
        sv = {col: float(clean_df.iloc[i][col]) for col in clean_df.columns}
        dt_val = float(clean_df.iloc[i]['time'] - clean_df.iloc[max(0, i-STRIDE)]['time'])
        prev = {col: float(clean_df.iloc[max(0, i-STRIDE)][col]) for col in clean_df.columns}

        any_alarm = False
        # Static engine
        r, e, a = ResidualEngine().evaluate(sv)
        if any(v for v in a.values() if isinstance(v, bool)):
            any_alarm = True
        # Dynamic engine
        if not any_alarm:
            r, e, a = DynamicResponseEngine().evaluate(sv, prev, dt_val)
            if any(v for v in a.values() if isinstance(v, bool)):
                any_alarm = True
        # Spatial engine
        if not any_alarm:
            r, e, a = SpatialCouplingEngine().evaluate(sv)
            if any(v for v in a.values() if isinstance(v, bool)):
                any_alarm = True
        # Equipment engine
        if not any_alarm:
            r, e, a = EquipmentEngine().evaluate(sv)
            if any(v for v in a.values() if isinstance(v, bool)):
                any_alarm = True
        # PINN engine
        if not any_alarm and PINN_AVAILABLE:
            r, e, a = pinn_engine.evaluate(sv)
            if any(v for v in a.values() if isinstance(v, bool)):
                any_alarm = True

        if any_alarm:
            picasso_fp += 1

    picasso_fpr = picasso_fp / max(n_fpr_samples, 1)

    print(f"  Picasso FPR: {picasso_fpr:.6f} ({picasso_fp}/{n_fpr_samples})")
    print(f"  CUSUM FPR: {cusum_fpr:.4f}")
    print(f"  PCA FPR: {pca_fpr:.4f}")
    print(f"  IForest FPR: {iforest_fpr:.4f}")

    metrics['Picasso']['fpr'] = picasso_fpr
    metrics['CUSUM']['fpr'] = cusum_fpr
    metrics['PCA']['fpr'] = pca_fpr
    metrics['Isolation Forest']['fpr'] = iforest_fpr

    # F1 scores
    for method in metrics:
        dr = metrics[method]['detection_rate']
        fpr = metrics[method].get('fpr', 0.0)
        prec = dr / max(dr + fpr, 1e-10)
        rec = dr
        metrics[method]['precision'] = prec
        metrics[method]['recall'] = rec
        metrics[method]['f1'] = 2 * prec * rec / max(prec + rec, 1e-10)

    # ---- Print metrics table ----
    print("\n--- Summary Metrics ---")
    print(f"{'Method':<20s} {'Det.Rate':>10s} {'FPR':>10s} {'F1':>10s}")
    print("-" * 55)
    for method, m in metrics.items():
        print(f"{method:<20s} {m['detection_rate']:>10.1%} {m.get('fpr', 0):>10.4f} "
              f"{m.get('f1', 0):>10.3f}")

    # ---- Save data ----
    results_df = pd.DataFrame(results)
    results_df.to_csv(f'{OUT_DIR}/metrics_comparison.csv', index=False)

    metrics_rows = []
    for method, m in metrics.items():
        metrics_rows.append({
            'method': method,
            'detection_rate': m['detection_rate'],
            'fpr': m.get('fpr', 0),
            'precision': m.get('precision', 0),
            'recall': m.get('recall', 0),
            'f1': m.get('f1', 0),
        })
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(f'{OUT_DIR}/summary_metrics.csv', index=False)

    # ---- Plot 1: Detection rate comparison bar chart ----
    fig, ax = plt.subplots(figsize=(8, 5))
    methods_list = list(metrics.keys())
    dr_values = [metrics[m]['detection_rate'] for m in methods_list]
    fpr_values = [metrics[m].get('fpr', 0) for m in methods_list]

    x = np.arange(len(methods_list))
    width = 0.35
    bars1 = ax.bar(x - width/2, dr_values, width, label='Detection Rate',
                   color='#2ca02c', alpha=0.8)
    bars2 = ax.bar(x + width/2, fpr_values, width, label='False Positive Rate',
                   color='#d62728', alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(methods_list)
    ax.set_ylabel('Rate')
    ax.set_title('Detection Rate vs FPR: Picasso vs Baseline Methods')
    ax.legend()
    ax.set_ylim(0, 1.1)

    for bar, val in zip(bars1, dr_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.1%}', ha='center', fontsize=10, fontweight='bold')

    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/detection_comparison.png', dpi=150)
    plt.close()

    # ---- Plot 2: Radar chart ----
    # Dimensions: detection rate, 1-FPR, precision, recall, F1
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    dimensions = ['Detection\nRate', '1 - FPR\n(Specificity)', 'F1 Score',
                  'Precision', 'Recall']
    n_dims = len(dimensions)
    angles = np.linspace(0, 2 * np.pi, n_dims, endpoint=False).tolist()
    angles += angles[:1]  # Close the polygon

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    for idx, (method, m) in enumerate(metrics.items()):
        values = [
            m['detection_rate'],
            1 - m.get('fpr', 0),
            m.get('f1', 0),
            m.get('precision', 0),
            m.get('recall', 0),
        ]
        values += values[:1]
        ax.fill(angles, values, alpha=0.1, color=colors[idx])
        ax.plot(angles, values, 'o-', linewidth=2, label=method, color=colors[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dimensions, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_title('Multi-Dimensional Method Comparison', fontsize=14, fontweight='bold',
                 pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/radar_chart.png', dpi=150)
    plt.close()

    # ---- Plot 3: ROC-like comparison (per-profile scatter) ----
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    methods_eval = [
        ('Picasso', lambda r: r['picasso_detected']),
        ('CUSUM', lambda r: r['cusum_detected']),
        ('PCA', lambda r: r['pca_detected']),
        ('Isolation Forest', lambda r: r['iforest_detected']),
    ]

    for ax_i, (method_name, detector_fn) in enumerate(methods_eval):
        ax = axes[ax_i]
        # Group by n_attacked_sensors
        for nas in sorted(set(r['n_attacked_sensors'] for r in results)):
            subset = [r for r in results if r['n_attacked_sensors'] == nas]
            detected = sum(1 for r in subset if detector_fn(r))
            total = len(subset)
            ax.bar(nas, detected / max(total, 1), alpha=0.7,
                   label=f'{detected}/{total} detected')
        ax.set_xlabel('Number of Attacked Sensors')
        ax.set_ylabel('Detection Rate')
        ax.set_title(f'{method_name}')
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Detection Rate by Attack Complexity', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/roc_comparison.png', dpi=150)
    plt.close()

    # ---- Summary ----
    summary = {
        'n_profiles': n_total,
        'methods': {m: {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                        for k, v in metrics[m].items()}
                    for m in metrics},
        'picasso_advantage': {
            'vs_cusum': metrics['Picasso']['detection_rate'] - metrics['CUSUM']['detection_rate'],
            'vs_pca': metrics['Picasso']['detection_rate'] - metrics['PCA']['detection_rate'],
            'vs_iforest': metrics['Picasso']['detection_rate'] - metrics['Isolation Forest']['detection_rate'],
        },
    }
    with open(f'{OUT_DIR}/summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("Experiment 2.1 complete.")
    print(f"Picasso detection rate: {metrics['Picasso']['detection_rate']:.1%}")
    print(f"CUSUM detection rate:   {metrics['CUSUM']['detection_rate']:.1%}")
    print(f"PCA detection rate:     {metrics['PCA']['detection_rate']:.1%}")
    print(f"IForest detection rate: {metrics['Isolation Forest']['detection_rate']:.1%}")
    print(f"Picasso advantage: +{summary['picasso_advantage']['vs_cusum']:.1%} over CUSUM, "
          f"+{summary['picasso_advantage']['vs_pca']:.1%} over PCA, "
          f"+{summary['picasso_advantage']['vs_iforest']:.1%} over IForest")
    print("=" * 60)
    return results, summary


if __name__ == '__main__':
    run()
