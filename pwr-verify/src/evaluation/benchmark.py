"""
Quantitative Evaluation Benchmark — Task A of Phase 7.

Provides detection rate, false positive rate, confusion matrices,
blind spot analysis, and parameter sensitivity sweeps for all
28 attack profiles × 33 physical residuals.

Builds on top of the existing evaluate() methods — does not modify
any engine code.
"""
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any
from copy import deepcopy
from collections import defaultdict

sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
sys.path.insert(0, '/mnt/d/workspace/picasso/src/engine')
sys.path.insert(0, '/mnt/d/workspace/picasso/src/attacks')

from pwr_sim import PWRSolver, recompute_spatial_columns
from residual_engine import ResidualEngine, PhysicsParams
from dynamic_response import DynamicResponseEngine
from spatial_coupling import SpatialCouplingEngine
from equipment import EquipmentEngine
from attribution import ALL_RESIDUALS, AttributionEngine
from injector import AttackInjector, AttackProfile, AttackAction
from pinn_engine import pinn_engine


@dataclass
class ProfileMetrics:
    """Quantitative detection metrics for a single attack profile."""
    profile_name: str
    expected_residuals: List[str]
    attacked_sensors: List[str]
    # Per-residual metrics during attack window
    detection_rates: Dict[str, float] = field(default_factory=dict)
    tpr: float = 0.0          # TP / (TP + FN) over expected residuals
    fpr: float = 0.0          # FP / (FP + TN) over non-expected residuals
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    mean_time_to_detect: float = float('inf')  # seconds from attack start
    alarm_fraction: float = 0.0  # fraction of attack-window timesteps with any alarm


@dataclass
class BenchmarkResult:
    """Complete benchmark output."""
    profiles: List[ProfileMetrics]
    coverage_matrix: np.ndarray  # [n_profiles, n_residuals]
    profile_names: List[str]
    residual_names: List[str]
    steady_state_fpr: float
    blind_spot: dict
    param_sweeps: dict


class BenchmarkRunner:
    """Runs quantitative evaluation across all attack profiles."""

    def __init__(self):
        self.solver = PWRSolver()
        self.injector = AttackInjector()
        self.physics_params = PhysicsParams()
        # Exclude replay (no actions) and noise (non-deterministic) from
        # some analyses where determinism matters
        self._deterministic_profiles = [
            n for n in self.injector.list_profiles()
            if n not in ('replay_T_m', 'noise_injection')
        ]

    # ================================================================
    # Core evaluation
    # ================================================================

    def _evaluate_all_engines_dataframe(self, df: pd.DataFrame,
                                        attack_start_t: float = 0.0
                                        ) -> pd.DataFrame:
        """Evaluate all 33 residuals across a full DataFrame.

        Iterates timestep-by-timestep to preserve engine buffer state.
        Returns a DataFrame with columns: r_*, eps_*, alarm_* for all 33.
        """
        eng = ResidualEngine()
        dyn_eng = DynamicResponseEngine()
        spat_eng = SpatialCouplingEngine()
        equip_eng = EquipmentEngine()

        n = len(df)
        result_cols = {}
        for rn in ALL_RESIDUALS:
            result_cols[rn] = np.zeros(n)
            result_cols['eps_' + rn[2:]] = np.zeros(n)
            result_cols['alarm_' + rn[2:]] = np.zeros(n, dtype=bool)

        prev_sv = None
        for i in range(n):
            row = df.iloc[i]
            sv = {col: float(row[col]) for col in df.columns}
            dt = row['time'] - (df.iloc[i - 1]['time'] if i > 0 else 0.01)

            r1, e1, a1 = eng.evaluate(sv)
            r2, e2, a2 = dyn_eng.evaluate(sv, prev_sv, dt)
            r3, e3, a3 = spat_eng.evaluate(sv)
            r4, e4, a4 = equip_eng.evaluate(sv)
            r5, e5, a5 = pinn_engine.evaluate(sv)

            residuals = {}; epsilons = {}; alarms = {}
            residuals.update(r1); residuals.update(r2)
            residuals.update(r3); residuals.update(r4)
            residuals.update(r5)
            epsilons.update(e1); epsilons.update(e2)
            epsilons.update(e3); epsilons.update(e4)
            epsilons.update(e5)
            alarms.update(a1); alarms.update(a2)
            alarms.update(a3); alarms.update(a4)
            alarms.update(a5)

            for rn in ALL_RESIDUALS:
                result_cols[rn][i] = residuals[rn]
                result_cols['eps_' + rn[2:]][i] = epsilons[rn]
                result_cols['alarm_' + rn[2:]][i] = alarms[rn]

            prev_sv = sv

        result = df.copy()
        for key, values in result_cols.items():
            result[key] = values
        return result

    def run_clean_baseline(self, t_span: Tuple[float, float] = (0, 60),
                           dt: float = 0.01) -> pd.DataFrame:
        """Generate and evaluate a clean (no-attack) simulation."""
        clean_df = self.solver.simulate(t_span=t_span, dt=dt)
        return self._evaluate_all_engines_dataframe(clean_df)

    def run_attack(self, profile_name: str,
                   t_span: Tuple[float, float] = (0, 60),
                   dt: float = 0.01) -> pd.DataFrame:
        """Apply attack and evaluate all engines."""
        clean_df = self.solver.simulate(t_span=t_span, dt=dt)
        profile = self.injector.get_profile(profile_name)
        tainted = self.injector.apply(clean_df, profile_name)
        attacked_cols = {a.sensor for a in profile.actions}
        tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)
        return self._evaluate_all_engines_dataframe(tainted)

    # ================================================================
    # Confusion matrix per residual
    # ================================================================

    def compute_per_timestep_confusion(self,
                                       alarm_col: np.ndarray,
                                       is_expected: bool,
                                       attack_mask: np.ndarray
                                       ) -> Dict[str, int]:
        """Compute TP/FP/TN/FN for a single residual over attack window.

        Args:
            alarm_col: boolean array, alarm state at each timestep
            is_expected: True if this residual is in profile.expected_residuals
            attack_mask: boolean array, True for timesteps after attack starts

        Returns:
            {'TP': int, 'FP': int, 'TN': int, 'FN': int}
        """
        active = alarm_col & attack_mask
        inactive = (~alarm_col) & attack_mask

        if is_expected:
            tp = int(np.sum(active))
            fn = int(np.sum(inactive))
            fp = 0
            tn = 0
        else:
            fp = int(np.sum(active))
            tn = int(np.sum(inactive))
            tp = 0
            fn = 0

        return {'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn}

    # ================================================================
    # Per-profile metrics
    # ================================================================

    def compute_profile_metrics(self, profile_name: str,
                                t_span: Tuple[float, float] = (0, 60),
                                dt: float = 0.01) -> ProfileMetrics:
        """Compute full detection metrics for an attack profile."""
        profile = self.injector.get_profile(profile_name)
        expected = set(profile.expected_residuals)
        attack_start = profile.actions[0].start_t if profile.actions else 10.0

        result_df = self.run_attack(profile_name, t_span, dt)
        attack_mask = result_df['time'].values >= attack_start

        metrics = ProfileMetrics(
            profile_name=profile_name,
            expected_residuals=list(expected),
            attacked_sensors=list(profile.attacked_sensors),
        )

        tp_total = 0; fn_total = 0; fp_total = 0; tn_total = 0

        for rn in ALL_RESIDUALS:
            alarm_col = result_df[f'alarm_{rn[2:]}'].values
            is_exp = rn in expected
            conf = self.compute_per_timestep_confusion(alarm_col, is_exp, attack_mask)

            tp_total += conf['TP']; fn_total += conf['FN']
            fp_total += conf['FP']; tn_total += conf['TN']

            n_active = conf['TP'] + conf['FN'] if is_exp else 0
            if is_exp and n_active > 0:
                metrics.detection_rates[rn] = conf['TP'] / n_active
            elif is_exp:
                metrics.detection_rates[rn] = 0.0

        metrics.tpr = tp_total / max(tp_total + fn_total, 1)
        metrics.fpr = fp_total / max(fp_total + tn_total, 1)
        metrics.recall = metrics.tpr
        metrics.precision = tp_total / max(tp_total + fp_total, 1)
        metrics.f1 = (2 * metrics.precision * metrics.recall /
                      max(metrics.precision + metrics.recall, 1e-10))

        # Mean time to detection: first timestep where an expected residual fires
        attack_indices = np.where(attack_mask)[0]
        if len(attack_indices) > 0 and expected:
            first_detect = float('inf')
            for rn in expected:
                alarm_col = result_df[f'alarm_{rn[2:]}'].values
                fire_indices = np.where(alarm_col & attack_mask)[0]
                if len(fire_indices) > 0:
                    first_detect = min(first_detect, fire_indices[0])
            if first_detect != float('inf'):
                metrics.mean_time_to_detect = (
                    result_df['time'].iloc[int(first_detect)] - attack_start)
            else:
                metrics.mean_time_to_detect = float('inf')
        else:
            metrics.mean_time_to_detect = 0.0

        # Alarm fraction
        any_alarm = np.zeros(len(result_df), dtype=bool)
        for rn in ALL_RESIDUALS:
            any_alarm = any_alarm | result_df[f'alarm_{rn[2:]}'].values
        n_attack = np.sum(attack_mask)
        metrics.alarm_fraction = (np.sum(any_alarm & attack_mask) /
                                  max(n_attack, 1))

        return metrics

    # ================================================================
    # Coverage matrix
    # ================================================================

    def compute_coverage_matrix(self,
                                profiles: Optional[List[str]] = None
                                ) -> Tuple[np.ndarray, List[str], List[str]]:
        """Build detection-rate matrix: rows=profiles, cols=residuals.

        Returns:
            (matrix [n_profiles, 33], profile_names, residual_names)
        """
        if profiles is None:
            profiles = self._deterministic_profiles

        n_profiles = len(profiles)
        n_residuals = len(ALL_RESIDUALS)
        coverage = np.zeros((n_profiles, n_residuals))

        for i, pname in enumerate(profiles):
            profile = self.injector.get_profile(pname)
            expected = set(profile.expected_residuals)
            attack_start = profile.actions[0].start_t if profile.actions else 10.0

            result_df = self.run_attack(pname, (0, 60), 0.01)
            attack_mask = (result_df['time'].values >= attack_start).astype(int)

            for j, rn in enumerate(ALL_RESIDUALS):
                alarm_col = result_df[f'alarm_{rn[2:]}'].values.astype(int)
                n_attack = max(np.sum(attack_mask), 1)
                coverage[i, j] = np.sum(alarm_col * attack_mask) / n_attack

        return coverage, profiles, list(ALL_RESIDUALS)

    # ================================================================
    # Parameter sweeps
    # ================================================================

    def sweep_parameter(self, profile_name: str, param_name: str,
                        param_values: List[float],
                        t_span: Tuple[float, float] = (0, 60),
                        dt: float = 0.01) -> List[Dict[str, Any]]:
        """Sweep a parameter and measure detection rate.

        Args:
            profile_name: base attack profile to clone
            param_name: 'delta', 'target_ratio', or 'std'
            param_values: list of values to sweep

        Returns:
            list of dicts with keys: param_value, detection_rate, alarm_fraction
        """
        profile = self.injector.get_profile(profile_name)
        expected = set(profile.expected_residuals)
        attack_start = profile.actions[0].start_t if profile.actions else 10.0

        results = []
        for pv in param_values:
            # Clone profile with modified parameter
            variant = self._clone_profile_with_param(profile, param_name, pv)

            # Run simulation with variant
            clean_df = self.solver.simulate(t_span=t_span, dt=dt)
            tainted = self._apply_profile(clean_df, variant)
            attacked_cols = {a.sensor for a in variant.actions}
            tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

            result_df = self._evaluate_all_engines_dataframe(tainted)
            attack_mask = result_df['time'].values >= attack_start

            # Detection rate over expected residuals
            tp_total = 0
            total_expected = 0
            any_alarm = np.zeros(len(result_df), dtype=bool)
            for rn in expected:
                alarm_col = result_df[f'alarm_{rn[2:]}'].values
                any_alarm = any_alarm | alarm_col
                tp_total += np.sum(alarm_col & attack_mask)
                total_expected += np.sum(attack_mask)

            detection_rate = tp_total / max(total_expected, 1)
            alarm_fraction = (np.sum(any_alarm & attack_mask) /
                              max(np.sum(attack_mask), 1))

            results.append({
                'param_value': pv,
                'detection_rate': float(detection_rate),
                'alarm_fraction': float(alarm_fraction),
            })

        return results

    def _clone_profile_with_param(self, profile: AttackProfile,
                                  param_name: str,
                                  param_value: float) -> AttackProfile:
        """Clone an attack profile, modifying one parameter in all actions."""
        new_actions = []
        for action in profile.actions:
            new_params = dict(action.params)
            new_params[param_name] = param_value
            new_actions.append(AttackAction(
                sensor=action.sensor,
                action=action.action,
                start_t=action.start_t,
                params=new_params,
            ))
        return AttackProfile(
            name=f'{profile.name}_sweep_{param_name}_{param_value:.6f}',
            description=f'Sweep variant of {profile.name}',
            actions=new_actions,
            expected_residuals=list(profile.expected_residuals),
            attacked_sensors=list(profile.attacked_sensors),
        )

    def _apply_profile(self, df: pd.DataFrame,
                       profile: AttackProfile) -> pd.DataFrame:
        """Apply an AttackProfile to a DataFrame (inline copy of injector logic)."""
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
                delta = action.params.get('delta', 0.0)
                tainted.loc[mask, action.sensor] = clean + delta

            elif action.action == 'ramp':
                target_ratio = action.params.get('target_ratio', 1.0)
                ramp_time = action.params.get('ramp_time', 10.0)
                time_col = tainted.loc[mask, 'time'].values
                ramp = np.ones(n)
                for i in range(n):
                    elapsed = time_col[i] - time_col[0]
                    frac = min(elapsed / ramp_time, 1.0)
                    ramp[i] = 1.0 + (target_ratio - 1.0) * frac
                tainted.loc[mask, action.sensor] = clean * ramp

            elif action.action == 'noise':
                std_frac = action.params.get('std', 0.02)
                noise = np.random.normal(0, std_frac * np.abs(clean), n)
                tainted.loc[mask, action.sensor] = clean + noise

            elif action.action == 'freeze':
                value = action.params.get('value', clean[0])
                tainted.loc[mask, action.sensor] = value
        return tainted

    # ================================================================
    # Detection boundary search
    # ================================================================

    def find_detection_boundary(self, profile_name: str,
                                param_name: str,
                                param_range: Tuple[float, float] = (0.001, 0.5),
                                tolerance: float = 0.01,
                                max_iter: int = 15
                                ) -> Dict[str, Any]:
        """Binary search for minimum parameter value achieving >50% detection.

        Returns:
            {'boundary': float, 'detection_at_boundary': float, 'converged': bool}
        """
        lo, hi = param_range
        profile = self.injector.get_profile(profile_name)
        expected = set(profile.expected_residuals)
        attack_start = profile.actions[0].start_t if profile.actions else 10.0

        def _detection_rate_at(val):
            variant = self._clone_profile_with_param(profile, param_name, val)
            clean_df = self.solver.simulate(t_span=(0, 30), dt=0.01)
            tainted = self._apply_profile(clean_df, variant)
            attacked_cols = {a.sensor for a in variant.actions}
            tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)
            result_df = self._evaluate_all_engines_dataframe(tainted)
            attack_mask = result_df['time'].values >= attack_start

            tp = 0; total = 0
            for rn in expected:
                alarm_col = result_df[f'alarm_{rn[2:]}'].values
                tp += np.sum(alarm_col & attack_mask)
                total += np.sum(attack_mask)
            return tp / max(total, 1)

        # Check if detection is possible even at hi
        rate_hi = _detection_rate_at(hi)
        if rate_hi < 0.5:
            return {'boundary': float('inf'),
                    'detection_at_boundary': rate_hi,
                    'converged': False}

        for _ in range(max_iter):
            if hi - lo < tolerance:
                break
            mid = (lo + hi) / 2
            rate = _detection_rate_at(mid)
            if rate >= 0.5:
                hi = mid
            else:
                lo = mid

        final_rate = _detection_rate_at(hi)
        return {'boundary': hi,
                'detection_at_boundary': final_rate,
                'converged': True}

    # ================================================================
    # Blind spot report
    # ================================================================

    def generate_blind_spot_report(self,
                                   profiles: Optional[List[str]] = None
                                   ) -> dict:
        """Identify structural weaknesses in the residual system.

        Returns dict with keys:
          - never_firing_residuals: residuals that never exceed 5% alarm rate
          - weak_detection_profiles: profiles with <50% detection
          - narrow_coverage_residuals: residuals that only fire for 1-2 profiles
          - residual_alert_rates: per-residual average alarm rate across profiles
        """
        coverage, pnames, rnames = self.compute_coverage_matrix(profiles)

        # Residuals that never fire significantly
        max_rate = coverage.max(axis=0)
        never_fire = [rnames[j] for j in range(len(rnames)) if max_rate[j] < 0.05]

        # Profiles with weak overall detection
        expected_dict = {}
        for pname in pnames:
            prof = self.injector.get_profile(pname)
            expected_dict[pname] = set(prof.expected_residuals)

        weak_profiles = []
        for i, pname in enumerate(pnames):
            expected = expected_dict[pname]
            if not expected:
                continue
            expected_indices = [rnames.index(rn) for rn in expected
                                if rn in rnames]
            if expected_indices:
                avg_rate = np.mean([coverage[i, j] for j in expected_indices])
                if avg_rate < 0.5:
                    weak_profiles.append({
                        'profile': pname,
                        'avg_expected_detection_rate': float(avg_rate),
                        'expected_residuals': list(expected),
                    })

        # Narrow coverage: residuals that fire (>10%) for only 0-2 profiles
        fire_count = np.sum(coverage > 0.1, axis=0)
        narrow = [rnames[j] for j in range(len(rnames)) if fire_count[j] <= 2]

        # Per-residual alert rates
        avg_rates = {rnames[j]: float(np.mean(coverage[:, j]))
                     for j in range(len(rnames))}

        return {
            'never_firing_residuals': never_fire,
            'weak_detection_profiles': weak_profiles,
            'narrow_coverage_residuals': narrow,
            'residual_alert_rates': avg_rates,
        }

    # ================================================================
    # Steady-state FPR
    # ================================================================

    def compute_steady_state_fpr(self,
                                 t_span: Tuple[float, float] = (0, 60),
                                 dt: float = 0.01) -> float:
        """Compute overall false-positive rate on clean steady-state data."""
        result_df = self.run_clean_baseline(t_span, dt)

        # Skip burn-in (first 10% of timesteps)
        n = len(result_df)
        start_idx = n // 10
        total_checks = (n - start_idx) * len(ALL_RESIDUALS)
        fp_count = 0

        for rn in ALL_RESIDUALS:
            alarm_col = result_df[f'alarm_{rn[2:]}'].values[start_idx:]
            fp_count += int(np.sum(alarm_col))

        return fp_count / max(total_checks, 1)

    # ================================================================
    # End-to-end latency
    # ================================================================

    def measure_end_to_end_latency(self,
                                   n_timesteps: int = 100,
                                   t_span: Tuple[float, float] = (0, 30),
                                   dt: float = 0.01) -> Dict[str, float]:
        """Measure wall-clock latency of the full engine evaluation pipeline.

        Runs n_timesteps through all 5 engines (residual, dynamic, spatial,
        equipment, pinn) and measures total wall-clock time.

        Returns:
            {'total_time_s': float, 'avg_ms_per_step': float,
             'residuals_per_second': float, 'n_timesteps': int,
             'n_residuals': int}
        """
        import time

        clean_df = self.solver.simulate(t_span=t_span, dt=dt)
        n_actual = min(n_timesteps, len(clean_df))

        eng = ResidualEngine()
        dyn_eng = DynamicResponseEngine()
        spat_eng = SpatialCouplingEngine()
        equip_eng = EquipmentEngine()

        prev_sv = None
        t_start = time.perf_counter()

        for i in range(n_actual):
            row = clean_df.iloc[i]
            sv = {col: float(row[col]) for col in clean_df.columns}
            dt_step = row['time'] - (clean_df.iloc[i - 1]['time'] if i > 0 else 0.01)

            r1, e1, a1 = eng.evaluate(sv)
            r2, e2, a2 = dyn_eng.evaluate(sv, prev_sv, dt_step)
            r3, e3, a3 = spat_eng.evaluate(sv)
            r4, e4, a4 = equip_eng.evaluate(sv)
            r5, e5, a5 = pinn_engine.evaluate(sv)

            prev_sv = sv

        t_end = time.perf_counter()
        elapsed = t_end - t_start
        n_resid = len(ALL_RESIDUALS)

        return {
            'total_time_s': elapsed,
            'avg_ms_per_step': (elapsed / n_actual) * 1000.0,
            'residuals_per_second': (n_actual * n_resid) / elapsed,
            'n_timesteps': n_actual,
            'n_residuals': n_resid,
        }

    # ================================================================
    # Full benchmark
    # ================================================================

    def run_full_benchmark(self) -> BenchmarkResult:
        """Run the complete benchmark suite and return structured results."""
        profiles = self._deterministic_profiles

        # Per-profile metrics
        profile_metrics = []
        for pname in profiles:
            m = self.compute_profile_metrics(pname, (0, 60), 0.01)
            profile_metrics.append(m)

        # Coverage matrix
        coverage, pnames, rnames = self.compute_coverage_matrix(profiles)

        # Steady-state FPR
        steady_fpr = self.compute_steady_state_fpr()

        # Blind spot report
        blind_spot = self.generate_blind_spot_report(profiles)

        # Parameter sweeps for representative profiles
        param_sweeps = {}
        try:
            # Offset sweep: steam flow offset
            sweep_results = self.sweep_parameter(
                'offset_steam_flow', 'delta',
                [1.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0])
            param_sweeps['offset_steam_flow_delta'] = sweep_results

            # Ramp sweep: T_m ramp
            sweep_results = self.sweep_parameter(
                'freeze_T_m', 'target_ratio',
                [1.001, 1.002, 1.005, 1.01, 1.02, 1.05, 1.10])
            param_sweeps['freeze_T_m_target_ratio'] = sweep_results

            # Offset sweep: T_sat offset (new residual)
            sweep_results = self.sweep_parameter(
                'sg_pressure_tamper', 'delta',
                [0.5, 1.0, 2.0, 3.0, 5.0, 10.0])
            param_sweeps['sg_pressure_tamper_delta'] = sweep_results
        except Exception as e:
            param_sweeps['_error'] = str(e)

        return BenchmarkResult(
            profiles=profile_metrics,
            coverage_matrix=coverage,
            profile_names=pnames,
            residual_names=rnames,
            steady_state_fpr=steady_fpr,
            blind_spot=blind_spot,
            param_sweeps=param_sweeps,
        )

    def export_report(self, result: BenchmarkResult, filepath: str):
        """Export benchmark results to JSON."""
        import json

        def _to_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.float64, np.float32)):
                return float(obj)
            if isinstance(obj, (np.int64, np.int32)):
                return int(obj)
            if isinstance(obj, dict):
                return {k: _to_serializable(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_to_serializable(v) for v in obj]
            if hasattr(obj, '__dataclass_fields__'):
                return _to_serializable(obj.__dict__)
            return obj

        report = {
            'steady_state_fpr': result.steady_state_fpr,
            'n_profiles': len(result.profile_names),
            'n_residuals': len(result.residual_names),
            'profile_names': result.profile_names,
            'residual_names': result.residual_names,
            'coverage_matrix': result.coverage_matrix.tolist(),
            'profiles': [m.__dict__ for m in result.profiles],
            'blind_spot': result.blind_spot,
            'param_sweeps': result.param_sweeps,
        }

        with open(filepath, 'w') as f:
            json.dump(_to_serializable(report), f, indent=2, ensure_ascii=False)
        print(f"Report exported to {filepath}")


# ============================================================
# Smoke test
# ============================================================

if __name__ == "__main__":
    print("=" * 70)
    print("BenchmarkRunner — Smoke Test")
    print("=" * 70)

    runner = BenchmarkRunner()

    # 1. Steady-state FPR
    print("\n[1] Steady-state FPR...")
    fpr = runner.compute_steady_state_fpr((0, 30), 0.01)
    print(f"  FPR = {fpr:.6f} ({fpr*100:.4f}%)")

    # 2. Single profile metrics
    print("\n[2] Profile metrics (freeze_T_m)...")
    m = runner.compute_profile_metrics('freeze_T_m', (0, 40), 0.01)
    print(f"  TPR={m.tpr:.3f}  FPR={m.fpr:.3f}  F1={m.f1:.3f}")
    print(f"  Mean time to detect: {m.mean_time_to_detect:.2f}s")
    print(f"  Detection rates: {dict((k, f'{v:.2f}') for k, v in m.detection_rates.items())}")

    # 3. Coverage matrix
    print("\n[3] Coverage matrix...")
    coverage, pnames, rnames = runner.compute_coverage_matrix()
    print(f"  Shape: {coverage.shape}")
    print(f"  Mean coverage: {coverage.mean():.3f}")
    n_detected = np.sum(coverage.max(axis=0) > 0.1)
    print(f"  Residuals with >10% detection in some profile: {n_detected}/{len(rnames)}")

    # 4. Parameter sweep
    print("\n[4] Parameter sweep (offset_steam_flow, delta)...")
    sweep = runner.sweep_parameter('offset_steam_flow', 'delta',
                                   [1.0, 10.0, 40.0, 80.0])
    for s in sweep:
        print(f"    delta={s['param_value']:6.1f}: "
              f"detection_rate={s['detection_rate']:.3f}, "
              f"alarm_fraction={s['alarm_fraction']:.3f}")

    # 5. Detection boundary
    print("\n[5] Detection boundary (offset_steam_flow, delta)...")
    boundary = runner.find_detection_boundary(
        'offset_steam_flow', 'delta', (0.5, 160.0))
    print(f"  Boundary: {boundary}")

    # 6. Blind spot
    print("\n[6] Blind spot report...")
    bs = runner.generate_blind_spot_report()
    print(f"  Never-firing residuals: {bs['never_firing_residuals']}")
    print(f"  Weak-detection profiles: {[w['profile'] for w in bs['weak_detection_profiles']]}")
    print(f"  Narrow-coverage residuals: {bs['narrow_coverage_residuals']}")

    # 7. Full benchmark
    print("\n[7] Full benchmark...")
    result = runner.run_full_benchmark()
    runner.export_report(result, '/tmp/benchmark_result.json')
    print(f"  Profiles evaluated: {len(result.profiles)}")
    for pm in result.profiles:
        print(f"    {pm.profile_name:>25s}: F1={pm.f1:.3f}, "
              f"TPR={pm.tpr:.3f}, FPR={pm.fpr:.4f}, "
              f"T_detect={pm.mean_time_to_detect:.1f}s")

    print(f"\n{'=' * 70}")
    print("Smoke test complete.")
