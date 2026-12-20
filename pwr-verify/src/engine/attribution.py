"""
Anomaly Attribution Engine — Module 4 of the Physical Consistency
Verification System.

Takes the 25 residual alarm bits (from static, dynamic, spatial, and
equipment engines) and produces a ranked list of likely compromised
sensors with confidence scores.

Algorithm: Weighted Signature Matching + Greedy Set-Cover

Each sensor has a "signature" — the set of residuals it influences, with
weights (1.0 = direct input to the residual equation, 0.5 = secondary
or compound term). The engine matches the observed alarm pattern against
these signatures. For coordinated attacks (multiple sensors attacked
simultaneously), a greedy set-cover iteratively selects the sensor that
best explains the currently unexplained alarms.

The signature matrix is analytically derived from the residual equations
in all four engine modules.
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from copy import deepcopy


# ============================================================
# Ordered list of all 25 residuals (must match dashboard)
# ============================================================
ALL_RESIDUALS = [
    'r_mass', 'r_core', 'r_sg', 'r_sg_steam', 'r_turb', 'r_cool', 'r_equil',
    'r_sg_saturation', 'r_reactivity_balance', 'r_subcooling',
    'r_dTf_dt', 'r_dTm_dt', 'r_causal',
    'r_T_mono', 'r_T_axial', 'r_P_cascade', 'r_mdot_dir', 'r_transport',
    'r_fuel_cosine', 'r_coolant_axial', 'r_leg_consistency',
    'r_pump', 'r_valve', 'r_U_sg', 'r_pump_head',
    'r_pzr_pressure', 'r_pzr_level', 'r_xe_balance',
    'r_pinn_spatial_tamper', 'r_pinn_axial_power', 'r_pinn_fuel_radial',
    'r_pinn_loop_th', 'r_pinn_sg_utube',
]


# ============================================================
# Signature matrix: sensor_name -> {residual_name: weight}
#
# Weights: 1.0 = sensor is a direct input to the residual equation
#          0.5 = sensor appears in a compound/secondary term
#          0.0 = no influence (omitted from dict)
# ============================================================
SIGNATURE_MATRIX: Dict[str, Dict[str, float]] = {
    'P_th': {
        'r_core': 1.0, 'r_cool': 1.0, 'r_equil': 1.0, 'r_dTf_dt': 1.0,
        'r_causal': 0.5, 'r_pinn_fuel_radial': 1.0,
    },
    'T_f': {
        'r_core': 1.0, 'r_sg': 1.0, 'r_dTf_dt': 1.0, 'r_dTm_dt': 1.0,
        'r_causal': 0.5, 'r_T_axial': 0.5, 'r_pinn_axial_power': 1.0,
    },
    'T_m': {
        'r_core': 1.0, 'r_sg': 1.0, 'r_sg_steam': 1.0, 'r_turb': 1.0,
        'r_equil': 1.0, 'r_dTf_dt': 1.0, 'r_dTm_dt': 1.0, 'r_U_sg': 1.0,
        'r_cool': 0.5, 'r_T_axial': 0.5,
        'r_pinn_spatial_tamper': 1.0, 'r_pinn_axial_power': 0.5,
        'r_pinn_loop_th': 0.5,
    },
    'T_in': {
        'r_cool': 1.0, 'r_T_mono': 1.0,
        'r_transport': 0.5, 'r_pinn_spatial_tamper': 1.0,
        'r_pinn_loop_th': 1.0,
    },
    'T_out': {
        'r_cool': 1.0, 'r_T_mono': 1.0,
        'r_transport': 0.5, 'r_pinn_spatial_tamper': 1.0,
        'r_pinn_loop_th': 1.0,
    },
    'mdot_M': {
        'r_cool': 1.0, 'r_pump': 1.0,
        'r_mdot_dir': 0.5, 'r_pinn_sg_utube': 1.0,
    },
    'mdot_steam': {
        'r_mass': 1.0, 'r_sg_steam': 1.0, 'r_valve': 1.0,
        'r_mdot_dir': 0.5, 'r_U_sg': 0.5, 'r_pinn_sg_utube': 0.5,
    },
    'mdot_fw': {
        'r_mass': 1.0,
    },
    'P_elec': {
        'r_turb': 1.0,
    },
    'T_f_mid': {
        'r_T_axial': 1.0,
    },
    'P_pump_discharge': {
        'r_pump': 1.0, 'r_pump_head': 1.0,
        'r_P_cascade': 0.5,
    },
    'P_pump_suction': {
        'r_pump_head': 1.0,
        'r_P_cascade': 0.5,
    },
    'pump_head': {
        'r_pump_head': 1.0,
    },
    'P_sg': {
        'r_sg_saturation': 1.0, 'r_pinn_sg_utube': 1.0,
    },
    'T_sat': {
        'r_sg_saturation': 1.0,
    },
    'P_rcp': {
        'r_subcooling': 1.0, 'r_pzr_pressure': 1.0,
    },
    'rho_ext': {
        'r_reactivity_balance': 1.0, 'r_pinn_axial_power': 1.0,
    },
    'T_hot_leg': {
        'r_leg_consistency': 1.0,
        'r_T_mono': 0.5,
        'r_pinn_loop_th': 1.0, 'r_pinn_sg_utube': 1.0,
    },
    'T_cold_leg': {
        'r_leg_consistency': 1.0,
        'r_T_mono': 0.5,
        'r_pinn_loop_th': 1.0, 'r_pinn_sg_utube': 1.0,
    },
    'T_f_bottom': {
        'r_fuel_cosine': 1.0,
    },
    'T_f_top': {
        'r_fuel_cosine': 1.0,
    },
    'T_m_bottom': {
        'r_coolant_axial': 1.0,
        'r_pinn_spatial_tamper': 0.5,
    },
    'T_m_mid': {
        'r_coolant_axial': 1.0,
        'r_pinn_spatial_tamper': 1.0,
    },
    'T_m_top': {
        'r_coolant_axial': 1.0,
        'r_pinn_spatial_tamper': 0.5,
    },
    'T_l': {
        'r_pzr_pressure': 1.0,
    },
    'M_l': {
        'r_pzr_level': 1.0,
    },
    'L_pzr': {
        'r_pzr_level': 1.0,
    },
    'Xe_135': {
        'r_xe_balance': 1.0, 'r_reactivity_balance': 1.0,
    },
    'I_135': {
        'r_xe_balance': 0.5,
    },
}


@dataclass
class AttributionResult:
    """A single attribution finding."""
    sensor: str
    confidence: float          # 0.0 to 1.0
    matched_residuals: List[str]  # which residuals this sensor explains
    residual_overlap: float     # fraction of active alarms this sensor covers


class AttributionEngine:
    """Identifies likely compromised sensors from residual alarm patterns.

    Uses a pre-computed analytical signature matrix mapping each sensor
    to the residuals it influences. The evaluate() method applies weighted
    signature matching with optional greedy set-cover for coordinated attacks.
    """

    def __init__(self):
        self.signatures = SIGNATURE_MATRIX
        self.sensor_names = list(self.signatures.keys())
        self.residual_names = ALL_RESIDUALS

    def evaluate(self, alarms: Dict[str, bool],
                 residuals: Optional[Dict[str, float]] = None,
                 epsilons: Optional[Dict[str, float]] = None,
                 max_suspects: int = 5,
                 min_confidence: float = 0.0,
                 use_set_cover: bool = True) -> List[AttributionResult]:
        """Attribute active alarms to likely compromised sensors.

        Args:
            alarms: dict of residual_name -> boolean alarm state
            residuals: optional dict of residual_name -> float value
                       (used to weight alarms by magnitude of violation)
            epsilons: optional dict of residual_name -> float threshold
                      (used with residuals to compute normalized excess)
            max_suspects: max number of sensors to return
            min_confidence: filter out results below this threshold
            use_set_cover: if True, use greedy set-cover to de-conflict
                           overlapping signatures (recommended for
                           coordinated attacks)

        Returns:
            Ranked list of AttributionResult, highest confidence first
        """
        # Step 1: Build weighted alarm vector
        w = {}
        total_active = 0
        for rn in self.residual_names:
            if alarms.get(rn, False):
                if residuals and epsilons and rn in residuals and rn in epsilons:
                    excess = (residuals[rn] - epsilons[rn]) / max(epsilons[rn], 1e-10)
                    w[rn] = min(1.0, max(0.1, excess))
                else:
                    w[rn] = 1.0
                total_active += 1
            else:
                w[rn] = 0.0

        if total_active == 0:
            return []

        w_original = dict(w)

        # Step 2: Compute scores and rank
        results = []

        # Score each sensor: primary = weighted coverage (how many alarms it explains)
        # Secondary (tiebreaker) = specificity (prefer narrower signatures)
        sensor_scores = {}
        for sensor in self.sensor_names:
            sig = self.signatures[sensor]
            total_sig = sum(sig.get(r, 0) for r in self.residual_names)
            coverage = sum(sig.get(r, 0) * w.get(r, 0) for r in self.residual_names)
            sensor_scores[sensor] = (coverage, total_sig, sensor)

        if use_set_cover:
            remaining_w = dict(w)
            used_sensors = set()

            for _ in range(max_suspects):
                if sum(remaining_w.values()) <= 0.001:
                    break

                # Find best sensor for remaining alarms:
                # Sort by (coverage, -total_sig) — more coverage first, then
                # narrower signature as tiebreaker
                best_sensor = None
                best_coverage = -1.0
                best_total_sig = float('inf')
                best_covered = set()

                for sensor in self.sensor_names:
                    if sensor in used_sensors:
                        continue
                    sig = self.signatures[sensor]
                    covered = {r for r in self.residual_names
                               if sig.get(r, 0) > 0 and remaining_w[r] > 0}
                    coverage = sum(sig.get(r, 0) * remaining_w[r] for r in covered)
                    total_sig = sum(sig.get(r, 0) for r in self.residual_names)

                    if coverage > best_coverage or \
                       (abs(coverage - best_coverage) < 0.001 and total_sig < best_total_sig):
                        best_coverage = coverage
                        best_total_sig = total_sig
                        best_sensor = sensor
                        best_covered = covered

                if best_sensor is None or best_coverage <= 0:
                    break

                used_sensors.add(best_sensor)

                # Remove explained residuals
                for r in best_covered:
                    remaining_w[r] = 0.0

                # Confidence = how well the sensor's full signature
                # matched the ORIGINAL alarm pattern
                sig = self.signatures[best_sensor]
                full_match = sum(sig.get(r, 0) * w_original.get(r, 0)
                                 for r in self.residual_names)
                max_possible = sum(sig.get(r, 0) for r in self.residual_names)
                confidence = full_match / max_possible if max_possible > 0 else 0.0

                if confidence >= min_confidence:
                    results.append(AttributionResult(
                        sensor=best_sensor,
                        confidence=confidence,
                        matched_residuals=sorted(list(best_covered)),
                        residual_overlap=(len(best_covered) / max(total_active, 1)),
                    ))
        else:
            # Simple ranking: sort by (coverage, -total_sig)
            sorted_sensors = sorted(sensor_scores.items(),
                                    key=lambda x: (x[1][0], -x[1][1]),
                                    reverse=True)
            for sensor, (coverage, total_sig, _) in sorted_sensors[:max_suspects]:
                sig = self.signatures[sensor]
                confidence = coverage / max(total_sig, 0.01)
                if confidence >= min_confidence:
                    matched = [r for r in self.residual_names
                               if sig.get(r, 0) > 0 and w.get(r, 0) > 0]
                    results.append(AttributionResult(
                        sensor=sensor,
                        confidence=confidence,
                        matched_residuals=matched,
                        residual_overlap=(len(matched) / max(total_active, 1)
                                          if total_active > 0 else 0),
                    ))

        return results

    def summary(self, results: List[AttributionResult]) -> str:
        """Text summary of attribution results."""
        if not results:
            return "No alarms — system normal."
        lines = [f"{'Sensor':>20s}  {'Conf':>6s}  {'Coverage':>8s}  Residuals"]
        for r in results:
            lines.append(
                f"{r.sensor:>20s}  {r.confidence:5.0%}  "
                f"{r.residual_overlap:7.0%}  {', '.join(r.matched_residuals[:5])}"
            )
        return "\n".join(lines)


# ============================================================
# Smoke test
# ============================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
    sys.path.insert(0, '/mnt/d/workspace/picasso/src/attacks')
    from pwr_sim import PWRSolver, recompute_spatial_columns
    from residual_engine import ResidualEngine
    from dynamic_response import DynamicResponseEngine
    from spatial_coupling import SpatialCouplingEngine
    from equipment import EquipmentEngine
    from injector import AttackInjector

    print("=" * 70)
    print("Attribution Engine — Smoke Test")
    print("=" * 70)

    solver = PWRSolver()
    clean_df = solver.simulate(t_span=(0, 30), dt=0.01)
    injector = AttackInjector()

    engine = ResidualEngine()
    dyn_engine = DynamicResponseEngine()
    spat_engine = SpatialCouplingEngine()
    equip_engine = EquipmentEngine()
    attr_engine = AttributionEngine()

    prev_sv = None
    prev_t = 0.0

    for name in injector.list_profiles():
        if name == 'replay_T_m':
            continue

        profile = injector.get_profile(name)
        print(f"\n--- {name}: {profile.description[:50]}... ---")
        print(f"  Attacked sensors: {profile.attacked_sensors}")

        # Apply attack and recompute
        tainted = injector.apply(clean_df, name)
        attacked_cols = {a.sensor for a in profile.actions}
        tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

        # Evaluate at t=20s (10s after attack start)
        idx = int(20.0 / 0.01)
        if idx >= len(tainted):
            idx = len(tainted) - 1
        row = tainted.iloc[idx]
        sv = {col: float(row[col]) for col in tainted.columns}
        dt = row['time'] - prev_t if prev_t > 0 else 0.01

        r1, e1, a1 = engine.evaluate(sv)
        r2, e2, a2 = dyn_engine.evaluate(sv, prev_sv, dt)
        r3, e3, a3 = spat_engine.evaluate(sv)
        r4, e4, a4 = equip_engine.evaluate(sv)

        # Merge
        residuals = {}
        residuals.update(r1); residuals.update(r2)
        residuals.update(r3); residuals.update(r4)
        epsilons = {}
        epsilons.update(e1); epsilons.update(e2)
        epsilons.update(e3); epsilons.update(e4)
        alarms = {}
        alarms.update(a1); alarms.update(a2)
        alarms.update(a3); alarms.update(a4)

        active = [k for k, v in alarms.items() if v]
        print(f"  Active alarms ({len(active)}): {active}")

        results = attr_engine.evaluate(alarms, residuals, epsilons,
                                       max_suspects=5, use_set_cover=True)
        print(attr_engine.summary(results))

        # Check if true attacked sensors ranked high
        true_sensors = set(profile.attacked_sensors)
        top_sensors = {r.sensor for r in results[:len(true_sensors)]}
        overlap = true_sensors & top_sensors
        print(f"  True sensors in top results: {overlap if overlap else 'NONE'}")

        prev_sv = sv
        prev_t = row['time']

    print(f"\n{'=' * 70}")
    print("Smoke test complete.")
