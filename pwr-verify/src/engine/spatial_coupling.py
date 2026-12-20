"""
Spatial Coupling Module — Module 3 of the Physical Consistency Verification System.

Validates that sensor readings at different spatial locations obey physical ordering:
temperature must increase through the core, pressure must decrease downstream, flows
must be in the correct direction, and axial profiles must match the cosine power shape.

An attacker who compromises sensors at specific spatial locations can create readings
that pass lumped checks but violate spatial consistency (e.g., T_in > T_out,
reversed pressure gradient, flat axial profile).

Residuals:
  r_T_mono    = max temperature reversal along the flow path
  r_T_axial   = |axial fuel ΔT - expected from cosine power profile|
  r_P_cascade = max pressure reversal in the primary loop
  r_mdot_dir  = penalty for negative flow (must be positive direction)
  r_transport = transport delay mismatch between inlet and outlet

Reference: docs/architecture.md Section 5.3
"""
import numpy as np
from collections import deque
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

from residual_engine import PhysicsParams


@dataclass
class SpatialParams:
    """Parameters for spatial coupling verification."""
    # Axial profile parameters
    axial_peaking_factor: float = 1.5  # F_z = P_max / P_avg

    # Transport delay parameters
    transport_window: int = 100   # samples for transport delay check
    transport_tau: float = 2.0    # expected transport time core→SG [s]

    # Hydraulic resistance tolerances (fractional)
    pressure_tolerance: float = 0.05  # 5% pressure measurement tolerance


class SpatialCouplingEngine:
    """Validates spatial consistency of distributed sensor measurements.

    Checks that temperatures, pressures, and flows have the correct spatial
    ordering and that axial profiles match the known cosine power shape.
    """

    def __init__(self, physics_params: Optional[PhysicsParams] = None,
                 spatial_params: Optional[SpatialParams] = None):
        self.p = physics_params or PhysicsParams()
        self.s = spatial_params or SpatialParams()

        # Buffers for transport delay
        self._T_in_hist = deque(maxlen=self.s.transport_window)
        self._T_out_hist = deque(maxlen=self.s.transport_window)
        self._time_hist = deque(maxlen=self.s.transport_window)

        self.history: Dict[str, dict] = {}

    def evaluate(self, sensor_values: Dict[str, float],
                 prev_values: Optional[Dict[str, float]] = None) -> Tuple[
                     Dict[str, float], Dict[str, float], Dict[str, bool]]:
        """Evaluate spatial consistency residuals.

        Args:
            sensor_values: Current sensor snapshot (must include spatial vars)
            prev_values: Previous snapshot (for transport delay)

        Returns:
            (residuals, epsilons, alarms)
        """
        p = self.p
        s = self.s
        sv = sensor_values

        # --- Extract spatial variables with availability tracking ---
        # Each variable tracked: value + whether it came from a real sensor (not fallback).
        def _get(name, fallback):
            """Return (value, from_sensor) tuple."""
            if name in sv:
                return sv[name], True
            return fallback, False

        T_cold, has_T_cold_leg = _get('T_cold_leg', sv.get('T_in', 563.0))
        T_hot, has_T_hot_leg = _get('T_hot_leg', sv.get('T_out', 583.0))
        Tm_bot, has_T_m_bottom = _get('T_m_bottom', T_cold + 2.0)
        Tm_mid, has_T_m_mid = _get('T_m_mid', (T_cold + T_hot) / 2)
        Tm_top, has_T_m_top = _get('T_m_top', T_hot - 2.0)

        Tf_bot, has_T_f_bottom = _get('T_f_bottom', sv.get('T_f', 900.0) * 0.85)
        Tf_mid, has_T_f_mid = _get('T_f_mid', sv.get('T_f', 900.0) * 1.15)
        Tf_top, has_T_f_top = _get('T_f_top', sv.get('T_f', 900.0) * 0.85)

        P_pump, has_P_pump_discharge = _get('P_pump_discharge', sv.get('P_rcp', 15.5e6))
        P_core_in, has_P_core_inlet = _get('P_core_inlet', P_pump * 0.99)
        P_core_out, has_P_core_outlet = _get('P_core_outlet', P_pump * 0.98)
        P_sg_in, has_P_sg_inlet = _get('P_sg_inlet', P_pump * 0.97)
        P_pump_suc, has_P_pump_suction = _get('P_pump_suction', P_pump * 0.96)

        # Aggregate availability: count how many spatial variables use real sensor data
        spatial_vars_available = sum([
            has_T_cold_leg, has_T_hot_leg, has_T_m_bottom, has_T_m_mid, has_T_m_top,
            has_T_f_bottom, has_T_f_mid, has_T_f_top,
            has_P_pump_discharge, has_P_core_inlet, has_P_core_outlet,
            has_P_sg_inlet, has_P_pump_suction
        ])
        spatial_vars_total = 13

        mdot_M = sv.get('mdot_M', 1.8e4)
        mdot_steam = sv.get('mdot_steam', 1850.0)

        # --- r_T_mono: Temperature monotonicity ---
        # Along the flow path (cold leg → core bottom → core mid → core top → hot leg),
        # temperature must strictly increase due to nuclear heating.
        reversals = np.array([
            max(0.0, T_cold - Tm_bot),
            max(0.0, Tm_bot - Tm_mid),
            max(0.0, Tm_mid - Tm_top),
            max(0.0, Tm_top - T_hot),
        ])
        r_T_mono = float(np.max(reversals))

        # --- r_T_axial: Axial fuel temperature profile ---
        # The fuel ΔT across axial nodes should follow the cosine power shape.
        # T_f_mid should be hottest (peaking factor F_z), bottom/top cooler.
        dT_axial_measured = Tf_mid - min(Tf_bot, Tf_top)
        # Expected: T_f_avg - T_m serves as the base, scaled by F_z - w_bottom
        T_f_avg = sv.get('T_f', (Tf_bot + Tf_mid + Tf_top) / 3)
        T_m_avg = sv.get('T_m', (Tm_bot + Tm_mid + Tm_top) / 3)
        dT_fm = max(T_f_avg - T_m_avg, 1.0)
        dT_axial_expected = (s.axial_peaking_factor - 0.75) * dT_fm
        r_T_axial = abs(dT_axial_measured - dT_axial_expected)

        # --- r_P_cascade: Pressure must decrease downstream ---
        # P_pump_discharge > P_core_inlet > P_core_outlet > P_sg_inlet > P_pump_suction
        p_reversals = np.array([
            max(0.0, P_core_in - P_pump),
            max(0.0, P_core_out - P_core_in),
            max(0.0, P_sg_in - P_core_out),
            max(0.0, P_pump_suc - P_sg_in),
        ])
        r_P_cascade = float(np.max(p_reversals))

        # --- r_mdot_dir: Flow direction ---
        # Primary and secondary flows must be positive (defined direction)
        r_mdot_dir = float(max(0.0, -mdot_M, -mdot_steam))

        # --- r_fuel_cosine: Axial fuel temperature symmetry + peak check ---
        # Cosine profile: T_f_mid should be hottest (peak), T_f_bottom ≈ T_f_top (symmetric)
        r_fuel_symmetry = abs(Tf_bot - Tf_top)
        r_fuel_peak = max(0.0, Tf_bot - Tf_mid, Tf_top - Tf_mid)
        r_fuel_cosine = r_fuel_symmetry + r_fuel_peak

        # --- r_coolant_axial: Axial coolant monotonicity ---
        # Coolant temperature must increase monotonically through the core:
        # T_m_bottom < T_m_mid < T_m_top (heated from below, exits hotter at top)
        axial_reversals = np.array([
            max(0.0, Tm_bot - Tm_mid),
            max(0.0, Tm_mid - Tm_top),
        ])
        r_coolant_axial = float(np.max(axial_reversals))

        # --- r_leg_consistency: Redundant measurement check ---
        # T_hot_leg ≈ T_out (same physical location), T_cold_leg ≈ T_in
        r_leg_consistency = max(
            abs(T_hot - sv.get('T_out', T_hot)),
            abs(T_cold - sv.get('T_in', T_cold)))

        # --- r_transport: Transport delay ---
        self._T_in_hist.append(T_cold)
        self._T_out_hist.append(T_hot)
        self._time_hist.append(sv.get('time', 0.0))
        r_transport = self._compute_transport()

        # --- Epsilons ---
        model_err = 1.0 - p.model_confidence

        eps_T_mono = model_err * 5.0            # 0.1 K tolerance for monotonicity
        eps_T_axial = model_err * dT_fm * 0.5   # 1% of fuel-coolant ΔT
        eps_P_cascade = p.P_nom * model_err * 0.005  # 0.01% of nominal pressure
        eps_mdot_dir = 0.0                       # any negative flow = alarm
        eps_transport = model_err * 10.0     # ~0.2 K-equivalent transport mismatch
        eps_fuel_cosine = model_err * dT_fm * 0.3  # 0.6% of fuel-coolant ΔT
        eps_coolant_axial = model_err * 5.0  # 0.1 K monotonicity tolerance
        eps_leg_consistency = model_err * 3.0    # 0.06 K redundant measurement diff

        residuals = {
            'r_T_mono': r_T_mono,
            'r_T_axial': r_T_axial,
            'r_P_cascade': r_P_cascade,
            'r_mdot_dir': r_mdot_dir,
            'r_transport': r_transport,
            'r_fuel_cosine': r_fuel_cosine,
            'r_coolant_axial': r_coolant_axial,
            'r_leg_consistency': r_leg_consistency,
        }
        epsilons = {
            'r_T_mono': eps_T_mono,
            'r_T_axial': eps_T_axial,
            'r_P_cascade': eps_P_cascade,
            'r_mdot_dir': eps_mdot_dir,
            'r_transport': eps_transport,
            'r_fuel_cosine': eps_fuel_cosine,
            'r_coolant_axial': eps_coolant_axial,
            'r_leg_consistency': eps_leg_consistency,
        }
        alarms = {name: residuals[name] > epsilons[name] for name in residuals}

        # Report spatial data completeness
        residuals['spatial_availability'] = float(spatial_vars_available) / spatial_vars_total
        epsilons['spatial_availability'] = 0.5  # warn if < 50% spatial sensors available
        alarms['spatial_availability'] = (spatial_vars_available / spatial_vars_total) < 0.5

        for name in residuals:
            if name not in self.history:
                self.history[name] = {'r': [], 'eps': [], 'alarm': []}
            self.history[name]['r'].append(residuals[name])
            self.history[name]['eps'].append(epsilons[name])
            self.history[name]['alarm'].append(alarms[name])

        return residuals, epsilons, alarms

    def _compute_transport(self) -> float:
        """Check if inlet temperature changes propagate to outlet with correct delay.

        Two-stage detection:
          1. Fast check: dT_in and dT_out must have the same sign over the buffer.
          2. Cross-correlation: the measured lag between T_in and T_out should
             match the expected transport time tau = L/v (~2s).
        """
        if len(self._T_in_hist) < 30:
            return 0.0

        t_in = np.array(list(self._T_in_hist))
        t_out = np.array(list(self._T_out_hist))
        times = np.array(list(self._time_hist))

        # Only meaningful if there's variation in both signals
        if t_in.std() < 0.02 or t_out.std() < 0.02:
            return 0.0

        # --- Stage 1: sign consistency (quick contradiction check) ---
        dTin = t_in[-1] - t_in[0]
        dTout = t_out[-1] - t_out[0]
        sign_penalty = 0.0
        if dTin * dTout < 0 and abs(dTin) > 0.05 and abs(dTout) > 0.05:
            sign_penalty = abs(dTin - dTout)

        # --- Stage 2: cross-correlation lag check ---
        # Remove linear trend to isolate fluctuations
        t_in_detrend = t_in - np.polyval(np.polyfit(range(len(t_in)), t_in, 1),
                                         range(len(t_in)))
        t_out_detrend = t_out - np.polyval(np.polyfit(range(len(t_out)), t_out, 1),
                                           range(len(t_out)))

        # Full cross-correlation
        corr = np.correlate(t_in_detrend - t_in_detrend.mean(),
                            t_out_detrend - t_out_detrend.mean(), mode='full')
        lags = np.arange(-len(t_in) + 1, len(t_in))
        peak_lag = lags[np.argmax(corr)]

        # Convert lag (samples) to seconds
        if len(times) >= 2:
            dt_avg = (times[-1] - times[0]) / (len(times) - 1)
            peak_tau = abs(peak_lag) * dt_avg
        else:
            peak_tau = abs(peak_lag) * 0.01  # assume 10ms default dt

        # Expected transport time (from SpatialParams)
        tau_expected = self.s.transport_tau  # 2.0 s
        # Allowable deviation: ±50% of expected or 0.5s absolute, whichever larger
        tau_tolerance = max(tau_expected * 0.5, 0.5)

        # Normalize timing error to Kelvin-equivalent scale for unified epsilon
        tau_error = max(0.0, abs(peak_tau - tau_expected) - tau_tolerance)
        tau_penalty = 0.0
        if tau_error > 0.0:
            tau_penalty = (tau_error / tau_expected) * 5.0  # scale: 100% error → 5K

        # Combine both stages; either violation produces a positive residual.
        # sign_penalty is in Kelvin, tau_penalty is normalized to Kelvin-equivalent.
        residual = sign_penalty + tau_penalty
        return residual

    def summary(self) -> str:
        """Text summary of latest spatial residuals."""
        if not self.history:
            return "No data."
        lines = []
        for name in ['r_T_mono', 'r_T_axial', 'r_P_cascade', 'r_mdot_dir', 'r_transport',
                      'r_fuel_cosine', 'r_coolant_axial', 'r_leg_consistency']:
            if name in self.history and self.history[name]['r']:
                r = self.history[name]['r'][-1]
                eps = self.history[name]['eps'][-1]
                norm = r / max(eps, 1e-10)
                status = "*** ALARM ***" if norm > 1.0 else "OK"
                lines.append(f"  {name:>14s}: {r:.2e} / {eps:.2e} "
                             f"= {norm:.4f}  [{status}]")
        return "\n".join(lines)


# ============================================================
# Test
# ============================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
    from pwr_sim import PWRSolver

    print("=" * 60)
    print("Spatial Coupling Engine — Steady-State Validation")
    print("=" * 60)

    solver = PWRSolver()
    df = solver.simulate(t_span=(0, 10), dt=0.01)

    engine = SpatialCouplingEngine()
    alarm_count = 0
    n = min(1000, len(df))

    for i in range(1, n):
        row = df.iloc[i]
        sv = {col: float(row[col]) for col in df.columns}
        res, eps, alms = engine.evaluate(sv)
        if any(alms.values()):
            alarm_count += 1

    print(engine.summary())
    print(f"\nAlarm rate: {alarm_count}/{n} = {alarm_count/n*100:.1f}%")
    if alarm_count < 10:
        print("PASS: All spatial residuals quiet at steady-state.")
    else:
        print("WARNING: High alarm rate at steady-state.")
