"""
Dynamic Response Module — Module 2 of the Physical Consistency Verification System.

Validates time-evolution behavior that static (algebraic) residuals cannot catch.
A coordinated attacker who preserves instantaneous energy/mass balances will still
leave traces in the time domain: dT/dt won't match the heat input, causal lags
between control actions and responses will be wrong, and rates may exceed physical
limits.

Residuals:
  r_dTf_dt   = |dT_f/dt_measured - dT_f/dt_analytical|   [fuel thermal inertia]
  r_dTm_dt   = |dT_m/dt_measured - dT_m/dt_analytical|   [coolant thermal inertia]
  r_causal   = normalized cross-correlation lag deviation  [causal time-lag]

Reference: docs/architecture.md Section 5.2
"""
import numpy as np
from collections import deque
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

from residual_engine import PhysicsParams


@dataclass
class DynamicParams:
    """Parameters for dynamic response verification."""
    # Window sizes
    derivative_window: int = 10       # points for dT/dt finite difference
    correlation_window: int = 500     # points for cross-correlation (~5s at 10ms)
    variance_window: int = 100        # points for transient detection (~1s)

    # Rate-of-change hard bounds (SI units per second)
    max_dTf_dt: float = 50.0          # K/s — fuel cannot change faster
    max_dTm_dt: float = 5.0           # K/s — coolant has large thermal mass
    max_dP_dt: float = 2.775e8        # W/s — 10% P0/s max ramp

    # Causal lag expected ranges (seconds)
    lag_rho_P: Tuple[float, float] = (0.05, 0.5)    # reactivity → power
    lag_P_Tf: Tuple[float, float] = (1.0, 10.0)     # power → fuel temp
    lag_Tf_Tm: Tuple[float, float] = (2.0, 20.0)    # fuel temp → coolant temp

    # Transient detection
    transient_var_threshold: float = 0.01  # fractional variance to flag transient


class DynamicResponseEngine:
    """Validates that sensor time-evolution obeys thermal physics.

    Complements the static ResidualEngine by checking temporal derivatives,
    rate-of-change hard bounds, and causal time-lag consistency.
    """

    def __init__(self, physics_params: Optional[PhysicsParams] = None,
                 dyn_params: Optional[DynamicParams] = None):
        self.p = physics_params or PhysicsParams()
        self.d = dyn_params or DynamicParams()

        # Ring buffers for derivative estimation
        self._t_buffer = deque(maxlen=self.d.derivative_window)
        self._Tf_buffer = deque(maxlen=self.d.derivative_window)
        self._Tm_buffer = deque(maxlen=self.d.derivative_window)
        self._Pth_buffer = deque(maxlen=self.d.derivative_window)

        # Ring buffers for cross-correlation
        self._corr_Tf = deque(maxlen=self.d.correlation_window)
        self._corr_Tm = deque(maxlen=self.d.correlation_window)
        self._corr_Pth = deque(maxlen=self.d.correlation_window)
        self._corr_time = deque(maxlen=self.d.correlation_window)

        # Transient detection state
        self._var_buffer = deque(maxlen=self.d.variance_window)

        # History storage
        self.history: Dict[str, dict] = {}

        # Discrete derivative estimate (updated each evaluate call)
        self._dTf_dt_meas = 0.0
        self._dTm_dt_meas = 0.0
        self._dPth_dt_meas = 0.0

    def _estimate_derivative(self, buf: deque, t_buf: deque) -> float:
        """Linear regression slope over buffer window (robust to noise)."""
        if len(buf) < 3:
            return 0.0
        t = np.array(list(t_buf)[-len(buf):])
        y = np.array(list(buf))
        t_mean = t.mean()
        y_mean = y.mean()
        num = np.sum((t - t_mean) * (y - y_mean))
        den = np.sum((t - t_mean) ** 2)
        if abs(den) < 1e-15:
            return 0.0
        return num / den

    def _detect_transient(self, P_th: float) -> bool:
        """Detect transient state from rolling P_th variance."""
        self._var_buffer.append(P_th)
        if len(self._var_buffer) < 10:
            return False
        arr = np.array(list(self._var_buffer))
        mean = arr.mean()
        if mean < 1e-6:
            return False
        return (arr.std() / mean) > self.d.transient_var_threshold

    def _compute_causal_residual(self) -> float:
        """Compute causal time-lag violation score.

        Uses cross-correlation between P_th and T_f. At steady-state this
        returns 0 (no causal dynamics to check). During transients, checks
        whether the lag between power and fuel temperature is physically
        plausible.
        """
        if len(self._corr_Pth) < 50:
            return 0.0

        pth = np.array(list(self._corr_Pth))
        tf = np.array(list(self._corr_Tf))

        # Check if there's enough variation for meaningful correlation
        if pth.std() / (abs(pth.mean()) + 1e-10) < 0.001:
            return 0.0  # steady-state, no causal check needed

        # Normalize and compute cross-correlation
        pth_n = (pth - pth.mean()) / (pth.std() + 1e-15)
        tf_n = (tf - tf.mean()) / (tf.std() + 1e-15)
        corr = np.correlate(pth_n, tf_n, mode='full')
        lags = np.arange(-len(pth) + 1, len(pth))
        peak_idx = np.argmax(np.abs(corr))
        peak_lag_samples = lags[peak_idx]

        # Convert to time lag
        if len(self._corr_time) >= 2:
            dt_sample = (self._corr_time[-1] - self._corr_time[0]) / len(self._corr_time)
        else:
            dt_sample = 0.01
        lag_seconds = abs(peak_lag_samples) * dt_sample

        # Expected range for P_th → T_f
        lag_min, lag_max = self.d.lag_P_Tf
        if lag_min <= lag_seconds <= lag_max:
            return 0.0

        # Deviation beyond expected range
        if lag_seconds < lag_min:
            return (lag_min - lag_seconds) / lag_min
        else:
            return (lag_seconds - lag_max) / lag_max

    def evaluate(self, sensor_values: Dict[str, float],
                 prev_values: Optional[Dict[str, float]] = None,
                 dt: float = 0.01) -> Tuple[Dict[str, float],
                                              Dict[str, float],
                                              Dict[str, bool]]:
        """Evaluate dynamic consistency residuals.

        Args:
            sensor_values: Current sensor snapshot
            prev_values: Previous sensor snapshot (for finite difference)
            dt: Time step in seconds since last evaluation

        Returns:
            (residuals, epsilons, alarms)
        """
        p = self.p
        d = self.d
        sv = sensor_values

        t_now = sv.get('time', 0.0)
        P_th = sv['P_th']
        T_f = sv['T_f']
        T_m = sv['T_m']

        # --- Update buffers ---
        self._t_buffer.append(t_now)
        self._Tf_buffer.append(T_f)
        self._Tm_buffer.append(T_m)
        self._Pth_buffer.append(P_th)

        self._corr_time.append(t_now)
        self._corr_Tf.append(T_f)
        self._corr_Tm.append(T_m)
        self._corr_Pth.append(P_th)

        # --- Detect transient ---
        is_transient = self._detect_transient(P_th)

        # --- Thermal inertia residuals ---
        # Analytical dT/dt from lumped-parameter ODE (same as simulator)
        dTf_dt_expected = (P_th - p.U_fm * (T_f - T_m)) / (p.M_f * p.cp_f)
        dTm_dt_expected = (p.U_fm * (T_f - T_m) - p.U_sg * (T_m - p.T_sg_ref)) / (p.M_m * p.cp)

        # Measured dT/dt from linear regression of buffer
        self._dTf_dt_meas = self._estimate_derivative(self._Tf_buffer, self._t_buffer)
        self._dTm_dt_meas = self._estimate_derivative(self._Tm_buffer, self._t_buffer)
        self._dPth_dt_meas = self._estimate_derivative(self._Pth_buffer, self._t_buffer)

        # Residual = |measured - expected|
        r_dTf_dt = abs(self._dTf_dt_meas - dTf_dt_expected)
        r_dTm_dt = abs(self._dTm_dt_meas - dTm_dt_expected)

        # Fold rate-of-change hard bounds into residuals
        if abs(self._dTf_dt_meas) > d.max_dTf_dt:
            r_dTf_dt = max(r_dTf_dt, d.max_dTf_dt * 2.0)
        if abs(self._dTm_dt_meas) > d.max_dTm_dt:
            r_dTm_dt = max(r_dTm_dt, d.max_dTm_dt * 2.0)

        # --- Causal time-lag residual ---
        r_causal = self._compute_causal_residual()

        # --- Epsilons ---
        model_err = 1.0 - p.model_confidence
        transient_factor = 3.0 if is_transient else 1.0

        # Scale: at steady-state, expected dT/dt ≈ 0 ± model error
        eps_dTf = max(d.max_dTf_dt * model_err * transient_factor, 0.01)
        eps_dTm = max(d.max_dTm_dt * model_err * transient_factor, 0.001)
        eps_causal = 0.5 * transient_factor  # normalized score threshold

        residuals = {
            'r_dTf_dt': r_dTf_dt,
            'r_dTm_dt': r_dTm_dt,
            'r_causal': r_causal,
        }
        epsilons = {
            'r_dTf_dt': eps_dTf,
            'r_dTm_dt': eps_dTm,
            'r_causal': eps_causal,
        }
        alarms = {name: residuals[name] > epsilons[name] for name in residuals}

        # Store history
        for name in residuals:
            if name not in self.history:
                self.history[name] = {'r': [], 'eps': [], 'alarm': []}
            self.history[name]['r'].append(residuals[name])
            self.history[name]['eps'].append(epsilons[name])
            self.history[name]['alarm'].append(alarms[name])

        # Also store derivative estimates for external inspection
        self._last_is_transient = is_transient

        return residuals, epsilons, alarms

    def summary(self) -> str:
        """Text summary of latest dynamic residuals."""
        if not self.history:
            return "No data."
        lines = []
        for name in ['r_dTf_dt', 'r_dTm_dt', 'r_causal']:
            if name in self.history and self.history[name]['r']:
                r = self.history[name]['r'][-1]
                eps = self.history[name]['eps'][-1]
                norm = r / max(eps, 1e-10)
                status = "*** ALARM ***" if norm > 1.0 else "OK"
                lines.append(f"  {name:>12s}: {r:.2e} / {eps:.2e} "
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
    print("Dynamic Response Engine — Steady-State Validation")
    print("=" * 60)

    solver = PWRSolver()
    df = solver.simulate(t_span=(0, 20), dt=0.01)
    print(f"Generated {len(df)} timesteps of steady-state data")

    engine = DynamicResponseEngine()

    # Evaluate step by step
    prev = None
    alarm_count = 0
    for i in range(1, min(5000, len(df))):
        row = df.iloc[i]
        prev_row = df.iloc[i-1]
        sv = {
            'time': row['time'],
            'P_th': row['P_th'], 'T_f': row['T_f'], 'T_m': row['T_m'],
            'T_in': row['T_in'], 'T_out': row['T_out'],
            'mdot_M': row['mdot_M'], 'mdot_steam': row['mdot_steam'],
            'mdot_fw': row['mdot_fw'], 'P_elec': row['P_elec'],
        }
        dt = row['time'] - prev_row['time']
        res, eps, alms = engine.evaluate(sv, prev, dt)
        prev = sv
        if any(alms.values()):
            alarm_count += 1

    print(engine.summary())
    print(f"\nAlarm rate: {alarm_count}/5000 = {alarm_count/50:.1f}%")
    if alarm_count < 100:
        print("PASS: Dynamic residuals at steady-state within tolerance.")
    else:
        print("WARNING: High alarm rate at steady-state.")
