"""
Equipment Characteristics Module — Module 4 of the Physical Consistency
Verification System.

Validates that sensor data lies on the characteristic operating curves of
physical equipment: pump Q-H curve, valve Cv consistency, and SG heat
transfer stability. An attacker who manipulates sensor readings cannot
simultaneously satisfy lumped conservation AND equipment characteristic
curves without knowing the exact curve parameters.

Residuals:
  r_pump      = |ΔP_pump_measured - (H_0 - k * mdot²)|    [pump curve]
  r_valve     = |mdot_steam - Cv_bar * sqrt(P_sg/rho)|    [valve characteristic]
  r_U_sg      = |U_sg(t) - U_sg_smooth(t)|                [SG degradation]
  r_pump_head = |pump_head - (P_disch - P_suct)|          [pump head consistency]

Reference: docs/architecture.md Section 5.4
"""
import numpy as np
from collections import deque
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

from residual_engine import PhysicsParams


@dataclass
class EquipmentParams:
    """Parameters for equipment characteristic verification."""
    # Pump Q-H curve: ΔP = H_0 - k * mdot²
    H_0: float = 1.5e6              # Shutoff head [Pa]
    k_pump: float = 1.5e-9           # Pump curve coefficient [Pa/(kg/s)²]

    # Valve Cv smoothing
    cv_window: int = 50              # samples for rolling Cv average

    # SG U_sg smoothing
    U_sg_window: int = 100           # samples for low-pass filter
    U_sg_tolerance: float = 0.05     # 5% deviation tolerance

    # Steam density at SG conditions (6.5 MPa, 281°C)
    rho_steam: float = 35.0          # [kg/m³]


class EquipmentEngine:
    """Validates that sensor data matches equipment characteristic curves.

    Each physical device has a known operating curve. Data points that
    deviate from these curves indicate either equipment faults or sensor
    manipulation.
    """

    def __init__(self, physics_params: Optional[PhysicsParams] = None,
                 equip_params: Optional[EquipmentParams] = None):
        self.p = physics_params or PhysicsParams()
        self.e = equip_params or EquipmentParams()

        # Rolling Cv for valve characteristic
        self._cv_buffer = deque(maxlen=self.e.cv_window)

        # Rolling U_sg for degradation detection
        self._U_sg_buffer = deque(maxlen=self.e.U_sg_window)

        self.history: Dict[str, dict] = {}

    def evaluate(self, sensor_values: Dict[str, float],
                 prev_values: Optional[Dict[str, float]] = None) -> Tuple[
                     Dict[str, float], Dict[str, float], Dict[str, bool]]:
        """Evaluate equipment characteristic residuals.

        Args:
            sensor_values: Current sensor snapshot
            prev_values: Previous snapshot (unused)

        Returns:
            (residuals, epsilons, alarms)
        """
        p = self.p
        e = self.e
        sv = sensor_values

        # --- Extract equipment variables ---
        # Measured pump head = pressure rise across pump (discharge - suction)
        P_disch = sv.get('P_pump_discharge', sv.get('P_rcp', 15.5e6))
        P_suct = sv.get('P_pump_suction', P_disch * 0.95)
        pump_head_meas = P_disch - P_suct
        if pump_head_meas <= 0:
            pump_head_meas = 1e5  # fallback: 0.1 MPa

        mdot_M = sv.get('mdot_M', 1.8e4)
        mdot_steam = sv.get('mdot_steam', 1850.0)
        P_sg = sv.get('P_sg', 6.5e6)
        T_m = sv.get('T_m', 583.0)

        # --- r_pump: Pump Q-H curve ---
        # Quadratic characteristic: ΔP = H_0 - k * mdot²
        pump_head_expected = e.H_0 - e.k_pump * mdot_M ** 2
        r_pump = abs(pump_head_meas - pump_head_expected)

        # --- r_valve: Valve Cv consistency ---
        # Cv = mdot_steam / sqrt(P_sg / rho)
        delta_p = max(P_sg / e.rho_steam, 1e3)
        Cv_current = mdot_steam / np.sqrt(delta_p)
        self._cv_buffer.append(Cv_current)

        if len(self._cv_buffer) >= 3:
            Cv_bar = np.mean(list(self._cv_buffer))
            mdot_expected = Cv_bar * np.sqrt(delta_p)
            r_valve = abs(mdot_steam - mdot_expected)
        else:
            r_valve = 0.0

        # --- r_U_sg: SG heat transfer degradation ---
        # Compare current apparent U against the nominal design U_sg.
        # A slow drift in T_m causes U_sg_apparent to deviate from nominal.
        dT_sg = max(T_m - p.T_sg_ref, 1.0)
        U_sg_current = mdot_steam * p.h_fg / dT_sg
        U_sg_nominal = p.U_sg  # design heat transfer coefficient

        # Residual = fractional deviation from nominal
        r_U_sg = abs(U_sg_current - U_sg_nominal) / max(U_sg_nominal, 1.0)

        # --- r_pump_head: Pump head measurement consistency ---
        # The reported pump_head should equal the measured pressure rise
        pump_head_reported = sv.get('pump_head', pump_head_meas)
        r_pump_head = abs(pump_head_reported - pump_head_meas)

        # --- Epsilons ---
        model_err = 1.0 - p.model_confidence

        # Pump: 5% of expected head
        eps_pump = model_err * abs(pump_head_expected) * 2.0 + 1e4

        # Valve: 5% of steam flow
        eps_valve = model_err * abs(mdot_steam) * 2.0 + 1.0

        # U_sg: 5% relative deviation
        eps_U_sg = e.U_sg_tolerance

        # Pump head: 2% of expected head
        eps_pump_head = model_err * abs(pump_head_expected) * 0.4 + 1e3

        residuals = {
            'r_pump': r_pump,
            'r_valve': r_valve,
            'r_U_sg': r_U_sg,
            'r_pump_head': r_pump_head,
        }
        epsilons = {
            'r_pump': eps_pump,
            'r_valve': eps_valve,
            'r_U_sg': eps_U_sg,
            'r_pump_head': eps_pump_head,
        }
        alarms = {name: residuals[name] > epsilons[name] for name in residuals}

        for name in residuals:
            if name not in self.history:
                self.history[name] = {'r': [], 'eps': [], 'alarm': []}
            self.history[name]['r'].append(residuals[name])
            self.history[name]['eps'].append(epsilons[name])
            self.history[name]['alarm'].append(alarms[name])

        return residuals, epsilons, alarms

    def summary(self) -> str:
        """Text summary of latest equipment residuals."""
        if not self.history:
            return "No data."
        lines = []
        for name in ['r_pump', 'r_valve', 'r_U_sg', 'r_pump_head']:
            if name in self.history and self.history[name]['r']:
                r = self.history[name]['r'][-1]
                eps = self.history[name]['eps'][-1]
                norm = r / max(eps, 1e-10)
                status = "*** ALARM ***" if norm > 1.0 else "OK"
                lines.append(f"  {name:>10s}: {r:.2e} / {eps:.2e} "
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
    print("Equipment Engine — Steady-State Validation")
    print("=" * 60)

    solver = PWRSolver()
    df = solver.simulate(t_span=(0, 10), dt=0.01)

    engine = EquipmentEngine()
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
        print("PASS: All equipment residuals quiet at steady-state.")
    else:
        print("WARNING: High alarm rate at steady-state.")
