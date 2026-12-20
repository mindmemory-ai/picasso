"""
Static Conservation Module — Module 1 of the Physical Consistency Verification System.

Encodes mass and energy conservation laws as residual functions using CasADi.
Evaluates residuals against sensor measurements and compares against dynamic
tolerance epsilon.

The residual equations mirror the simulator's internal physics. At steady-state
with clean data, all residuals should be ~0. When an attacker modifies sensor
data, the affected residuals spike above epsilon.

Residual equations:
  r_mass_SG  = |ṁ_fw - ṁ_steam|                         [SG mass balance]
  r_core     = |P_th - U_fm · (T_f - T_m)|              [Core energy balance]
  r_sg       = |U_fm·(T_f-T_m) - U_sg·(T_m-T_sg_ref)|  [SG energy transfer]
  r_turb     = |η·U_sg·(T_m-T_sg_ref) - P_elec|         [Turbine power balance]
  r_cool_mass= |mdot_M · cp · (T_out-T_in) - U_fm·(T_f-T_m)| [Coolant loop]

Reference: docs/architecture.md Section 5.1
"""
import numpy as np
import casadi as ca
import os
from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional
import pandas as pd


@dataclass
class PhysicsParams:
    """Physics constants matching the PWR simulator.

    Defaults are loaded from pwr-sim/configs/parameters.yaml if available
    (via PWR_SIM_CONFIG env var or auto-discovery).  Falls back to hardcoded
    defaults when the YAML is not found.
    """
    # Heat transfer coefficients (same as simulator)
    U_fm: float = 8.75e6           # Fuel-to-coolant [W/K]
    U_sg: float = 9.57e7           # SG overall [W/K]
    T_sg_ref: float = 554.0        # SG saturation ref temp [K]
    cp: float = 5500.0             # Coolant specific heat [J/(kg·K)]
    h_fg: float = 1.5e6            # Steam latent heat [J/kg]
    eta_turb: float = 0.33         # Thermal → electric efficiency

    # Thermal masses (for dynamic response module)
    M_f: float = 1.05e5            # Fuel mass [kg]
    cp_f: float = 300.0            # Fuel specific heat [J/(kg·K)]
    M_m: float = 2.5e5             # Moderator/coolant mass [kg]

    # Reactivity feedback coefficients
    alpha_f: float = -3.0e-5       # Doppler coeff (Δk/k per K)
    alpha_m: float = -3.0e-4       # Moderator temp coeff (Δk/k per K)
    alpha_Xe: float = -0.0028      # Xe reactivity coefficient [Δk/k]
    T_f0: float = 900.0            # Reference fuel temp [K]
    T_m0: float = 583.0            # Reference moderator temp [K]

    # Xenon/Iodine parameters
    lambda_X: float = 2.09e-5      # Xe-135 decay constant [1/s]
    sigma_phi: float = 2.1e-5      # Xe burnup rate at full power [1/s]

    # PWR nominal values (for scaling epsilons)
    P_nom: float = 2775e6          # [W] — overridden from parameters.yaml if found
    mdot_nom: float = 1600.0       # [kg/s]
    T_nom: float = 583.0           # [K]
    Pelec_nom: float = 900e6       # [W] — overridden from parameters.yaml if found
    P_rcp_nom: float = 15.5e6      # Primary pressure [Pa]
    subcooling_margin: float = 20.0  # Minimum subcooling [K]

    # Pressurizer parameters (matching PWR simulator)
    A_pzr: float = 6.0             # PZR cross-sectional area [m²]
    rho_l_pzr: float = 740.0       # Liquid density at PZR conditions [kg/m³]
    T_pzr_ref: float = 416.0       # P_sat reference temp [K]
    C_pzr: float = 73.8            # P_sat coefficient [K]

    # Model confidence (fraction — how much we trust lumped model)
    # Lower = tighter epsilon = more sensitive detection
    model_confidence: float = 0.98  # 2% model uncertainty

    def __post_init__(self):
        """Load overrides from pwr-sim/configs/parameters.yaml if available."""
        overrides = self._load_params_from_yaml()
        for key, value in overrides.items():
            if hasattr(self, key):
                setattr(self, key, value)

    @staticmethod
    def _params_yaml_path():
        """Resolve path to pwr-sim's parameters.yaml.

        1. PWR_SIM_CONFIG env var (explicit path)
        2. Auto-discovery: ../../pwr-sim/configs/parameters.yaml
           (relative to residual_engine.py's location)
        """
        env = os.environ.get('PWR_SIM_CONFIG', '')
        if env and os.path.exists(env):
            return env
        auto = os.path.join(
            os.path.dirname(__file__), '..', '..', '..',
            'pwr-sim', 'configs', 'parameters.yaml')
        if os.path.exists(auto):
            return auto
        return None

    @staticmethod
    def _load_params_from_yaml():
        """Extract matching physics constants from parameters.yaml.

        Returns a dict of field_name → value overrides.  Fields not found
        in the YAML are left at their hardcoded defaults.
        """
        path = PhysicsParams._params_yaml_path()
        if path is None:
            return {}

        import yaml
        with open(path, 'r') as f:
            cfg = yaml.safe_load(f)

        def _val(d, key):
            """Extract numeric value from a {value: X, unit: ...} dict or plain number."""
            v = d.get(key)
            if isinstance(v, dict):
                return float(v['value'])
            return float(v) if v is not None else None

        overrides = {}
        np_cfg = cfg.get('nominal_point', {})
        if 'P_th' in np_cfg:
            overrides['P_nom'] = _val(np_cfg, 'P_th') * 1e6
        if 'P_elec' in np_cfg:
            overrides['Pelec_nom'] = _val(np_cfg, 'P_elec') * 1e6
        if 'T_F_avg' in np_cfg:
            overrides['T_f0'] = _val(np_cfg, 'T_F_avg')
        if 'T_M_avg' in np_cfg:
            overrides['T_m0'] = _val(np_cfg, 'T_M_avg')

        mats = cfg.get('materials', {})
        eff = mats.get('efficiencies', {}) if mats else {}
        if 'eta_overall' in eff:
            overrides['eta_turb'] = _val(eff, 'eta_overall')

        geo = cfg.get('geometry', {})
        pl = geo.get('primary_loop', {}) if geo else {}
        if 'p_RCP' in pl:
            overrides['P_rcp_nom'] = _val(pl, 'p_RCP') * 1e6

        return overrides


class ResidualEngine:
    """Computes physical consistency residuals from sensor data.

    Each residual measures the violation of a conservation law.
    Epsilon is dynamically computed from sensor noise + model uncertainty.
    """

    def __init__(self, params: Optional[PhysicsParams] = None):
        self.p = params or PhysicsParams()
        self._build_symbolic()
        self.history: Dict[str, list] = {}

    def _build_symbolic(self):
        """Pre-compile residual functions with CasADi."""
        p = self.p

        # Symbolic inputs
        P_th = ca.SX.sym('P_th')
        T_f = ca.SX.sym('T_f')
        T_m = ca.SX.sym('T_m')
        T_in = ca.SX.sym('T_in')
        T_out = ca.SX.sym('T_out')
        mdot_M = ca.SX.sym('mdot_M')
        mdot_steam = ca.SX.sym('mdot_steam')
        mdot_fw = ca.SX.sym('mdot_fw')
        P_elec = ca.SX.sym('P_elec')
        P_sg = ca.SX.sym('P_sg')
        T_sat = ca.SX.sym('T_sat')
        rho_ext = ca.SX.sym('rho_ext')
        P_rcp = ca.SX.sym('P_rcp')
        T_l = ca.SX.sym('T_l')
        M_l = ca.SX.sym('M_l')
        L_pzr = ca.SX.sym('L_pzr')
        I_135 = ca.SX.sym('I_135')
        Xe_135 = ca.SX.sym('Xe_135')

        # --- Residual Definitions ---

        # Mass: SG must balance
        r_mass = ca.fabs(mdot_fw - mdot_steam)

        # Core energy: power generated = heat to coolant via fuel
        Q_fuel_to_cool = p.U_fm * (T_f - T_m)
        r_core = ca.fabs(P_th - Q_fuel_to_cool)

        # SG energy (primary side): heat from fuel = heat to SG
        Q_to_sg = p.U_sg * (T_m - p.T_sg_ref)
        r_sg = ca.fabs(Q_fuel_to_cool - Q_to_sg)

        # SG energy (secondary side): SG heat = steam energy
        r_sg_steam = ca.fabs(Q_to_sg - mdot_steam * p.h_fg)

        # Turbine: steam energy in = electrical out
        r_turb = ca.fabs(p.eta_turb * Q_to_sg - P_elec)

        # Coolant transport: mdot*cp*ΔT should = heat from fuel
        Q_cool_transport = mdot_M * p.cp * (T_out - T_in)
        r_cool = ca.fabs(P_th - Q_cool_transport)

        # Equilibrium check: all heat transfer links should agree
        # (compound residual — most sensitive for coordinated attacks)
        r_equil = ca.fabs(P_th - Q_to_sg)

        # SG saturation: T_sat must match saturation temp at P_sg
        # Steam table fit (matches simulator exactly, including clipping):
        # T_sat(P_sg) = clip(530 + 29.5*log(P_sg[MPa]/5.0 + 0.01), 540, 570)
        P_sg_mpa_clipped = ca.fmin(ca.fmax(P_sg / 1e6, 5.0), 8.0)
        T_sat_raw = 530.0 + 29.5 * ca.log(P_sg_mpa_clipped / 5.0 + 0.01)
        T_sat_computed = ca.fmin(ca.fmax(T_sat_raw, 540.0), 570.0)
        r_sg_saturation = ca.fabs(T_sat - T_sat_computed)

        # Reactivity balance: at steady state, total reactivity must be ~0
        # ρ_total = ρ_ext + α_F*(T_f-T_f0) + α_M*(T_m-T_m0) + α_Xe*(X-1) ≈ 0
        rho_total = (rho_ext + p.alpha_f * (T_f - p.T_f0)
                     + p.alpha_m * (T_m - p.T_m0)
                     + p.alpha_Xe * (Xe_135 - 1.0))
        r_reactivity_balance = ca.fabs(rho_total)

        # Subcooling margin: T_m must stay well below T_sat(P_rcp).
        # Proper steam-table fit for 5-16 MPa range (IAPWS-IF97 approximation):
        # T_sat(P) ≈ 422 + 72 * ln(P[MPa])
        # At nominal P_rcp=15.5 MPa: T_sat ≈ 619 K.
        # Nominal subcooling: T_sat_nom - T_m0 = 619 - 583 = 36 K.
        # Residual detects deviation from expected subcooling (not just loss).
        P_rcp_mpa = P_rcp / 1e6
        T_sat_rcp = 422.0 + 72.0 * ca.log(ca.fmax(P_rcp_mpa, 5.0))
        # Nominal: T_sat(15.5MPa) ≈ 619.3K, subcooling = 619.3 - 583 = 36.3K
        expected_subcooling = 36.3
        r_subcooling = ca.fabs(T_sat_rcp - T_m - expected_subcooling)

        # Pressurizer pressure-temperature consistency
        # P_sat(T_l) = 1e6 * exp((T_l - T_pzr_ref) / C_pzr)
        P_sat_Tl = 1e6 * ca.exp((T_l - p.T_pzr_ref) / p.C_pzr)
        r_pzr_pressure = ca.fabs(P_rcp - P_sat_Tl)

        # Pressurizer level-mass consistency
        # Expected level from mass: L = M_l / (rho_l * A_pzr)
        L_pzr_expected = M_l / (p.rho_l_pzr * p.A_pzr)
        r_pzr_level = ca.fabs(L_pzr - L_pzr_expected)

        # Xenon equilibrium: X should track its quasi-equilibrium given P
        # X_eq(P_th) = P_norm * (λ_X + σ_phi) / (λ_X + σ_phi * P_norm)
        P_norm = P_th / p.P_nom
        X_eq = P_norm * (p.lambda_X + p.sigma_phi) / (p.lambda_X + p.sigma_phi * P_norm)
        r_xe_balance = ca.fabs(Xe_135 - X_eq)

        # Compile
        self._f = {}
        self._f['r_mass'] = ca.Function('r_mass',
            [mdot_fw, mdot_steam], [r_mass])
        self._f['r_core'] = ca.Function('r_core',
            [P_th, T_f, T_m], [r_core])
        self._f['r_sg'] = ca.Function('r_sg',
            [T_f, T_m], [r_sg])
        self._f['r_sg_steam'] = ca.Function('r_sg_steam',
            [T_m, mdot_steam], [r_sg_steam])
        self._f['r_turb'] = ca.Function('r_turb',
            [T_m, P_elec], [r_turb])
        self._f['r_cool'] = ca.Function('r_cool',
            [P_th, mdot_M, T_out, T_in], [r_cool])
        self._f['r_equil'] = ca.Function('r_equil',
            [P_th, T_m], [r_equil])
        self._f['r_sg_saturation'] = ca.Function('r_sg_saturation',
            [P_sg, T_sat], [r_sg_saturation])
        self._f['r_reactivity_balance'] = ca.Function('r_reactivity_balance',
            [rho_ext, T_f, T_m, Xe_135], [r_reactivity_balance])
        self._f['r_subcooling'] = ca.Function('r_subcooling',
            [P_rcp, T_m], [r_subcooling])
        self._f['r_pzr_pressure'] = ca.Function('r_pzr_pressure',
            [P_rcp, T_l], [r_pzr_pressure])
        self._f['r_pzr_level'] = ca.Function('r_pzr_level',
            [L_pzr, M_l], [r_pzr_level])
        self._f['r_xe_balance'] = ca.Function('r_xe_balance',
            [P_th, Xe_135], [r_xe_balance])

        # Input variable names for each residual
        self._inputs = {
            'r_mass': ['mdot_fw', 'mdot_steam'],
            'r_core': ['P_th', 'T_f', 'T_m'],
            'r_sg':   ['T_f', 'T_m'],
            'r_sg_steam': ['T_m', 'mdot_steam'],
            'r_turb': ['T_m', 'P_elec'],
            'r_cool': ['P_th', 'mdot_M', 'T_out', 'T_in'],
            'r_equil': ['P_th', 'T_m'],
            'r_sg_saturation': ['P_sg', 'T_sat'],
            'r_reactivity_balance': ['rho_ext', 'T_f', 'T_m', 'Xe_135'],
            'r_subcooling': ['P_rcp', 'T_m'],
            'r_pzr_pressure': ['P_rcp', 'T_l'],
            'r_pzr_level': ['L_pzr', 'M_l'],
            'r_xe_balance': ['P_th', 'Xe_135'],
        }

    def _compute_epsilon(self, name: str, sv: Dict[str, float],
                         is_transient: bool = False) -> float:
        """Dynamic epsilon for a residual.

        ε = sensor_noise_floor + model_uncertainty * nominal_scale
        Designed so that at steady-state eps >> numerical noise,
        but small enough to catch ~1-5% deviations in key variables.
        """
        p = self.p
        model_err = (1.0 - p.model_confidence)  # 2%

        # Nominal scale for each residual type
        if name == 'r_mass':
            # ~1% of nominal steam flow
            nominal = model_err * 2.0 * p.mdot_nom
        elif name == 'r_core':
            # ~1% of nominal thermal power
            nominal = model_err * p.P_nom * 0.5
        elif name == 'r_sg':
            # ~1% of nominal power
            nominal = model_err * p.P_nom * 0.5
        elif name == 'r_sg_steam':
            # ~1.5% of SG heat transfer
            nominal = model_err * p.P_nom * 0.75
        elif name == 'r_turb':
            # ~1% of electrical power
            nominal = model_err * p.Pelec_nom * 0.5
        elif name == 'r_cool':
            # ~1% of nominal power
            nominal = model_err * p.P_nom * 0.5
        elif name == 'r_equil':
            # ~0.5% of nominal — most sensitive
            nominal = model_err * p.P_nom * 0.25
        elif name == 'r_sg_saturation':
            # ~2K temperature mismatch on steam table
            nominal = model_err * 50.0
        elif name == 'r_reactivity_balance':
            # ~10 pcm reactivity imbalance (1 pcm = 1e-5 Δk/k)
            nominal = model_err * 10.0e-5
        elif name == 'r_subcooling':
            # ~3K subcooling deviation tolerance
            nominal = model_err * 150.0
        elif name == 'r_pzr_pressure':
            # ~0.1 MPa pressure consistency check
            nominal = model_err * p.P_rcp_nom * 0.03
        elif name == 'r_pzr_level':
            # ~0.05 m level consistency check
            nominal = model_err * 2.5
        elif name == 'r_xe_balance':
            # ~0.5% Xe equilibrium deviation
            nominal = model_err * 0.05
        else:
            nominal = model_err * p.P_nom * 0.5

        # Wider tolerance during transients
        transient_factor = 3.0 if is_transient else 1.0

        return nominal * transient_factor

    def evaluate(self, sensor_values: Dict[str, float],
                 prev_values: Optional[Dict[str, float]] = None
                 ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, bool]]:
        """Evaluate all residuals against sensor data.

        Returns:
            (residuals, epsilons, alarms) — each a dict keyed by residual name
        """
        p = self.p
        sv = sensor_values

        # Detect transient
        is_transient = False
        if prev_values and 'P_th' in prev_values:
            dP = abs(sv.get('P_th', 0) - prev_values['P_th'])
            if dP > 1e6:
                is_transient = True

        # Evaluate all residuals
        residuals = {}
        residuals['r_mass'] = float(self._f['r_mass'](
            sv['mdot_fw'], sv['mdot_steam']))
        residuals['r_core'] = float(self._f['r_core'](
            sv['P_th'], sv['T_f'], sv['T_m']))
        residuals['r_sg'] = float(self._f['r_sg'](
            sv['T_f'], sv['T_m']))
        residuals['r_sg_steam'] = float(self._f['r_sg_steam'](
            sv['T_m'], sv['mdot_steam']))
        residuals['r_turb'] = float(self._f['r_turb'](
            sv['T_m'], sv['P_elec']))
        residuals['r_cool'] = float(self._f['r_cool'](
            sv['P_th'], sv['mdot_M'],
            sv['T_out'], sv['T_in']))
        residuals['r_equil'] = float(self._f['r_equil'](
            sv['P_th'], sv['T_m']))
        residuals['r_sg_saturation'] = float(self._f['r_sg_saturation'](
            sv.get('P_sg', 6.5e6), sv.get('T_sat', 554.0)))
        residuals['r_reactivity_balance'] = float(
            self._f['r_reactivity_balance'](
                sv.get('rho_ext', 0.0), sv.get('T_f', p.T_f0),
                sv.get('T_m', p.T_m0), sv.get('Xe_135', 1.0)))
        residuals['r_subcooling'] = float(self._f['r_subcooling'](
            sv.get('P_rcp', 15.5e6), sv.get('T_m', p.T_m0)))
        residuals['r_pzr_pressure'] = float(self._f['r_pzr_pressure'](
            sv.get('P_rcp', 15.5e6), sv.get('T_l', 618.5)))
        residuals['r_pzr_level'] = float(self._f['r_pzr_level'](
            sv.get('L_pzr', 3.38), sv.get('M_l', 1.5e4)))
        residuals['r_xe_balance'] = float(self._f['r_xe_balance'](
            sv.get('P_th', p.P_nom), sv.get('Xe_135', 1.0)))

        # Compute epsilons
        epsilons = {name: self._compute_epsilon(name, sv, is_transient)
                    for name in residuals}

        # Alarm check
        alarms = {name: residuals[name] > epsilons[name]
                  for name in residuals}

        # Store history
        for name in residuals:
            if name not in self.history:
                self.history[name] = {'r': [], 'eps': [], 'alarm': []}
            self.history[name]['r'].append(residuals[name])
            self.history[name]['eps'].append(epsilons[name])
            self.history[name]['alarm'].append(alarms[name])

        return residuals, epsilons, alarms

    def evaluate_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Evaluate residuals across an entire simulation DataFrame."""
        result = df.copy()
        n = len(df)

        r_names = ['r_mass', 'r_core', 'r_sg', 'r_sg_steam',
                   'r_turb', 'r_cool', 'r_equil',
                   'r_sg_saturation', 'r_reactivity_balance', 'r_subcooling',
                   'r_pzr_pressure', 'r_pzr_level', 'r_xe_balance']
        for rn in r_names:
            result[rn] = np.zeros(n)
            result['eps_' + rn[2:]] = np.zeros(n)
            result['alarm_' + rn[2:]] = np.zeros(n, dtype=int)

        prev = None
        for i in range(n):
            row = df.iloc[i]
            sv = {
                'P_th': row['P_th'], 'T_f': row['T_f'], 'T_m': row['T_m'],
                'T_in': row['T_in'], 'T_out': row['T_out'],
                'mdot_M': row['mdot_M'], 'mdot_steam': row['mdot_steam'],
                'mdot_fw': row['mdot_fw'], 'P_elec': row['P_elec'],
                'P_sg': row.get('P_sg', 6.5e6),
                'T_sat': row.get('T_sat', 554.0),
                'rho_ext': row.get('rho_ext', 0.0),
                'P_rcp': row.get('P_rcp', 15.5e6),
                'T_l': row.get('T_l', 618.5),
                'M_l': row.get('M_l', 1.5e4),
                'L_pzr': row.get('L_pzr', 3.38),
                'Xe_135': row.get('Xe_135', 1.0),
            }
            res, eps, alm = self.evaluate(sv, prev)
            prev = sv

            for rn in r_names:
                result.at[i, rn] = res[rn]
                result.at[i, 'eps_' + rn[2:]] = eps[rn]
                result.at[i, 'alarm_' + rn[2:]] = int(alm[rn])

        return result

    def summary(self) -> str:
        """Text summary of latest residuals."""
        if not self.history:
            return "No data."
        lines = []
        for name in self.history:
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
    print("Residual Engine — Steady-State Validation")
    print("=" * 60)

    solver = PWRSolver()
    df = solver.simulate(t_span=(0, 20), dt=0.01)

    engine = ResidualEngine()
    result_df = engine.evaluate_dataframe(df)

    print(engine.summary())

    # Check: at steady state, all residuals should be << epsilon
    all_ok = True
    for name in engine.history:
        r = engine.history[name]['r'][-1]
        eps = engine.history[name]['eps'][-1]
        if r > eps:
            print(f"  WARNING: {name} exceeds epsilon at steady-state!")
            all_ok = False

    if all_ok:
        print("\n  All residuals within tolerance at steady-state.")

    result_df.to_csv("/mnt/d/workspace/picasso/tests/pwr_with_residuals.csv",
                     index=False, float_format='%.6e')
    print("\nResults saved to tests/pwr_with_residuals.csv")
