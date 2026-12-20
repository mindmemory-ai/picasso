"""
PWR (Pressurized Water Reactor) Simulator — Coupled Point Kinetics + Thermal-Hydraulics.

Solves the coupled ODE system:
  1. Point kinetics (6-group delayed neutrons)
  2. Fuel temperature (lumped energy balance)
  3. Coolant temperature (lumped energy balance)
  4. Steam generator + turbine (simplified)
  5. Reactivity feedback (Doppler + moderator density)

Outputs time-series CSV of all simulated sensor variables for the
physical consistency verification system.

Physics reference: Duderstadt & Hamilton, "Nuclear Reactor Analysis"; IAEA-TECDOC-949.
"""
import numpy as np
from scipy.integrate import solve_ivp
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional


# ============================================================
# PWR Physics Constants (900 MWe class, ~2775 MWth)
# ============================================================

@dataclass
class PWRParams:
    """PWR design and kinetics parameters."""
    # --- Kinetics (U-235 thermal fission, Keepin 1965) ---
    beta: np.ndarray = field(default_factory=lambda: np.array(
        [0.000247, 0.0013845, 0.001222, 0.0026455, 0.000832, 0.000169]))
    beta_tot: float = 0.0065               # Total delayed neutron fraction
    lambdas: np.ndarray = field(default_factory=lambda: np.array(
        [0.0127, 0.0317, 0.115, 0.311, 1.40, 3.87]))  # Decay constants [1/s]
    Lambda: float = 2.0e-5                 # Prompt neutron generation time [s]
    n_pg: int = 6                          # Number of precursor groups

    # --- Reactivity Feedback Coefficients ---
    alpha_f: float = -3.0e-5              # Doppler coeff (Δk/k per K)
    alpha_m: float = -3.0e-4              # Moderator temp coeff (Δk/k per K)

    # --- Thermal-Hydraulic (Lumped Parameters) ---
    M_f: float = 1.05e5                    # Fuel mass [kg] (UO2 in core)
    cp_f: float = 300.0                    # Fuel specific heat [J/(kg·K)]
    M_m: float = 2.5e5                     # Moderator/coolant mass [kg]
    cp_m: float = 5500.0                   # Coolant specific heat [J/(kg·K)]

    # --- Steam Generator & Turbine ---
    T_sg_ref: float = 554.0               # SG saturation temp at 6.5 MPa [K] (~281°C)
    M_sg: float = 3.0e4                    # SG secondary side water inventory [kg]
    eta_turb: float = 0.33                 # Thermal → electric efficiency
    h_fg: float = 1.5e6                    # Latent heat of vaporization [J/kg]

    # --- Initial Conditions (100% power steady-state) ---
    P0: float = 2775e6                     # Nominal thermal power [W]
    T_f0: float = 900.0                    # Initial fuel avg temp [K]
    T_m0: float = 583.0                    # Initial moderator avg temp [K]
    T_in0: float = 563.0                   # Core inlet temp [K]
    P_sg0: float = 6.5e6                   # SG pressure [Pa]

    # --- Derived ---
    U_fm: float = 8.75e6                   # = P0/(T_f0-T_m0) = 2775e6/317 [W/K]
    U_sg: float = 9.57e7                   # = P0/(T_m0-T_sg_ref) = 2775e6/29 [W/K]
    mdot_m0: float = 1.8e4                 # Primary mass flow rate [kg/s]
    mdot_steam0: float = 1.85e3            # Steam mass flow rate [kg/s] (closes SG energy balance)
    mdot_fw0: float = 1.85e3               # Feedwater mass flow rate [kg/s]
    P_elec0: float = 900e6                 # Nominal electrical power [W]
    rod_pos0: float = 200.0                # Control rod position [steps] (out of 228)

    # --- Pressurizer Parameters (Two-Zone Model) ---
    V_pzr: float = 40.0                    # Total PZR volume [m³]
    A_pzr: float = 6.0                     # PZR cross-sectional area [m²]
    Q_prop_max: float = 1.5e6              # Proportional heater max [W]
    Q_backup_max: float = 1.0e6            # Backup heater max [W]
    T_pzr_set: float = 618.5               # PZR temperature setpoint [K]
    T_pzr_band: float = 2.0                # Proportional heater band [K]
    T_spray_setpoint: float = 619.5        # Spray activation temperature [K]
    mdot_spray_max: float = 10.0           # Max spray flow [kg/s]
    k_surge: float = 1e-4                   # Surge line coefficient [kg/(s·Pa)]
    k_surge_thermal: float = 50.0           # Thermal surge coefficient [kg/(s·K)]
    M_l0: float = 1.5e4                    # Initial liquid mass [kg]
    T_l0: float = 618.5                    # Initial liquid temperature [K]
    T_hot_leg_nom: float = 591.0            # Nominal hot leg temperature [K]

    # --- Xenon/Iodine Dynamics ---
    lambda_I: float = 2.87e-5               # I-135 decay constant [1/s]
    lambda_X: float = 2.09e-5               # Xe-135 decay constant [1/s]
    gamma_I: float = 0.061                  # I-135 cumulative fission yield
    gamma_X: float = 0.003                  # Xe-135 direct fission yield
    sigma_phi: float = 2.1e-5               # Xe burnup rate at full power [1/s]
    alpha_Xe: float = -0.0028               # Xe reactivity coefficient [Δk/k]
    I_0: float = 1.0                        # Initial normalized I-135
    X_0: float = 1.0                        # Initial normalized Xe-135


class PWRSolver:
    """Solves the PWR coupled ODE system and generates sensor output."""

    def __init__(self, params: Optional[PWRParams] = None):
        self.p = params or PWRParams()
        self._validate()

    def _validate(self):
        """Ensure parameters are physically consistent."""
        p = self.p
        # Steady-state check: P0 ≈ U_fm * (T_f0 - T_m0)
        expected_dT = p.P0 / p.U_fm
        actual_dT = p.T_f0 - p.T_m0
        rel_err = abs(expected_dT - actual_dT) / actual_dT
        if rel_err > 0.05:
            print(f"Note: U_fm={p.U_fm:.2e} gives ΔT={expected_dT:.1f}K, "
                  f"actual ΔT={actual_dT:.1f}K (rel err={rel_err:.2%})")

    def _ode_system(self, t: float, y: np.ndarray,
                    rho_ext: float = 0.0,
                    perturbation: dict = None) -> np.ndarray:
        """Right-hand side of the PWR coupled ODE system.

        State vector y:
          y[0]     = P      : normalized power (P/P0)
          y[1:7]   = C_i    : delayed neutron precursor concentrations
          y[7]     = T_f    : fuel average temperature [K]
          y[8]     = T_m    : moderator average temperature [K]
          y[9]     = P_sg   : SG secondary pressure [Pa]
          y[10]    = m_sg   : SG secondary water mass [kg]
        """
        p = self.p

        P, C = y[0], y[1:1+p.n_pg]
        T_f, T_m = y[7], y[8]
        P_sg, m_sg = y[9], y[10]
        M_l, T_l = y[11], y[12]
        I, X = y[13], y[14]

        # Total reactivity with feedback (Doppler + moderator + Xe poison)
        rho = (rho_ext
               + p.alpha_f * (T_f - p.T_f0)
               + p.alpha_m * (T_m - p.T_m0)
               + p.alpha_Xe * (X - 1.0))

        # --- 1. Point Kinetics ---
        reactivity_term = (rho - p.beta_tot) / p.Lambda
        dPdt = reactivity_term * P + np.sum(p.lambdas * C)

        dCdt = np.zeros(p.n_pg)
        for i in range(p.n_pg):
            dCdt[i] = (p.beta[i] / p.Lambda) * P - p.lambdas[i] * C[i]

        # --- 2. Fuel Temperature ---
        P_abs = P * p.P0  # Absolute power [W]
        dTfdt = (P_abs - p.U_fm * (T_f - T_m)) / (p.M_f * p.cp_f)

        # --- 3. Moderator/Coolant Temperature ---
        # Heat gained from fuel, lost to SG
        dTmdt = (p.U_fm * (T_f - T_m) - p.U_sg * (T_m - p.T_sg_ref)) / (p.M_m * p.cp_m)

        # --- 4. Steam Generator ---
        # Simplified: SG pressure follows heat transfer
        Q_sg = p.U_sg * (T_m - p.T_sg_ref)
        # Mass balance
        dm_sg_dt = p.mdot_fw0 - p.mdot_steam0  # perturbations handled externally
        # Pressure dynamics (simplified - proportional to net energy input)
        dPsg_dt = (Q_sg - p.mdot_steam0 * p.h_fg) / (p.M_sg * 2000.0)

        # --- 5. Pressurizer Two-Zone Model ---
        # P_rcp derived from saturation pressure at T_l
        # P_sat(T) = 1e6 * exp((T - 422) / 72)  for 5-16 MPa range
        P_rcp_dyn = 1e6 * np.exp((T_l - 416.0) / 73.8)

        # Surge flow: driven by thermal expansion/contraction in loop
        # T_l > T_set → coolant expands → P_rcp rises → out-surge (negative)
        # T_l < T_set → coolant contracts → P_rcp drops → in-surge (positive)
        mdot_surge = -p.k_surge_thermal * (T_l - p.T_pzr_set)

        # Spray: activated when T_l exceeds setpoint
        if T_l > p.T_spray_setpoint:
            mdot_spray = p.mdot_spray_max * min(1.0, (T_l - p.T_spray_setpoint) / 1.0)
        else:
            mdot_spray = 0.0

        # Proportional heaters: continuous modulation within band
        if T_l < p.T_pzr_set:
            Q_prop = p.Q_prop_max * min(1.0, (p.T_pzr_set - T_l) / p.T_pzr_band)
        else:
            Q_prop = 0.0

        # Backup heaters: on/off when temperature drops below band
        if T_l < p.T_pzr_set - 2.0 * p.T_pzr_band:
            Q_backup = p.Q_backup_max
        else:
            Q_backup = 0.0

        Q_heaters = Q_prop + Q_backup

        # Liquid energy balance: cp * d(M_l * T_l)/dt
        # M_l * cp * dT_l/dt + cp * T_l * dM_l/dt = Q_heaters + ...
        # Approximate: M_l * cp * dT_l/dt ≈ Q_heaters + mdot_surge*cp*(T_hot_leg - T_l)
        #                                      + mdot_spray*cp*(T_cold - T_l)
        T_cold_leg = p.T_in0  # spray comes from cold leg
        T_surge = p.T_hot_leg_nom if mdot_surge >= 0 else T_l  # in-surge vs out-surge
        dTl_dt = (Q_heaters
                  + mdot_surge * p.cp_m * (T_surge - T_l)
                  + mdot_spray * p.cp_m * (T_cold_leg - T_l)) / (M_l * p.cp_m)

        # Liquid mass balance: surge + spray change liquid inventory
        # Evaporation/condensation net is small at steady state, neglected here
        dMl_dt = mdot_surge + mdot_spray

        # --- 6. Xenon/Iodine Dynamics ---
        # Normalized: I=1, X=1 at full-power equilibrium
        # dI/dt = λ_I * (P - I)
        # dX/dt = (λ_X + σ_phi) * (f_X*P + f_I*I) - λ_X*X - σ_phi*P*X
        f_I = p.gamma_I / (p.gamma_I + p.gamma_X)
        f_X = p.gamma_X / (p.gamma_I + p.gamma_X)
        dIdt = p.lambda_I * (P - I)
        dXdt = ((p.lambda_X + p.sigma_phi) * (f_X * P + f_I * I)
                - p.lambda_X * X - p.sigma_phi * P * X)

        # Apply external perturbations to the state derivatives
        if perturbation:
            for key, delta in perturbation.items():
                if key == 'dTfdt':
                    dTfdt += delta
                elif key == 'dTmdt':
                    dTmdt += delta
                elif key == 'dPsg_dt':
                    dPsg_dt += delta
                elif key == 'dTldt':
                    dTl_dt += delta

        return np.concatenate([[dPdt], dCdt, [dTfdt, dTmdt, dPsg_dt, dm_sg_dt,
                              dMl_dt, dTl_dt, dIdt, dXdt]])

    def simulate(self,
                 t_span: tuple = (0, 100),
                 dt: float = 0.01,
                 rho_ext_func=None,
                 perturbation_func=None,
                 rod_motion_func=None) -> pd.DataFrame:
        """Run the PWR simulation.

        Args:
            t_span: (t_start, t_end) in seconds
            dt: output timestep in seconds
            rho_ext_func: optional callable(t) → external reactivity
            perturbation_func: optional callable(t) → perturbation dict
            rod_motion_func: optional callable(t) → rod position in steps

        Returns:
            DataFrame with all simulated sensor variables at each timestep
        """
        p = self.p

        # Initial conditions: P + C(1..6) + T_f + T_m + P_sg + m_sg + M_l + T_l + I + X
        n_states = 1 + p.n_pg + 4 + 2 + 2
        y0 = np.zeros(n_states)
        y0[0] = 1.0          # Normalized power = 1 at steady state
        for i in range(p.n_pg):
            y0[1+i] = (p.beta[i] * y0[0]) / (p.lambdas[i] * p.Lambda)
        y0[7] = p.T_f0        # Fuel temperature
        y0[8] = p.T_m0        # Moderator temperature
        y0[9] = p.P_sg0       # SG pressure
        y0[10] = p.M_sg       # SG water mass
        y0[11] = p.M_l0       # PZR liquid mass
        y0[12] = p.T_l0       # PZR liquid temperature
        y0[13] = p.I_0        # I-135 (normalized)
        y0[14] = p.X_0        # Xe-135 (normalized)

        # Time points for output
        t_eval = np.linspace(t_span[0], t_span[1],
                             int((t_span[1] - t_span[0]) / dt) + 1)

        # Solve with adaptive integration
        sol = solve_ivp(
            fun=lambda t, y: self._ode_system(
                t, y,
                rho_ext=rho_ext_func(t) if rho_ext_func else 0.0,
                perturbation=perturbation_func(t) if perturbation_func else None
            ),
            t_span=t_span,
            y0=y0,
            t_eval=t_eval,
            method='RK45',
            rtol=1e-8,
            atol=1e-10,
            max_step=0.1
        )

        if not sol.success:
            raise RuntimeError(f"ODE solver failed: {sol.message}")

        # Build output DataFrame with derived sensor variables
        df = pd.DataFrame({'time': sol.t})
        n = len(sol.t)
        y = sol.y.T  # shape: (n_timesteps, n_states)

        # Raw state variables
        P_norm = y[:, 0]
        P_th = P_norm * p.P0
        T_f = y[:, 7]
        T_m = y[:, 8]
        P_sg = y[:, 9]
        m_sg = y[:, 10]
        M_l = y[:, 11]
        T_l = y[:, 12]
        I_135 = y[:, 13]
        Xe_135 = y[:, 14]

        # Derived variables
        T_in = np.full(n, p.T_in0)

        # Mass flows (constant at steady state, perturbed by attacks)
        mdot_steam_arr = np.full(n, p.mdot_steam0)
        mdot_fw_arr = np.full(n, p.mdot_fw0)
        mdot_m_arr = np.full(n, p.mdot_m0)

        # T_out from energy balance: P_th = mdot_M * cp * (T_out - T_in)
        T_out = T_in + P_th / (mdot_m_arr * p.cp_m)

        # SG saturation temperature from steam tables approximation
        # At P_sg=6.5MPa: T_sat ≈ 554 K (281°C)
        # Using Antoine-like fit for 5-8 MPa range: T = a + b*log(P[MPa])
        P_sg_mpa = np.clip(P_sg / 1e6, 5.0, 8.0)
        T_sat = 530.0 + 29.5 * np.log(P_sg_mpa / 5.0 + 0.01)
        T_sat = np.clip(T_sat, 540.0, 570.0)

        # SG water level (proportional to mass)
        L_sg = 10.0 + (m_sg - p.M_sg) / (p.M_sg * 0.05)  # 5% mass change = 1m level change

        # Electrical power
        P_elec = P_th * p.eta_turb

        # Primary pressure — dynamic from pressurizer model
        # P_sat(T) = 1e6 * exp((T - 422) / 72) for 5-16 MPa range
        P_rcp = 1e6 * np.exp((T_l - 416.0) / 73.8)

        # PZR water level [m] (0=empty, V_pzr/A_pzr=full)
        rho_l_nom = 740.0  # liquid density at PZR conditions [kg/m³]
        L_pzr = M_l / (rho_l_nom * p.A_pzr)

        # Control rod position
        if rod_motion_func:
            rod_pos = np.array([rod_motion_func(t) for t in sol.t])
        else:
            rod_pos = np.full(n, p.rod_pos0)

        # ============================================================
        # Phase 3: Virtual Spatial Sensors + Equipment Algebraics
        # Derived from existing lumped solution using physical profiles.
        # No ODE changes — these are post-integration computed columns.
        # ============================================================

        # --- Axial Core Discretization (3 nodes) ---
        # Cosine-shaped axial power profile: P(z) / P_avg = w(z)
        # w_bottom=0.75, w_mid=1.5 (F_z), w_top=0.75 → average=1.0
        F_z = 1.5  # axial peaking factor
        w_bottom = 0.75
        w_mid = F_z   # 1.5
        w_top = 0.75

        # Fuel temperature: T_f(z) - T_m(z) proportional to local power
        dT_fm_avg = T_f - T_m
        T_f_bottom = T_m + w_bottom * dT_fm_avg
        T_f_mid = T_m + w_mid * dT_fm_avg
        T_f_top = T_m + w_top * dT_fm_avg

        # Coolant temperature rises through core (bottom → top)
        # Core inlet/outlet mixing: T_m_bottom ≈ T_in + small mixing
        delta_mix_in = np.full(n, 2.0)   # 2K mixing at inlet
        delta_mix_out = np.full(n, 2.0)  # 2K mixing at outlet
        T_m_bottom = T_in + delta_mix_in
        T_m_top = T_out - delta_mix_out
        T_m_mid = T_m_bottom + 0.5 * (T_m_top - T_m_bottom)

        # --- Primary Loop Spatial Variables ---
        T_hot_leg = T_out.copy()
        T_cold_leg = T_in.copy()

        # Hydraulic resistances [Pa / (kg/s)^2] — calibrated so
        # total loop ΔP ≈ pump head at nominal flow (~1 MPa)
        R_core = 1.0e-6
        R_hot_leg = 0.3e-6
        R_sg_primary = 1.2e-6

        mdot2 = mdot_m_arr ** 2

        # Pump quadratic Q-H curve: ΔP = H_0 - k * mdot²
        H_0 = 1.5e6     # shutoff head [Pa] (~1.5 MPa)
        k_pump = 1.5e-9  # pump curve coefficient [Pa/(kg/s)²]
        pump_head = H_0 - k_pump * mdot2

        # Pressure cascade: pump suction = base system pressure,
        # pump discharge = suction + pump head, then drops through loop
        P_pump_suction = P_rcp - 1.5e6
        P_pump_discharge = P_pump_suction + pump_head
        P_core_inlet = P_pump_discharge - 0.05e6  # small pipe loss
        P_core_outlet = P_core_inlet - R_core * mdot2
        P_sg_inlet = P_core_outlet - R_hot_leg * mdot2
        # P_pump_suction should be P_sg_inlet - R_sg_primary * mdot²
        # but we already set it above. The residual engine checks consistency.

        # Turbine valve Cv: mdot_steam = Cv * sqrt(P_sg / rho)
        rho_steam = 35.0  # steam density at 6.5 MPa, 281°C [kg/m³]
        Cv_valve = mdot_steam_arr / np.sqrt(np.clip(P_sg / rho_steam, 1e3, 1e9))

        # SG apparent U: Q_sg / (T_m - T_sg_ref)
        U_sg_apparent = mdot_steam_arr * p.h_fg / np.clip(T_m - p.T_sg_ref, 1.0, 200.0)

        # Build DataFrame — existing variables
        df['P_th'] = P_th
        df['T_f'] = T_f
        df['T_m'] = T_m
        df['T_in'] = T_in
        df['T_out'] = T_out
        df['T_sat'] = T_sat
        df['P_rcp'] = P_rcp
        df['T_l'] = T_l
        df['M_l'] = M_l
        df['L_pzr'] = L_pzr
        df['I_135'] = I_135
        df['Xe_135'] = Xe_135
        df['P_sg'] = P_sg
        df['mdot_M'] = mdot_m_arr
        df['mdot_steam'] = mdot_steam_arr
        df['mdot_fw'] = mdot_fw_arr
        df['L_sg'] = L_sg
        df['P_elec'] = P_elec
        df['rod_pos'] = rod_pos

        # Phase 3: Spatial sensors
        df['T_f_bottom'] = T_f_bottom
        df['T_f_mid'] = T_f_mid
        df['T_f_top'] = T_f_top
        df['T_m_bottom'] = T_m_bottom
        df['T_m_mid'] = T_m_mid
        df['T_m_top'] = T_m_top
        df['T_hot_leg'] = T_hot_leg
        df['T_cold_leg'] = T_cold_leg
        df['P_core_inlet'] = P_core_inlet
        df['P_core_outlet'] = P_core_outlet
        df['P_sg_inlet'] = P_sg_inlet
        df['P_pump_suction'] = P_pump_suction
        df['P_pump_discharge'] = P_pump_discharge

        # Phase 3: Equipment algebraics
        df['pump_head'] = pump_head
        df['Cv_valve'] = Cv_valve
        df['U_sg_apparent'] = U_sg_apparent

        # Add control inputs
        df['rho_ext'] = np.array([rho_ext_func(t) if rho_ext_func else 0.0
                                   for t in sol.t])

        return df

    def save_csv(self, df: pd.DataFrame, filepath: str):
        """Save simulation output to CSV."""
        df.to_csv(filepath, index=False, float_format='%.6f')
        print(f"Saved {len(df)} timesteps to {filepath}")

    def save_hdf5(self, df: pd.DataFrame, filepath: str):
        """Save simulation output to HDF5."""
        df.to_hdf(filepath, key='pwr_sim', mode='w', complevel=5)
        print(f"Saved {len(df)} timesteps to {filepath}")


def recompute_spatial_columns(df: pd.DataFrame,
                               skip_cols: set = None) -> pd.DataFrame:
    """Recompute derived spatial and equipment columns from base sensor values.

    Call this after attack injection to ensure spatial/equipment columns
    are consistent with (possibly modified) sensor data.

    Args:
        df: DataFrame with at minimum: P_th, T_f, T_m, T_in, T_out,
            mdot_M, mdot_steam, P_rcp, P_sg
        skip_cols: Set of column names to NOT recompute (directly attacked sensors)

    Returns:
        DataFrame with all spatial/equipment columns recomputed
    """
    result = df.copy()
    skip = skip_cols or set()
    p = PWRParams()

    # Axial core discretization
    F_z = 1.5
    w_bottom = 0.75
    w_mid = F_z
    w_top = 0.75

    dT_fm_avg = result['T_f'] - result['T_m']
    if 'T_f_bottom' not in skip:
        result['T_f_bottom'] = result['T_m'] + w_bottom * dT_fm_avg
    if 'T_f_mid' not in skip:
        result['T_f_mid'] = result['T_m'] + w_mid * dT_fm_avg
    if 'T_f_top' not in skip:
        result['T_f_top'] = result['T_m'] + w_top * dT_fm_avg

    if 'T_m_bottom' not in skip:
        result['T_m_bottom'] = result['T_in'] + 2.0
    if 'T_m_top' not in skip:
        result['T_m_top'] = result['T_out'] - 2.0
    if 'T_m_mid' not in skip:
        result['T_m_mid'] = result['T_m_bottom'] + 0.5 * (result['T_m_top'] - result['T_m_bottom'])

    # Loop spatial variables
    if 'T_hot_leg' not in skip:
        result['T_hot_leg'] = result['T_out']
    if 'T_cold_leg' not in skip:
        result['T_cold_leg'] = result['T_in']

    R_core = 1.0e-6
    R_hot_leg = 0.3e-6
    R_sg_primary = 1.2e-6
    mdot2 = result['mdot_M'] ** 2

    # Pump head from Q-H curve
    H_0 = 1.5e6
    k_pump = 1.5e-9
    pump_head_calc = H_0 - k_pump * mdot2

    # Pressure cascade: build from reference (P_rcp = pressurizer, ~hot leg)
    # Pump suction at cold leg, then + pump_head = discharge, then drop through loop
    if 'P_pump_suction' not in skip:
        result['P_pump_suction'] = result['P_rcp'] - 1.5e6  # ~14 MPa
    if 'P_pump_discharge' not in skip:
        result['P_pump_discharge'] = result['P_pump_suction'] + pump_head_calc
    if 'P_core_inlet' not in skip:
        result['P_core_inlet'] = result['P_pump_discharge'] - 0.05e6
    if 'P_core_outlet' not in skip:
        result['P_core_outlet'] = result['P_core_inlet'] - R_core * mdot2
    if 'P_sg_inlet' not in skip:
        result['P_sg_inlet'] = result['P_core_outlet'] - R_hot_leg * mdot2

    # PZR level from liquid mass (if M_l was not directly attacked)
    if 'L_pzr' not in skip and 'M_l' in result.columns:
        rho_l_nom = 740.0
        result['L_pzr'] = result['M_l'] / (rho_l_nom * p.A_pzr)

    # Dynamic P_rcp from T_l (if P_rcp was not directly attacked)
    if 'P_rcp' not in skip and 'T_l' in result.columns:
        result['P_rcp'] = 1e6 * np.exp((result['T_l'] - 416.0) / 73.8)

    # Equipment algebraics
    if 'pump_head' not in skip:
        result['pump_head'] = pump_head_calc

    rho_steam = 35.0
    if 'Cv_valve' not in skip:
        delta_p = np.clip(result['P_sg'] / rho_steam, 1e3, 1e9)
        result['Cv_valve'] = result['mdot_steam'] / np.sqrt(delta_p)

    if 'U_sg_apparent' not in skip:
        dT_sg = np.clip(result['T_m'] - p.T_sg_ref, 1.0, 200.0)
        result['U_sg_apparent'] = result['mdot_steam'] * p.h_fg / dT_sg

    return result


# ============================================================
# Example Usage
# ============================================================

if __name__ == "__main__":
    solver = PWRSolver()

    # Run steady-state simulation
    print("Running PWR steady-state simulation...")
    df = solver.simulate(t_span=(0, 20), dt=0.01)
    print(f"Output: {len(df)} timesteps, {len(df.columns)} variables")
    print(f"Variables: {list(df.columns)}")

    # Print steady-state values
    print(f"\nSteady-state snapshot (t=19.9s):")
    for col in ['P_th', 'T_f', 'T_m', 'T_in', 'T_out', 'P_sg', 'mdot_steam', 'P_elec']:
        val = df[col].iloc[-1]
        print(f"  {col:>15s}: {val:.3e}" if abs(val) > 1000 else f"  {col:>15s}: {val:.2f}")

    # Save output
    solver.save_csv(df, "/mnt/d/workspace/picasso/tests/pwr_steady_state.csv")
    print("Done.")
