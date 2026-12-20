"""SG U-Tube Counter-Flow Heat Exchanger PDE Solver for PINN Training Data.

Solves along the U-tube path x ∈ [0, L_tube=20m]:
  mdot_p * cp_p * dT_p/dx = -U(x) * pi * D_i * (T_p(x) - T_s(x))

where U(x) depends on the secondary-side regime:
  - Boiling (bulk of tube):    T_s = T_sat, h_s ≈ 15 kW/m²K
  - Economizer (near outlet):  T_s rises from T_fw to T_sat, h_s ≈ 5 kW/m²K

Self-consistent solution: iteratively finds x_sat (transition to saturation),
then solves the primary temperature profile.

Used to generate fine-grid T_p(x,t) training data for SGUtubePINN.
"""

import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import dataclass
from typing import Callable, Optional, Dict


@dataclass
class SGParams:
    """SG design parameters calibrated to achieve T_p drop ≈ 28K.

    The overall heat transfer coefficients are calibrated to match the
    lumped simulator: Q_sg = 2.72 GW, T_hot_leg=591K, T_cold_leg=563K.
    Per-tube values assume N_tubes equivalent tubes carry the total flow.
    """
    L_tube: float = 20.0
    D_i: float = 0.017
    D_o: float = 0.019
    N_tubes: int = 10000           # effective number (calibrated, not physical)
    k_wall: float = 15.0
    h_p: float = 50000.0           # primary Dittus-Boelter [W/(m²·K)]
    h_s_boiling: float = 60000.0   # secondary nucleate boiling [W/(m²·K)]
    h_s_single: float = 8000.0     # secondary subcooled [W/(m²·K)]
    T_fw: float = 500.0
    cp_p: float = 5400.0
    cp_fw: float = 4200.0
    h_fg: float = 1.5e6
    fouling_factor: float = 1.0    # 1.0 = clean, < 1.0 reduces U proportionally


class SGUtubeSolver:
    """Solve counter-flow SG U-tube heat transfer on fine spatial grid.

    Uses the Method of Lines on a single equivalent tube representing
    all N_tubes in parallel. Self-consistent determination of the
    economizer/boiling transition point x_sat.
    """

    def __init__(self,
                 n_nodes: int = 100,
                 params: Optional[SGParams] = None):
        self.n_nodes = n_nodes
        self.p = params or SGParams()

        self.dx = self.p.L_tube / (n_nodes - 1)
        self.x = np.linspace(0, self.p.L_tube, n_nodes)

        # Per-tube primary flow
        self.mdot_tube = 18000.0 / self.p.N_tubes

        # Derived U values (clean tube)
        self._compute_baseline_U()

    def _compute_baseline_U(self):
        """Compute overall HTC for boiling and economizer regions.

        U = [1/h_p + D_i/(2*k_w)*ln(D_o/D_i) + D_i/(D_o*h_s)]^(-1)
        """
        r_wall = (self.p.D_i / (2 * self.p.k_wall) *
                  np.log(self.p.D_o / self.p.D_i))
        r_ratio = self.p.D_i / self.p.D_o

        def U_for_hs(hs):
            return 1.0 / (1.0 / self.p.h_p + r_wall + r_ratio / hs)

        self._U_boiling = U_for_hs(self.p.h_s_boiling)
        self._U_single = U_for_hs(self.p.h_s_single)

    def _U_at(self, x: float) -> float:
        """Local overall HTC including fouling factor."""
        # Check if x is in economizer region (computed during solve)
        base = self._U_boiling
        if hasattr(self, '_x_sat_current'):
            if x >= self._x_sat_current:
                base = self._U_single
        return base * self.p.fouling_factor

    def _T_s_at(self, x: float, T_sat: float) -> float:
        """Secondary-side temperature at position x."""
        if not hasattr(self, '_x_sat_current'):
            return T_sat
        if x < self._x_sat_current:
            return T_sat
        # Economizer: linear rise from T_fw (at x=L_tube) to T_sat (at x=x_sat)
        frac = (x - self._x_sat_current) / max(self.p.L_tube - self._x_sat_current, 0.01)
        return T_sat - frac * (T_sat - self.p.T_fw)

    def solve_steady(self, T_p_in: float, T_sat: float,
                     mdot_steam: float = 1850.0) -> Dict[str, np.ndarray]:
        """Solve steady-state T_p(x) profile with self-consistent x_sat.

        Args:
            T_p_in: primary inlet temperature [K] (≈ T_hot_leg)
            T_sat: saturation temperature at P_sg [K] (≈ 554 K)
            mdot_steam: steam mass flow [kg/s]

        Returns:
            dict with x, T_p, T_s, x_sat, U_x arrays
        """
        # Find x_sat: point where feedwater reaches saturation
        # Heat needed to bring feedwater to saturation:
        # Q_econ = mdot_fw * cp_fw * (T_sat - T_fw) per tube
        mdot_fw = mdot_steam / self.p.N_tubes
        Q_econ = mdot_fw * self.p.cp_fw * (T_sat - self.p.T_fw)

        # In boiling region: Q = U_boiling * pi * D_i * (T_p - T_sat) * dx
        # In economizer: Q = U_single * pi * D_i * (T_p - T_s(x)) * dx
        # Primary cools along the tube: dT_p/dx = -U*pi*D_i*(T_p - T_s) / (mdot*cp)

        # Iterate to find x_sat
        perimeter = np.pi * self.p.D_i
        mdot_cp = self.mdot_tube * self.p.cp_p

        x_sat = self.p.L_tube * 0.85  # initial guess: 85% boiling

        for iteration in range(20):
            self._x_sat_current = x_sat

            # Solve primary T_p(x) by integrating from x=0
            T_p = np.zeros(self.n_nodes)
            T_p[0] = T_p_in

            for i in range(1, self.n_nodes):
                x_i = self.x[i - 1]
                T_p_i = T_p[i - 1]
                T_s_i = self._T_s_at(x_i, T_sat)
                U_i = self._U_at(x_i)
                dT = -(U_i * perimeter * (T_p_i - T_s_i) / mdot_cp) * self.dx
                T_p[i] = T_p_i + dT

            # Verify heat transferred in economizer
            Q_econ_actual = 0.0
            for i in range(1, self.n_nodes):
                if self.x[i] >= x_sat:
                    T_p_i = T_p[i]
                    T_s_i = self._T_s_at(self.x[i], T_sat)
                    U_i = self._U_at(self.x[i])
                    Q_econ_actual += (U_i * perimeter *
                                      (T_p_i - T_s_i) * self.dx)

            Q_econ_actual *= self.p.N_tubes  # scale back to total

            # Adjust x_sat
            if abs(Q_econ_actual - Q_econ) / max(Q_econ, 1.0) < 0.01:
                break

            if Q_econ_actual < Q_econ:
                x_sat -= 0.05 * self.p.L_tube  # need more economizer
            else:
                x_sat += 0.05 * self.p.L_tube  # need more boiling

            x_sat = np.clip(x_sat, 0.6 * self.p.L_tube, 0.98 * self.p.L_tube)

        self._x_sat_current = x_sat

        # T_s(x) profile
        T_s = np.array([self._T_s_at(xi, T_sat) for xi in self.x])
        U_x = np.array([self._U_at(xi) for xi in self.x])

        return {
            'x': self.x.copy(),
            'T_p': T_p,
            'T_s': T_s,
            'x_sat': x_sat,
            'U_x': U_x,
        }

    def solve(self,
              t_span: tuple = (0, 60),
              dt_eval: float = 0.5,
              T_p_in_func: Optional[Callable[[float], float]] = None,
              T_sat_func: Optional[Callable[[float], float]] = None,
              mdot_steam_func: Optional[Callable[[float], float]] = None
              ) -> Dict[str, np.ndarray]:
        """Time-dependent solve: quasi-steady snapshots at each time step.

        The SG thermal time constant is ~5-10s. We use quasi-steady
        approximation: at each time step, solve the steady profile with
        the current boundary conditions.

        Args:
            t_span: time range to solve over
            dt_eval: time step for output
            T_p_in_func: T_p(0,t) = T_hot_leg(t)
            T_sat_func: T_sat(t) from P_sg(t)
            mdot_steam_func: steam flow rate(t)

        Returns:
            dict with 't', 'x', 'T_p', 'T_s', 'x_sat', 'U_x' arrays
        """
        T_p_in_fn = T_p_in_func or (lambda t: 591.0)
        T_sat_fn = T_sat_func or (lambda t: 554.0)
        mdot_fn = mdot_steam_func or (lambda t: 1850.0)

        t_eval = np.arange(t_span[0], t_span[1] + dt_eval, dt_eval)
        if t_eval[-1] > t_span[1]:
            t_eval = t_eval[:-1]

        n_t = len(t_eval)
        T_p = np.zeros((n_t, self.n_nodes))
        T_s = np.zeros((n_t, self.n_nodes))
        U_x = np.zeros((n_t, self.n_nodes))
        x_sat_arr = np.zeros(n_t)

        for ti, t_val in enumerate(t_eval):
            result = self.solve_steady(
                T_p_in=T_p_in_fn(t_val),
                T_sat=T_sat_fn(t_val),
                mdot_steam=mdot_fn(t_val),
            )
            T_p[ti, :] = result['T_p']
            T_s[ti, :] = result['T_s']
            U_x[ti, :] = result['U_x']
            x_sat_arr[ti] = result['x_sat']

        return {
            't': t_eval,
            'x': self.x.copy(),
            'T_p': T_p,      # shape (n_t, n_nodes)
            'T_s': T_s,      # shape (n_t, n_nodes)
            'U_x': U_x,      # shape (n_t, n_nodes)
            'x_sat': x_sat_arr,
        }

    def generate_from_simulator(self, pwr_df,
                                n_nodes: Optional[int] = None
                                ) -> Dict[str, np.ndarray]:
        """Generate fine-grid T_p(x,t) from lumped simulator output.

        Takes simulator DataFrame (15 ODE variables) and extracts boundary
        conditions to drive the SG U-tube solver.

        Args:
            pwr_df: DataFrame from PWRSolver.simulate()
            n_nodes: override number of spatial nodes

        Returns:
            dict with 'x', 't', 'T_p', 'T_s', 'U_x', 'x_sat' arrays
        """
        if n_nodes is not None and n_nodes != self.n_nodes:
            self.n_nodes = n_nodes
            self.dx = self.p.L_tube / (n_nodes - 1)
            self.x = np.linspace(0, self.p.L_tube, n_nodes)

        times = pwr_df['time'].values

        # Approximate hot_leg and cold_leg from available columns
        T_hot_leg = pwr_df.get('T_hot_leg', pwr_df.get('T_out'))
        T_cold_leg = pwr_df.get('T_cold_leg', pwr_df.get('T_in'))

        if T_hot_leg is None or T_cold_leg is None:
            raise ValueError("Simulator output missing T_hot_leg/T_cold_leg "
                             "or T_out/T_in columns")

        # T_sat from P_sg
        if 'T_sat' in pwr_df.columns:
            T_sat_arr = pwr_df['T_sat'].values
        elif 'P_sg' in pwr_df.columns:
            P_sg_mpa = np.clip(pwr_df['P_sg'].values / 1e6, 5.0, 8.0)
            T_sat_arr = 530.0 + 29.5 * np.log(P_sg_mpa / 5.0 + 0.01)
            T_sat_arr = np.clip(T_sat_arr, 540.0, 570.0)
        else:
            T_sat_arr = np.full(len(times), 554.0)

        mdot_steam = (pwr_df['mdot_steam'].values
                      if 'mdot_steam' in pwr_df.columns
                      else np.full(len(times), 1850.0))

        n_t = len(times)
        T_p = np.zeros((n_t, self.n_nodes))
        T_s = np.zeros((n_t, self.n_nodes))
        U_x = np.zeros((n_t, self.n_nodes))
        x_sat_arr = np.zeros(n_t)

        for ti in range(n_t):
            result = self.solve_steady(
                T_p_in=float(T_hot_leg.values[ti]),
                T_sat=float(T_sat_arr[ti]),
                mdot_steam=float(mdot_steam[ti]),
            )
            T_p[ti, :] = result['T_p']
            T_s[ti, :] = result['T_s']
            U_x[ti, :] = result['U_x']
            x_sat_arr[ti] = result['x_sat']

        return {
            'x': self.x.copy(),
            't': times,
            'T_p': T_p,       # shape (n_t, n_nodes)
            'T_s': T_s,       # shape (n_t, n_nodes)
            'U_x': U_x,       # shape (n_t, n_nodes)
            'x_sat': x_sat_arr,
        }


# ============================================================
# Smoke test
# ============================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')

    print("=" * 60)
    print("SG U-Tube Solver — Smoke Test")
    print("=" * 60)

    # Test 1: Basic steady-state solve
    solver = SGUtubeSolver(n_nodes=100)
    result = solver.solve_steady(T_p_in=591.0, T_sat=554.0)

    print(f"\nSteady-state solve:")
    print(f"  T_p(0)   = {result['T_p'][0]:.1f} K")
    print(f"  T_p(L/2) = {result['T_p'][49]:.1f} K")
    print(f"  T_p(L)   = {result['T_p'][-1]:.1f} K")
    print(f"  x_sat    = {result['x_sat']:.2f} m ({100*result['x_sat']/20:.0f}% of tube)")
    delta_T = result['T_p'][0] - result['T_p'][-1]
    print(f"  ΔT       = {delta_T:.1f} K (expected ~28 K)")

    # Test 2: Fouling scenario
    solver_fouled = SGUtubeSolver(n_nodes=100,
                                   params=SGParams(fouling_factor=0.5))
    result_f = solver_fouled.solve_steady(T_p_in=591.0, T_sat=554.0)
    delta_T_f = result_f['T_p'][0] - result_f['T_p'][-1]
    print(f"\nFouled (50%):")
    print(f"  ΔT       = {delta_T_f:.1f} K (should be less cooling)")

    # Test 3: generate_from_simulator
    from pwr_sim import PWRSolver
    pwr = PWRSolver()
    df = pwr.simulate(t_span=(0, 10), dt=0.5)
    gen = solver.generate_from_simulator(df, n_nodes=50)
    print(f"\ngenerate_from_simulator:")
    print(f"  T_p shape: {gen['T_p'].shape}")
    print(f"  x range:   [{gen['x'][0]:.1f}, {gen['x'][-1]:.1f}]")
    print(f"  t range:   [{gen['t'][0]:.1f}, {gen['t'][-1]:.1f}]")
    print(f"  x_sat mean: {gen['x_sat'].mean():.2f} m")

    print(f"\n{'=' * 60}")
    print("Smoke test complete.")
