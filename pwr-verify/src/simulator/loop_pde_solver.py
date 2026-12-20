"""Full-Loop 1D MOL Convection PDE Solver for PINN Training Data.

Solves along the primary loop arc-length s ∈ [0, L_total=37m]:
  rho*cp * dT/dt + mdot*cp/A * dT/ds = Q_section(s, T, t)

where Q_section depends on the loop segment:
  - Core (0-4m):         Q = U_core * (T_f(t) - T)
  - Hot leg (4-10m):     Q = 0 (adiabatic transport)
  - SG primary (10-20m): Q = -U_sg * (T - T_sg_ref(t))
  - Crossover (20-25m):  Q = 0
  - Pump (25-27m):       Q = 0 (small ΔT from ΔP handled separately)
  - Cold leg (27-33m):   Q = 0
  - Core inlet (33-37m): Q = 0 (connects to core inlet, periodic BC)

Method of Lines with upwind finite difference on fine spatial grid (~200 nodes).
Used to generate fine-grid T(s,t) training data for LoopCoolantPINN.
"""

import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import dataclass, field
from typing import Callable, Optional, List


@dataclass
class LoopSection:
    """A section of the primary loop with its own heat source behavior."""
    name: str
    s_start: float
    s_end: float
    heat_type: str = 'none'  # 'core_heating', 'sg_cooling', 'adiabatic', 'none'


class LoopPDESolver:
    """Solve 1D convection PDE along full primary loop on fine spatial grid."""

    def __init__(self,
                 n_nodes: int = 200,
                 L_total: float = 37.0,
                 rho: float = 740.0,
                 cp: float = 5400.0,
                 mdot: float = 18000.0,
                 A_flow: float = 0.8,
                 U_core: float = 50000.0,
                 U_sg: float = 50000.0,
                 sections: Optional[List[LoopSection]] = None):
        self.n_nodes = n_nodes
        self.L_total = L_total
        self.rho = rho
        self.cp = cp
        self.mdot = mdot
        self.A_flow = A_flow
        self.U_core = U_core
        self.U_sg = U_sg

        self.ds = L_total / (n_nodes - 1)
        self.s = np.linspace(0, L_total, n_nodes)
        self.v = mdot / (rho * A_flow)

        # Default loop sections (37m PWR primary loop)
        self.sections = sections or [
            LoopSection('core',          0.0,  4.0,   'core_heating'),
            LoopSection('hot_leg',       4.0,  10.0,  'adiabatic'),
            LoopSection('sg_primary',    10.0, 20.0,  'sg_cooling'),
            LoopSection('crossover',     20.0, 25.0,  'adiabatic'),
            LoopSection('pump',          25.0, 27.0,  'adiabatic'),
            LoopSection('cold_leg',      27.0, 33.0,  'adiabatic'),
            LoopSection('core_inlet',    33.0, 37.0,  'adiabatic'),
        ]

        self._section_ids = self._compute_section_ids()

    @property
    def n_sections(self) -> int:
        return len(self.sections)

    def _compute_section_ids(self) -> np.ndarray:
        section_ids = np.zeros(self.n_nodes, dtype=int)
        for idx, sec in enumerate(self.sections):
            mask = (self.s >= sec.s_start) & (self.s < sec.s_end)
            section_ids[mask] = idx
        section_ids[-1] = len(self.sections) - 1
        return section_ids

    def get_section_id(self, s_val: float) -> int:
        for idx, sec in enumerate(self.sections):
            if sec.s_start <= s_val < sec.s_end:
                return idx
        return len(self.sections) - 1

    def _spatial_derivative(self, T: np.ndarray, T_in: float) -> np.ndarray:
        """Upwind finite difference: dT/ds along arc length."""
        dTds = np.zeros_like(T)
        for i in range(1, self.n_nodes):
            dTds[i] = (T[i] - T[i - 1]) / self.ds
        dTds[0] = (T[0] - T_in) / (self.ds / 2)
        return dTds

    def _heat_source(self, s_vals: np.ndarray, T: np.ndarray,
                     T_f: float, T_sg_ref: float) -> np.ndarray:
        """Compute section-dependent volumetric heat source [W/m³]."""
        Q = np.zeros(len(s_vals))
        for idx, sec in enumerate(self.sections):
            mask = self._section_ids == idx
            if sec.heat_type == 'core_heating':
                Q[mask] = self.U_core * (T_f - T[mask])
            elif sec.heat_type == 'sg_cooling':
                Q[mask] = -self.U_sg * (T[mask] - T_sg_ref)
        return Q

    def _rhs(self, t: float, T: np.ndarray,
             T_in_func: Callable, T_f_func: Callable,
             T_sg_func: Callable) -> np.ndarray:
        """RHS for solve_ivp: dT/dt at each spatial node."""
        T_in = T_in_func(t)
        T_f = T_f_func(t)
        T_sg_ref = T_sg_func(t)

        dTds = self._spatial_derivative(T, T_in)
        Q = self._heat_source(self.s, T, T_f, T_sg_ref)

        dTdt = -self.v * dTds + Q / (self.rho * self.cp)
        return dTdt

    def solve(self,
              t_span: tuple = (0.0, 60.0),
              dt_eval: float = 0.1,
              T_in_func: Optional[Callable] = None,
              T_f_func: Optional[Callable] = None,
              T_sg_func: Optional[Callable] = None,
              T_init_slope: float = 28.0) -> dict:
        """Solve full-loop convection PDE.

        Args:
            t_span: (t_start, t_end) in seconds.
            dt_eval: output time step.
            T_in_func: callable t -> T_in [K] (core inlet / cold leg temperature).
            T_f_func: callable t -> T_f [K] (fuel average temperature).
            T_sg_func: callable t -> T_sg_ref [K] (SG saturation temperature).
            T_init_slope: initial Tout-Tin temperature rise across core.

        Returns:
            dict with keys 't' (1D), 's' (1D), 'T' (2D: [n_t, n_nodes]).
        """
        if T_in_func is None:
            T_in_func = lambda t: 563.0
        if T_f_func is None:
            T_f_func = lambda t: 900.0
        if T_sg_func is None:
            T_sg_func = lambda t: 554.0

        T_in0 = T_in_func(t_span[0])

        # Build initial temperature profile along the loop
        T_init = np.zeros(self.n_nodes)
        for i in range(self.n_nodes):
            sid = self._section_ids[i]
            sec = self.sections[sid]
            if sec.heat_type == 'core_heating':
                frac = (self.s[i] - sec.s_start) / max(sec.s_end - sec.s_start, 0.01)
                T_init[i] = T_in0 + frac * T_init_slope
            elif sid == 2:  # SG primary side
                frac = (self.s[i] - sec.s_start) / max(sec.s_end - sec.s_start, 0.01)
                T_init[i] = T_in0 + T_init_slope - frac * T_init_slope
            else:
                # Find the closest upstream core outlet temperature
                T_out = T_in0 + T_init_slope
                if sid >= 3 and sid <= 6:  # downstream of core
                    T_init[i] = T_in0 + T_init_slope
                elif sid == 0:  # core
                    pass  # handled above
                else:
                    T_init[i] = T_in0

        # Refine initial profile: find last core node, set downstream temps
        core_mask = self._section_ids == 0
        if np.any(core_mask):
            T_core_out = T_in0 + T_init_slope
            sg_mask = self._section_ids == 2
            if np.any(sg_mask):
                sg_nodes = np.where(sg_mask)[0]
                for j, i in enumerate(sg_nodes):
                    frac = j / max(len(sg_nodes) - 1, 1)
                    T_init[i] = T_core_out - frac * T_init_slope
            for sid in [1, 3, 4, 5, 6]:
                mask = self._section_ids == sid
                if np.any(mask):
                    T_init[mask] = T_in0
            # Hot leg after core
            hl_mask = self._section_ids == 1
            if np.any(hl_mask):
                T_init[hl_mask] = T_core_out

        t_eval = np.arange(t_span[0], t_span[1] + dt_eval * 0.5, dt_eval)

        sol = solve_ivp(
            fun=lambda t, T: self._rhs(t, T, T_in_func, T_f_func, T_sg_func),
            t_span=t_span, y0=T_init, t_eval=t_eval,
            method='RK45', rtol=1e-6, atol=1e-8,
        )

        return {'t': sol.t, 's': self.s, 'T': sol.y.T,
                'section_ids': self._section_ids}

    def generate_from_simulator(self, pwr_df, n_nodes=200):
        """Generate fine-grid T(s,t) from lumped simulator output.

        Interpolates simulator data to the fine spatial grid. The lumped
        simulator provides boundary conditions (T_in, T_out, T_f, T_sg_ref,
        mdot_M) that are used to construct a physically reasonable T(s) profile
        along the full loop for each timestep.

        Args:
            pwr_df: DataFrame from PWRSolver.simulate() with columns:
                    time, T_in, T_out, T_f, T_m, mdot_M, P_sg (optional), T_sat (optional).
            n_nodes: number of spatial nodes for the fine grid.

        Returns:
            dict with keys 't', 's', 'T', 'section_ids'.
        """
        self.n_nodes = n_nodes
        self.ds = self.L_total / (n_nodes - 1)
        self.s = np.linspace(0, self.L_total, n_nodes)
        self._section_ids = self._compute_section_ids()

        times = pwr_df['time'].values
        T_in_vals = pwr_df['T_in'].values
        T_out_vals = pwr_df['T_out'].values
        T_f_vals = pwr_df['T_f'].values
        T_sg_ref = pwr_df.get('T_sat', pwr_df.get('T_sg_ref',
                            np.full_like(times, 554.0))).values
        mdot_vals = pwr_df.get('mdot_M', np.full_like(times, 18000.0)).values

        T_fine = np.zeros((len(times), n_nodes))

        for i in range(len(times)):
            T_in = float(T_in_vals[i])
            T_out = float(T_out_vals[i])
            T_f = float(T_f_vals[i])
            T_sg = float(T_sg_ref[i])
            mdot = float(mdot_vals[i])

            v_i = mdot / (self.rho * self.A_flow)
            dT_core = T_out - T_in

            for sid, sec in enumerate(self.sections):
                mask = self._section_ids == sid
                s_sec = self.s[mask]
                if len(s_sec) == 0:
                    continue

                if sec.heat_type == 'core_heating':
                    frac = (s_sec - sec.s_start) / max(sec.s_end - sec.s_start, 0.01)
                    T_fine[i, mask] = T_in + frac * dT_core
                elif sec.heat_type == 'sg_cooling':
                    frac = (s_sec - sec.s_start) / max(sec.s_end - sec.s_start, 0.01)
                    T_fine[i, mask] = T_out - frac * dT_core
                elif sid >= 1 and sid <= 6:
                    if sid == 1:  # hot leg
                        T_fine[i, mask] = T_out
                    elif sid == 3:  # crossover
                        T_sg_out_val = T_in + dT_core * 0.05
                        T_fine[i, mask] = T_sg_out_val
                    elif sid in (4, 5, 6):  # pump, cold leg, core inlet
                        T_fine[i, mask] = T_in
                else:
                    T_fine[i, mask] = T_in

        return {'t': times, 's': self.s, 'T': T_fine,
                'section_ids': self._section_ids}


# ============================================================
# Smoke test
# ============================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
    from pwr_sim import PWRSolver

    print("=" * 60)
    print("LoopPDESolver — Smoke Test")
    print("=" * 60)

    # Test 1: Basic solve with constant boundary conditions
    print("\n1. Solving with constant BCs...")
    solver = LoopPDESolver(n_nodes=80)
    result = solver.solve(
        t_span=(0, 30),
        dt_eval=0.5,
        T_in_func=lambda t: 563.0,
        T_f_func=lambda t: 900.0,
        T_sg_func=lambda t: 554.0,
        T_init_slope=28.0,
    )
    print(f"   T shape: {result['T'].shape}, t: {len(result['t'])}, s: {len(result['s'])}")
    print(f"   T range: [{result['T'][-1].min():.1f}, {result['T'][-1].max():.1f}] K")
    print(f"   T(0)={result['T'][-1, 0]:.1f}K, T(core_out)≈{result['T'][-1, 20]:.1f}K")

    # Verify temperature structure
    T_final = result['T'][-1]
    core_mask = result['section_ids'] == 0
    sg_mask = result['section_ids'] == 2
    assert T_final[core_mask].max() > T_final[core_mask].min(), "Core should heat up"
    assert T_final[sg_mask].max() > T_final[sg_mask].min(), "SG should have gradient"
    print("   PASS: Temperature profile has expected structure")

    # Test 2: generate_from_simulator
    print("\n2. Generating from simulator...")
    pwr = PWRSolver()
    df = pwr.simulate(t_span=(0, 60), dt=0.1)
    gen_result = solver.generate_from_simulator(df, n_nodes=120)
    print(f"   T shape: {gen_result['T'].shape}, s nodes: {len(gen_result['s'])}")
    T_last = gen_result['T'][-1]
    core_mask = gen_result['section_ids'] == 0
    assert T_last[core_mask].max() > T_last[core_mask].min(), "Core monotonicity"
    print(f"   T range final timestep: [{T_last.min():.1f}, {T_last.max():.1f}] K")
    print("   PASS: generation from simulator successful")

    # Test 3: Heat balance check (T rises in core, drops in SG)
    print("\n3. Heat balance check...")
    core_sorted = np.sort(T_last[core_mask])
    assert core_sorted[-1] - core_sorted[0] > 5.0, f"Core ΔT too small: {core_sorted[-1] - core_sorted[0]:.1f}K"
    sg_temps = T_last[gen_result['section_ids'] == 2]
    assert sg_temps[0] > sg_temps[-1] + 5.0, f"SG not cooling: {sg_temps[0]:.1f}→{sg_temps[-1]:.1f}K"
    print("   PASS: Heat balance verified (core heats, SG cools)")

    print(f"\n{'=' * 60}")
    print("Smoke test complete.")
