"""1D MOL Convection PDE Solver for PINN Training Data.

Solves: rho*cp * dT/dt + mdot*cp * dT/dz = U * (T_f(z,t) - T(z,t))
on a fine spatial grid using Method of Lines with upwind FD.
"""

import numpy as np
from scipy.integrate import solve_ivp
from typing import Callable, Optional


class ConvectionPDESolver:
    """Solve 1D convection PDE with fuel rod heat source on fine grid."""

    def __init__(self,
                 n_nodes: int = 80,
                 H: float = 4.0,
                 rho: float = 740.0,
                 cp: float = 5400.0,
                 mdot: float = 15000.0,
                 A_flow: float = 1.5,
                 U: float = 50000.0):
        self.n_nodes = n_nodes
        self.H = H
        self.rho = rho
        self.cp = cp
        self.mdot = mdot
        self.A_flow = A_flow
        self.U = U
        self.dz = H / (n_nodes - 1)
        self.z = np.linspace(0, H, n_nodes)
        self.v = mdot / (rho * A_flow)

    def _spatial_derivative(self, T, T_in, T_f):
        dTdz = np.zeros_like(T)
        for i in range(1, self.n_nodes):
            dTdz[i] = (T[i] - T[i - 1]) / self.dz
        dTdz[0] = (T[0] - T_in) / (self.dz / 2)
        return dTdz

    def _rhs(self, t, T, T_in_func, T_f_func):
        T_in = T_in_func(t)
        T_f = T_f_func(t)
        dTdz = self._spatial_derivative(T, T_in, T_f)
        dTdt = -self.v * dTdz + (self.U / (self.rho * self.cp)) * (T_f - T)
        return dTdt

    def solve(self,
              t_span: tuple = (0.0, 60.0),
              dt_eval: float = 0.1,
              T_in_func: Optional[Callable] = None,
              T_f_func: Optional[Callable] = None,
              T_init_func: Optional[Callable] = None) -> dict:
        if T_in_func is None:
            T_in_func = lambda t: 563.0
        if T_f_func is None:
            T_f_avg = 900.0
            T_f_func = lambda t: T_f_avg * (1.0 + np.cos(np.pi * (self.z / self.H - 0.5)))

        test_val = T_f_func(t_span[0])
        if np.isscalar(test_val):
            T_f_scalar = T_f_func
            T_f_func = lambda t: T_f_scalar(t) * (1.0 + np.cos(np.pi * (self.z / self.H - 0.5)))

        if T_init_func is None:
            T_in0 = T_in_func(t_span[0])
            T_out0 = T_in0 + 35.0
            T_init = np.linspace(T_in0, T_out0, self.n_nodes)
        else:
            T_init = T_init_func(self.z)

        t_eval = np.arange(t_span[0], t_span[1] + dt_eval * 0.5, dt_eval)

        sol = solve_ivp(
            fun=lambda t, T: self._rhs(t, T, T_in_func, T_f_func),
            t_span=t_span, y0=T_init, t_eval=t_eval,
            method='RK45', rtol=1e-6, atol=1e-8,
        )

        return {'t': sol.t, 'z': self.z, 'T': sol.y.T}

    def generate_from_simulator(self, pwr_df, n_nodes=80):
        self.n_nodes = n_nodes
        self.dz = self.H / (n_nodes - 1)
        self.z = np.linspace(0, self.H, n_nodes)

        times = pwr_df['time'].values
        T_in_vals = pwr_df['T_in'].values
        T_f_vals = pwr_df['T_f'].values
        T_f_mid = pwr_df.get('T_f_mid', pwr_df['T_f']).values
        T_out_vals = pwr_df['T_out'].values

        z_coarse = np.array([0.0, self.H / 2, self.H])
        T_fine = np.zeros((len(times), n_nodes))
        for i in range(len(times)):
            T_vals = np.array([T_in_vals[i], T_f_mid[i], T_out_vals[i]])
            T_fine[i] = np.interp(self.z, z_coarse, T_vals)

        T_f_z = np.zeros((len(times), n_nodes))
        for i in range(len(times)):
            T_f_z[i] = T_f_vals[i] * (1.0 + np.cos(np.pi * (self.z / self.H - 0.5)))

        return {'t': times, 'z': self.z, 'T': T_fine, 'T_f': T_f_z}
