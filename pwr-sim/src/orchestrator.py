"""
Orchestrator — Five-stage PINN simulation scheduler.

Coordinates the sequential execution of 5 PINN models with
under-relaxed fixed-point iteration for temperature feedback.

Phase 1 (smoke test): real PyTorch inference with smoke-test models.
Phase 2+: retrained models with full coupling, ONNX export.
"""

import logging
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from state_snapshot import StateSnapshot
from control_mapper import ControlMapper
from pinn_models.inference import (
    PinnInferenceSession,
    grid_1d,
    grid_2d_rz,
    grid_2d_xy,
    expand_time,
    expand_params,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model registry — architecture params matching trained checkpoints
# ---------------------------------------------------------------------------

MODEL_SPECS = {
    "neutronics_3d": {
        "cls": "pinn_models.neutronics.model_3d.Neutronics3DPINN",
        "ckpt": "models/neutronics/best_model.pth",
        "kwargs": {"hidden_dim": 64, "n_layers": 4, "n_frequencies": 6,
                    "n_time_freq": 4, "fourier_sigma": 1.0, "activation": "silu"},
        "input_cols": ["x", "y", "z", "t", "rod", "C_B", "T_F", "T_M"],
        "output_cols": ["phi_fast", "phi_thermal", "C1", "C2", "C3", "C4", "C5", "C6"],
    },
    "heat_conduction": {
        "cls": "pinn_models.heat_conduction.model.HeatConductionPINN",
        "ckpt": "models/heat_conduction/best_model.pth",
        "kwargs": {"hidden_dim": 64, "n_layers": 4, "n_frequencies": 6,
                    "n_time_freq": 4, "fourier_sigma": 1.0, "activation": "silu"},
        "input_cols": ["r", "z", "t", "q_norm", "T_clad_norm"],
        "output_cols": ["T_F"],
    },
    "thermal_hydraulic": {
        "cls": "pinn_models.thermal_hydraulic.model.ThermalHydraulicPINN",
        "ckpt": "models/thermal_hydraulic/best_model.pth",
        "kwargs": {"hidden_dim": 64, "n_layers": 4, "n_frequencies": 6,
                    "n_time_freq": 4, "fourier_sigma": 1.0, "activation": "silu"},
        "input_cols": ["z", "t", "T_in", "m_dot", "q_wall_norm", "F_z"],
        "output_cols": ["T_M"],
    },
    "steam_generator": {
        "cls": "pinn_models.steam_generator.model.SteamGeneratorPINN",
        "ckpt": "models/steam_generator/best_model.pth",
        "kwargs": {"hidden_dim": 64, "n_layers": 4, "n_frequencies": 6,
                    "n_time_freq": 4, "fourier_sigma": 1.0, "activation": "silu"},
        "input_cols": ["z", "t", "T_hot", "T_cold", "m_dot_fw", "T_feed",
                       "m_dot_primary"],
        "output_cols": ["T_SG"],
    },
    "turbine": {
        "cls": "pinn_models.turbine.model.TurbinePINN",
        "ckpt": "models/turbine/best_model.pth",
        "kwargs": {"hidden_dim": 64, "n_layers": 4,
                    "n_time_freq": 4, "activation": "silu"},
        "input_cols": ["t", "P_in", "T_in", "valve_opening", "P_condenser", "m_dot"],
        "output_cols": ["P_elec"],
    },
}


def _import_class(dotted_path: str):
    """Import a class from 'module.path.ClassName' string."""
    parts = dotted_path.rsplit(".", 1)
    mod = __import__(parts[0], fromlist=[parts[1]])
    return getattr(mod, parts[1])


class PinnSession:
    """Thin wrapper around PinnInferenceSession with model metadata."""

    def __init__(self, name: str, spec: dict, device: str = "cpu"):
        self.name = name
        self.spec = spec
        model_cls = _import_class(spec["cls"])
        ckpt_path = spec["ckpt"]
        if not os.path.isabs(ckpt_path):
            ckpt_path = os.path.join(
                os.path.dirname(__file__), "..", ckpt_path)
        self.session = PinnInferenceSession(
            model_cls, ckpt_path, spec["kwargs"], device=device)
        self.input_cols = spec["input_cols"]
        self.output_cols = spec["output_cols"]


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class Orchestrator:
    """Five-stage PINN simulation scheduler with fixed-point iteration."""

    # Spatial grid resolution for field models (smoke test)
    N_R = 8
    N_Z = 16
    N_XYZ = 256

    def __init__(self, config_path: str, device: str = "auto"):
        import yaml
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")
        with open(config_path, 'r', encoding='utf-8') as f:
            raw = yaml.safe_load(f)

        self._sim_cfg = raw.get('simulation', {})
        self._geo_cfg = raw.get('geometry', {})
        self._ic_cfg = raw.get('initial_conditions', {})
        self._modbus_cfg = raw.get('modbus', {})

        self.dt = self._sim_cfg.get('dt', 0.1)
        self.relax = self._sim_cfg.get('relax', 0.7)
        self.max_iter = self._sim_cfg.get('max_iter', 5)
        self.tol = self._sim_cfg.get('convergence_tol', 1e-4)
        self.abs_tol = self._sim_cfg.get('abs_tol', 0.5)

        self._control = ControlMapper(self._geo_cfg)
        self._t = 0.0
        self._running = False
        self._step_count = 0

        # ---- Derived geometry constants for flux-to-power conversion ----
        core = self._geo_cfg.get("core", {})
        n_rods = (core.get("n_assemblies", {}).get("value", 177)
                  * core.get("rods_per_assembly", {}).get("value", 264))
        R_pellet = self._geo_cfg.get("fuel_rod", {}).get("R_pellet", {}).get("value", 0.41)
        H_active_m = core.get("active_height", {}).get("value", 3.66)
        self._N_RODS = n_rods
        self._R_PELLET = R_pellet                      # cm
        self._H_ACTIVE_CM = H_active_m * 100.0         # m → cm
        self._T_CLAD_NOM = 615.0                       # K
        self._T_FEED_NOM = self._ic_cfg.get("T_feed", 493.0)
        self._P_PRIMARY_NOM = 15.5                     # MPa
        self._P_COND_NOM = 7.5                         # kPa
        self._CP_PRIMARY = 5400.0                      # J/(kg·K)
        self._H_FG = 1540e3                            # J/kg latent heat at 6.5 MPa

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = device

        # Initialize state from config initial conditions
        self._snapshot = StateSnapshot()
        self._snapshot.rod_position = self._ic_cfg.get('rod_position', 180)
        self._snapshot.boron_ppm = self._ic_cfg.get('boron_ppm', 1200.0)
        self._snapshot.pump_speed = self._ic_cfg.get('pump_speed', 0.90)
        self._snapshot.valve_opening = self._ic_cfg.get('valve_opening', 0.85)
        self._snapshot.feedwater_flow = self._ic_cfg.get('feedwater_flow', 1640.0)
        self._snapshot.power_setpoint = self._ic_cfg.get('power_setpoint', 100.0)

        # Load PINN models
        self._sessions = {}
        for name in ["heat_conduction", "thermal_hydraulic",
                      "steam_generator", "turbine", "neutronics_3d"]:
            try:
                self._sessions[name] = PinnSession(
                    name, MODEL_SPECS[name], device=self._device)
                logger.info("Loaded %s (epoch %d)", name,
                           self._sessions[name].session.epoch)
            except Exception as e:
                logger.warning("Failed to load %s: %s — will use fallback", name, e)
                self._sessions[name] = None

        # Pre-compute spatial grids
        self._grids = self._build_grids()

        logger.info("Orchestrator initialized: dt=%.1fs, relax=%.2f, "
                     "max_iter=%d, device=%s", self.dt, self.relax,
                     self.max_iter, self._device)

    def _build_grids(self) -> dict:
        """Pre-compute spatial sample points for each model domain."""
        d = self._device
        return {
            "heat_conduction": grid_2d_rz(
                self.N_R, self.N_Z, r_max=0.41, z_max=366.0, device=d),
            "thermal_hydraulic": grid_1d(self.N_Z, z_max=3.66, device=d),
            "steam_generator": grid_1d(self.N_Z, z_max=21.4, device=d),
            "neutronics_3d": grid_2d_xy(self.N_XYZ, r_max=154.0, device=d),
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_snapshot(self) -> StateSnapshot:
        return StateSnapshot.from_dict(self._snapshot.to_dict())

    def step(self) -> StateSnapshot:
        """Execute one timestep with fixed-point iteration."""
        self._t += self.dt
        self._step_count += 1
        snap = self._snapshot
        snap.t = self._t

        missing = [n for n, s in self._sessions.items() if s is None]
        if missing:
            raise RuntimeError(
                f"Cannot step: {len(missing)} PINN model(s) failed to load: {missing}")

        return self._step_pinn(snap)

    def _step_pinn(self, snap: StateSnapshot) -> StateSnapshot:
        """Real PINN inference chain with fixed-point iteration.

        Full closed-loop parameter flow:
          1. Neutronics (x,y,z,t,rod,C_B,T_F,T_M) → φ
          2. Heat conduction (r,z,t,q''',T_clad) → T_F
          3. Thermal hydraulic (z,t,T_in,m_dot,q_wall,F_z) → T_M, T_out
          4. Steam generator (z,t,T_hot,T_cold,m_dot_fw,T_feed,m_dot_prim) → T_SG
          5. Turbine (t,P_in,T_in,valve,P_cond,m_dot) → P_elec

        T_F/M feedback → neutronics cross sections via C.5b models.
        """
        import math as _math
        t_val = float(self._t)
        t_clamped = min(t_val, 9.99)

        # ---- Control params (raw physical values — models normalize internally) ----
        rod_steps = snap.rod_position
        boron_ppm = snap.boron_ppm
        pump_frac = snap.pump_speed
        valve = snap.valve_opening
        m_dot_fw = snap.feedwater_flow
        m_dot_primary_nom = 18500.0
        m_dot_primary = pump_frac * m_dot_primary_nom

        # ---- Temperature feedback seeds from previous state ----
        T_F_seed = snap.T_F_avg if snap.T_F_avg > 0 else 900.0
        T_M_seed = snap.T_M_avg if snap.T_M_avg > 0 else 583.0

        for iteration in range(self.max_iter):
            # ================================================================
            # 1. Neutronics 3D — (x,y,z,t,rod,C_B,T_F,T_M) → φ
            # ================================================================
            n_neut = self.N_XYZ
            xy = self._grids["neutronics_3d"]
            z_neut = torch.zeros(n_neut, 1, device=self._device)
            t_neut = expand_time(n_neut, t_clamped, self._device)
            rod_col = expand_params(n_neut, [rod_steps], self._device)[0]
            cb_col = expand_params(n_neut, [boron_ppm], self._device)[0]
            tf_col = expand_params(n_neut, [T_F_seed], self._device)[0]
            tm_col = expand_params(n_neut, [T_M_seed], self._device)[0]
            neut_input = torch.cat([xy, z_neut, t_neut, rod_col, cb_col,
                                    tf_col, tm_col], dim=1)

            if self._sessions.get("neutronics_3d"):
                out_n = self._sessions["neutronics_3d"].session.predict(neut_input)
                phi_fast = out_n[:, 0:1].mean().item()
                phi_thermal = out_n[:, 1:2].mean().item()
                phi_max_val = out_n[:, 0:1].max().item()
            else:
                phi_fast, phi_thermal, phi_max_val = 1.0, 1.0, 1.0

            # Flux-to-power: P_th ∝ φ · Σf · V
            # Use ratio to nominal (φ_nom ≈ 1 at 3000 MW)
            pwr_factor = max(phi_thermal, 1e-3)
            P_th = 3000.0 * pwr_factor

            # ================================================================
            # 2. Heat conduction — (r,z,t,q_norm,T_clad_norm) → T_F
            # ================================================================
            # q''' = P_th / (N_rods * π * R_pellet² * H_active) in W/cm³
            # q_nom ≈ 100 W/cm³ at 3000 MW
            q_vol = P_th * 1e6 / (self._N_RODS * _math.pi *
                                   self._R_PELLET**2 * self._H_ACTIVE_CM)
            T_clad = self._T_CLAD_NOM  # 615 K

            rz = self._grids["heat_conduction"]
            n_hc = rz.shape[0]
            t_hc = expand_time(n_hc, t_clamped, self._device)
            q_col = expand_params(n_hc, [q_vol], self._device)[0]
            tc_col = expand_params(n_hc, [T_clad], self._device)[0]
            hc_input = torch.cat([rz, t_hc, q_col, tc_col], dim=1)

            if self._sessions.get("heat_conduction"):
                T_F_field = self._sessions["heat_conduction"].session.predict(hc_input)
                T_F_raw = T_F_field.mean().item()
                T_F_peak = T_F_field.max().item()
            else:
                T_F_raw = T_F_seed
                T_F_peak = T_F_seed + 100.0

            # ================================================================
            # 3. Thermal hydraulic — (z,t,T_in,m_dot,q_wall_norm,F_z) → T_M
            # ================================================================
            # q_wall = q_vol * R_pellet / 2 → W/cm² → MW/m² (/100)
            q_wall_Wcm2 = q_vol * self._R_PELLET / 2.0  # W/cm²
            q_wall_MWm2 = q_wall_Wcm2 / 100.0           # MW/m²
            F_z = 1.55  # nominal axial peaking factor

            z_th = self._grids["thermal_hydraulic"]
            n_th = z_th.shape[0]
            t_th = expand_time(n_th, t_clamped, self._device)
            T_in_val = snap.T_in if snap.T_in > 0 else 565.0
            T_in_col = expand_params(n_th, [T_in_val], self._device)[0]
            m_dot_col = expand_params(n_th, [m_dot_primary], self._device)[0]
            qw_col = expand_params(n_th, [q_wall_MWm2], self._device)[0]
            fz_col = expand_params(n_th, [F_z], self._device)[0]
            th_input = torch.cat([z_th, t_th, T_in_col, m_dot_col, qw_col, fz_col],
                                 dim=1)

            if self._sessions.get("thermal_hydraulic"):
                T_M_field = self._sessions["thermal_hydraulic"].session.predict(th_input)
                T_M_raw = T_M_field.mean().item()
                T_out = T_M_field[-1].item()
            else:
                T_M_raw = T_M_seed
                T_out = 595.0

            # ================================================================
            # 4. Steam generator — (z,t,T_hot,T_cold,m_dot_fw,T_feed,m_dot_prim) → T_SG
            # ================================================================
            z_sg = self._grids["steam_generator"]
            n_sg = z_sg.shape[0]
            t_sg = expand_time(n_sg, t_clamped, self._device)
            T_hot = T_out
            T_cold = snap.T_in if snap.T_in > 0 else 565.0
            T_feed = self._T_FEED_NOM
            sg_input = torch.cat([
                z_sg, t_sg,
                expand_params(n_sg, [T_hot], self._device)[0],
                expand_params(n_sg, [T_cold], self._device)[0],
                expand_params(n_sg, [m_dot_fw], self._device)[0],
                expand_params(n_sg, [T_feed], self._device)[0],
                expand_params(n_sg, [m_dot_primary], self._device)[0],
            ], dim=1)

            if self._sessions.get("steam_generator"):
                T_SG_field = self._sessions["steam_generator"].session.predict(sg_input)
                T_SG_outlet = T_SG_field[-1].item()
            else:
                T_SG_outlet = 555.0

            # Antoine equation for steam: log10(P[bar]) = A - B/(T[°C] + C)
            T_SG_C = T_SG_outlet - 273.15  # K → °C
            P_SG_bar = 10.0 ** (5.11564 - 1687.54 / (T_SG_C + 230.17))
            P_SG = P_SG_bar / 10.0  # bar → MPa
            P_SG = max(5.0, min(8.0, P_SG))  # clamp to plausible range

            # ================================================================
            # 5. Turbine — (t,P_in,T_in,valve,P_cond,m_dot) → P_elec
            # ================================================================
            n_t = 16
            t_turb = expand_time(n_t, t_clamped, self._device)
            turb_input = torch.cat([
                t_turb,
                expand_params(n_t, [P_SG], self._device)[0],
                expand_params(n_t, [T_SG_outlet], self._device)[0],
                expand_params(n_t, [valve], self._device)[0],
                expand_params(n_t, [self._P_COND_NOM], self._device)[0],
                expand_params(n_t, [m_dot_fw], self._device)[0],
            ], dim=1)

            if self._sessions.get("turbine"):
                P_elec_field = self._sessions["turbine"].session.predict(turb_input)
                P_elec = P_elec_field.mean().item()
            else:
                P_elec = 1050.0

            # ---- Under-relaxation ----
            T_F_new = self.relax * T_F_raw + (1.0 - self.relax) * T_F_seed
            T_M_new = self.relax * T_M_raw + (1.0 - self.relax) * T_M_seed

            # ---- Convergence check ----
            err_F = abs(T_F_new - T_F_seed) / max(abs(T_F_seed), 1.0)
            err_M = abs(T_M_new - T_M_seed) / max(abs(T_M_seed), 1.0)
            abs_err = max(abs(T_F_new - T_F_seed), abs(T_M_new - T_M_seed))

            # Update feedback seeds (raw K — model normalizes internally)
            T_F_seed = T_F_new
            T_M_seed = T_M_new

            if max(err_F, err_M) < self.tol or abs_err < self.abs_tol:
                converged = True
                break
        else:
            converged = False
            T_F_new = T_F_seed
            T_M_new = T_M_seed
            logger.debug("t=%.1f: fixed-point did not converge in %d iterations",
                         self._t, self.max_iter)

        # ---- Steam flow from SG energy balance ----
        Q_primary = m_dot_primary * self._CP_PRIMARY * (T_out - T_cold)
        h_fg = self._H_FG
        m_dot_steam = Q_primary / (h_fg + 5000.0 * (T_SG_outlet - T_feed))

        # ---- Pin to snapshot ----
        snap.converged = converged
        snap.iter_count = iteration + 1
        snap.P_th = P_th
        snap.T_F_avg = T_F_new
        snap.T_F_peak = T_F_peak
        snap.q_wall = q_wall_MWm2
        snap.T_M_avg = T_M_new
        snap.T_out = T_out
        snap.T_in = T_cold + 2.0  # cold leg temp slightly above SG cold outlet
        snap.T_feed = self._T_FEED_NOM
        snap.m_dot_primary = m_dot_primary
        snap.p_primary = self._P_PRIMARY_NOM
        snap.P_SG = P_SG
        snap.m_dot_steam = m_dot_steam
        snap.P_elec = max(0.0, P_elec)
        snap.omega = P_elec / max(1050.0, 0.1)  # normalized rotor speed
        snap.k_eff = 1.0  # model output pending
        snap.phi_max = phi_max_val

        if snap.scram_active:
            snap.rod_position = 0
            snap.P_th *= 0.07
            snap.P_elec = 0.0
            snap.alarms = ["SCRAM_ACTIVE"]

        return StateSnapshot.from_dict(snap.to_dict())

    def set_control(self, register: int, value: float) -> None:
        if register not in self._control.REGISTERS:
            logger.warning(f"Unknown holding register: {register}")
            return
        _, _, _, pmin, pmax, _ = self._control.REGISTERS[register]
        clamped = float(np.clip(value, pmin, pmax))
        snap = self._snapshot
        if register == 40001:
            snap.rod_position = int(clamped)
        elif register == 40002:
            snap.boron_ppm = clamped
        elif register == 40003:
            snap.pump_speed = clamped
        elif register == 40004:
            snap.valve_opening = clamped
        elif register == 40005:
            snap.feedwater_flow = clamped
        elif register == 40006:
            snap.power_setpoint = clamped

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def max_time(self) -> float:
        return self._sim_cfg.get('max_time', 3600.0)

    @property
    def modbus_config(self) -> dict:
        return dict(self._modbus_cfg)

    @property
    def control_mapper(self) -> ControlMapper:
        return self._control

    def start(self) -> None:
        self._running = True
        logger.info("Simulation started")

    def pause(self) -> None:
        self._running = False
        logger.info("Simulation paused")

    def trigger_scram(self) -> None:
        self._snapshot.scram_active = True
        logger.info("SCRAM triggered")

    def reset(self) -> None:
        self._t = 0.0
        self._running = False
        self._step_count = 0
        self._snapshot = StateSnapshot()
        self._snapshot.scram_active = False
        self._snapshot.alarms = []
        self._snapshot.rod_position = self._ic_cfg.get('rod_position', 180)
        self._snapshot.boron_ppm = self._ic_cfg.get('boron_ppm', 1200.0)
        self._snapshot.pump_speed = self._ic_cfg.get('pump_speed', 0.90)
        self._snapshot.valve_opening = self._ic_cfg.get('valve_opening', 0.85)
        self._snapshot.feedwater_flow = self._ic_cfg.get('feedwater_flow', 1640.0)
        self._snapshot.power_setpoint = self._ic_cfg.get('power_setpoint', 100.0)
        logger.info("Simulation reset to initial conditions")
