"""
PinnEngine — Multi-model PINN anomaly detection engine.

Wraps 5 pre-trained PINN models and implements the standard engine contract:
  evaluate(sv) -> (residuals_dict, epsilons_dict, alarms_dict)

Models:
  1. CoolantPINN     → r_pinn_spatial_tamper  (axial T(z) tamper detection)
  2. AxialPowerPINN  → r_pinn_axial_power     (xenon oscillation, rod misalignment)
  3. FuelRadialPINN  → r_pinn_fuel_radial     (centerline melt risk, gap degradation)
  4. LoopCoolantPINN → r_pinn_loop_th         (full-loop T(s) anomaly detection)
  5. SGUtubePINN     → r_pinn_sg_utube        (SG U-tube counter-flow anomaly)

Each model loads independently from its own checkpoint. Missing checkpoint →
that model's residual defaults to 0 with epsilon=1e10 (never triggers alarm).
"""

import sys
import numpy as np
import torch
import os
import warnings

# The PINN models are small MLPs; multi-threaded CPU inference incurs more
# thread-scheduling overhead than it saves.  Single-threaded is measurably
# faster here (~8.4 ms vs ~12.4 ms per full engine step).
torch.set_num_threads(1)

_src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

# ---------------------------------------------------------------------------
# Checkpoint paths (absolute, resolved at module load time)
# ---------------------------------------------------------------------------
_MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'pinn_framework', 'models')

CHECKPOINT_PATHS = {
    'coolant':       os.path.join(_MODEL_DIR, 'coolant', 'checkpoints', 'best_model.pth'),
    'axial_power':   os.path.join(_MODEL_DIR, 'axial_power', 'checkpoints', 'best_model.pth'),
    'fuel_radial':   os.path.join(_MODEL_DIR, 'fuel_radial', 'checkpoints', 'best_model.pth'),
    'loop_coolant':  os.path.join(_MODEL_DIR, 'loop_coolant', 'checkpoints', 'best_model.pth'),
    'sg_utube':     os.path.join(_MODEL_DIR, 'sg_utube', 'checkpoints', 'best_model.pth'),
}

# ---------------------------------------------------------------------------
# _ModelSlot — per-model loader with graceful degradation
# ---------------------------------------------------------------------------

class _ModelSlot:
    """Loads one PINN model independently. Graceful if checkpoint absent."""

    def __init__(self, name: str, checkpoint_path: str,
                 model_cls, model_kwargs: dict,
                 physics_defaults: dict):
        self.name = name
        self.available = False
        self.model = None
        self._physics = physics_defaults

        if not os.path.exists(checkpoint_path):
            return  # silent — not every model needs to be trained

        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            cfg = checkpoint.get('config_dict', checkpoint.get('config', {}))
            # Merge checkpoint physics into defaults
            for k in physics_defaults:
                if k in cfg:
                    self._physics[k] = cfg[k]

            self.model = model_cls(**model_kwargs)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            self.available = True

            metrics = checkpoint.get('training_metrics', checkpoint.get('metrics', {}))
            rmse = metrics.get('rmse', metrics.get('val_rmse', '?'))
            print(f"PinnEngine [{name}]: loaded, RMSE={rmse}")

        except Exception as e:
            warnings.warn(f"PinnEngine [{name}]: failed to load — {e}")

    def get_param(self, key, default=None):
        return self._physics.get(key, default)


# ---------------------------------------------------------------------------
# PinnEngine
# ---------------------------------------------------------------------------

class PinnEngine:
    """Multi-model PINN anomaly detection engine.

    Each model loads independently. evaluate() produces residuals, epsilons,
    and alarms for all available models.
    """

    def __init__(self, checkpoint_paths: dict = None):
        paths = checkpoint_paths or CHECKPOINT_PATHS

        # ---- Slot 1: CoolantPINN ----
        from pinn_framework.models.coolant.model import CoolantPINN
        self.coolant = _ModelSlot(
            'coolant', paths['coolant'],
            CoolantPINN,
            dict(n_frequencies=6, hidden_dim=128, n_layers=8),
            dict(H=4.0, t_max=60.0),
        )

        # ---- Slot 2: AxialPowerPINN ----
        from pinn_framework.models.axial_power.model import AxialPowerPINN
        self.axial = _ModelSlot(
            'axial_power', paths['axial_power'],
            AxialPowerPINN,
            dict(n_frequencies=6, hidden_dim=128, n_layers=6),
            dict(H=4.0, H_ext=4.2, t_max=3600.0,  # v2 checkpoint with Xe/I data
                 rho_range=200.0, T_f_nominal=900.0, T_f_range=50.0,
                 T_m_nominal=583.0, T_m_range=30.0),
        )

        # ---- Slot 3: FuelRadialPINN ----
        from pinn_framework.models.fuel_radial.model import FuelRadialPINN
        self.fuel = _ModelSlot(
            'fuel_radial', paths['fuel_radial'],
            FuelRadialPINN,
            dict(n_frequencies=6, hidden_dim=128, n_layers=6),
            dict(R_pellet=0.0041, H=4.0, t_max=20.0,
                 q_max=5.0e8, T_offset=700.0, T_range=2800.0),
        )

        # ---- Slot 4: LoopCoolantPINN ----
        from pinn_framework.models.loop_coolant.model import LoopCoolantPINN
        self.loop = _ModelSlot(
            'loop_coolant', paths['loop_coolant'],
            LoopCoolantPINN,
            dict(n_frequencies=6, hidden_dim=128, n_layers=8, n_sections=7),
            dict(L_total=37.0, t_max=200.0),
        )

        # ---- Slot 5: SGUtubePINN ----
        from pinn_framework.models.sg_utube.model import SGUtubePINN
        self.sg_utube = _ModelSlot(
            'sg_utube', paths['sg_utube'],
            SGUtubePINN,
            dict(n_frequencies=6, hidden_dim=128, n_layers=8),
            dict(L_tube=20.0, t_max=60.0),
        )

        # ---- Thresholds ----
        self.coolant_threshold = 3.0    # sigma multiplier
        self.coolant_sigma = 10.0       # K
        self.axial_threshold = 0.15     # dimensionless ΔF_z deviation from baseline
        self.fuel_threshold = 250.0     # K deviation (~1.6× RMSE 154K; nomin ~227K)
        self.loop_threshold = 30.0      # K max T deviation (~3x RMSE 11.1K)
        self.sg_utube_threshold = 15.0  # K max T_p deviation (PINN lacks BC inputs)

        # ---- Baseline profiles (computed at init for residual baselining) ----
        self._axial_baseline = self._compute_axial_baseline()

    # ------------------------------------------------------------------
    # evaluate() — standard engine contract
    # ------------------------------------------------------------------

    def evaluate(self, sv):
        """Compute all PINN residuals.

        Args:
            sv: state vector dict with keys from simulator

        Returns:
            (residuals, epsilons, alarms) — three dicts
        """
        residuals = {}
        epsilons = {}
        alarms = {}

        # --- Coolant: r_pinn_spatial_tamper ---
        if self.coolant.available:
            r, eps, alarm = self._eval_coolant(sv)
        else:
            r, eps, alarm = 0.0, 1e10, False
        residuals['r_pinn_spatial_tamper'] = r
        epsilons['r_pinn_spatial_tamper'] = eps
        alarms['r_pinn_spatial_tamper'] = alarm

        # --- Axial power: r_pinn_axial_power ---
        if self.axial.available:
            r, eps, alarm = self._eval_axial(sv)
        else:
            r, eps, alarm = 0.0, 1e10, False
        residuals['r_pinn_axial_power'] = r
        epsilons['r_pinn_axial_power'] = eps
        alarms['r_pinn_axial_power'] = alarm

        # --- Fuel radial: r_pinn_fuel_radial ---
        if self.fuel.available:
            r, eps, alarm = self._eval_fuel(sv)
        else:
            r, eps, alarm = 0.0, 1e10, False
        residuals['r_pinn_fuel_radial'] = r
        epsilons['r_pinn_fuel_radial'] = eps
        alarms['r_pinn_fuel_radial'] = alarm

        # --- Loop coolant: r_pinn_loop_th ---
        if self.loop.available:
            r, eps, alarm = self._eval_loop_coolant(sv)
        else:
            r, eps, alarm = 0.0, 1e10, False
        residuals['r_pinn_loop_th'] = r
        epsilons['r_pinn_loop_th'] = eps
        alarms['r_pinn_loop_th'] = alarm

        # --- SG U-Tube: r_pinn_sg_utube ---
        if self.sg_utube.available:
            r, eps, alarm = self._eval_sg_utube(sv)
        else:
            r, eps, alarm = 0.0, 1e10, False
        residuals['r_pinn_sg_utube'] = r
        epsilons['r_pinn_sg_utube'] = eps
        alarms['r_pinn_sg_utube'] = alarm

        # --- Aggregate availability flag ---
        any_available = (self.coolant.available or
                         self.axial.available or
                         self.fuel.available or
                         self.loop.available or
                         self.sg_utube.available)
        residuals['pinn_available'] = 1.0 if any_available else 0.0
        epsilons['pinn_available'] = 1.0 if any_available else 0.0
        alarms['pinn_available'] = any_available

        return residuals, epsilons, alarms

    # ------------------------------------------------------------------
    # Per-model evaluation
    # ------------------------------------------------------------------

    def _eval_coolant(self, sv):
        """CoolantPINN: spatial tamper detection at 3 axial nodes."""
        from pinn_framework.models.coolant.infer import compute_anomaly_scores

        slot = self.coolant
        H = slot.get_param('H', 4.0)
        t_max = slot.get_param('t_max', 60.0)
        sigma = self.coolant_sigma

        t_sim = min(sv.get('time', 0.0), t_max)
        z_m = np.array([0.0, 2.0, 4.0], dtype=np.float32)
        T_m = np.array([
            sv.get('T_in', 563.0),
            sv.get('T_m', 583.0),
            sv.get('T_out', 598.0),
        ], dtype=np.float32)

        scores = compute_anomaly_scores(
            slot.model, z_m, t_sim, T_m, H, t_max, sigma=sigma)

        max_score = float(np.max(scores))
        epsilon = self.coolant_threshold * sigma
        residual = max_score * sigma

        return residual, epsilon, bool(max_score > self.coolant_threshold)

    def _compute_axial_baseline(self):
        """Compute AxialPowerPINN baseline ΔF_z at nominal conditions.

        The model predicts ΔF_z = F_z_actual - F_z_cosine. In the simulator,
        the T_f-T_m axial profile isn't a perfect cosine, so even the baseline
        ΔF_z is non-zero (~0.25 at boundaries). This method captures the
        expected baseline profile so that _eval_axial detects deviations
        from baseline, not deviations from zero.
        """
        if not self.axial.available:
            return None

        slot = self.axial
        H = slot.get_param('H', 4.0)
        t_max = slot.get_param('t_max', 3600.0)
        rho_range = slot.get_param('rho_range', 200.0)
        T_f_nom = slot.get_param('T_f_nominal', 900.0)
        T_f_range = slot.get_param('T_f_range', 50.0)
        T_m_nom = slot.get_param('T_m_nominal', 583.0)
        T_m_range = slot.get_param('T_m_range', 30.0)

        z_fine = np.linspace(0, H, 50, dtype=np.float32)
        z_n = z_fine / H
        t_n = np.full(50, 30.0 / t_max, dtype=np.float32)
        r_n = np.zeros(50, dtype=np.float32)
        Tf_n = np.zeros(50, dtype=np.float32)
        Tm_n = np.zeros(50, dtype=np.float32)

        device = next(slot.model.parameters()).device
        with torch.no_grad():
            z_t = torch.tensor(z_n, dtype=torch.float32, device=device)
            t_t = torch.tensor(t_n, dtype=torch.float32, device=device)
            r_t = torch.tensor(r_n, dtype=torch.float32, device=device)
            Tf_t = torch.tensor(Tf_n, dtype=torch.float32, device=device)
            Tm_t = torch.tensor(Tm_n, dtype=torch.float32, device=device)
            baseline = slot.model(z_t, t_t, r_t, Tf_t, Tm_t).cpu().numpy()

        return z_fine, baseline

    def _eval_axial(self, sv):
        """AxialPowerPINN: detect axial power shape deviation from baseline.

        Uses deviation from the pre-computed baseline ΔF_z profile rather
        than deviation from zero, because the simulator's T_f(z)-T_m(z)
        is not a perfect cosine even in steady-state.
        """
        slot = self.axial
        H = slot.get_param('H', 4.0)
        t_max = slot.get_param('t_max', 3600.0)
        rho_range = slot.get_param('rho_range', 200.0)
        T_f_nom = slot.get_param('T_f_nominal', 900.0)
        T_f_range = slot.get_param('T_f_range', 50.0)
        T_m_nom = slot.get_param('T_m_nominal', 583.0)
        T_m_range = slot.get_param('T_m_range', 30.0)

        t_sim = min(sv.get('time', 0.0), t_max)

        # Evaluate at 3 axial positions
        z_vals = np.array([0.0, 2.0, 4.0], dtype=np.float32)
        z_norm = z_vals / H
        t_norm = np.full(3, t_sim / t_max, dtype=np.float32)

        rho_norm = np.full(3, sv.get('rho_ext', 0.0) / rho_range, dtype=np.float32)
        T_f_norm = np.full(3, (sv.get('T_f', T_f_nom) - T_f_nom) / T_f_range, dtype=np.float32)
        T_m_norm = np.full(3, (sv.get('T_m', T_m_nom) - T_m_nom) / T_m_range, dtype=np.float32)

        device = next(slot.model.parameters()).device
        with torch.no_grad():
            z_t = torch.tensor(z_norm, dtype=torch.float32, device=device)
            t_t = torch.tensor(t_norm, dtype=torch.float32, device=device)
            r_t = torch.tensor(rho_norm, dtype=torch.float32, device=device)
            Tf_t = torch.tensor(T_f_norm, dtype=torch.float32, device=device)
            Tm_t = torch.tensor(T_m_norm, dtype=torch.float32, device=device)
            dF_pred = slot.model(z_t, t_t, r_t, Tf_t, Tm_t).cpu().numpy()

        # Subtract baseline: residual is deviation from expected ΔF_z profile
        if self._axial_baseline is not None:
            z_base, dF_base = self._axial_baseline
            dF_baseline = np.interp(z_vals, z_base, dF_base)
            dF_deviation = dF_pred - dF_baseline
        else:
            dF_deviation = dF_pred

        max_dev = float(np.max(np.abs(dF_deviation)))
        epsilon = self.axial_threshold

        return max_dev, epsilon, bool(max_dev > epsilon)

    def _eval_fuel(self, sv):
        """FuelRadialPINN: detect centerline temperature anomaly."""
        slot = self.fuel
        R = slot.get_param('R_pellet', 0.0041)
        H = slot.get_param('H', 4.0)
        t_max = slot.get_param('t_max', 20.0)
        q_max = float(slot.get_param('q_max', 5.0e8))

        t_sim = min(sv.get('time', 0.0), t_max)

        # Estimate q''' from P_th (total core thermal power)
        P_th = sv.get('P_th', 2.5e9)  # ~2500 MWth
        core_volume = np.pi * R**2 * H  # single pellet volume
        n_pellets = 50000  # approximate: total core / single pellet
        q_est = P_th / (core_volume * n_pellets)

        # Evaluate at key radial positions
        r_vals = np.array([0.0, 0.5 * R, R], dtype=np.float32)  # center, mid, surface
        r_norm = r_vals / R
        z_norm = np.full(3, 0.5, dtype=np.float32)  # mid-core
        t_norm = np.full(3, t_sim / t_max, dtype=np.float32)
        q_norm = np.full(3, min(q_est / q_max, 1.0), dtype=np.float32)

        device = next(slot.model.parameters()).device
        with torch.no_grad():
            r_t = torch.tensor(r_norm, dtype=torch.float32, device=device)
            z_t = torch.tensor(z_norm, dtype=torch.float32, device=device)
            t_t = torch.tensor(t_norm, dtype=torch.float32, device=device)
            q_t = torch.tensor(q_norm, dtype=torch.float32, device=device)
            T_pred = slot.model(r_t, z_t, t_t, q_t).cpu().numpy()

        # Residual: centerline temperature anomaly
        # Compare predicted centerline T against expected from Fourier-Bessel
        T_center_pred = float(T_pred[0])
        T_surface_pred = float(T_pred[-1])
        # Expected centerline from analytical solution
        q_phys = q_norm[0] * q_max
        k_f = 3.5
        T_center_expected = T_surface_pred + q_phys * R**2 / (4 * k_f)
        deviation = abs(T_center_pred - T_center_expected)

        epsilon = self.fuel_threshold
        return deviation, epsilon, bool(deviation > epsilon)

    def _eval_loop_coolant(self, sv):
        """LoopCoolantPINN: detect full-loop temperature anomalies."""
        slot = self.loop
        L_total = slot.get_param('L_total', 37.0)
        t_max = slot.get_param('t_max', 200.0)

        t_sim = min(sv.get('time', 0.0), t_max)

        # Measurement positions along the loop
        s_meas = np.array([0.0, 2.0, 4.0, 7.0, 15.0, 20.0, 22.0, 30.0, 36.0],
                          dtype=np.float32)
        section_ids = np.array([0, 0, 0, 1, 2, 2, 3, 5, 6], dtype=np.int64)

        # Measured temperatures at these positions from state vector
        T_in = float(sv.get('T_in', 563.0))
        T_out = float(sv.get('T_out', 591.0))
        T_hot = float(sv.get('T_hot_leg', T_out))
        T_cold = float(sv.get('T_cold_leg', T_in))
        T_m = float(sv.get('T_m', 583.0))

        T_meas = np.array([
            T_in,       # s=0:  core inlet
            T_m,        # s=2:  core mid
            T_out,      # s=4:  core outlet
            T_hot,      # s=7:  hot leg
            T_m - 15,   # s=15: SG mid (cooling)
            T_cold,     # s=20: SG outlet
            T_cold,     # s=22: crossover
            T_cold,     # s=30: cold leg
            T_in,       # s=36: near core inlet (loop closure)
        ], dtype=np.float32)

        device = next(slot.model.parameters()).device
        s_n = s_meas / L_total
        t_n = np.full_like(s_n, t_sim / t_max)

        with torch.no_grad():
            s_t = torch.tensor(s_n, dtype=torch.float32, device=device)
            t_t = torch.tensor(t_n, dtype=torch.float32, device=device)
            sec_t = torch.tensor(section_ids, dtype=torch.long, device=device)
            T_pred = slot.model(s_t, t_t, sec_t).cpu().numpy()

        max_dev = float(np.max(np.abs(T_meas - T_pred)))
        epsilon = self.loop_threshold
        return max_dev, epsilon, bool(max_dev > epsilon)

    # ------------------------------------------------------------------
    # Dashboard visualization helpers
    # ------------------------------------------------------------------

    def get_temperature_field(self, t_sim):
        """Get CoolantPINN-predicted T(z) axial profile for plotting."""
        if not self.coolant.available:
            return None

        slot = self.coolant
        H = slot.get_param('H', 4.0)
        t_max = slot.get_param('t_max', 60.0)
        t_use = min(t_sim, t_max)
        z_fine = np.linspace(0, H, 50, dtype=np.float32)

        device = next(slot.model.parameters()).device
        with torch.no_grad():
            z_n = torch.tensor(z_fine / H, dtype=torch.float32, device=device)
            t_n = torch.full_like(z_n, t_use / t_max)
            T_pred_z = slot.model(z_n, t_n).cpu().numpy()

        return z_fine, t_use, T_pred_z

    def get_axial_power_shape(self, t_sim, rho_ext=0.0, T_f=900.0, T_m=583.0):
        """Get AxialPowerPINN-predicted ΔF_z(z) for plotting."""
        if not self.axial.available:
            return None

        slot = self.axial
        H = slot.get_param('H', 4.0)
        H_ext = slot.get_param('H_ext', 4.2)
        t_max = slot.get_param('t_max', 3600.0)
        rho_range = slot.get_param('rho_range', 200.0)
        T_f_nom = slot.get_param('T_f_nominal', 900.0)
        T_f_range = slot.get_param('T_f_range', 50.0)
        T_m_nom = slot.get_param('T_m_nominal', 583.0)
        T_m_range = slot.get_param('T_m_range', 30.0)

        t_use = min(t_sim, t_max)
        z_fine = np.linspace(0, H, 50, dtype=np.float32)
        z_n = z_fine / H
        t_n = np.full(50, t_use / t_max, dtype=np.float32)
        r_n = np.full(50, rho_ext / rho_range, dtype=np.float32)
        Tf_n = np.full(50, (T_f - T_f_nom) / T_f_range, dtype=np.float32)
        Tm_n = np.full(50, (T_m - T_m_nom) / T_m_range, dtype=np.float32)

        device = next(slot.model.parameters()).device
        with torch.no_grad():
            z_t = torch.tensor(z_n, dtype=torch.float32, device=device)
            t_t = torch.tensor(t_n, dtype=torch.float32, device=device)
            r_t = torch.tensor(r_n, dtype=torch.float32, device=device)
            Tf_t = torch.tensor(Tf_n, dtype=torch.float32, device=device)
            Tm_t = torch.tensor(Tm_n, dtype=torch.float32, device=device)
            dF = slot.model(z_t, t_t, r_t, Tf_t, Tm_t).cpu().numpy()

        # Reconstruct F_z(z) = ideal cosine + ΔF_z
        F_cos = np.cos(np.pi * (z_fine - H / 2) / H_ext)
        F_z = F_cos + dF

        return z_fine, t_use, dF, F_z, F_cos

    def get_loop_temperature_profile(self, t_sim):
        """Get LoopCoolantPINN-predicted T(s) full-loop profile for plotting."""
        if not self.loop.available:
            return None

        slot = self.loop
        L_total = slot.get_param('L_total', 37.0)
        t_max = slot.get_param('t_max', 200.0)
        t_use = min(t_sim, t_max)
        n_points = 200

        s_fine = np.linspace(0, L_total, n_points, dtype=np.float32)

        # Section IDs
        section_ids = np.zeros(n_points, dtype=np.int64)
        sections = [(0, 4, 0), (4, 10, 1), (10, 20, 2), (20, 25, 3),
                     (25, 27, 4), (27, 33, 5), (33, 37, 6)]
        for i, s in enumerate(s_fine):
            for s_s, s_e, sid in sections:
                if s_s <= s < s_e:
                    section_ids[i] = sid
                    break
            else:
                section_ids[i] = 6

        device = next(slot.model.parameters()).device
        with torch.no_grad():
            s_t = torch.tensor(s_fine / L_total, dtype=torch.float32, device=device)
            t_t = torch.full((n_points,), t_use / t_max, dtype=torch.float32, device=device)
            sec_t = torch.tensor(section_ids, dtype=torch.long, device=device)
            T_pred = slot.model(s_t, t_t, sec_t).cpu().numpy()

        return s_fine, t_use, T_pred, section_ids

    def get_fuel_radial_profile(self, t_sim, z_pos=2.0, q_est=None):
        """Get FuelRadialPINN-predicted T(r) radial profile for plotting."""
        if not self.fuel.available:
            return None

        slot = self.fuel
        R = slot.get_param('R_pellet', 0.0041)
        H = slot.get_param('H', 4.0)
        t_max = slot.get_param('t_max', 20.0)
        q_max = float(slot.get_param('q_max', 5.0e8))

        t_use = min(t_sim, t_max)
        r_fine = np.linspace(0, R, 50, dtype=np.float32)
        r_n = r_fine / R
        z_n = np.full(50, z_pos / H, dtype=np.float32)
        t_n = np.full(50, t_use / t_max, dtype=np.float32)

        if q_est is None:
            q_est = 2.5e8  # nominal
        q_n = np.full(50, min(q_est / q_max, 1.0), dtype=np.float32)

        device = next(slot.model.parameters()).device
        with torch.no_grad():
            r_t = torch.tensor(r_n, dtype=torch.float32, device=device)
            z_t = torch.tensor(z_n, dtype=torch.float32, device=device)
            t_t = torch.tensor(t_n, dtype=torch.float32, device=device)
            q_t = torch.tensor(q_n, dtype=torch.float32, device=device)
            T_pred = slot.model(r_t, z_t, t_t, q_t).cpu().numpy()

        # Analytical Fourier-Bessel solution for comparison
        k_f = 3.5
        T_surface = float(T_pred[-1])
        q_phys = q_est
        T_analytic = T_surface + (q_phys / (4 * k_f)) * (R**2 - r_fine**2)

        return r_fine, t_use, T_pred, T_analytic

    # ------------------------------------------------------------------
    # SG U-Tube evaluation
    # ------------------------------------------------------------------

    def _eval_sg_utube(self, sv):
        """SGUtubePINN: detect U-tube temperature profile anomalies.

        Uses SGUtubeSolver as the physics-based reference — compares
        PINN-predicted T_p(x) against solver T_p(x) at 5 positions.

        The steady-state solver reference depends only on the boundary
        conditions (T_hot, T_sat, mdot_steam), so it is cached across steps.
        """
        slot = self.sg_utube
        L_tube = slot.get_param('L_tube', 20.0)
        t_max = slot.get_param('t_max', 60.0)

        t_sim = min(sv.get('time', 0.0), t_max)

        # Extract BCs from state vector
        T_hot = float(sv.get('T_hot_leg', sv.get('T_out', 591.0)))
        T_sat = float(sv.get('T_sat', 554.0))
        mdot_steam = float(sv.get('mdot_steam', 1850.0))

        # Cache the steady solver reference keyed on its boundary conditions.
        key = (round(T_hot, 4), round(T_sat, 4), round(mdot_steam, 4))
        cached = getattr(self, '_sg_cache', None)
        if cached is None or cached[0] != key:
            from simulator.sg_utube_solver import SGUtubeSolver
            solver = SGUtubeSolver(n_nodes=100)
            ref = solver.solve_steady(T_p_in=T_hot, T_sat=T_sat,
                                      mdot_steam=mdot_steam)
            x_meas = np.array([0.0, L_tube/4, L_tube/2, 3*L_tube/4, L_tube],
                              dtype=np.float32)
            T_solver = np.interp(x_meas, ref['x'], ref['T_p'])
            self._sg_cache = (key, x_meas, T_solver)
        else:
            _, x_meas, T_solver = cached

        # PINN prediction at same positions
        x_n = x_meas / L_tube
        t_n = np.full_like(x_n, t_sim / t_max, dtype=np.float32)

        device = next(slot.model.parameters()).device
        with torch.no_grad():
            x_t = torch.tensor(x_n, dtype=torch.float32, device=device)
            t_t = torch.tensor(t_n, dtype=torch.float32, device=device)
            output = slot.model(x_t, t_t)
            T_pred = output['T_p'].cpu().numpy()

        max_dev = float(np.max(np.abs(T_solver - T_pred)))
        epsilon = self.sg_utube_threshold
        return max_dev, epsilon, bool(max_dev > epsilon)

    def get_sg_utube_profile(self, t_sim: float):
        """Get SG U-tube T_p(x) and T_s(x) profile for visualization.

        Returns:
            (x, t_use, T_p, T_s) or None if model unavailable
        """
        slot = self.sg_utube
        if not slot.available:
            return None

        L_tube = slot.get_param('L_tube', 20.0)
        t_max = slot.get_param('t_max', 60.0)
        t_use = min(t_sim, t_max)

        n_pts = 100
        x_fine = np.linspace(0, L_tube, n_pts, dtype=np.float32)
        x_n = x_fine / L_tube
        t_n = np.full(n_pts, t_use / t_max, dtype=np.float32)

        device = next(slot.model.parameters()).device
        with torch.no_grad():
            x_t = torch.tensor(x_n, dtype=torch.float32, device=device)
            t_t = torch.tensor(t_n, dtype=torch.float32, device=device)
            output = slot.model(x_t, t_t)
            T_p = output['T_p'].cpu().numpy()
            T_s = output['T_s'].cpu().numpy()

        return x_fine, t_use, T_p, T_s


# Module-level singleton — loaded once at import time
pinn_engine = PinnEngine()
