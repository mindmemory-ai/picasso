"""Inference helpers for LoopCoolantPINN."""

import torch
import numpy as np
from typing import Dict


def predict(model, s_val: float, t_val: float, section_id: int,
            L_total: float, t_max: float) -> float:
    """Single-point temperature prediction."""
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        s_t = torch.tensor([s_val / L_total], dtype=torch.float32, device=device)
        t_t = torch.tensor([t_val / t_max], dtype=torch.float32, device=device)
        sec_t = torch.tensor([section_id], dtype=torch.long, device=device)
        T = model(s_t, t_t, sec_t)
    return float(T.item())


def predict_loop_profile(model, t_val: float, L_total: float, t_max: float,
                          n_points: int = 200) -> np.ndarray:
    """Predict full-loop temperature profile at a given time.

    Returns:
        T(s) array of shape (n_points,) in Kelvin.
    """
    from ..coolant.pde_solver import ConvectionPDESolver
    # Reuse section definitions from LoopPDESolver
    s_vals = np.linspace(0, L_total, n_points)
    section_ids = np.zeros(n_points, dtype=np.int64)
    sections = [
        (0, 4.0, 0), (4.0, 10.0, 1), (10.0, 20.0, 2),
        (20.0, 25.0, 3), (25.0, 27.0, 4), (27.0, 33.0, 5), (33.0, 37.0, 6),
    ]
    for i, s in enumerate(s_vals):
        for s_start, s_end, sid in sections:
            if s_start <= s < s_end:
                section_ids[i] = sid
                break
        else:
            section_ids[i] = 6

    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        s_t = torch.tensor(s_vals / L_total, dtype=torch.float32, device=device)
        t_t = torch.full((n_points,), t_val / t_max, dtype=torch.float32, device=device)
        sec_t = torch.tensor(section_ids, dtype=torch.long, device=device)
        T = model(s_t, t_t, sec_t).cpu().numpy()

    return T.astype(np.float64)


def compute_loop_anomaly_scores(model, s_meas: np.ndarray, t_meas: float,
                                 T_meas: np.ndarray, section_ids: np.ndarray,
                                 L_total: float, t_max: float,
                                 sigma: float = 5.0) -> np.ndarray:
    """Compute anomaly scores at measurement points along the loop.

    Args:
        model: LoopCoolantPINN model.
        s_meas: arc-length positions of measurement points [m].
        t_meas: current simulation time [s].
        T_meas: measured temperatures at those points [K].
        section_ids: section ID for each measurement point.
        L_total: total loop length [m].
        t_max: max time for normalization [s].
        sigma: temperature uncertainty [K].

    Returns:
        Anomaly scores (z-scores) at each measurement point.
    """
    device = next(model.parameters()).device
    n = len(s_meas)
    model.eval()
    with torch.no_grad():
        s_t = torch.tensor(s_meas / L_total, dtype=torch.float32, device=device)
        t_t = torch.full((n,), t_meas / t_max, dtype=torch.float32, device=device)
        sec_t = torch.tensor(section_ids, dtype=torch.long, device=device)
        T_pred = model(s_t, t_t, sec_t).cpu().numpy()

    scores = np.abs(T_meas - T_pred) / sigma
    return scores


def benchmark_loop_inference(model, s_meas, t_meas, section_ids,
                              L_total, t_max, n_trials=100) -> Dict:
    """Benchmark inference latency for loop temperature prediction."""
    import time
    device = next(model.parameters()).device
    n = len(s_meas)
    model.eval()

    # Warmup
    with torch.no_grad():
        for _ in range(10):
            s_t = torch.tensor(s_meas / L_total, dtype=torch.float32, device=device)
            t_t = torch.full((n,), t_meas / t_max, dtype=torch.float32, device=device)
            sec_t = torch.tensor(section_ids, dtype=torch.long, device=device)
            _ = model(s_t, t_t, sec_t)

    times = []
    with torch.no_grad():
        for _ in range(n_trials):
            s_t = torch.tensor(s_meas / L_total, dtype=torch.float32, device=device)
            t_t = torch.full((n,), t_meas / t_max, dtype=torch.float32, device=device)
            sec_t = torch.tensor(section_ids, dtype=torch.long, device=device)
            t0 = time.perf_counter()
            _ = model(s_t, t_t, sec_t)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)

    times_ms = np.array(times)
    return {
        'mean_ms': float(times_ms.mean()),
        'std_ms': float(times_ms.std()),
        'p50_ms': float(np.median(times_ms)),
        'p99_ms': float(np.percentile(times_ms, 99)),
        'n_trials': n_trials,
    }
