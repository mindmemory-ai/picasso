"""
PINN Inference: prediction, anomaly scoring, and spatial tamper detection.

The key insight for tamper detection:
  If an attacker modifies T(z_mid) locally while keeping the spatial average
  constant, lumped residuals may miss it. But the PINN predicts T(z,t) from
  boundary conditions alone — a local mismatch triggers a spatial anomaly alert.
"""

import torch
import numpy as np
from typing import Tuple, Optional
import time


def predict(model, z: float, t: float, H: float, t_max: float) -> float:
    """Predict T at a single (z, t) point."""
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        z_n = torch.tensor([z / H], dtype=torch.float32, device=device)
        t_n = torch.tensor([t / t_max], dtype=torch.float32, device=device)
        T_val = model(z_n, t_n)
    return float(T_val.item())


def predict_grid(model, z: np.ndarray, t: np.ndarray,
                 H: float, t_max: float) -> np.ndarray:
    """Predict T on a full (z, t) grid.

    Args:
        model: CoolantPINN
        z: spatial positions [nz]
        t: time points [nt]
        H: core height [m]
        t_max: max time [s]

    Returns:
        T grid [nt, nz] in Kelvin
    """
    model.eval()
    device = next(model.parameters()).device
    nz = len(z)
    nt = len(t)
    T_grid = np.zeros((nt, nz))
    with torch.no_grad():
        for i in range(nt):
            z_batch = np.tile(z / H, 1)
            t_batch = np.full_like(z_batch, t[i] / t_max)
            z_t = torch.tensor(z_batch, dtype=torch.float32, device=device)
            t_t = torch.tensor(t_batch, dtype=torch.float32, device=device)
            T_grid[i] = model(z_t, t_t).cpu().numpy()
    return T_grid


def compute_anomaly_scores(model,
                           z_measured: np.ndarray,
                           t_measured: float,
                           T_measured: np.ndarray,
                           H: float, t_max: float,
                           sigma: float = 2.0) -> np.ndarray:
    """Compute anomaly scores at measurement points.

    score(z) = |T_measured(z) - T_pred(z)| / sigma

    Args:
        model: CoolantPINN
        z_measured: measurement positions [n_points]
        t_measured: measurement time [s]
        T_measured: measured temperatures [n_points]
        H, t_max: normalization constants
        sigma: expected measurement noise std [K]

    Returns:
        anomaly scores [n_points]
    """
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        z_n = torch.tensor(z_measured / H, dtype=torch.float32, device=device)
        t_n = torch.full_like(z_n, t_measured / t_max)
        T_pred = model(z_n, t_n).cpu().numpy()

    scores = np.abs(T_measured - T_pred) / sigma
    return scores


def detect_spatial_tamper(model,
                          z_measured: np.ndarray,
                          t_measured: float,
                          T_measured: np.ndarray,
                          H: float, t_max: float,
                          threshold: float = 3.0,
                          sigma: float = 2.0) -> dict:
    """Detect spatially-localized sensor tampering.

    The key test: if a single measurement point deviates from PINN
    prediction while the spatial mean stays consistent, it suggests
    a point tamper rather than a global process change.

    Args:
        model: CoolantPINN
        z_measured: measurement positions (e.g., 3 PWR nodes)
        t_measured: measurement time
        T_measured: measured temperatures at those positions
        H, t_max: normalization
        threshold: anomaly score threshold (default 3*sigma)
        sigma: expected noise level [K]

    Returns:
        dict with 'anomaly_detected', 'anomaly_scores',
        'suspicious_positions', 'max_score'
    """
    scores = compute_anomaly_scores(
        model, z_measured, t_measured, T_measured, H, t_max, sigma)

    suspicious = z_measured[scores > threshold]
    anomaly_detected = len(suspicious) > 0

    return {
        'anomaly_detected': bool(anomaly_detected),
        'anomaly_scores': scores.tolist(),
        'suspicious_positions': suspicious.tolist(),
        'max_score': float(np.max(scores)),
        'mean_score': float(np.mean(scores)),
    }


def benchmark_inference_latency(model, H: float, t_max: float,
                                n_trials: int = 1000) -> dict:
    """Benchmark single-point inference latency.

    Target: < 10ms per prediction for real-time use.

    Returns:
        dict with 'mean_ms', 'std_ms', 'p50_ms', 'p99_ms', 'n_trials'
    """
    model.eval()
    device = next(model.parameters()).device
    latencies = []

    for _ in range(10):
        _ = predict(model, 2.0, 30.0, H, t_max)

    with torch.no_grad():
        for _ in range(n_trials):
            z_val = np.random.uniform(0, H)
            t_val = np.random.uniform(0, t_max)
            z_t = torch.tensor([z_val / H], dtype=torch.float32, device=device)
            t_t = torch.tensor([t_val / t_max], dtype=torch.float32, device=device)
            t0 = time.perf_counter()
            _ = model(z_t, t_t)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000)

    latencies = np.array(latencies)
    return {
        'mean_ms': float(np.mean(latencies)),
        'std_ms': float(np.std(latencies)),
        'p50_ms': float(np.percentile(latencies, 50)),
        'p99_ms': float(np.percentile(latencies, 99)),
        'n_trials': n_trials,
    }
