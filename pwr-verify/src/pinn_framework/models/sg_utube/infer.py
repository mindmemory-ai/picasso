"""Inference helpers for SGUtubePINN."""
import torch
import numpy as np
import time


def predict(model, x_norm, t_norm, device='cpu'):
    """Predict T_p and T_s at given (x,t) points."""
    model.eval()
    with torch.no_grad():
        x_t = torch.as_tensor(x_norm, dtype=torch.float32, device=device)
        t_t = torch.as_tensor(t_norm, dtype=torch.float32, device=device)
        output = model(x_t, t_t)
        return output['T_p'].cpu().numpy(), output['T_s'].cpu().numpy()


def predict_utube_profile(model, L_tube, t_sim, t_max, n_points=100,
                          device='cpu'):
    """Generate T_p(x) and T_s(x) profiles along the U-tube at time t_sim.

    Args:
        model: SGUtubePINN instance
        L_tube: tube length [m]
        t_sim: simulation time [s]
        t_max: max time for normalization
        n_points: number of spatial points

    Returns:
        x, T_p, T_s arrays
    """
    x = np.linspace(0, L_tube, n_points)
    x_n = x / L_tube
    t_n = np.full(n_points, min(t_sim, t_max) / t_max)

    T_p, T_s = predict(model, x_n, t_n, device)
    return x, T_p, T_s


def compute_utube_anomaly_scores(model, T_meas, x_positions, t_sim,
                                  L_tube, t_max, device='cpu'):
    """Compute per-position anomaly scores along the U-tube.

    Args:
        model: SGUtubePINN instance
        T_meas: measured T_p values at x_positions
        x_positions: positions where measurements exist [m]
        t_sim: current simulation time [s]
        L_tube, t_max: normalization constants

    Returns:
        deviations at each measurement position [K]
    """
    t_n = np.full_like(x_positions, min(t_sim, t_max) / t_max, dtype=np.float32)
    x_n = (np.asarray(x_positions, dtype=np.float32) / L_tube)

    T_p_pred, _ = predict(model, x_n, t_n, device)
    deviations = np.abs(np.asarray(T_meas) - T_p_pred)
    return deviations


def benchmark_utube_inference(model, device='cpu', n_points=100, n_runs=100):
    """Measure inference latency for U-tube profile prediction."""
    x_n = torch.rand(n_points, device=device)
    t_n = torch.rand(n_points, device=device)

    model.eval()
    # Warm-up
    with torch.no_grad():
        for _ in range(10):
            _ = model(x_n, t_n)

    if device == 'cuda':
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            _ = model(x_n, t_n)
    if device == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    return elapsed / n_runs * 1000  # ms per inference
