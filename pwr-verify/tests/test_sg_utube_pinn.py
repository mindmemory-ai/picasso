"""Test SGUtubePINN — Phase 4 model validation.

Verifies:
  1. Model instantiation and parameter count
  2. Forward pass produces correct output shapes
  3. Output values in expected temperature ranges
  4. Registry integration
  5. predict() inference helper
  6. predict_utube_profile() returns correct shapes
  7. Benchmark runs without error
"""
import sys
import numpy as np
import pytest
import os
import torch

sys.path.insert(0, '/mnt/d/workspace/picasso/src')
sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')


def test_model_instantiation():
    """SGUtubePINN creates with correct param count."""
    print("\n--- Test 1: Model Instantiation ---")
    from pinn_framework.models.sg_utube.model import SGUtubePINN

    model = SGUtubePINN(n_frequencies=6, hidden_dim=128, n_layers=8)
    n_params = sum(p.numel() for p in model.parameters())
    assert 100_000 <= n_params <= 250_000, f"Param count {n_params} out of expected range"
    print(f"  PASS: {n_params} parameters")


def test_forward_pass_shapes():
    """Forward pass produces correct output dict with T_p and T_s."""
    print("\n--- Test 2: Forward Pass Shapes ---")
    from pinn_framework.models.sg_utube.model import SGUtubePINN

    model = SGUtubePINN(n_frequencies=6, hidden_dim=128, n_layers=8)
    model.eval()

    x = torch.rand(100)
    t = torch.rand(100)
    with torch.no_grad():
        output = model(x, t)

    assert 'T_p' in output, "Missing 'T_p' in output"
    assert 'T_s' in output, "Missing 'T_s' in output"
    assert output['T_p'].shape == (100,), f"T_p shape: {output['T_p'].shape}"
    assert output['T_s'].shape == (100,), f"T_s shape: {output['T_s'].shape}"
    print(f"  PASS: T_p shape={output['T_p'].shape}, T_s shape={output['T_s'].shape}")


def test_output_value_ranges():
    """Outputs should be in physically reasonable temperature ranges."""
    print("\n--- Test 3: Output Value Ranges ---")
    from pinn_framework.models.sg_utube.model import SGUtubePINN

    model = SGUtubePINN(n_frequencies=6, hidden_dim=128, n_layers=8)
    model.eval()

    x = torch.rand(100)
    t = torch.rand(100)
    with torch.no_grad():
        output = model(x, t)

    T_p = output['T_p'].numpy()
    T_s = output['T_s'].numpy()

    # With offsets, T_p should be ~540-600K, T_s ~500-560K
    assert 500 < T_p.mean() < 650, f"T_p mean={T_p.mean():.1f} out of expected range"
    assert 480 < T_s.mean() < 600, f"T_s mean={T_s.mean():.1f} out of expected range"
    # T_p should generally be higher than T_s at most positions
    assert T_p.mean() > T_s.mean(), "T_p should be warmer than T_s on average"
    print(f"  PASS: T_p mean={T_p.mean():.1f}K, T_s mean={T_s.mean():.1f}K")


def test_registry_integration():
    """sg_utube_pinn is registered in ModelRegistry."""
    print("\n--- Test 4: Registry Integration ---")
    from pinn_framework.registry import ModelRegistry

    entry = ModelRegistry.get('sg_utube_pinn')
    assert entry is not None, "sg_utube_pinn not found in registry"
    assert 'model_cls' in entry
    assert 'trainer_cls' in entry
    assert entry['trainer_cls'] is not None
    print(f"  PASS: {entry['description']}")


def test_predict_inference():
    """predict() returns numpy arrays of correct shape."""
    print("\n--- Test 5: predict() Inference ---")
    from pinn_framework.models.sg_utube.model import SGUtubePINN
    from pinn_framework.models.sg_utube.infer import predict

    model = SGUtubePINN(n_frequencies=6, hidden_dim=128, n_layers=8)
    model.eval()

    x_n = np.linspace(0, 1, 10, dtype=np.float32)
    t_n = np.full(10, 0.5, dtype=np.float32)
    T_p, T_s = predict(model, x_n, t_n)

    assert T_p.shape == (10,)
    assert T_s.shape == (10,)
    assert isinstance(T_p, np.ndarray)
    print(f"  PASS: T_p shape={T_p.shape}, T_s shape={T_s.shape}")


def test_predict_utube_profile():
    """predict_utube_profile returns correct shapes for visualization."""
    print("\n--- Test 6: predict_utube_profile ---")
    from pinn_framework.models.sg_utube.model import SGUtubePINN
    from pinn_framework.models.sg_utube.infer import predict_utube_profile

    model = SGUtubePINN(n_frequencies=6, hidden_dim=128, n_layers=8)
    model.eval()

    x, T_p, T_s = predict_utube_profile(model, L_tube=20.0, t_sim=30.0,
                                         t_max=60.0, n_points=50)

    assert len(x) == 50
    assert len(T_p) == 50
    assert len(T_s) == 50
    assert x[0] == 0.0
    assert x[-1] == 20.0
    print(f"  PASS: x=[{x[0]:.0f}, {x[-1]:.0f}], T_p shape={T_p.shape}")


def test_benchmark_runs():
    """Benchmark runs without error and returns positive time."""
    print("\n--- Test 7: Benchmark Runs ---")
    from pinn_framework.models.sg_utube.model import SGUtubePINN
    from pinn_framework.models.sg_utube.infer import benchmark_utube_inference

    model = SGUtubePINN(n_frequencies=6, hidden_dim=128, n_layers=8)
    model.eval()

    latency_ms = benchmark_utube_inference(model, device='cpu', n_points=50, n_runs=20)
    assert latency_ms > 0, f"Latency should be positive, got {latency_ms}"
    assert latency_ms < 500, f"Latency {latency_ms:.1f}ms seems too high"
    print(f"  PASS: {latency_ms:.2f} ms per inference")


if __name__ == "__main__":
    print("=" * 60)
    print("SG U-Tube PINN — Test Suite")
    print("=" * 60)
    test_model_instantiation()
    test_forward_pass_shapes()
    test_output_value_ranges()
    test_registry_integration()
    test_predict_inference()
    test_predict_utube_profile()
    test_benchmark_runs()
    print("\n" + "=" * 60)
    print("All tests passed.")
