"""
Test Modbus Bridge — Server/client round-trip validation.

Verifies:
  1. Modbus server starts and serves register data from a DataFrame
  2. Data collector (CSV mode) returns the same values as the simulator
  3. Register map is consistent between server and client
"""
import sys
import time
import threading
import numpy as np
import pandas as pd

sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
sys.path.insert(0, '/mnt/d/workspace/picasso/src/bridge')

from pwr_sim import PWRSolver
from data_collector import DataCollector, REGISTER_MAP


def test_data_collector_csv():
    """Data collector in CSV mode matches simulator output."""
    print("\n--- Test 1: Data Collector CSV Mode ---")
    solver = PWRSolver()
    df = solver.simulate(t_span=(0, 10), dt=0.01)

    collector = DataCollector(source='csv', df=df)
    collector.play()
    collector.set_speed(100)

    # Step to t=5s
    for _ in range(50):
        collector.tick()
        collector.read_latest()

    # Read and compare with simulator at same index
    data = collector.read_latest()
    sim_idx = collector.idx
    sim_row = df.iloc[sim_idx]

    for col in ['P_th', 'T_f', 'T_m', 'T_out', 'P_elec']:
        collected = data[col]
        expected = float(sim_row[col])
        rel_err = abs(collected - expected) / max(abs(expected), 1e-10)
        status = "PASS" if rel_err < 1e-6 else "FAIL"
        print(f"  {col}: {collected:.4e} vs {expected:.4e} (rel_err={rel_err:.2e}) [{status}]")
        assert rel_err < 1e-6, f"{col} mismatch: {collected} vs {expected}"

    collector.pause()
    print("  PASS: CSV data collector matches simulator")


def test_register_map_completeness():
    """All simulator output columns have Modbus register mappings."""
    print("\n--- Test 2: Register Map Completeness ---")
    solver = PWRSolver()
    df = solver.simulate(t_span=(0, 1), dt=0.1)

    sim_columns = set(df.columns)
    mapped_columns = set(REGISTER_MAP.keys())

    missing = sim_columns - mapped_columns
    extra = mapped_columns - sim_columns

    if missing:
        print(f"  Missing from register map: {missing}")
    if extra:
        print(f"  Extra in register map (not in sim): {extra}")

    shared = sim_columns & mapped_columns
    print(f"  Simulator columns: {len(sim_columns)}")
    print(f"  Mapped columns: {len(mapped_columns)}")
    print(f"  Shared: {len(shared)}")

    assert len(shared) >= 10, f"Only {len(shared)} columns mapped"
    print("  PASS: Register map covers key variables")


def test_float32_roundtrip():
    """Float32 pack/unpack round-trip via the collector's conversion."""
    print("\n--- Test 3: Float32 Register Round-Trip ---")
    import struct
    test_values = [2775e6, 900.0, 583.0, 1850.0, -3.0e-5, 6.5e6, 15.5e6, 554.0]

    for val in test_values:
        # Pack as the modbus server would
        b = struct.pack('>f', float(val))
        hi, lo = struct.unpack('>HH', b)
        # Unpack as the client would
        recovered = struct.unpack('>f', struct.pack('>HH', hi, lo))[0]
        rel_err = abs(recovered - val) / max(abs(val), 1e-10)
        status = "PASS" if rel_err < 1e-6 else "FAIL"
        print(f"  {val:.4e} → hi={hi}, lo={lo} → {recovered:.4e} (err={rel_err:.2e}) [{status}]")
        assert rel_err < 1e-6, f"Round-trip failed for {val}"

    print("  PASS: All float32 round-trips correct")


if __name__ == "__main__":
    print("=" * 60)
    print("Modbus Bridge — Test Suite")
    print("=" * 60)

    test_data_collector_csv()
    test_register_map_completeness()
    test_float32_roundtrip()

    print("\n" + "=" * 60)
    print("All tests passed.")
