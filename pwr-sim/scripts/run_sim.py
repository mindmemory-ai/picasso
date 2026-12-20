#!/usr/bin/env python3
"""PWR-SIM simulation entry script.

Usage:
    python scripts/run_sim.py --config configs/default.yaml
    python scripts/run_sim.py --config configs/default.yaml --duration 60 --dt 0.1
    python scripts/run_sim.py --config configs/default.yaml --output outputs/run.csv
    python scripts/run_sim.py --config configs/default.yaml --modbus
"""
import argparse
import csv
import dataclasses
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from orchestrator import Orchestrator
from state_snapshot import StateSnapshot


def main():
    parser = argparse.ArgumentParser(description='PWR-SIM Simulation Runner')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                        help='Path to YAML config file')
    parser.add_argument('--duration', type=float, default=None,
                        help='Simulation duration [s] (overrides config)')
    parser.add_argument('--dt', type=float, default=None,
                        help='Time step [s] (overrides config)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output CSV file path')
    parser.add_argument('--modbus', action='store_true',
                        help='Start Modbus TCP server (passive: step in main loop)')
    parser.add_argument('--modbus-auto', action='store_true',
                        help='Start Modbus server with auto-step background thread')
    args = parser.parse_args()

    # Resolve config path
    config_path = args.config
    if not os.path.isabs(config_path):
        # Try relative to project root
        project_root = os.path.join(os.path.dirname(__file__), '..')
        config_path = os.path.join(project_root, config_path)
    config_path = os.path.abspath(config_path)

    if not os.path.exists(config_path):
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)

    print(f"Loading config: {config_path}")
    orch = Orchestrator(config_path)

    duration = args.duration or orch.max_time
    if args.dt is not None:
        orch.dt = args.dt
    dt = orch.dt

    # Modbus server
    modbus = None
    if args.modbus or args.modbus_auto:
        from bridge.modbus_server import ModbusServer
        modbus_cfg = orch.modbus_config
        modbus = ModbusServer(orch, host=modbus_cfg.get('host', '0.0.0.0'),
                              port=modbus_cfg.get('port', 5020))
        auto = args.modbus_auto
        modbus.start(auto_step=auto)
        mode = "auto-step background" if auto else "passive (manual step)"
        print(f"Modbus server running on {modbus_cfg.get('host', '0.0.0.0')}:{modbus_cfg.get('port', 5020)} ({mode})")

    # --modbus-auto: step loop runs in background, main thread waits
    if args.modbus_auto:
        print("Auto-step mode: simulation running in background. Press Ctrl+C to stop.")
        try:
            while True:
                snap = orch.get_snapshot()
                print(f"\rt={snap.t:.1f}s  P_th={snap.P_th:.0f}MW  "
                      f"P_elec={snap.P_elec:.0f}MWe  "
                      f"converged={snap.converged}  ", end='', flush=True)
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("\nShutting down...")
        if modbus:
            modbus.stop()
        orch.pause()
        return

    # Output file
    output_path = args.output or os.path.join(
        os.path.dirname(__file__), '..', 'outputs',
        f"sim_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    if not os.path.isabs(output_path):
        output_path = os.path.join(
            os.path.dirname(__file__), '..', output_path)
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Run simulation loop
    steps = int(duration / dt)
    print(f"Starting simulation: {duration}s, dt={dt}s, {steps} steps")
    print(f"Output: {output_path}")

    orch.start()
    t0 = time.time()

    fieldnames = [f.name for f in dataclasses.fields(StateSnapshot)]

    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for i in range(steps):
            snap = orch.step()

            # Flatten alarms to string for CSV
            row = snap.to_dict()
            row['alarms'] = '|'.join(snap.alarms) if snap.alarms else ''
            writer.writerow(row)

            # Sync Modbus output registers
            if modbus:
                modbus.update_outputs()

            if i % 100 == 0 and i > 0:
                elapsed = time.time() - t0
                rt_factor = (i * dt) / elapsed if elapsed > 0 else 0
                print(f"  t={snap.t:.1f}s  P_th={snap.P_th:.0f}MW  "
                      f"P_elec={snap.P_elec:.0f}MWe  "
                      f"real-time={rt_factor:.1f}x")

    elapsed = time.time() - t0
    print(f"Simulation complete: {steps} steps in {elapsed:.1f}s "
          f"({steps * dt / elapsed:.1f}x real-time)")
    print(f"Output saved to: {output_path}")

    if modbus:
        modbus.stop()

    orch.pause()


if __name__ == '__main__':
    main()
