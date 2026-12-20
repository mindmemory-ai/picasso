#!/usr/bin/env python3
"""Attack injection CLI — run attack scenarios against the PWR simulator.

Usage:
    # List available scenarios
    python scripts/run_attack.py --list

    # Run a specific scenario
    python scripts/run_attack.py configs/attacks/rod_ramp.yaml

    # Run with real PINN models
    python scripts/run_attack.py configs/attacks/rod_ramp.yaml --device cpu

    # Run with custom steps
    python scripts/run_attack.py configs/attacks/feedwater_freeze.yaml --steps 100

    # Export results to JSON for pwr-verify consumption
    python scripts/run_attack.py configs/attacks/coordinated.yaml -o results.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def list_scenarios(attacks_dir: str):
    """Print available attack scenarios."""
    path = Path(attacks_dir)
    if not path.exists():
        print(f"No attack scenarios found in {attacks_dir}")
        return

    yamls = sorted(path.glob("*.yaml"))
    if not yamls:
        print("No YAML files found")
        return

    import yaml
    print(f"{'Name':<35} {'Description'}")
    print("-" * 70)
    for yf in yamls:
        try:
            cfg = yaml.safe_load(open(yf))
            name = cfg.get("name", yf.stem)
            desc = cfg.get("description", "")[:50]
            print(f"{name:<35} {desc}")
        except Exception:
            print(f"{yf.stem:<35} (parse error)")


def run_attack(scenario_path: str, device: str = "cpu",
               output_json: str = None):
    """Run an attack scenario and optionally export results."""
    from orchestrator import Orchestrator
    from attack.injector import AttackInjector

    # Resolve config path
    proj_root = os.path.join(os.path.dirname(__file__), "..")
    config_path = os.path.join(proj_root, "configs", "default.yaml")

    if not os.path.exists(config_path):
        print(f"Config not found: {config_path}")
        sys.exit(1)

    if not os.path.exists(scenario_path):
        print(f"Scenario not found: {scenario_path}")
        sys.exit(1)

    print(f"Loading orchestrator (device={device})...")
    orch = Orchestrator(config_path, device=device)
    inj = AttackInjector(orch)

    print(f"Running scenario: {scenario_path}")
    results = inj.run_scenario(scenario_path)

    # Print summary
    snap = orch.get_snapshot()
    print(f"\nFinal state (t={len(results) * orch.dt:.1f}s):")
    print(f"  P_th    = {snap.P_th:.0f} MW")
    print(f"  T_F_avg = {snap.T_F_avg:.0f} K")
    print(f"  T_M_avg = {snap.T_M_avg:.0f} K")
    print(f"  T_out   = {snap.T_out:.0f} K")
    print(f"  P_SG    = {snap.P_SG:.2f} MPa")
    print(f"  P_elec  = {snap.P_elec:.0f} MWe")
    print(f"  m_dot_s = {snap.m_dot_steam:.0f} kg/s")
    print(f"  converged: {snap.converged}, iter={snap.iter_count}")
    if snap.alarms:
        print(f"  ALARMS: {snap.alarms}")

    # Export JSON
    if output_json:
        export = {
            "scenario": os.path.basename(scenario_path),
            "dt": orch.dt,
            "steps": len(results),
            "final_state": snap.to_dict(),
            "timeline": [
                {"i": i, "t": r["t"],
                 "P_th": r["snapshot"]["P_th"],
                 "P_elec": r["snapshot"]["P_elec"],
                 "T_F_avg": r["snapshot"]["T_F_avg"],
                 "T_out": r["snapshot"]["T_out"],
                 "monitor_overrides": r["monitor_overrides"],
                 "active_tampers": r["active_tampers"]}
                for i, r in enumerate(results)
            ],
        }
        with open(output_json, "w") as f:
            json.dump(export, f, indent=2)
        print(f"\nResults exported to {output_json}")


def main():
    parser = argparse.ArgumentParser(
        description="PWR-SIM Attack Injection CLI")
    parser.add_argument("scenario", nargs="?", default=None,
                        help="Path to attack scenario YAML")
    parser.add_argument("--list", action="store_true",
                        help="List available attack scenarios")
    parser.add_argument("--device", default="cpu",
                        help="Device for PINN inference (cpu/cuda)")
    parser.add_argument("-o", "--output", default=None,
                        help="Export results to JSON file")
    parser.add_argument("--attacks-dir",
                        default=os.path.join(os.path.dirname(__file__),
                                             "..", "configs", "attacks"),
                        help="Path to attack scenarios directory")

    args = parser.parse_args()

    if args.list:
        list_scenarios(args.attacks_dir)
        return

    if not args.scenario:
        parser.print_help()
        print("\nUse --list to see available scenarios.")
        sys.exit(1)

    run_attack(args.scenario, device=args.device, output_json=args.output)


if __name__ == "__main__":
    main()
