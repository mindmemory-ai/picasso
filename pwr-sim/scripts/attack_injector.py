#!/usr/bin/env python3
"""Standalone Modbus attack injection CLI tool.

Reads attack profiles from YAML files and executes Modbus register
manipulations (freeze, ramp, offset, noise) against a running pwr-sim
Modbus server.

Usage:
    python attack_injector.py --profile rod_ejection
    python attack_injector.py --profile feedwater_freeze --duration 60
    python attack_injector.py --list
"""
import argparse
import sys
import os
import time
import yaml
from pathlib import Path
from dataclasses import dataclass


PROJ_ROOT = Path(__file__).resolve().parent.parent
ATTACK_DIR = PROJ_ROOT / 'configs' / 'attacks'


@dataclass
class AttackProfile:
    name: str
    description: str = ''
    attack_type: str = 'control'  # 'control' | 'monitor'
    target_register: int = 40001
    attack_function: str = 'freeze'  # 'freeze' | 'ramp' | 'offset' | 'noise'
    start_value: float = 0.0
    ramp_rate: float = 0.0
    offset_value: float = 0.0
    noise_amplitude: float = 0.0
    duration: float = 30.0
    register_type: str = 'holding'  # 'holding' | 'input'


def load_profile(name: str) -> AttackProfile:
    """Load an attack profile from YAML file."""
    path = ATTACK_DIR / f'{name}.yaml'
    if not path.exists():
        raise FileNotFoundError(f'Attack profile not found: {path}')

    with open(path) as f:
        data = yaml.safe_load(f)

    return AttackProfile(
        name=data.get('name', name),
        description=data.get('description', ''),
        attack_type=data.get('attack_type', 'control'),
        target_register=data.get('target_register', 40001),
        attack_function=data.get('attack_function', 'freeze'),
        start_value=data.get('start_value', 0.0),
        ramp_rate=data.get('ramp_rate', 0.0),
        offset_value=data.get('offset_value', 0.0),
        noise_amplitude=data.get('noise_amplitude', 0.0),
        duration=data.get('duration', 30.0),
        register_type=data.get('register_type', 'holding'),
    )


def list_profiles():
    """List all available attack profiles."""
    profiles = sorted(ATTACK_DIR.glob('*.yaml'))
    if not profiles:
        print('No attack profiles found in', ATTACK_DIR)
        return

    print(f'Available attack profiles ({len(profiles)}):')
    print('-' * 60)
    for p in profiles:
        with open(p) as f:
            data = yaml.safe_load(f)
        name = data.get('name', p.stem)
        desc = data.get('description', '')
        atype = data.get('attack_type', 'control')
        func = data.get('attack_function', 'freeze')
        reg = data.get('target_register', '?')
        print(f'  {name:<30s} [{atype}] {func} @ {reg}')
        print(f'    {desc}')
    print('-' * 60)


def execute_attack(profile: AttackProfile, modbus_host: str = '127.0.0.1',
                   modbus_port: int = 502, dry_run: bool = False):
    """Execute an attack profile against the Modbus server.

    In Phase 0-2, this prints the attack plan without actual Modbus
    communication. Phase 4 adds real pymodbus write operations.
    """
    print(f'Attack Profile: {profile.name}')
    print(f'  Type:        {profile.attack_type}')
    print(f'  Function:    {profile.attack_function}')
    print(f'  Register:    {profile.target_register} ({profile.register_type})')
    print(f'  Duration:    {profile.duration}s')
    print(f'  Target:      {modbus_host}:{modbus_port}')

    if profile.attack_function == 'freeze':
        print(f'  Action:      FREEZE register at {profile.start_value}')
    elif profile.attack_function == 'ramp':
        print(f'  Action:      RAMP from {profile.start_value} '
              f'at {profile.ramp_rate}/s')
    elif profile.attack_function == 'offset':
        print(f'  Action:      OFFSET by {profile.offset_value}')
    elif profile.attack_function == 'noise':
        print(f'  Action:      NOISE with amplitude {profile.noise_amplitude}')

    if dry_run:
        print('\n[Dry run — no Modbus communication]')
        return

    print('\n[Modbus communication not yet implemented — Phase 4]')
    print('Attack plan loaded successfully.')


def main():
    parser = argparse.ArgumentParser(
        description='PWR-SIM Attack Injector — Modbus attack CLI')
    parser.add_argument('--profile', '-p', type=str,
                        help='Attack profile name (without .yaml extension)')
    parser.add_argument('--list', '-l', action='store_true',
                        help='List all available attack profiles')
    parser.add_argument('--duration', '-d', type=float,
                        help='Override attack duration (seconds)')
    parser.add_argument('--host', type=str, default='127.0.0.1',
                        help='Modbus server host (default: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=502,
                        help='Modbus server port (default: 502)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print attack plan without execution')

    args = parser.parse_args()

    if args.list:
        list_profiles()
        return

    if not args.profile:
        parser.print_help()
        print('\nError: --profile is required (or use --list)')
        sys.exit(1)

    try:
        profile = load_profile(args.profile)
    except FileNotFoundError as e:
        print(f'Error: {e}')
        sys.exit(1)

    if args.duration:
        profile.duration = args.duration

    execute_attack(profile, modbus_host=args.host,
                   modbus_port=args.port, dry_run=args.dry_run)


if __name__ == '__main__':
    main()
