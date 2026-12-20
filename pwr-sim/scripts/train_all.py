#!/usr/bin/env python3
"""Unified training entry script for all PINN models.

Usage:
    python scripts/train_all.py --model neutronics
    python scripts/train_all.py --model neutronics --dry-run
    python scripts/train_all.py --model all --gpu 0
"""
import argparse
import sys
import os

# Add src/ to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

MODELS = ['neutronics', 'heat_conduction', 'thermal_hydraulic',
          'steam_generator', 'turbine']


def main():
    parser = argparse.ArgumentParser(description='PWR-SIM PINN Training')
    parser.add_argument('--model', type=str, required=True,
                        choices=MODELS + ['all'],
                        help='Which PINN model to train')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print config summary without training')
    parser.add_argument('--config', type=str, default=None,
                        help='Override default config file path')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU device ID (default: 0)')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override n_epochs from config')
    args = parser.parse_args()

    models_to_train = MODELS if args.model == 'all' else [args.model]

    for model_name in models_to_train:
        config_path = args.config or \
            f'configs/pinn/{model_name}.yaml'

        if args.dry_run:
            print(f"[DRY-RUN] Would train {model_name}")
            print(f"  Config: {config_path}")
            print(f"  GPU: {args.gpu}")
            if args.epochs:
                print(f"  Epochs: {args.epochs}")
            print(f"  Status: Config file {'EXISTS' if os.path.exists(config_path) else 'NOT FOUND'}")
            continue

        if not os.path.exists(config_path):
            print(f"Error: Config file not found: {config_path}")
            print(f"Hint: Create {config_path} with model, training, checkpoint sections")
            sys.exit(1)

        print(f"Training {model_name}...")
        print(f"  Config: {config_path}")
        print(f"  GPU: {args.gpu}")
        # Phase 1+: real training logic here
        print(f"  [TODO] Real training not implemented in Phase 0")

    if args.dry_run:
        print("\n[Dry-run complete. Use without --dry-run to start training.]")


if __name__ == '__main__':
    main()
