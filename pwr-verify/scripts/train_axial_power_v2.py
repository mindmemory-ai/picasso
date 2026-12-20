"""Retrain AxialPowerPINN with real Xe/I physics coupling from simulator.

Replaces the v1 synthetic data (toy 30s sine oscillations) with simulator-driven
data that includes authentic Xe-135/I-135 dynamics, extended time domain (1 hour),
and Xe-tilt physics constraints in the PDE loss.

Usage:
    python scripts/train_axial_power_v2.py

Output:
    Checkpoints saved to src/pinn_framework/models/axial_power/checkpoints/
"""
import sys
import os

# Ensure project root and modules are importable
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_project_root, 'src'))
sys.path.insert(0, os.path.join(_project_root, 'src', 'simulator'))

from pinn_framework.registry import ModelRegistry


def main():
    print("=" * 60)
    print("AxialPowerPINN v2 — Retraining with Xe/I Physics")
    print("=" * 60)

    # Load model, trainer, config via registry
    model, trainer, config = ModelRegistry.create('axial_power_pinn')

    print(f"\nConfig:")
    print(f"  Model: {type(model).__name__}")
    print(f"  Trainer: {type(trainer).__name__}")
    print(f"  t_span: {config.training.t_span}")
    print(f"  n_epochs: {config.training.n_epochs}")
    print(f"  batch_size: {config.training.batch_size}")
    print(f"  lambda_xe: {config.physics.get('lambda_Xe', 2.09e-5)}")
    print(f"  alpha_tilt: {config.physics.get('alpha_tilt', 0.15)}")

    print(f"\nGenerating training data from PWR simulator...")
    print(f"  (This runs multiple simulations with Xe-exciting perturbations)")

    result = trainer.train()

    print(f"\nTraining complete:")
    print(f"  Best epoch: {result.get('best_epoch', 'N/A')}")
    print(f"  Best RMSE:  {result.get('best_metric', 0.0):.6f}")
    print(f"  Total epochs: {result.get('total_epochs', 'N/A')}")

    print(f"\nCheckpoints saved to:")
    ckpt_dir = os.path.join(os.path.dirname(__file__), '..', 'src',
                            'pinn_framework', 'models', 'axial_power', 'checkpoints')
    print(f"  {os.path.abspath(ckpt_dir)}")

    # After retraining, update PinnEngine t_max from 30.0 → t_span[1]
    print(f"\nReminder: update PinnEngine axial physics dict:")
    print(f"  t_max: {config.training.t_span[1]} (currently 30.0 for v1 checkpoint)")


if __name__ == "__main__":
    main()
