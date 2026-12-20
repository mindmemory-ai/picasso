"""Train SGUtubePINN on SG U-tube counter-flow heat transfer data.

Uses SGUtubeSolver to generate fine-grid training data from PWR simulator.
Architecture: Fourier Feature + Modified MLP + Dual Output (~400K params).

Usage:
    python scripts/train_sg_utube.py
"""
import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_project_root, 'src'))
sys.path.insert(0, os.path.join(_project_root, 'src', 'simulator'))

from pinn_framework.registry import ModelRegistry


def main():
    print("=" * 60)
    print("SGUtubePINN — U-Tube Counter-Flow Heat Transfer Training")
    print("=" * 60)

    model, trainer, config = ModelRegistry.create('sg_utube_pinn')

    print(f"\nConfig:")
    print(f"  Model: {type(model).__name__}")
    print(f"  L_tube: {config.physics.get('L_tube', 20.0)} m")
    print(f"  t_span: {config.training.t_span}")
    print(f"  n_epochs: {config.training.n_epochs}")
    print(f"  batch_size: {config.training.batch_size}")

    print(f"\nGenerating training data from SGUtubeSolver + PWR simulator...")
    result = trainer.train()

    print(f"\nTraining complete:")
    print(f"  Best epoch: {result.get('best_epoch', 'N/A')}")
    print(f"  Best RMSE:  {result.get('best_metric', 0.0):.4f} K")
    print(f"  Total epochs: {result.get('total_epochs', 'N/A')}")


if __name__ == "__main__":
    main()
