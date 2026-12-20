#!/usr/bin/env python3
"""Transient smoke training — 5 PINN models, transfer-learning from steady-state.

Loads existing best_model.pth checkpoints, retrains 1-2 epochs with
time-dependent PDE terms active, and saves as best_model_transient.pth.

The neutronics model is the only one whose PDE changed (steady → transient
with ∂/∂t terms).  The other 4 models already have transient PDEs and just
need a smoke validation pass.

Usage:
    python scripts/retrain_transient.py [--epochs 2] [--device cpu]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


MODELS = [
    {
        'name': 'neutronics',
        'module': 'pinn_models.neutronics.model_3d',
        'model_cls': 'Neutronics3DPINN',
        'trainer_module': 'pinn_models.neutronics.trainer_3d',
        'trainer_cls': 'Neutronics3DTrainer',
        'pde_module': 'pinn_models.neutronics.pde_3d',
        'pde_cls': 'Diffusion3DTwoGroup',
        'ckpt': 'models/neutronics/best_model.pth',
        'config': 'src/pinn_models/neutronics/config.yaml',
        'output': 'models/neutronics/best_model_transient.pth',
        'note': 'NEW: transient PDE (∂φ/∂t, ∂Cᵢ/∂t)',
    },
    {
        'name': 'heat_conduction',
        'module': 'pinn_models.heat_conduction.model',
        'model_cls': 'HeatConductionPINN',
        'trainer_module': 'pinn_models.heat_conduction.trainer',
        'trainer_cls': 'HeatConductionTrainer',
        'pde_module': 'pinn_models.heat_conduction.pde',
        'pde_cls': 'HeatConductionPDE',
        'ckpt': 'models/heat_conduction/best_model.pth',
        'config': 'src/pinn_models/heat_conduction/config.yaml',
        'output': 'models/heat_conduction/best_model_transient.pth',
        'note': 'already transient (∂T_F/∂t) — smoke only',
    },
    {
        'name': 'thermal_hydraulic',
        'module': 'pinn_models.thermal_hydraulic.model',
        'model_cls': 'ThermalHydraulicPINN',
        'trainer_module': 'pinn_models.thermal_hydraulic.trainer',
        'trainer_cls': 'ThermalHydraulicTrainer',
        'pde_module': 'pinn_models.thermal_hydraulic.pde',
        'pde_cls': 'ThermalHydraulicPDE',
        'ckpt': 'models/thermal_hydraulic/best_model.pth',
        'config': 'src/pinn_models/thermal_hydraulic/config.yaml',
        'output': 'models/thermal_hydraulic/best_model_transient.pth',
        'note': 'already transient (∂T_M/∂t) — smoke only',
    },
    {
        'name': 'steam_generator',
        'module': 'pinn_models.steam_generator.model',
        'model_cls': 'SteamGeneratorPINN',
        'trainer_module': 'pinn_models.steam_generator.trainer',
        'trainer_cls': 'SteamGeneratorTrainer',
        'pde_module': 'pinn_models.steam_generator.pde',
        'pde_cls': 'SteamGeneratorPDE',
        'ckpt': 'models/steam_generator/best_model.pth',
        'config': 'src/pinn_models/steam_generator/config.yaml',
        'output': 'models/steam_generator/best_model_transient.pth',
        'note': 'already transient (∂T_SG/∂t) — smoke only',
    },
    {
        'name': 'turbine',
        'module': 'pinn_models.turbine.model',
        'model_cls': 'TurbinePINN',
        'trainer_module': 'pinn_models.turbine.trainer',
        'trainer_cls': 'TurbineTrainer',
        'pde_module': 'pinn_models.turbine.pde',
        'pde_cls': 'TurbinePDE',
        'ckpt': 'models/turbine/best_model.pth',
        'config': 'src/pinn_models/turbine/config.yaml',
        'output': 'models/turbine/best_model_transient.pth',
        'note': 'already transient (dP_elec/dt) — smoke only',
    },
]


def train_one(spec, epochs: int, device: str):
    """Train one model for the given number of epochs."""
    import torch
    import importlib

    proj_root = os.path.join(os.path.dirname(__file__), '..')

    # Dynamically import model and trainer classes
    mod = importlib.import_module(spec['module'])
    model_cls = getattr(mod, spec['model_cls'])
    trainer_mod = importlib.import_module(spec['trainer_module'])
    trainer_cls = getattr(trainer_mod, spec['trainer_cls'])

    # Load config
    import yaml
    config_path = os.path.join(proj_root, spec['config'])
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    model_cfg = cfg.get('model', {})
    train_cfg = cfg.get('training', {})

    # Use orchestrator MODEL_SPECS kwargs to match saved checkpoint shapes
    base_kwargs = {
        'hidden_dim': 64, 'n_layers': 4, 'activation': 'silu',
        'n_frequencies': 6, 'n_time_freq': 4,
    }
    # Turbine has no Fourier features
    if spec['name'] == 'turbine':
        model_kwargs = {k: v for k, v in base_kwargs.items()
                        if k in ('hidden_dim', 'n_layers', 'activation', 'n_time_freq')}
    else:
        model_kwargs = dict(base_kwargs)

    model = model_cls(**model_kwargs)

    # Load existing steady-state weights (transfer learning)
    ckpt_path = os.path.join(proj_root, spec['ckpt'])
    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location=device)
        # Handle wrapped checkpoints
        if 'model_state_dict' in state:
            state = state['model_state_dict']
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            print(f"  {spec['name']}: {len(missing)} missing keys (new transient params)")
        print(f"  Loaded existing weights from {spec['ckpt']}")
    else:
        print(f"  WARNING: checkpoint not found: {ckpt_path} — training from scratch")

    model = model.to(device)

    # Build PDE
    pde = None
    pde_module = spec.get('pde_module')
    pde_cls_name = spec.get('pde_cls')
    if pde_module and pde_cls_name:
        pde_mod = importlib.import_module(pde_module)
        pde_cls = getattr(pde_mod, pde_cls_name)
        pde = pde_cls()

    # Build trainer
    trainer = trainer_cls(
        model=model,
        pde=pde,
        config=cfg,
        device=device,
    )
    trainer.n_epochs = epochs
    # Also update lr_schedule T_max to match
    if hasattr(trainer, 'scheduler') and hasattr(trainer.scheduler, 'T_max'):
        trainer.scheduler.T_max = epochs

    print(f"  {spec['name']}: {spec['note']}")
    print(f"  Training {epochs} epoch(s) on {device}...")

    t0 = time.time()
    trainer.train()

    elapsed = time.time() - t0

    # Save transient checkpoint
    output_path = os.path.join(proj_root, spec['output'])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(model.state_dict(), output_path)
    print(f"  Saved to {spec['output']} ({elapsed:.0f}s)")

    return True


def main():
    parser = argparse.ArgumentParser(description='Transient smoke training')
    parser.add_argument('--epochs', type=int, default=2,
                        help='Training epochs per model (default: 2)')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device (cpu/cuda)')
    parser.add_argument('--model', type=str, default=None,
                        help='Train only a specific model (e.g. "neutronics")')
    args = parser.parse_args()

    proj_root = os.path.join(os.path.dirname(__file__), '..')
    os.chdir(proj_root)

    specs = MODELS
    if args.model:
        specs = [s for s in MODELS if s['name'] == args.model]
        if not specs:
            print(f"Unknown model: {args.model}")
            print(f"Available: {[m['name'] for m in MODELS]}")
            sys.exit(1)

    print(f"Transient smoke training — {len(specs)} model(s), "
          f"{args.epochs} epoch(s) each, device={args.device}")
    print("=" * 60)

    success = 0
    for spec in specs:
        print(f"\n[{spec['name']}]")
        try:
            train_one(spec, args.epochs, args.device)
            success += 1
        except Exception as e:
            print(f"  FAILED: {e}")

    print(f"\n{'=' * 60}")
    print(f"Done: {success}/{len(specs)} models trained")


if __name__ == '__main__':
    main()
