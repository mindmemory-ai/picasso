"""
AxialPowerPINN — 1D axial power shape deviation PINN.

Predicts ΔF_z(z,t) — the deviation from ideal cosine axial power shape —
given (z, t, ρ_ext, T_f, T_m). Detects xenon oscillations and control rod
misalignment that shift the axial power distribution.
"""

import os
from pinn_framework.registry import register_model


@register_model("axial_power_pinn")
def _register():
    from .model import AxialPowerPINN
    from .trainer import AxialPowerTrainer

    _dir = os.path.dirname(__file__)
    return {
        'model_cls': AxialPowerPINN,
        'trainer_cls': AxialPowerTrainer,
        'description': (
            "1D axial power shape PINN. Predicts ΔF_z(z,t) deviation from "
            "cosine shape given reactivity, fuel/coolant temperatures. "
            "Detects xenon oscillation and control rod misalignment."
        ),
        'config_path': os.path.join(_dir, 'config.yaml'),
        'doc_path': os.path.join(_dir, 'README.md'),
    }
