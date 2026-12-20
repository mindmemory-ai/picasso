"""
CoolantPINN — 1D convection heat transfer PINN for PWR coolant channel.

Registered as 'coolant_pinn' in the ModelRegistry.
"""

import os
import torch
from pinn_framework.registry import register_model


@register_model("coolant_pinn")
def _register():
    from .model import CoolantPINN
    from .trainer import CoolantTrainer

    _dir = os.path.dirname(__file__)
    return {
        'model_cls': CoolantPINN,
        'trainer_cls': CoolantTrainer,
        'description': (
            "1D coolant convection PINN. Solves rho*cp*dT/dt + mdot*cp/A*dT/dz "
            "= U*(T_f(z)-T(z)) on z in [0, H]. Detects spatially-localized "
            "temperature sensor tampering that preserves spatial averages."
        ),
        'config_path': os.path.join(_dir, 'config.yaml'),
        'doc_path': os.path.join(_dir, 'README.md'),
    }
