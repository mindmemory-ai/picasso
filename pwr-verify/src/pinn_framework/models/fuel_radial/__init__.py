"""
FuelRadialPINN — 1D fuel pellet radial heat conduction PINN.

Solves the radial heat conduction equation in a UO2 fuel pellet:
  ρ_f c_{p,f} ∂T_f/∂t = (1/r) ∂/∂r (r k_f ∂T_f/∂r) + q'''(r,z,t)

Detects fuel centerline melt risk and gap conductance degradation.
Uses Fourier-Bessel analytical solution for training data generation.
"""

import os
from pinn_framework.registry import register_model


@register_model("fuel_radial_pinn")
def _register():
    from .model import FuelRadialPINN
    from .trainer import FuelRadialTrainer

    _dir = os.path.dirname(__file__)
    return {
        'model_cls': FuelRadialPINN,
        'trainer_cls': FuelRadialTrainer,
        'description': (
            "1D fuel pellet radial heat conduction PINN. Solves "
            "rho*cp*dT/dt = (1/r)*d/dr(r*k_f*dT/dr) + q''' on r in [0,R]. "
            "Detects fuel centerline melt risk and gap conductance anomalies."
        ),
        'config_path': os.path.join(_dir, 'config.yaml'),
        'doc_path': os.path.join(_dir, 'README.md'),
    }
