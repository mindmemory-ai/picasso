"""LoopCoolantPINN — Full-loop 1D thermal-hydraulic convection PINN."""
import os
from pinn_framework.registry import register_model


@register_model("loop_coolant_pinn")
def _register():
    from .model import LoopCoolantPINN
    from .trainer import LoopCoolantTrainer
    return {
        'model_cls': LoopCoolantPINN,
        'trainer_cls': LoopCoolantTrainer,
        'description': "Full-loop 1D TH convection PINN covering core-hotleg-SG-coldleg-pump",
        'config_path': os.path.join(os.path.dirname(__file__), 'config.yaml'),
        'doc_path': os.path.join(os.path.dirname(__file__), 'README.md'),
    }
