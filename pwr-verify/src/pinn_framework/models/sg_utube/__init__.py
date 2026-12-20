"""SGUtubePINN — SG U-tube counter-flow heat exchanger PINN."""
import os
from pinn_framework.registry import register_model


@register_model("sg_utube_pinn")
def _register():
    from .model import SGUtubePINN
    from .trainer import SGUtubeTrainer
    return {
        'model_cls': SGUtubePINN,
        'trainer_cls': SGUtubeTrainer,
        'description': "SG U-tube counter-flow heat exchanger PINN — detects local fouling/dryout",
        'config_path': os.path.join(os.path.dirname(__file__), 'config.yaml'),
        'doc_path': os.path.join(os.path.dirname(__file__), 'README.md'),
    }
