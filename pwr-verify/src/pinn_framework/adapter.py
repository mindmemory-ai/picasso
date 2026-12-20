"""
PinnEngineAdapter — Standard engine integration interface.

Wraps any registered PINN model to expose the standard engine contract:
    evaluate(sv) -> (residuals_dict, epsilons_dict, alarms_dict)

This matches the existing PinnEngine interface so the dashboard and
attack evaluation pipeline can use any PINN model without code changes.
"""

import numpy as np
from typing import Dict, Tuple, Optional


class PinnEngineAdapter:
    """Wraps a PINN model for engine/dashboard integration.

    Provides the standard evaluate(sv) contract used by all engines
    in the Picasso system.
    """

    def __init__(self, model,
                 residual_name: str = 'r_pinn_spatial_tamper',
                 threshold: float = 3.0,
                 sigma: float = 10.0,
                 description: str = ""):
        """
        Args:
            model: a trained PINN model (BasePINN instance)
            residual_name: key in returned residuals dict
            threshold: anomaly threshold (in sigma units)
            sigma: expected noise level (for epsilon computation)
            description: human-readable description
        """
        self.model = model
        self.residual_name = residual_name
        self.threshold = threshold
        self.sigma = sigma
        self.description = description
        self.available = model is not None

    def evaluate(self, sv: Dict[str, float]
                 ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, bool]]:
        """Compute anomaly residual from sensor values.

        Subclasses should override _compute_residual() to implement
        model-specific inference logic.

        Args:
            sv: sensor value dict from simulator/dashboard

        Returns:
            (residuals, epsilons, alarms)
        """
        if not self.available or self.model is None:
            return (
                {self.residual_name: 0.0, 'pinn_available': 0.0},
                {self.residual_name: 1e10, 'pinn_available': 1e10},
                {self.residual_name: False, 'pinn_available': False},
            )

        residual = self._compute_residual(sv)
        epsilon = self.threshold * self.sigma

        return (
            {self.residual_name: residual, 'pinn_available': 1.0},
            {self.residual_name: epsilon, 'pinn_available': 0.0},
            {self.residual_name: residual > epsilon, 'pinn_available': True},
        )

    def _compute_residual(self, sv: Dict[str, float]) -> float:
        """Override in subclasses for model-specific inference.

        Default: returns 0 (no anomaly). Subclasses implement
        PINN forward pass and comparison to measured values.
        """
        return 0.0

    def get_temperature_field(self, *args, **kwargs):
        """Override in subclasses if model supports field prediction."""
        return None

    @staticmethod
    def load_model_from_checkpoint(checkpoint_path: str, model_class,
                                   device: str = 'cpu'):
        """Load a model from a checkpoint file.

        Args:
            checkpoint_path: path to .pth file
            model_class: BasePINN subclass to instantiate
            device: 'cpu' or 'cuda'

        Returns:
            Loaded model instance, or None on failure
        """
        import os
        import torch

        if not os.path.exists(checkpoint_path):
            return None

        try:
            checkpoint = torch.load(checkpoint_path, map_location=device,
                                    weights_only=False)

            config = checkpoint.get('config', checkpoint.get('config_dict', {}))
            arch = config if isinstance(config, dict) else {}

            # Try common constructor patterns
            kwargs = {}
            for key in ['n_frequencies', 'hidden_dim', 'n_layers', 'T_scale']:
                if key in arch:
                    kwargs[key] = arch[key]

            if kwargs:
                model = model_class(**kwargs)
            else:
                model = model_class()

            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            return model

        except Exception as e:
            import warnings
            warnings.warn(f"Failed to load PINN checkpoint from {checkpoint_path}: {e}")
            return None
