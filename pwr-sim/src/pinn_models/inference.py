"""Lightweight PINN inference helper — loads trained model, runs forward pass.

No trainer/optimizer/scheduler dependency. Just model weights + eval mode.
"""

import os
from typing import Optional

import torch


class PinnInferenceSession:
    """Load a trained PINN model and run inference.

    Usage:
        session = PinnInferenceSession(
            model_cls=SteamGeneratorPINN,
            ckpt_path="models/sg/best_model.pth",
            model_kwargs={"hidden_dim": 64, "n_layers": 4},
        )
        output = session.predict(input_tensor)  # (N, output_dim)
    """

    def __init__(
        self,
        model_cls,
        ckpt_path: str,
        model_kwargs: Optional[dict] = None,
        device: str = "cpu",
    ):
        model_kwargs = model_kwargs or {}
        self.model = model_cls(**model_kwargs)

        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(device).eval()
        self.device = device
        self._epoch = ckpt.get("epoch", 0)

    @property
    def epoch(self) -> int:
        return self._epoch

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Run forward pass.

        Args:
            x: (N, input_dim) tensor matching model's expected input columns.

        Returns:
            (N, output_dim) tensor.
        """
        with torch.no_grad():
            return self.model(x.to(self.device))


# ---------------------------------------------------------------------------
# Spatial grid helpers — used by orchestrator to sample each model's domain
# ---------------------------------------------------------------------------

def grid_1d(n: int, z_max: float, device: str = "cpu") -> torch.Tensor:
    """Uniform 1D grid from 0 to z_max. Returns (N, 1)."""
    return torch.linspace(0, z_max, n, device=device).unsqueeze(1)


def grid_2d_rz(n_r: int, n_z: int, r_max: float, z_max: float,
               device: str = "cpu") -> torch.Tensor:
    """2D (r,z) grid. Returns (n_r*n_z, 2)."""
    r = torch.linspace(0, r_max, n_r, device=device)
    z = torch.linspace(0, z_max, n_z, device=device)
    rr, zz = torch.meshgrid(r, z, indexing="ij")
    return torch.stack([rr.flatten(), zz.flatten()], dim=1)


def grid_2d_xy(n: int, r_max: float, device: str = "cpu") -> torch.Tensor:
    """2D disk grid (x,y) for neutronics. Returns (N, 2)."""
    r = torch.sqrt(torch.rand(n, device=device)) * r_max
    theta = torch.rand(n, device=device) * 2 * torch.pi
    x = r * torch.cos(theta)
    y = r * torch.sin(theta)
    return torch.stack([x, y], dim=1)


def expand_time(n: int, t: float, device: str = "cpu") -> torch.Tensor:
    """Create (N, 1) tensor filled with time value."""
    return torch.full((n, 1), t, device=device)


def expand_params(n: int, values: list, device: str = "cpu") -> list:
    """Create list of (N, 1) tensors, one per scalar value."""
    return [torch.full((n, 1), v, device=device) for v in values]
