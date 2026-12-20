"""2D single-group neutron diffusion PDE residual.

Equation (steady-state, bare homogeneous cylinder):
    -D ∇²φ + Σa·φ = (νΣf / k_eff) · φ

Boundary: φ(R_extrap) = 0 (extrapolated Dirichlet)

The residual form for PINN training:
    R = -D·∇²φ + Σa·φ - (νΣf/k_eff)·φ

Physics parameters are read from configs/parameters.yaml via the
one_group section (C.5a).
"""

import torch


class Diffusion2DPDE:
    """2D single-group diffusion PDE in Cartesian (x,y) coordinates.

    The domain is a disk of radius R_extrap; points outside are
    excluded during collocation sampling.
    """

    def __init__(self, D: float, Sigma_a: float, nuSigma_f: float, k_eff: float):
        self.D = D
        self.Sigma_a = Sigma_a
        self.nuSigma_f = nuSigma_f
        self.k_eff = k_eff

    def residual(self, model: torch.nn.Module, xy: torch.Tensor) -> torch.Tensor:
        """Compute PDE residual at collocation points.

        Args:
            model: PINN model mapping (N,2) → (N,1) for φ
            xy: (N,2) tensor of (x,y) coordinates [cm], requires_grad=True

        Returns:
            residual: (N,1) tensor of PDE residuals
        """
        xy.requires_grad_(True)

        phi = model(xy)  # (N, 1)

        # First derivatives: ∂φ/∂x, ∂φ/∂y
        grad = torch.autograd.grad(
            phi, xy, grad_outputs=torch.ones_like(phi),
            create_graph=True
        )[0]  # (N, 2)
        dphi_dx = grad[:, 0:1]
        dphi_dy = grad[:, 1:2]

        # Second derivatives: ∂²φ/∂x², ∂²φ/∂y²
        d2phi_dx2 = torch.autograd.grad(
            dphi_dx, xy, grad_outputs=torch.ones_like(dphi_dx),
            create_graph=True
        )[0][:, 0:1]
        d2phi_dy2 = torch.autograd.grad(
            dphi_dy, xy, grad_outputs=torch.ones_like(dphi_dy),
            create_graph=True
        )[0][:, 1:2]

        laplacian = d2phi_dx2 + d2phi_dy2

        # -D·∇²φ + Σa·φ - (νΣf/k_eff)·φ = 0
        residual = -self.D * laplacian + self.Sigma_a * phi - (self.nuSigma_f / self.k_eff) * phi
        return residual

    def analytical_solution(self, r: torch.Tensor, A: float = 1.0) -> torch.Tensor:
        """Analytical flux: φ(r) = A * J₀(2.405 * r / R_extrap).

        Args:
            r: radial coordinate [cm]
            A: amplitude (arbitrary for homogeneous problem)

        Returns:
            phi: scalar flux at each radial position
        """
        import math
        beta = 2.405 / 154.0  # first zero of J₀ / R_extrap
        # Use torch.special for Bessel J0 (PyTorch >= 1.10)
        if hasattr(torch.special, 'bessel_j0'):
            return A * torch.special.bessel_j0(beta * r)
        else:
            # Fallback: scipy-based, convert to tensor
            from scipy.special import j0
            val = A * torch.from_numpy(j0(beta * r.detach().cpu().numpy())).to(r.device)
            return val.to(torch.float32)

    @staticmethod
    def from_yaml(yaml_path: str = None):
        """Load physics parameters from parameters.yaml.

        Args:
            yaml_path: path to parameters.yaml; defaults to
                       configs/parameters.yaml relative to project root.
        """
        import yaml
        from pathlib import Path

        if yaml_path is None:
            yaml_path = Path(__file__).parent.parent.parent.parent / "configs" / "parameters.yaml"

        with open(yaml_path) as f:
            p = yaml.safe_load(f)

        og = p["neutronics"]["one_group"]
        return Diffusion2DPDE(
            D=og["D"]["value"],
            Sigma_a=og["Sigma_a"]["value"],
            nuSigma_f=og["nuSigma_f"]["value"],
            k_eff=og["k_eff"]["value"],
        )
