"""3D core visualization — flux isosurface + control rod positions.

Uses analytical flux shape (J0 × cosine) from pde_3d.py as data source.
Pluggable: swap generate_flux_grid() for PINN inference when model is ready.
"""
import numpy as np
import plotly.graph_objects as go

# Core geometry — matches Diffusion3DTwoGroup in pde_3d.py
R_EXTRAP = 154.0   # cm
H_EXTRAP = 370.0   # cm
R_CORE = 152.0     # cm
H_ACTIVE = 366.0   # cm

GRID_RES = 30  # 30³ = 27k points; balances detail vs render perf

# Approximate 24 guide tube layout (simplified from 11×11 assembly grid)
GUIDE_TUBE_RINGS = [
    (0.30, [0, 90, 180, 270]),
    (0.50, [45, 135, 225, 315]),
    (0.68, [0, 60, 120, 180, 240, 300]),
    (0.84, [30, 90, 150, 210, 270, 330]),
]


def generate_flux_grid(resolution: int = GRID_RES):
    """Generate 3D structured grid and J0×cosine analytical flux.

    Returns:
        X, Y, Z: 3D arrays shape (resolution, resolution, resolution)
        phi:     3D flux array (0 outside cylinder, 0-1 inside)
        mask:    3D bool array — True inside cylinder
    """
    half_h = H_EXTRAP / 2.0
    lin = np.linspace(-R_EXTRAP, R_EXTRAP, resolution)
    X, Y, Z = np.meshgrid(lin, lin, lin, indexing='ij')

    R = np.sqrt(X**2 + Y**2)
    mask = (R <= R_EXTRAP) & (np.abs(Z) <= half_h)

    from scipy.special import j0
    beta_r = 2.40483 / R_EXTRAP  # J0 first zero
    beta_z = np.pi / H_EXTRAP

    phi = np.zeros_like(R)
    phi[mask] = j0(beta_r * R[mask]) * np.cos(beta_z * Z[mask])
    phi = np.clip(phi, 0.0, None)
    pmax = phi.max()
    if pmax > 0:
        phi = phi / pmax

    return X, Y, Z, phi, mask


def get_guide_tube_positions(rod_position: int = 180):
    """Compute 3D line segments for 24 guide tubes.

    Args:
        rod_position: control rod steps [0–228], 228 = fully inserted

    Returns:
        list of dicts {x, y, z_start, z_end}
    """
    tubes = []
    insertion_frac = rod_position / 228.0
    # Rod tip moves from top (+H/2) to bottom as insertion increases
    z_top = H_ACTIVE / 2.0
    rod_length = H_ACTIVE
    tip_z = z_top - insertion_frac * rod_length

    for r_frac, angles in GUIDE_TUBE_RINGS:
        radius = r_frac * R_CORE
        for ang in angles:
            rad = np.radians(ang)
            tubes.append({
                'x': radius * np.cos(rad),
                'y': radius * np.sin(rad),
                'z_start': z_top,
                'z_end': tip_z,
            })
    return tubes


def _add_cylinder_boundary(fig):
    """Draw a transparent wireframe at the extrapolated cylinder boundary."""
    theta = np.linspace(0, 2 * np.pi, 72)
    half_h = H_EXTRAP / 2.0
    x_r = R_EXTRAP * np.cos(theta)
    y_r = R_EXTRAP * np.sin(theta)

    # Top / bottom rings
    for z_val in (half_h, -half_h):
        fig.add_trace(go.Scatter3d(
            x=x_r, y=y_r, z=np.full_like(theta, z_val),
            mode='lines',
            line=dict(color='rgba(255,255,255,0.35)', width=1.2, dash='dot'),
            showlegend=False, hoverinfo='skip',
        ))

    # 4 vertical edge lines
    for ang in [0, np.pi / 2, np.pi, 3 * np.pi / 2]:
        x_v = [R_EXTRAP * np.cos(ang), R_EXTRAP * np.cos(ang)]
        y_v = [R_EXTRAP * np.sin(ang), R_EXTRAP * np.sin(ang)]
        fig.add_trace(go.Scatter3d(
            x=x_v, y=y_v, z=[-half_h, half_h],
            mode='lines',
            line=dict(color='rgba(255,255,255,0.20)', width=1, dash='dot'),
            showlegend=False, hoverinfo='skip',
        ))


def _add_control_rods(fig, rod_position: int):
    """Draw 24 guide-tube lines coloured by insertion depth."""
    tubes = get_guide_tube_positions(rod_position)
    for i, t in enumerate(tubes):
        fig.add_trace(go.Scatter3d(
            x=[t['x'], t['x']],
            y=[t['y'], t['y']],
            z=[t['z_start'], t['z_end']],
            mode='lines',
            line=dict(color='rgba(229, 57, 53, 0.7)', width=2.5),
            showlegend=(i == 0),
            name='Control rod' if i == 0 else None,
            hoverinfo='skip',
        ))


def build_core3d_figure(snap=None, iso_levels=None):
    """Build the complete 3D core visualization figure.

    Args:
        snap: StateSnapshot or None (uses analytical flux defaults)
        iso_levels: list of isosurface thresholds, default [0.15, 0.35, 0.65]

    Returns:
        plotly.graph_objects.Figure
    """
    if iso_levels is None:
        iso_levels = [0.15, 0.35, 0.65]

    X, Y, Z, phi, _mask = generate_flux_grid()

    fig = go.Figure()

    # ── Flux isosurfaces (blue gradient, outer→inner darker) ──
    color_specs = [
        ('#bbdefb', 0.08, 'φ ≥ 0.15'),
        ('#64b5f6', 0.18, 'φ ≥ 0.35'),
        ('#1565c0', 0.35, 'φ ≥ 0.65'),
    ]
    for (color, opacity, name), level in zip(color_specs, iso_levels):
        fig.add_trace(go.Isosurface(
            x=X.flatten(), y=Y.flatten(), z=Z.flatten(),
            value=phi.flatten(),
            isomin=level,
            isomax=1.0,
            surface_count=1,
            caps=dict(x_show=False, y_show=False, z_show=False),
            colorscale=[[0, color], [1, color]],
            showscale=False,
            opacity=opacity,
            name=name,
            hoverinfo='skip',
        ))

    # ── Cylinder boundary ──
    _add_cylinder_boundary(fig)

    # ── Control rods ──
    rod_pos = snap.rod_position if snap else 180
    _add_control_rods(fig, rod_pos)

    # ── Layout ──
    half_h = H_EXTRAP / 2.0
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        scene=dict(
            xaxis=dict(
                title='X [cm]', range=[-R_EXTRAP, R_EXTRAP],
                backgroundcolor='rgba(0,0,0,0)',
                gridcolor='rgba(255,255,255,0.05)',
                showspikes=False,
            ),
            yaxis=dict(
                title='Y [cm]', range=[-R_EXTRAP, R_EXTRAP],
                backgroundcolor='rgba(0,0,0,0)',
                gridcolor='rgba(255,255,255,0.05)',
                showspikes=False,
            ),
            zaxis=dict(
                title='Z [cm]', range=[-half_h, half_h],
                backgroundcolor='rgba(0,0,0,0)',
                gridcolor='rgba(255,255,255,0.05)',
                showspikes=False,
            ),
            camera=dict(eye=dict(x=1.4, y=1.4, z=1.1)),
            aspectmode='data',
        ),
        margin=dict(l=0, r=0, t=10, b=0),
        height=520,
        legend=dict(
            x=0.01, y=0.99,
            bgcolor='rgba(26,39,64,0.7)',
            bordercolor='rgba(255,255,255,0.1)',
            borderwidth=1,
            font=dict(size=11, color='#eceff1'),
        ),
    )

    return fig
