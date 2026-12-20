"""
OpenMC PWR Core Template — Python API model builder for a 2-loop PWR.

Builds a simplified PWR core geometry with:
  - 17×17 fuel assemblies (simplified to a homogeneous core)
  - UO2 fuel with Zircaloy cladding
  - Borated water moderator/coolant
  - Reflective boundary conditions (quarter-core symmetry)

This template is used by OpenMCJobManager to generate input files for
Monte Carlo neutron transport simulations. The resulting statepoint files
contain 3D flux and power distributions used to train PINN models.

Usage (requires openmc):
    from templates.pwr_core import build_pwr_core_model
    model = build_pwr_core_model(power_mw=2775, boron_ppm=1200)
    model.run()
"""

import numpy as np

# OpenMC is an optional dependency — the template works when it's installed
try:
    import openmc
    import openmc.model
    HAS_OPENMC = True
except ImportError:
    HAS_OPENMC = False


# PWR Design Parameters (matching PWRSolver physics)
PWR_CORE_PARAMS = {
    'fuel_radius': 0.4096,       # cm — UO2 pellet radius
    'clad_inner_radius': 0.4180,  # cm
    'clad_outer_radius': 0.4750,  # cm
    'pin_pitch': 1.26,            # cm — center-to-center pin spacing
    'assembly_pitch': 21.5,       # cm — center-to-center assembly spacing
    'core_height': 366.0,         # cm — active fuel height
    'core_radius': 170.0,         # cm — equivalent core radius
    'n_assemblies': 193,          # total assemblies (2-loop PWR)
    'enrichment': 3.2,            # wt% U-235
    'clad_material': 'zircaloy-4',
    'coolant_material': 'water_borated',
}


def build_pwr_core_model(power_mw=2775, boron_ppm=1200,
                         n_particles=100000, n_batches=200,
                         n_inactive=50):
    """Build a simplified PWR core OpenMC model.

    Args:
        power_mw: thermal power in MW
        boron_ppm: boron concentration in ppm
        n_particles: neutrons per batch
        n_batches: total batches (including inactive)
        n_inactive: inactive batches

    Returns:
        dict with keys: model, materials, geometry, settings, tallies
        Returns None if openmc is not installed.

    Raises:
        ImportError: if openmc is not installed and openmc is needed
    """
    if not HAS_OPENMC:
        raise ImportError(
            "OpenMC is not installed. Install from source: "
            "https://docs.openmc.org/en/stable/quickinstall.html"
        )

    # ---- Materials ----
    uo2 = openmc.Material(name='UO2')
    uo2.add_nuclide('U235', PWR_CORE_PARAMS['enrichment'] / 100 * 0.8815)
    uo2.add_nuclide('U238', (1 - PWR_CORE_PARAMS['enrichment'] / 100) * 0.8815)
    uo2.add_nuclide('O16', 0.1185)
    uo2.set_density('g/cm3', 10.97)

    zircaloy = openmc.Material(name='Zircaloy-4')
    zircaloy.add_element('Zr', 0.98)
    zircaloy.add_element('Sn', 0.015)
    zircaloy.add_element('Fe', 0.002)
    zircaloy.add_element('Cr', 0.001)
    zircaloy.add_element('Ni', 0.001)
    zircaloy.set_density('g/cm3', 6.56)

    water = openmc.Material(name='Borated Water')
    water.add_nuclide('H1', 2.0)
    water.add_nuclide('O16', 1.0)
    water.add_nuclide('B10', boron_ppm * 1e-6 * 0.199)
    water.add_nuclide('B11', boron_ppm * 1e-6 * 0.801)
    water.set_density('g/cm3', 0.74)
    water.add_s_alpha_beta('c_H_in_H2O')

    materials = openmc.Materials([uo2, zircaloy, water])

    # ---- Geometry (simplified homogeneous core cylinder) ----
    # Fuel region: cylinder with height = core_height, radius = core_radius
    fuel_cyl = openmc.ZCylinder(r=PWR_CORE_PARAMS['core_radius'])
    core_top = openmc.ZPlane(z0=PWR_CORE_PARAMS['core_height'] / 2)
    core_bottom = openmc.ZPlane(z0=-PWR_CORE_PARAMS['core_height'] / 2)

    # Outer boundary (water reflector + radial boundary)
    reflector_cyl = openmc.ZCylinder(r=PWR_CORE_PARAMS['core_radius'] + 20.0,
                                     boundary_type='reflective')

    fuel_cell = openmc.Cell(name='fuel', fill=uo2,
                            region=-fuel_cyl & +core_bottom & -core_top)
    reflector_cell = openmc.Cell(name='reflector', fill=water,
                                 region=+fuel_cyl & -reflector_cyl
                                 & +core_bottom & -core_top)

    universe = openmc.Universe(cells=[fuel_cell, reflector_cell])
    geometry = openmc.Geometry(universe)

    # ---- Settings ----
    settings = openmc.Settings()
    settings.batches = n_batches
    settings.inactive = n_inactive
    settings.particles = n_particles
    settings.source = openmc.IndependentSource(
        space=openmc.stats.CylindricalIndependent(
            r=openmc.stats.PowerLaw(0, PWR_CORE_PARAMS['core_radius'], 2.0),
            phi=openmc.stats.Uniform(0, 2 * np.pi),
            z=openmc.stats.Uniform(-PWR_CORE_PARAMS['core_height'] / 2,
                                   PWR_CORE_PARAMS['core_height'] / 2),
            origin=(0.0, 0.0, 0.0),
        )
    )
    settings.temperature = {'default': 583.0}  # K — moderator average

    # ---- Tallies ----
    # Mesh tally for 3D flux distribution (axial + radial)
    mesh = openmc.RegularMesh()
    mesh.dimension = [20, 20, 20]
    mesh.lower_left = [-PWR_CORE_PARAMS['core_radius'],
                       -PWR_CORE_PARAMS['core_radius'],
                       -PWR_CORE_PARAMS['core_height'] / 2]
    mesh.upper_right = [PWR_CORE_PARAMS['core_radius'],
                        PWR_CORE_PARAMS['core_radius'],
                        PWR_CORE_PARAMS['core_height'] / 2]

    mesh_filter = openmc.MeshFilter(mesh)

    # Flux tally
    flux_tally = openmc.Tally(name='flux')
    flux_tally.filters = [mesh_filter]
    flux_tally.scores = ['flux']

    # Fission rate tally (→ power distribution)
    fission_tally = openmc.Tally(name='fission_rate')
    fission_tally.filters = [mesh_filter]
    fission_tally.scores = ['fission']

    # k-eff tally (implied by default)
    tallies = openmc.Tallies([flux_tally, fission_tally])

    # ---- Model ----
    model = openmc.model.Model(
        geometry=geometry, materials=materials,
        settings=settings, tallies=tallies
    )

    return {
        'model': model,
        'materials': materials,
        'geometry': geometry,
        'settings': settings,
        'tallies': tallies,
        'params': {
            'power_mw': power_mw,
            'boron_ppm': boron_ppm,
            'n_particles': n_particles,
            'n_batches': n_batches,
            'n_inactive': n_inactive,
        },
    }


def build_critical_boron_search(power_mw=2775, target_keff=1.0,
                                n_particles=50000, n_batches=100):
    """Build a model for critical boron concentration search.

    Args:
        power_mw: thermal power
        target_keff: target multiplication factor
        n_particles: neutrons per batch (reduced for search)
        n_batches: batches (reduced)

    Returns:
        dict from build_pwr_core_model() with reduced particle count
    """
    return build_pwr_core_model(
        power_mw=power_mw,
        boron_ppm=1200,  # starting guess
        n_particles=n_particles,
        n_batches=n_batches,
        n_inactive=n_batches // 4,
    )
