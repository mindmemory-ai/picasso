"""
OpenMC Statepoint Parser — Extract structured data from HDF5 statepoint files.

OpenMC writes Monte Carlo results to statepoint.*.h5 files in HDF5 format.
This parser extracts:
  - k-eff (mean, std)
  - 3D mesh flux tally
  - 3D mesh fission rate tally
  - Axial/radial power profiles (derived from fission tally)

No OpenMC dependency required — uses h5py directly.
"""

import numpy as np
from typing import Dict, Optional, Any
from dataclasses import dataclass, field


@dataclass
class MeshTallyResult:
    """Parsed mesh tally data."""
    name: str
    scores: list
    shape: tuple           # mesh dimensions
    mean: np.ndarray       # mean values
    std_dev: np.ndarray    # standard deviations
    lower_left: np.ndarray  # mesh origin
    upper_right: np.ndarray  # mesh extent
    dimension: np.ndarray   # [nx, ny, nz]


@dataclass
class StatePointResult:
    """Complete parsed statepoint data."""
    k_eff: float = 0.0
    k_eff_std: float = 0.0
    n_batches: int = 0
    n_particles: int = 0
    n_inactive: int = 0
    tallies: Dict[str, MeshTallyResult] = field(default_factory=dict)
    raw_metadata: Dict[str, Any] = field(default_factory=dict)


def parse_statepoint(filepath: str) -> StatePointResult:
    """Parse an OpenMC statepoint HDF5 file.

    Args:
        filepath: path to statepoint.*.h5

    Returns:
        StatePointResult with extracted data

    Raises:
        FileNotFoundError: if file doesn't exist
        OSError: if file is not valid HDF5
    """
    import h5py

    result = StatePointResult()

    with h5py.File(filepath, 'r') as f:
        # ---- k-eff ----
        if 'k_combined' in f:
            k_group = f['k_combined']
            result.k_eff = float(k_group[()][0])
            result.k_eff_std = float(k_group[()][1])

        # ---- Runtime parameters ----
        result.n_batches = int(f.attrs.get('n_batches', 0))
        result.n_particles = int(f.attrs.get('n_particles', 0))
        result.n_inactive = int(f.attrs.get('n_inactive', 0))

        # Store all root-level attributes as metadata
        for key in f.attrs:
            try:
                result.raw_metadata[key] = f.attrs[key].item()
            except Exception:
                result.raw_metadata[key] = str(f.attrs[key])

        # ---- Tallies ----
        if 'tallies' not in f:
            return result

        tallies_group = f['tallies']
        for tally_name in tallies_group:
            tally = tallies_group[tally_name]
            mesh_result = _parse_mesh_tally(tally, tally_name)

            if mesh_result:
                result.tallies[tally_name] = mesh_result
            else:
                # Non-mesh tally — store basic info
                scores = _read_scores(tally)
                if 'flux' in scores or 'fission' in scores:
                    result.raw_metadata[f'tally_{tally_name}'] = {
                        'scores': scores,
                        'n_filters': _count_filters(tally),
                    }

    return result


def _parse_mesh_tally(tally_group, name: str) -> Optional[MeshTallyResult]:
    """Parse a mesh tally group from HDF5."""
    import h5py

    scores = _read_scores(tally_group)
    if not scores:
        return None

    # Find mesh filter
    mesh_filter = None
    n_filters = int(tally_group.attrs.get('n_filters', 0))

    for i in range(n_filters):
        filter_id = tally_group[f'filter {i+1}']
        filter_type = str(filter_id.attrs.get('type', b'')).strip("b'")
        if filter_type == 'mesh':
            mesh_filter = filter_id
            break

    if mesh_filter is None:
        return None

    # Read mesh geometry
    dimension = mesh_filter.attrs.get('dimension', [1, 1, 1])
    lower_left = mesh_filter.attrs.get('lower_left', [0, 0, 0])
    upper_right = mesh_filter.attrs.get('upper_right', [1, 1, 1])

    # Read tally results
    # OpenMC stores results as: (n_filter_bins, n_scores, 2) for [mean, std_dev]
    results = tally_group['results'][:]
    n_filter_bins = results.shape[0]

    # Reshape to mesh dimensions
    nx, ny, nz = int(dimension[0]), int(dimension[1]), int(dimension[2])
    expected_bins = nx * ny * nz

    if n_filter_bins != expected_bins:
        # Mesh may have been sliced; use actual dimensions
        nx = n_filter_bins
        ny = nz = 1

    mean_vals = results[:, 0, 0].reshape(nx, ny, nz)
    std_vals = results[:, 0, 1].reshape(nx, ny, nz)

    return MeshTallyResult(
        name=name,
        scores=scores,
        shape=(nx, ny, nz),
        mean=mean_vals,
        std_dev=std_vals,
        lower_left=np.array(lower_left),
        upper_right=np.array(upper_right),
        dimension=np.array(dimension),
    )


def _read_scores(tally_group) -> list:
    """Read score names from a tally group."""
    try:
        scores_raw = tally_group.attrs.get('scores', [])
        if isinstance(scores_raw, (bytes, np.bytes_)):
            return [str(scores_raw).strip("b'")]
        return [str(s).strip("b'") for s in scores_raw]
    except Exception:
        return []


def _count_filters(tally_group) -> int:
    """Count number of filters on a tally."""
    try:
        return int(tally_group.attrs.get('n_filters', 0))
    except Exception:
        return 0


def compute_axial_flux(flux_tally: MeshTallyResult) -> np.ndarray:
    """Compute axial (z) flux profile from a 3D mesh flux tally.

    Integrates over x,y dimensions to produce the 1D axial profile.
    """
    if flux_tally.mean.ndim == 3:
        return flux_tally.mean.sum(axis=(0, 1))
    elif flux_tally.mean.ndim == 1:
        return flux_tally.mean
    return np.array([])


def compute_radial_flux(flux_tally: MeshTallyResult) -> np.ndarray:
    """Compute radial flux profile from 3D mesh flux (mid-plane slice)."""
    if flux_tally.mean.ndim == 3:
        nz = flux_tally.mean.shape[2]
        mid = nz // 2
        return flux_tally.mean[:, :, mid]
    return np.array([])


def compute_axial_power(fission_tally: MeshTallyResult,
                        total_power_mw: float = 2775.0) -> np.ndarray:
    """Compute axial power distribution (MW per axial node).

    Fission rate * energy_per_fission ≈ power.
    """
    axial_fission = fission_tally.mean.sum(axis=(0, 1))
    total = axial_fission.sum()
    if total > 0:
        return axial_fission / total * total_power_mw
    return axial_fission


def compute_power_peaking(axial_power: np.ndarray) -> float:
    """Compute axial power peaking factor: F_z = P_max / P_avg."""
    if len(axial_power) == 0:
        return 1.0
    avg = axial_power.mean()
    if avg > 0:
        return axial_power.max() / avg
    return 1.0
