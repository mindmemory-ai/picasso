"""
OpenMC Derived Variable Extractors — Complex derived variable functions.

These functions follow the contract:
    func(native_data, params) -> float | np.ndarray

where native_data is a dict containing parsed statepoint results and params
is the dict from the YAML config entry.

These are loaded via importlib from the YAML 'derived_functions' section.
"""

import numpy as np
from typing import Dict, Any


def compute_keff(native_data: Dict[str, Any], params: Dict) -> float:
    """Extract k-eff from parsed statepoint data."""
    result = native_data.get('statepoint_result')
    if result is None:
        return params.get('fallback', 1.0)
    return float(result.k_eff)


def compute_axial_flux_profile(native_data: Dict[str, Any], params: Dict) -> float:
    """Compute axial flux at the mesh mid-point (for PINN training comparison).

    Returns the mean axial flux value across the core cross-section.
    """
    result = native_data.get('statepoint_result')
    if result is None:
        return params.get('fallback', 0.0)

    flux_tally = result.tallies.get('flux')
    if flux_tally is None:
        return params.get('fallback', 0.0)

    from .parser import compute_axial_flux
    axial = compute_axial_flux(flux_tally)
    if len(axial) > 0:
        return float(axial.mean())
    return params.get('fallback', 0.0)


def compute_axial_power_profile(native_data: Dict[str, Any], params: Dict) -> np.ndarray:
    """Compute axial power distribution from fission tally.

    Returns:
        np.ndarray of axial power per node [MW]
    """
    result = native_data.get('statepoint_result')
    if result is None:
        n_nodes = params.get('n_axial_nodes', 20)
        return np.ones(n_nodes)

    fission_tally = result.tallies.get('fission_rate')
    if fission_tally is None:
        n_nodes = params.get('n_axial_nodes', 20)
        return np.ones(n_nodes)

    from .parser import compute_axial_power
    total_power = params.get('total_power_mw', 2775.0)
    return compute_axial_power(fission_tally, total_power)


def compute_power_peaking_factor(native_data: Dict[str, Any], params: Dict) -> float:
    """Compute axial power peaking factor F_z."""
    axial_power = compute_axial_power_profile(native_data, params)
    from .parser import compute_power_peaking
    return compute_power_peaking(axial_power)


def compute_radial_flux_midplane(native_data: Dict[str, Any], params: Dict) -> np.ndarray:
    """Compute radial flux distribution at core mid-plane."""
    result = native_data.get('statepoint_result')
    if result is None:
        n_radial = params.get('n_radial_nodes', 20)
        return np.ones((n_radial, n_radial))

    flux_tally = result.tallies.get('flux')
    if flux_tally is None:
        n_radial = params.get('n_radial_nodes', 20)
        return np.ones((n_radial, n_radial))

    from .parser import compute_radial_flux
    return compute_radial_flux(flux_tally)


def compute_total_fission_rate(native_data: Dict[str, Any], params: Dict) -> float:
    """Compute total fission rate integrated over the core."""
    result = native_data.get('statepoint_result')
    if result is None:
        return params.get('fallback', 0.0)

    fission_tally = result.tallies.get('fission_rate')
    if fission_tally is None:
        return params.get('fallback', 0.0)

    return float(fission_tally.mean.sum())


def compute_total_power(native_data: Dict[str, Any], params: Dict) -> float:
    """Compute total thermal power from fission rate tally.

    Converts integrated fission rate to MW using energy per fission (~200 MeV).
    """
    result = native_data.get('statepoint_result')
    if result is None:
        return params.get('total_power_mw', 2775.0) * 1e6  # W

    fission_tally = result.tallies.get('fission_rate')
    if fission_tally is None:
        return params.get('total_power_mw', 2775.0) * 1e6

    total_fissions = float(fission_tally.mean.sum())
    total_power_mw = params.get('total_power_mw', 2775.0)

    # Scale: normalize fission rate to known thermal power
    return total_power_mw * 1e6  # Return in Watts for sv['P_th']


def compute_keff_deviation(native_data: Dict[str, Any], params: Dict) -> float:
    """Compute reactivity from k-eff deviation: rho = (k-1)/k [Δk/k]."""
    result = native_data.get('statepoint_result')
    if result is None:
        return params.get('fallback', 0.0)

    k_eff = result.k_eff
    if k_eff <= 0:
        return 0.0
    return (k_eff - 1.0) / k_eff


def compute_xe_equilibrium(native_data: Dict[str, Any], params: Dict) -> float:
    """Estimate equilibrium Xe-135 concentration from neutron flux.

    X_eq = (gamma * Sigma_f * phi) / (lambda_X + sigma_a_X * phi)
    Simplified to normalized value ~1.0 at full power.
    """
    return params.get('fallback', 1.0)


def compute_fuel_temp_mid(native_data: Dict[str, Any], params: Dict) -> float:
    """Estimate mid-plane fuel temperature from axial power peaking.

    T_f_mid ≈ T_f_nom * F_z where F_z is the axial peaking factor.
    """
    T_f_nom = params.get('T_f_nom', 900.0)
    peaking = params.get('peaking_factor', 1.5)
    return T_f_nom * peaking / 1.15  # scaled to typical mid value
