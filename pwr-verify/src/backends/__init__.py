"""
Backend Adapter Framework — Pluggable simulation backends for Picasso.

Each backend translates its native output into the canonical state vector dict (sv)
consumed by all 5 detection engines. The sv dict is the immutable contract between
backends and engines.

Architecture:
    Backend (PyRK/OpenMC/RELAP5/DCS)
        -> generate() / load()
    Native Data (DataFrame/HDF5/dict)
        -> extract(native_data)
    State Vector Dict {canonical keys}
        -> 5 Detection Engines -> residuals, alarms

Backends:
    - PyRKAdapter: wraps existing PWRSolver (lumped ODE)
    - OpenMCAdapter: Monte Carlo neutron transport (offline)
"""

from .base import BackendAdapter
from .registry import BackendRegistry

__all__ = ['BackendAdapter', 'BackendRegistry']
