"""Adapter: convert pwr-sim StateSnapshot to pwr-verify input format.

pwr-verify expects a flat dict of sensor readings keyed by standard
Modbus register names. This module defines the canonical mapping
from StateSnapshot fields to pwr-verify sensor keys.
"""
import csv
import json
from pathlib import Path
from typing import Dict, Any, List


# Mapping: StateSnapshot field → pwr-verify sensor key
SENSOR_MAP = {
    'P_th': 'P_th',
    'T_F_avg': 'T_F',
    'T_M_avg': 'T_m',
    'T_out': 'T_out',
    'T_in': 'T_in',
    'P_SG': 'P_SG',
    'm_dot_steam': 'mdot_steam',
    'P_elec': 'P_elec',
    'm_dot_primary': 'mdot_primary',
    'p_primary': 'p_primary',
    'alpha_sg': 'alpha_sg',
    'omega': 'omega',
}


def snapshot_to_sensor_dict(snap) -> Dict[str, Any]:
    """Convert a StateSnapshot to a flat sensor reading dict for pwr-verify.

    Args:
        snap: StateSnapshot instance.

    Returns:
        dict[str, float]: sensor_name → value mapping.
    """
    result = {}
    for src_field, dest_key in SENSOR_MAP.items():
        if hasattr(snap, src_field):
            result[dest_key] = getattr(snap, src_field)
    result['t'] = snap.t
    result['converged'] = snap.converged
    return result


def snapshots_to_csv(snapshots: List, path: str):
    """Export a list of StateSnapshots to CSV for pwr-verify offline consumption.

    Args:
        snapshots: List of StateSnapshot instances.
        path: Output CSV file path.
    """
    if not snapshots:
        return

    rows = [snapshot_to_sensor_dict(s) for s in snapshots]
    fieldnames = list(rows[0].keys())

    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f'Exported {len(rows)} timesteps to {path}')


def snapshots_to_jsonl(snapshots: List, path: str):
    """Export a list of StateSnapshots to JSONL for streaming consumption.

    Args:
        snapshots: List of StateSnapshot instances.
        path: Output JSONL file path.
    """
    with open(path, 'w') as f:
        for s in snapshots:
            row = snapshot_to_sensor_dict(s)
            f.write(json.dumps(row) + '\n')

    print(f'Exported {len(snapshots)} timesteps to {path}')
