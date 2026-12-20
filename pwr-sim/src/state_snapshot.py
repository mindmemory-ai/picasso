"""StateSnapshot — Full-plant state at a single converged timestep.

The universal data exchange format for pwr-sim. All downstream consumers
(dashboard, pwr-verify, logging) read from this structure.

See: docs/api-spec.md §一
"""
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any


@dataclass
class StateSnapshot:
    """Full-plant state at a single converged timestep."""

    # === Simulation metadata ===
    t: float = 0.0
    converged: bool = True
    iter_count: int = 1

    # === Neutronics (1) ===
    P_th: float = 3000.0           # [MW] core thermal power
    k_eff: float = 1.0             # effective multiplication factor
    phi_max: float = 1.0           # normalized peak neutron flux [a.u.]

    # === Heat conduction (2) ===
    T_F_avg: float = 912.0         # [K] average fuel temperature
    T_F_peak: float = 1250.0       # [K] peak fuel centerline temperature
    q_wall: float = 0.65           # [MW/m²] average cladding wall heat flux

    # === Thermal hydraulics (3) ===
    T_M_avg: float = 583.0         # [K] average moderator temperature
    T_out: float = 595.0           # [K] hot-leg outlet temperature
    T_in: float = 565.0            # [K] cold-leg inlet temperature
    m_dot_primary: float = 18500.0 # [kg/s] primary loop mass flow
    p_primary: float = 15.5        # [MPa] primary system pressure

    # === Steam generator (4) ===
    P_SG: float = 6.5              # [MPa] SG steam pressure
    m_dot_steam: float = 1640.0    # [kg/s] steam mass flow
    T_feed: float = 493.0          # [K] feedwater temperature
    alpha_sg: float = 0.45         # average void fraction [-]

    # === Turbine (5) ===
    P_elec: float = 1050.0         # [MWe] net electric power
    omega: float = 1.0             # normalized rotor speed [ω/ω₀]

    # === Control inputs (read from Modbus) ===
    rod_position: int = 180        # [0, 228] control rod steps
    boron_ppm: float = 1200.0      # [ppm] boron concentration
    pump_speed: float = 0.90       # [0, 1] primary pump speed fraction
    valve_opening: float = 0.85    # [0, 1] turbine inlet valve fraction
    feedwater_flow: float = 1640.0 # [kg/s] feedwater mass flow
    power_setpoint: float = 100.0  # [%FP] power setpoint

    # === Status flags ===
    scram_active: bool = False
    alarms: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dict for CSV/JSONL export."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'StateSnapshot':
        """Deserialize from dict."""
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def __repr__(self) -> str:
        return (f"StateSnapshot(t={self.t:.1f}s, P_th={self.P_th:.0f}MW, "
                f"P_elec={self.P_elec:.0f}MWe, T_out={self.T_out:.0f}K, "
                f"converged={self.converged})")
