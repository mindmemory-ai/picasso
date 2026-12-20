"""
ControlMapper — Modbus register values ↔ physical parameter mapping.

Maps between raw Modbus 16-bit integers and physical quantities.
Also generates the 3D control rod absorption cross-section mask.

See: docs/api-spec.md §三
"""
import numpy as np


class ControlMapper:
    """Bidirectional mapping between Modbus registers and physics parameters."""

    # Register definitions: (addr, name, raw_min, raw_max, phys_min, phys_max, unit)
    REGISTERS = {
        40001: ("rod_position",    0,   228,    0.0,   228.0,   "steps"),
        40002: ("boron_ppm",       0,  2500,    0.0,  2500.0,   "ppm"),
        40003: ("pump_speed",      0,  1000,    0.0,     1.0,   "fraction"),
        40004: ("valve_opening",   0,  1000,    0.0,     1.0,   "fraction"),
        40005: ("feedwater_flow",  0,  2500,    0.0,  2500.0,   "kg/s"),
        40006: ("power_setpoint",  0,   100,    0.0,   100.0,   "%FP"),
    }

    # Input registers (simulation → external): (addr, name, raw_min, raw_max, phys_min, phys_max, unit)
    INPUT_REGISTERS = {
        30001: ("P_th",            0, 65535,    0.0,  3200.0,   "MW"),
        30002: ("T_F_avg",         0, 65535,  300.0,  2200.0,   "K"),
        30003: ("T_M_avg",         0, 65535,  300.0,   700.0,   "K"),
        30004: ("T_out",           0, 65535,  300.0,   700.0,   "K"),
        30005: ("P_SG",            0, 65535,    0.0,    10.0,   "MPa"),
        30006: ("P_elec",          0, 65535,    0.0,  1200.0,   "MWe"),
        30007: ("m_dot_steam",     0, 65535,    0.0,  2500.0,   "kg/s"),
        30008: ("m_dot_primary",   0, 65535,    0.0, 25000.0,   "kg/s"),
        30009: ("p_primary",       0, 65535,    0.0,    20.0,   "MPa"),
        30010: ("alpha_sg",        0, 65535,    0.0,     1.0,   "-"),
        30011: ("omega",           0, 65535,    0.0,     1.5,   "-"),
        30012: ("k_eff",           0, 65535,    0.9,     1.1,   "-"),
    }

    def __init__(self, geometry_config: dict = None):
        self.geo = geometry_config or {}
        self.nx = self.geo.get('core_nx', 32)
        self.ny = self.geo.get('core_ny', 32)
        self.nz = self.geo.get('core_nz', 30)

    # ------------------------------------------------------------------
    # Holding register (40001-40006): external → simulation
    # ------------------------------------------------------------------

    def register_to_physics(self, addr: int, raw: int) -> float:
        """Convert Modbus raw integer → physical quantity."""
        if addr not in self.REGISTERS:
            raise KeyError(f"Unknown holding register: {addr}")
        name, rmin, rmax, pmin, pmax, unit = self.REGISTERS[addr]
        if rmax == rmin:
            return float(raw)
        fraction = (raw - rmin) / (rmax - rmin)
        value = pmin + fraction * (pmax - pmin)
        return float(np.clip(value, pmin, pmax))

    def physics_to_register(self, addr: int, value: float) -> int:
        """Convert physical quantity → Modbus raw integer."""
        if addr not in self.REGISTERS:
            raise KeyError(f"Unknown holding register: {addr}")
        name, rmin, rmax, pmin, pmax, unit = self.REGISTERS[addr]
        if pmax == pmin:
            return 0
        fraction = (value - pmin) / (pmax - pmin)
        raw = rmin + fraction * (rmax - rmin)
        return int(np.clip(round(raw), rmin, rmax))

    # ------------------------------------------------------------------
    # Input register (30001-30100): simulation → external
    # ------------------------------------------------------------------

    def physics_to_input_register(self, addr: int, value: float) -> int:
        """Convert physical quantity → input register raw integer."""
        if addr not in self.INPUT_REGISTERS:
            raise KeyError(f"Unknown input register: {addr}")
        name, rmin, rmax, pmin, pmax, unit = self.INPUT_REGISTERS[addr]
        if pmax == pmin:
            return 0
        fraction = (value - pmin) / (pmax - pmin)
        raw = rmin + fraction * (rmax - rmin)
        return int(np.clip(round(raw), rmin, rmax))

    def input_register_to_physics(self, addr: int, raw: int) -> float:
        """Convert input register raw integer → physical quantity."""
        if addr not in self.INPUT_REGISTERS:
            raise KeyError(f"Unknown input register: {addr}")
        name, rmin, rmax, pmin, pmax, unit = self.INPUT_REGISTERS[addr]
        if rmax == rmin:
            return float(raw)
        fraction = (raw - rmin) / (rmax - rmin)
        value = pmin + fraction * (pmax - pmin)
        return float(np.clip(value, pmin, pmax))

    # ------------------------------------------------------------------
    # Control rod → CR_mask(r) generation
    # ------------------------------------------------------------------

    def build_rod_mask(self, rod_steps: int) -> np.ndarray:
        """Generate 3D absorption cross-section mask CR_mask(x,y,z).

        Args:
            rod_steps: 0-228, 0=fully withdrawn, 228=fully inserted

        Returns:
            np.ndarray of shape (nx, ny, nz), values = ΔΣ_a increment per cell
        """
        rod_steps = max(0, min(228, int(rod_steps)))
        mask = np.zeros((self.nx, self.ny, self.nz), dtype=np.float32)

        insertion_frac = rod_steps / 228.0
        if insertion_frac == 0:
            return mask

        # Rods insert from top. tip_z is the bottom-most axial index
        # where rods are present. 1.0 insertion → tip_z=0 (rods everywhere).
        tip_z = int(self.nz * (1.0 - insertion_frac))

        # Full absorption above tip, tapered at tip (3 axial layers)
        delta_sigma = 0.15  # cm⁻¹ (typical inserted rod absorption)
        for iz in range(self.nz):
            if iz < tip_z - 3:
                mask[:, :, iz] = 0.0
            elif iz < tip_z:
                frac = (iz - (tip_z - 3)) / 3.0
                mask[:, :, iz] = delta_sigma * frac
            else:
                mask[:, :, iz] = delta_sigma

        return mask
