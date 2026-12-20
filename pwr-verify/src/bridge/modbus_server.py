"""
Modbus TCP Server — Wraps PWR simulator output as Modbus holding registers.

Simulates the data acquisition layer of a real NPP: sensor values are exposed
via Modbus TCP (standard industrial protocol for PLC/DCS communication).
The dashboard or data collector reads registers instead of parsing CSV directly.

Register map (all float32, 2 registers each, starting at address 0):
  Address  | Variable   | Description
  ---------|------------|--------------------------
  0-1      | P_th       | Thermal power [W]
  2-3      | T_f        | Fuel avg temperature [K]
  4-5      | T_m        | Coolant avg temperature [K]
  6-7      | T_in       | Core inlet temperature [K]
  8-9      | T_out      | Core outlet temperature [K]
  10-11    | T_sat      | SG saturation temperature [K]
  12-13    | P_rcp      | Primary pressure [Pa]
  14-15    | P_sg       | SG pressure [Pa]
  16-17    | mdot_M     | Primary mass flow [kg/s]
  18-19    | mdot_steam | Steam mass flow [kg/s]
  20-21    | mdot_fw    | Feedwater mass flow [kg/s]
  22-23    | L_sg       | SG water level [m]
  24-25    | P_elec     | Electrical power [W]
  26-27    | rod_pos    | Control rod position [steps]
  28-29    | rho_ext    | External reactivity

Control registers (uint16):
  100      | playback index (high 16 bits)
  101      | playback index (low 16 bits)
  102      | playback speed (timesteps per tick)
  103      | command: 0=stop, 1=play, 2=pause, 3=reset

Usage:
    python modbus_server.py [--port 5020] [--csv path/to/data.csv]
"""
import sys
import struct
import time
import threading
import argparse
import numpy as np
import pandas as pd

try:
    from pymodbus.server import StartTcpServer
    from pymodbus.datastore import ModbusSlaveContext, ModbusServerContext
    from pymodbus.datastore import ModbusSequentialDataBlock
    HAS_PYMODBUS = True
except ImportError:
    HAS_PYMODBUS = False


# Column → register address (word offset, 2 registers per float32)
REGISTER_MAP = {
    'P_th': 0, 'T_f': 2, 'T_m': 4, 'T_in': 6, 'T_out': 8,
    'T_sat': 10, 'P_rcp': 12, 'P_sg': 14, 'mdot_M': 16,
    'mdot_steam': 18, 'mdot_fw': 20, 'L_sg': 22, 'P_elec': 24,
    'rod_pos': 26, 'rho_ext': 28,
}
NUM_DATA_REGS = 30  # 15 float32 values

CONTROL_BASE = 100
NUM_CONTROL_REGS = 4

TOTAL_REGS = CONTROL_BASE + NUM_CONTROL_REGS


class PWRDataBlock(ModbusSequentialDataBlock):
    """Custom data block that serves live PWR data from a DataFrame."""

    def __init__(self, df: pd.DataFrame):
        self._df = df
        self._idx = 0
        self._speed = 1
        self._running = False
        self._lock = threading.Lock()
        super().__init__(0, [0] * TOTAL_REGS)

    @property
    def idx(self):
        return self._idx

    @property
    def running(self):
        return self._running

    def _pack_float32(self, value: float) -> list:
        """Pack a float32 into 2 uint16 registers (big-endian)."""
        b = struct.pack('>f', float(value))
        hi, lo = struct.unpack('>HH', b)
        return [hi, lo]

    def _unpack_float32(self, hi: int, lo: int) -> float:
        """Unpack 2 uint16 registers to float32."""
        b = struct.pack('>HH', hi, lo)
        return struct.unpack('>f', b)[0]

    def getValues(self, address: int, count: int = 1):
        """Override: serve live data for data registers, stored values for control."""
        with self._lock:
            values = []

            for offset in range(address, address + count):
                if offset < NUM_DATA_REGS:
                    # Data register: serve live from DataFrame
                    values.append(self._get_data_reg(offset))
                elif CONTROL_BASE <= offset < CONTROL_BASE + NUM_CONTROL_REGS:
                    # Control register: serve stored value
                    idx = offset - CONTROL_BASE
                    values.append(self.values[offset])
                else:
                    values.append(0)

            return values

    def setValues(self, address: int, values: list):
        """Override: handle writes to control registers."""
        with self._lock:
            for i, val in enumerate(values):
                offset = address + i
                if CONTROL_BASE <= offset < CONTROL_BASE + NUM_CONTROL_REGS:
                    self.values[offset] = val
                    if offset == CONTROL_BASE + 3:  # Command register
                        self._handle_command(val)

    def _get_data_reg(self, offset: int) -> int:
        """Get a single holding register value from live data."""
        col_idx = offset // 2
        is_high = (offset % 2 == 0)
        col_name = list(REGISTER_MAP.keys())[col_idx] if col_idx < len(REGISTER_MAP) else None
        if col_name is None:
            return 0

        if self._idx >= len(self._df):
            self._running = False

        idx = min(self._idx, len(self._df) - 1)
        value = float(self._df[col_name].iloc[idx])
        hi, lo = self._pack_float32(value)
        return hi if is_high else lo

    def _handle_command(self, cmd: int):
        """Process control command."""
        if cmd == 0:  # Stop
            self._running = False
        elif cmd == 1:  # Play
            self._running = True
        elif cmd == 2:  # Pause
            self._running = False
        elif cmd == 3:  # Reset
            self._idx = 0
            self._running = False

    def tick(self):
        """Advance playback by one step. Call periodically from a thread."""
        with self._lock:
            if self._running and self._idx < len(self._df) - 1:
                speed = max(1, self.values[CONTROL_BASE + 2])
                self._idx = min(self._idx + speed, len(self._df) - 1)
                # Update index registers
                self.values[CONTROL_BASE] = (self._idx >> 16) & 0xFFFF
                self.values[CONTROL_BASE + 1] = self._idx & 0xFFFF


def create_server(df: pd.DataFrame, port: int = 5020) -> ModbusServerContext:
    """Create and configure a Modbus TCP server context."""
    if not HAS_PYMODBUS:
        raise ImportError("pymodbus is required. Install with: pip install pymodbus")

    block = PWRDataBlock(df)
    store = ModbusSlaveContext(hr=block, zero_mode=True)
    context = ModbusServerContext(slaves=store, single=True)
    return context, block


def run_server(df: pd.DataFrame, port: int = 5020):
    """Start the Modbus TCP server in the foreground."""
    context, block = create_server(df, port)

    print(f"Modbus server starting on 0.0.0.0:{port}")
    print(f"  {len(df)} timesteps loaded, {len(REGISTER_MAP)} variables")
    print(f"  Register range: 0-{NUM_DATA_REGS-1} (float32 data)")
    print(f"  Control registers: {CONTROL_BASE}-{CONTROL_BASE + NUM_CONTROL_REGS - 1}")

    # Background tick for auto-playback
    def tick_loop():
        while True:
            time.sleep(0.01)
            block.tick()

    tick_thread = threading.Thread(target=tick_loop, daemon=True)
    tick_thread.start()

    StartTcpServer(context=context, address=("0.0.0.0", port))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Picasso Modbus TCP Server")
    parser.add_argument("--port", type=int, default=5020, help="TCP port (default: 5020)")
    parser.add_argument("--csv", type=str, default=None,
                        help="CSV file to serve (default: generate from simulator)")
    args = parser.parse_args()

    if args.csv:
        df = pd.read_csv(args.csv)
    else:
        sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
        from pwr_sim import PWRSolver
        print("Generating simulator data...")
        solver = PWRSolver()
        df = solver.simulate(t_span=(0, 60), dt=0.01)

    run_server(df, args.port)
