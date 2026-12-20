"""
Data Collector — Reads PWR sensor data via Modbus TCP or CSV fallback.

Provides a unified interface for the verification engine and dashboard,
regardless of whether data comes from a live Modbus server or a CSV file.

Usage:
    # Modbus mode
    collector = DataCollector(source='modbus', host='127.0.0.1', port=5020)
    data = collector.read_latest()  # → Dict[str, float]

    # CSV replay mode (no Modbus dependency)
    collector = DataCollector(source='csv', csv_path='data.csv')
    collector.play()  # start auto-advance
    data = collector.read_latest()
"""
import sys
import time
import threading
import struct
from collections import deque
from typing import Dict, Optional
import numpy as np
import pandas as pd

try:
    from pymodbus.client import ModbusTcpClient
    HAS_PYMODBUS = True
except ImportError:
    HAS_PYMODBUS = False


REGISTER_MAP = {
    'P_th': 0, 'T_f': 2, 'T_m': 4, 'T_in': 6, 'T_out': 8,
    'T_sat': 10, 'P_rcp': 12, 'P_sg': 14, 'mdot_M': 16,
    'mdot_steam': 18, 'mdot_fw': 20, 'L_sg': 22, 'P_elec': 24,
    'rod_pos': 26, 'rho_ext': 28,
}
NUM_DATA_REGS = 30

CONTROL_BASE = 100
CONTROL_PLAY = 1
CONTROL_PAUSE = 2
CONTROL_RESET = 3


class DataCollector:
    """Unified data source for the Picasso verification pipeline.

    Two modes:
      - 'modbus': Read holding registers from a Modbus TCP server
      - 'csv': Read rows from a DataFrame (offline testing, no Modbus needed)
    """

    def __init__(self, source: str = 'csv', csv_path: Optional[str] = None,
                 df: Optional[pd.DataFrame] = None,
                 host: str = '127.0.0.1', port: int = 5020,
                 register_base: int = 0):
        self.source = source
        self._register_base = register_base
        self._client = None
        self._df = None
        self._idx = 0
        self._running = False
        self._speed = 1
        self._lock = threading.Lock()
        self._connected = False

        if source == 'modbus':
            if not HAS_PYMODBUS:
                raise ImportError("pymodbus is required for Modbus mode. "
                                  "Use source='csv' or install pymodbus.")
            self._client = ModbusTcpClient(host, port=port)
            self._connected = self._client.connect()
            if self._connected:
                print(f"Connected to Modbus server at {host}:{port}")
            else:
                print(f"Warning: Could not connect to {host}:{port}")

        elif source == 'csv':
            if df is not None:
                self._df = df
            elif csv_path is not None:
                self._df = pd.read_csv(csv_path)
            else:
                # Generate default data from simulator
                sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
                from pwr_sim import PWRSolver
                solver = PWRSolver()
                self._df = solver.simulate(t_span=(0, 60), dt=0.01)
            self._connected = True

        else:
            raise ValueError(f"Unknown source: {source}")

        self._latest: Dict[str, float] = {}

    # --- CSV Mode ---

    def play(self):
        """Start CSV auto-advance."""
        with self._lock:
            self._running = True

    def pause(self):
        """Pause CSV auto-advance."""
        with self._lock:
            self._running = False

    def reset(self):
        """Reset CSV to beginning."""
        with self._lock:
            self._idx = 0
            self._running = False

    def set_speed(self, speed: int):
        with self._lock:
            self._speed = max(1, speed)

    def tick(self):
        """Advance CSV playback by one step."""
        with self._lock:
            if self._running and self._df is not None:
                self._idx = min(self._idx + self._speed, len(self._df) - 1)

    # --- Unified Interface ---

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def idx(self) -> int:
        return self._idx

    def read_latest(self) -> Dict[str, float]:
        """Read the current sensor snapshot.

        Returns:
            Dict mapping variable name → float value.
        """
        if self.source == 'modbus':
            return self._read_modbus()
        else:
            return self._read_csv()

    def _read_modbus(self) -> Dict[str, float]:
        if not self._client:
            return self._latest

        # Reconnect if disconnected
        if not self._connected:
            try:
                self._connected = self._client.connect()
            except Exception:
                return self._latest
            if not self._connected:
                return self._latest

        try:
            result = self._client.read_holding_registers(
                address=self._register_base, count=NUM_DATA_REGS, slave=1)
            if result.isError():
                self._connected = False
                return self._latest

            data = {}
            for name, addr in REGISTER_MAP.items():
                hi = result.registers[addr]
                lo = result.registers[addr + 1]
                b = struct.pack('>HH', hi, lo)
                data[name] = struct.unpack('>f', b)[0]

            data['time'] = data.get('time', 0.0) + 0.1  # estimate from dt
            self._latest = data
            return data

        except Exception as e:
            self._connected = False
            return self._latest

    def _read_csv(self) -> Dict[str, float]:
        if self._df is None:
            return self._latest

        row = self._df.iloc[self._idx]
        data = {col: float(row[col]) for col in self._df.columns}
        self._latest = data
        return data

    def close(self):
        """Close Modbus connection."""
        if self._client:
            self._client.close()
            self._connected = False


if __name__ == "__main__":
    print("Data Collector — Quick Test")
    print("=" * 50)

    # Test CSV mode
    collector = DataCollector(source='csv')
    collector.play()
    collector.set_speed(100)

    for _ in range(5):
        collector.tick()
        data = collector.read_latest()
        print(f"t={data.get('time', 0):.2f}s  P_th={data.get('P_th', 0)/1e6:.1f} MW  "
              f"T_m={data.get('T_m', 0)-273.15:.1f}°C  "
              f"P_elec={data.get('P_elec', 0)/1e6:.1f} MWe")
        time.sleep(0.1)

    collector.pause()
    print("CSV mode OK.")
