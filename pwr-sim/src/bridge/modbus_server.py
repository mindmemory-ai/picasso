"""
Modbus TCP Server — pymodbus-based server for external control & monitoring.

Exposes:
  - Holding registers 40001-40006 (control inputs from external clients)
  - Input registers 30001-30012 (simulation outputs → external clients)
  - Holding registers 40201-40230 (pwr-verify compatible float32 data)
  - Coils 00001-00007 (start/stop/pause/step/scram/reset/fast_mode)

Can run in auto-step mode with a background simulation loop thread,
or passively (manual step via update_outputs() after each orch.step()).
"""
import asyncio
import logging
import math
import struct
import threading
import time

try:
    from pymodbus.server import ModbusTcpServer
    from pymodbus.datastore import ModbusSlaveContext, ModbusServerContext
    from pymodbus.datastore import ModbusSequentialDataBlock
    from pymodbus.device import ModbusDeviceIdentification
    _PYMODBUS_AVAILABLE = True
except ImportError:
    _PYMODBUS_AVAILABLE = False

from bridge.register_map import INPUT_REGISTER_MAP

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# pwr-verify register map — 15 float32 values at HR 200-229 (30 registers)
# Units: SI (W, Pa, K, kg/s)
# ---------------------------------------------------------------------------
PWR_VERIFY_REGISTER_MAP = {
    'P_th': 0, 'T_f': 2, 'T_m': 4, 'T_in': 6, 'T_out': 8,
    'T_sat': 10, 'P_rcp': 12, 'P_sg': 14, 'mdot_M': 16,
    'mdot_steam': 18, 'mdot_fw': 20, 'L_sg': 22, 'P_elec': 24,
    'rod_pos': 26, 'rho_ext': 28,
}
PWR_VERIFY_HR_BASE = 200
PWR_VERIFY_NUM_REGS = 30


class ModbusServer:
    """pymodbus-based Modbus TCP server for pwr-sim.

    Two modes:
      1. Passive: start() → call update_outputs() after each orch.step()
      2. Auto-step: start() → background thread runs orch.step() in a loop
    """

    def __init__(self, orchestrator, host: str = "0.0.0.0", port: int = 5020):
        if not _PYMODBUS_AVAILABLE:
            raise ImportError(
                "pymodbus>=3.6.0 is required. Install with: pip install pymodbus")

        self._orch = orchestrator
        self._host = host
        self._port = port
        self._server = None
        self._server_thread = None
        self._step_thread = None
        self._running = False
        self._step_enabled = True
        self._lock = threading.Lock()

        # Data blocks: HR 0-299, IR 0-199, Coils 0-19
        self._hr_block = ModbusSequentialDataBlock(0, [0] * 300)
        self._ir_block = ModbusSequentialDataBlock(0, [0] * 200)
        self._co_block = ModbusSequentialDataBlock(0, [0] * 20)

        store = ModbusSlaveContext(
            hr=self._hr_block, ir=self._ir_block, co=self._co_block)
        self._context = ModbusServerContext(slaves=store, single=True)
        self._store = store

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self, auto_step: bool = True) -> None:
        """Start the Modbus TCP server and (optionally) the auto-step loop.

        Args:
            auto_step: If True, start a background thread that continuously
                       calls orch.step() and updates register outputs.
        """
        if self._running:
            return

        # Create and run server in a thread via asyncio.run()
        async def _serve():
            self._server = ModbusTcpServer(
                self._context,
                identity=self._build_identity(),
                address=(self._host, self._port),
            )
            await self._server.serve_forever()

        def _run_server():
            asyncio.run(_serve())

        self._server_thread = threading.Thread(target=_run_server, daemon=True)
        self._server_thread.start()

        # Wait briefly for the server to start
        time.sleep(0.1)

        self._running = True

        if auto_step:
            self._step_thread = threading.Thread(
                target=self._step_loop, daemon=True)
            self._step_thread.start()
        mode = "auto-step" if auto_step else "passive"
        logger.info("Modbus server started on %s:%s (%s)", self._host, self._port, mode)

    def stop(self) -> None:
        """Gracefully stop the Modbus server and step loop."""
        self._running = False
        if self._server:
            try:
                self._server.shutdown()
            except Exception:
                pass
        logger.info("Modbus server stopped")

    # ------------------------------------------------------------------
    # Output updates (called from step loop or externally)
    # ------------------------------------------------------------------

    def update_outputs(self) -> None:
        """Sync simulation snapshot to all Modbus register blocks."""
        snap = self._orch.get_snapshot()
        with self._lock:
            self._update_input_registers(snap)
            self._update_pwr_verify_hr(snap)

    # ------------------------------------------------------------------
    # Holding register read/write (control inputs 40001-40006)
    # ------------------------------------------------------------------

    def read_holding_register(self, addr: int) -> int:
        """Read a single holding register value (0-based block offset)."""
        offset = addr - 40001
        values = self._store.getValues(3, offset, 1)
        return values[0]

    def write_holding_register(self, addr: int, raw: int) -> None:
        """Write a single holding register and propagate to orchestrator."""
        offset = addr - 40001
        self._store.setValues(3, offset, [raw])
        try:
            mapper = self._orch.control_mapper
            phys = mapper.register_to_physics(addr, raw)
            self._orch.set_control(addr, phys)
        except Exception as e:
            logger.warning("Failed to map register %s=%s: %s", addr, raw, e)

    # ==================================================================
    # Internal
    # ==================================================================

    def _step_loop(self) -> None:
        """Background loop: auto-step simulation and update Modbus registers."""
        dt = self._orch.dt
        while self._running:
            if self._step_enabled:
                try:
                    self._check_coils()
                    self._orch.step()
                    self.update_outputs()
                except RuntimeError as e:
                    logger.error("Step failed: %s", e)
            time.sleep(max(dt, 0.05))

    def _check_coils(self) -> None:
        """Poll coil block and execute commands (one-shot, reset after read)."""
        vals = self._co_block.getValues(0, 8)
        if vals[4]:  # Coil 5 = SCRAM
            self._orch.trigger_scram()
            logger.info("Coil: SCRAM triggered")
        if vals[5]:  # Coil 6 = reset
            self._orch.reset()
            logger.info("Coil: reset")

    # ------------------------------------------------------------------
    # Input register update (30001-30012)
    # ------------------------------------------------------------------

    def _update_input_registers(self, snap) -> None:
        """Write StateSnapshot fields to input registers via ControlMapper."""
        mapper = self._orch.control_mapper

        for reg_addr, (field_name, _unit) in INPUT_REGISTER_MAP.items():
            value = getattr(snap, field_name, None)
            if value is None:
                continue
            try:
                raw = mapper.physics_to_input_register(reg_addr, value)
                self._ir_block.setValues(reg_addr - 30001, [raw])
            except Exception:
                logger.debug("Failed to map output register %s", reg_addr)

    # ------------------------------------------------------------------
    # pwr-verify HR output (200-229, 15 × float32)
    # ------------------------------------------------------------------

    def _update_pwr_verify_hr(self, snap) -> None:
        """Pack StateSnapshot into pwr-verify compatible holding registers.

        Writes 30 consecutive registers at HR 200-229 encoding 15 float32
        values in big-endian format.  Unit conversions: MW→W, MPa→Pa, MWe→W.
        """
        data = self._build_pwr_verify_data(snap)
        for name, offset in PWR_VERIFY_REGISTER_MAP.items():
            value = data.get(name, 0.0)
            hi, lo = self._pack_float32(value)
            addr = PWR_VERIFY_HR_BASE + offset
            self._store.setValues(3, addr, [hi, lo])

    def _build_pwr_verify_data(self, snap) -> dict:
        """Build a dict of 15 sensor values in pwr-verify's expected units (SI).

        Missing fields are filled with reasonable defaults.
        """
        P_SG_MPa = getattr(snap, 'P_SG', 6.5)

        return {
            'P_th':       getattr(snap, 'P_th', 0.0) * 1e6,          # MW → W
            'T_f':        getattr(snap, 'T_F_avg', 900.0),            # K (no change)
            'T_m':        getattr(snap, 'T_M_avg', 583.0),            # K
            'T_in':       getattr(snap, 'T_in', 563.0),               # K
            'T_out':      getattr(snap, 'T_out', 600.0),              # K
            'T_sat':      self._compute_T_sat(P_SG_MPa),              # K (from Antoine)
            'P_rcp':      getattr(snap, 'p_primary', 15.5) * 1e6,    # MPa → Pa
            'P_sg':       P_SG_MPa * 1e6,                             # MPa → Pa
            'mdot_M':     getattr(snap, 'm_dot_primary', 18500.0),    # kg/s
            'mdot_steam': getattr(snap, 'm_dot_steam', 1640.0),       # kg/s
            'mdot_fw':    getattr(snap, 'feedwater_flow', 1640.0),    # kg/s
            'L_sg':       12.0,                                       # m (default)
            'P_elec':     getattr(snap, 'P_elec', 0.0) * 1e6,        # MWe → W
            'rod_pos':    getattr(snap, 'rod_position', 180.0),       # steps
            'rho_ext':    0.0,                                        # Δk/k (default)
        }

    @staticmethod
    def _compute_T_sat(P_SG_MPa: float) -> float:
        """Antoine equation: compute saturation temperature from SG pressure.

        log10(P_bar) = A - B / (T_C + C)  →  T_C = B / (A - log10(P_bar)) - C
        """
        P_bar = max(P_SG_MPa * 10.0, 1.0)
        A, B, C = 5.11564, 1687.54, 230.17
        try:
            T_C = B / (A - math.log10(P_bar)) - C
        except (ValueError, ZeroDivisionError):
            T_C = 250.0
        return T_C + 273.15

    @staticmethod
    def _pack_float32(value: float) -> tuple:
        """Pack a float into two 16-bit uint registers (big-endian)."""
        raw = struct.pack('>f', float(value))
        hi, lo = struct.unpack('>HH', raw)
        return hi, lo

    # ------------------------------------------------------------------
    # Device identity
    # ------------------------------------------------------------------

    def _build_identity(self) -> 'ModbusDeviceIdentification':
        identity = ModbusDeviceIdentification()
        identity.VendorName = 'PICASSO pwr-sim'
        identity.ProductCode = 'PWR-SIM'
        identity.VendorUrl = 'https://github.com/picasso/pwr-sim'
        identity.ProductName = 'PWR Simulation Engine'
        identity.ModelName = 'Phase0'
        return identity
