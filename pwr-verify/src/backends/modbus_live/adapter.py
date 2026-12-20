"""ModbusLiveBackend — Live data from pwr-sim via Modbus TCP.

Implements BackendAdapter by wrapping DataCollector in Modbus mode.
Suitable for real-time dashboard display alongside the verification engines.
"""
from ..base import BackendAdapter, CANONICAL_SV_KEYS


class ModbusLiveBackend(BackendAdapter):
    """Read live sensor data from a pwr-sim Modbus TCP server.

    The server serves 15 float32 values at holding registers 200-229
    in SI units (W, Pa, K, kg/s).  This backend wraps DataCollector
    to read them and maps them to canonical state vector keys.

    Unavailable spatial/pressurizer/xenon keys are filled with defaults
    so the residual engines can still compute core residuals.
    """

    def __init__(self, name="modbus_live", config=None):
        super().__init__(name=name, config=config)
        host = config.get('host', '127.0.0.1') if config else '127.0.0.1'
        port = config.get('port', 5020) if config else 5020
        register_base = config.get('register_base', 200) if config else 200

        from bridge.data_collector import DataCollector
        self._collector = DataCollector(
            source='modbus', host=host, port=port,
            register_base=register_base)

    def generate(self, **kwargs):
        """Live mode: no pre-generated DataFrame.  Returns None."""
        return None

    def extract(self, native_data=None) -> dict:
        """Read latest Modbus data and return canonical state vector dict."""
        data = self._collector.read_latest()
        if not data:
            return {}

        sv = {}

        # Direct 1:1 mappings
        _direct = {
            'P_th': 'P_th', 'T_f': 'T_f', 'T_m': 'T_m',
            'T_in': 'T_in', 'T_out': 'T_out', 'T_sat': 'T_sat',
            'P_rcp': 'P_rcp', 'P_sg': 'P_sg',
            'mdot_M': 'mdot_M', 'mdot_steam': 'mdot_steam',
            'mdot_fw': 'mdot_fw', 'P_elec': 'P_elec',
            'rho_ext': 'rho_ext',
        }
        for dc_key, sv_key in _direct.items():
            if dc_key in data:
                sv[sv_key] = float(data[dc_key])

        sv['time'] = float(data.get('time', 0.0))

        # Defaults for keys not available via Modbus
        sv.setdefault('T_l', 618.5)
        sv.setdefault('M_l', 1.5e4)
        sv.setdefault('L_pzr', 3.38)
        sv.setdefault('I_135', 1.0)
        sv.setdefault('Xe_135', 1.0)
        sv.setdefault('pump_head', 100.0)

        # Spatial keys: copied from scalar sensors as best-effort
        T_m = sv.get('T_m', 583.0)
        T_f = sv.get('T_f', 900.0)
        T_out = sv.get('T_out', 600.0)
        T_in = sv.get('T_in', 563.0)
        sv.setdefault('T_cold_leg', T_in)
        sv.setdefault('T_hot_leg', T_out)
        sv.setdefault('T_m_bottom', T_m - 15)
        sv.setdefault('T_m_mid', T_m)
        sv.setdefault('T_m_top', T_m + 15)
        sv.setdefault('T_f_bottom', T_f - 200)
        sv.setdefault('T_f_mid', T_f)
        sv.setdefault('T_f_top', T_f + 200)

        sv.setdefault('P_pump_discharge', 16.0e6)
        sv.setdefault('P_pump_suction', 15.2e6)
        sv.setdefault('P_core_inlet', 15.5e6)
        sv.setdefault('P_core_outlet', 15.3e6)
        sv.setdefault('P_sg_inlet', 15.3e6)

        return sv

    def get_capabilities(self) -> set:
        """Canonical keys that this backend can provide.

        Core thermal-hydraulics keys come from Modbus.  Spatial and
        equipment keys have defaults but the engines handle missing
        keys gracefully.
        """
        return {
            'time', 'P_th', 'T_f', 'T_m', 'T_in', 'T_out',
            'P_sg', 'T_sat', 'P_rcp', 'mdot_M', 'mdot_steam', 'mdot_fw',
            'P_elec', 'rho_ext',
            'T_l', 'M_l', 'L_pzr', 'I_135', 'Xe_135',
            'T_cold_leg', 'T_hot_leg',
            'T_m_bottom', 'T_m_mid', 'T_m_top',
            'T_f_bottom', 'T_f_mid', 'T_f_top',
            'P_pump_discharge', 'P_pump_suction',
            'P_core_inlet', 'P_core_outlet', 'P_sg_inlet',
            'pump_head',
        }

    @property
    def connected(self) -> bool:
        return self._collector.connected

    def close(self):
        self._collector.close()
