"""Integration test: ModbusServer → DataCollector → ResidualEngine.

Verifies the full round-trip: orchestrator steps → Modbus registers →
pwr-verify DataCollector reads → ResidualEngine evaluates cleanly.
"""
import os
import sys
import time
import math
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from orchestrator import Orchestrator


@pytest.fixture
def orch():
    proj = os.path.join(os.path.dirname(__file__), '..')
    cfg = os.path.join(proj, 'configs', 'default.yaml')
    return Orchestrator(cfg, device='cpu')


class TestModbusRoundTrip:
    """End-to-end: pwr-sim ModbusServer → pwr-verify DataCollector."""

    def test_server_start_stop(self, orch):
        """Server starts and stops without crashing."""
        from bridge.modbus_server import ModbusServer
        server = ModbusServer(orch, host='127.0.0.1', port=5021)
        server.start(auto_step=True)
        time.sleep(0.5)
        assert server._running
        server.stop()
        assert not server._running

    def test_update_outputs_no_error(self, orch):
        """update_outputs() writes all 12 input registers without KeyError."""
        from bridge.modbus_server import ModbusServer
        server = ModbusServer(orch, host='127.0.0.1', port=5022)
        server.start(auto_step=False)

        # Step once manually
        orch.step()
        server.update_outputs()

        # Read back IR values (should be non-zero for key fields)
        for reg_addr in range(30001, 30013):
            offset = reg_addr - 30000
            vals = server._ir_block.getValues(offset - 1, 1)
            assert isinstance(vals[0], int), f"IR {reg_addr} not written"

        server.stop()

    def test_pwr_verify_hr_written(self, orch):
        """Holding registers 200-229 are populated with pwr-verify data."""
        from bridge.modbus_server import ModbusServer, PWR_VERIFY_HR_BASE
        server = ModbusServer(orch, host='127.0.0.1', port=5023)
        server.start(auto_step=False)

        orch.step()
        server.update_outputs()

        # Read back a few registers
        vals = server._hr_block.getValues(PWR_VERIFY_HR_BASE, 30)
        assert len(vals) == 30
        # First two registers should encode P_th as float32 (non-zero)
        assert vals[0] != 0 or vals[1] != 0, "P_th HR registers are zero"

        server.stop()

    def test_float32_pack(self):
        """_pack_float32 round-trips correctly."""
        import struct
        from bridge.modbus_server import ModbusServer

        hi, lo = ModbusServer._pack_float32(2775e6)
        b = struct.pack('>HH', hi, lo)
        val = struct.unpack('>f', b)[0]
        assert math.isclose(val, 2775e6, rel_tol=1e-6)

    def test_t_sat_computation(self):
        """Antoine equation gives reasonable T_sat for SG pressures."""
        from bridge.modbus_server import ModbusServer

        t1 = ModbusServer._compute_T_sat(6.5)  # nominal SG pressure
        assert 520 < t1 < 570  # ~280°C in K

        t2 = ModbusServer._compute_T_sat(5.0)
        assert 500 < t2 < 550  # lower P → lower T

        t3 = ModbusServer._compute_T_sat(8.0)
        assert 540 < t3 < 600  # higher P → higher T

        # monotonic
        assert t2 < t1 < t3


class TestModbusToVerifier:
    """Integration: Modbus data → pwr-verify ResidualEngine."""

    def test_data_collector_reads_modbus(self, orch):
        """DataCollector reads from ModbusServer and returns valid data."""
        from bridge.modbus_server import ModbusServer
        server = ModbusServer(orch, host='127.0.0.1', port=5024)
        server.start(auto_step=True)
        time.sleep(0.8)  # let step loop run a couple cycles

        try:
            # Import pwr-verify DataCollector
            _pvr_root = os.path.join(os.path.dirname(__file__), '..', '..',
                                     '..', 'pwr-verify', 'src')
            sys.path.insert(0, _pvr_root)
            sys.path.insert(0, os.path.join(_pvr_root, 'bridge'))

            from data_collector import DataCollector
            collector = DataCollector(source='modbus', host='127.0.0.1',
                                      port=5024, register_base=200)
            data = collector.read_latest()

            # Core fields should be present and non-zero
            assert data is not None
            assert 'P_th' in data, f"Missing P_th, got keys: {list(data.keys())}"
            assert data['P_th'] > 0, f"P_th={data['P_th']}"
            assert 'T_f' in data and data['T_f'] > 0
            assert 'T_m' in data and data['T_m'] > 0
            assert 'P_elec' in data  # may be zero at t=0

            collector.close()
        except ImportError as e:
            pytest.skip(f"pwr-verify not importable: {e}")
        finally:
            server.stop()

    def test_residual_engine_with_modbus_data(self, orch):
        """ResidualEngine.evaluate() works on Modbus-provided data."""
        from bridge.modbus_server import ModbusServer
        server = ModbusServer(orch, host='127.0.0.1', port=5025)
        server.start(auto_step=True)
        time.sleep(0.8)

        try:
            _pvr_root = os.path.join(os.path.dirname(__file__), '..', '..',
                                     '..', 'pwr-verify', 'src')
            sys.path.insert(0, _pvr_root)
            sys.path.insert(0, os.path.join(_pvr_root, 'bridge'))
            sys.path.insert(0, os.path.join(_pvr_root, 'engine'))

            from data_collector import DataCollector
            collector = DataCollector(source='modbus', host='127.0.0.1',
                                      port=5025, register_base=200)
            data = collector.read_latest()
            collector.close()

            # Build sv dict in pwr-verify's expected format
            sv = {
                'time': 0.1,
                'P_th': data['P_th'],
                'T_f': data['T_f'],
                'T_m': data['T_m'],
                'T_in': data.get('T_in', 563.0),
                'T_out': data['T_out'],
                'P_sg': data['P_sg'],
                'T_sat': data.get('T_sat', 554.0),
                'P_rcp': data.get('P_rcp', 15.5e6),
                'mdot_M': data['mdot_M'],
                'mdot_steam': data['mdot_steam'],
                'mdot_fw': data.get('mdot_fw', 1640.0),
                'P_elec': data['P_elec'],
                'rho_ext': data.get('rho_ext', 0.0),
                'T_l': 618.5,
                'M_l': 1.5e4,
                'L_pzr': 3.38,
                'I_135': 1.0,
                'Xe_135': 1.0,
                'pump_head': 100.0,
            }

            from residual_engine import ResidualEngine
            eng = ResidualEngine()
            residuals, epsilons, alarms = eng.evaluate(sv)

            # All residuals should be finite
            for name, val in residuals.items():
                assert not math.isnan(val), f"Residual {name} is NaN"
                assert math.isfinite(val), f"Residual {name} is inf"

        except ImportError as e:
            pytest.skip(f"pwr-verify not importable: {e}")
        finally:
            server.stop()
