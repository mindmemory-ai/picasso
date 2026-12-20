"""Tests for ControlMapper — see api-spec.md §三."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from control_mapper import ControlMapper


def test_register_to_physics_rod():
    mapper = ControlMapper()
    assert mapper.register_to_physics(40001, 0) == 0.0
    assert mapper.register_to_physics(40001, 228) == 228.0
    assert mapper.register_to_physics(40001, 114) == 114.0


def test_register_to_physics_boron():
    mapper = ControlMapper()
    assert mapper.register_to_physics(40002, 0) == 0.0
    assert mapper.register_to_physics(40002, 2500) == 2500.0
    assert mapper.register_to_physics(40002, 1200) == 1200.0


def test_register_to_physics_pump_speed():
    mapper = ControlMapper()
    assert mapper.register_to_physics(40003, 0) == 0.0
    assert mapper.register_to_physics(40003, 1000) == 1.0
    assert mapper.register_to_physics(40003, 500) == 0.5


def test_register_to_physics_valve():
    mapper = ControlMapper()
    v = mapper.register_to_physics(40004, 850)
    assert abs(v - 0.85) < 0.01


def test_register_to_physics_feedwater():
    mapper = ControlMapper()
    assert mapper.register_to_physics(40005, 0) == 0.0
    assert mapper.register_to_physics(40005, 1850) == 1850.0


def test_register_to_physics_power_sp():
    mapper = ControlMapper()
    assert mapper.register_to_physics(40006, 0) == 0.0
    assert mapper.register_to_physics(40006, 100) == 100.0


def test_physics_to_register_roundtrip():
    mapper = ControlMapper()
    for addr in [40001, 40002, 40003, 40004, 40005, 40006]:
        phys = mapper.register_to_physics(addr, 100)
        raw = mapper.physics_to_register(addr, phys)
        # Round-trip should be close (may differ by ±1 due to rounding)
        assert abs(raw - 100) <= 1


def test_out_of_range_clamp():
    mapper = ControlMapper()
    # Should clamp to valid range
    assert mapper.register_to_physics(40001, -999) == 0.0
    assert mapper.register_to_physics(40001, 99999) == 228.0


def test_unknown_register_raises():
    mapper = ControlMapper()
    try:
        mapper.register_to_physics(49999, 0)
        assert False, "Should have raised KeyError"
    except KeyError:
        pass


def test_build_rod_mask_shape():
    mapper = ControlMapper({'core_nx': 16, 'core_ny': 16, 'core_nz': 10})
    mask = mapper.build_rod_mask(114)
    assert mask.shape == (16, 16, 10)
    assert mask.dtype == np.float32


def test_build_rod_mask_zeros_when_withdrawn():
    mapper = ControlMapper()
    mask = mapper.build_rod_mask(0)
    assert np.all(mask == 0.0)


def test_build_rod_mask_nonzero_when_inserted():
    mapper = ControlMapper()
    mask = mapper.build_rod_mask(228)
    assert np.any(mask > 0.0)


def test_build_rod_mask_monotonic():
    """More insertion → more absorption."""
    mapper = ControlMapper({'core_nx': 16, 'core_ny': 16, 'core_nz': 10})
    mask1 = mapper.build_rod_mask(50)
    mask2 = mapper.build_rod_mask(200)
    assert np.sum(mask2) > np.sum(mask1)


def test_physics_to_input_register():
    mapper = ControlMapper()
    raw = mapper.physics_to_input_register(30001, 3000.0)
    assert 0 <= raw <= 65535
    # Round-trip
    phys = mapper.input_register_to_physics(30001, raw)
    assert abs(phys - 3000.0) < 0.1


def test_input_register_map_all():
    mapper = ControlMapper()
    for addr in mapper.INPUT_REGISTERS:
        raw = mapper.physics_to_input_register(addr, 100.0)
        assert isinstance(raw, int), f"Failed for addr {addr}"
