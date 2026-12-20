"""Smoke tests for dashboard module imports and component construction."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def test_mock_provider_import():
    from src.dashboard.data.mock_provider import MockProvider, StateSnapshot
    p = MockProvider(seed=0)
    s = p.get_snapshot()
    assert s.P_th > 0
    assert s.T_F_avg > 0
    assert isinstance(s.converged, bool)


def test_mock_provider_controls():
    from src.dashboard.data.mock_provider import MockProvider
    p = MockProvider(seed=0)
    p.apply_control(rod=100, boron=800)
    s = p.get_snapshot()
    assert s.rod_position == 100
    assert s.boron_ppm == 800


def test_mock_provider_scram():
    from src.dashboard.data.mock_provider import MockProvider
    p = MockProvider(seed=0)
    p.trigger_scram()
    s = p.get_snapshot()
    assert s.scram_active is True
    assert s.rod_position == 0
    p.reset_scram()
    s2 = p.get_snapshot()
    assert s2.scram_active is False


def test_flow_diagram_builds():
    from src.dashboard.data.mock_provider import MockProvider
    from src.dashboard.components.flow_diagram import build_flow_diagram
    p = MockProvider()
    s = p.get_snapshot()
    el = build_flow_diagram(s)
    assert el is not None
    assert len(el.children) == 2  # diagram row + feedback lines


def test_gauge_panel_builds():
    from src.dashboard.data.mock_provider import MockProvider
    from src.dashboard.components.gauge_panel import build_gauge_panel
    p = MockProvider()
    s = p.get_snapshot()
    el = build_gauge_panel(s)
    assert el is not None
    assert len(el.children) == 5


def test_control_tab_builds():
    from src.dashboard.layouts.control_tab import build_control_tab
    el = build_control_tab()
    assert el is not None


def test_trend_tab_builds():
    from src.dashboard.layouts.trend_tab import build_trend_tab
    el = build_trend_tab()
    assert el is not None


def test_dash_app_creates():
    from src.dashboard.app import app
    assert app.title == 'PWR-SIM — 核电站仿真引擎'
    assert len(app.callback_map) > 0


def test_state_snapshot_fields():
    from src.dashboard.data.mock_provider import StateSnapshot
    s = StateSnapshot()
    assert hasattr(s, 'P_th')
    assert hasattr(s, 'T_F_avg')
    assert hasattr(s, 'T_M_avg')
    assert hasattr(s, 'T_out')
    assert hasattr(s, 'P_SG')
    assert hasattr(s, 'P_elec')
    assert hasattr(s, 'rod_position')
    assert hasattr(s, 'scram_active')
