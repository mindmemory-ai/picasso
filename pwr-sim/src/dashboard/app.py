"""PWR-SIM Web Dashboard — Nuclear Power Plant Simulation Engine.

2-tab Dash app:
  - Tab 1 (/): 操控面板 — control panel with flow diagram
  - Tab 2 (/trend): 趋势分析 — gauge panel + trend curves + 3D core

Usage:
    python -m src.dashboard.app                           # mock provider
    PWR_USE_REAL=1 python -m src.dashboard.app            # real PINN orchestrator
    Then open http://127.0.0.1:8050 in a browser.
"""
import os
import sys

# Ensure pwr-sim source root is on path
_sim_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _sim_root not in sys.path:
    sys.path.insert(0, _sim_root)

import dash
from dash import dcc, html, Input, Output

from src.dashboard.layouts.control_tab import build_control_tab
from src.dashboard.layouts.trend_tab import build_trend_tab


def _create_provider():
    """Instantiate the data provider based on PWR_USE_REAL env var."""
    use_real = os.environ.get("PWR_USE_REAL", "").strip() in ("1", "true", "yes")
    if use_real:
        from src.dashboard.data.orchestrator_provider import OrchestratorProvider
        print("Using real PINN Orchestrator provider")
        return OrchestratorProvider()
    else:
        from src.dashboard.data.mock_provider import MockProvider
        print("Using MockProvider (set PWR_USE_REAL=1 for real PINN)")
        return MockProvider()


# ── Global state ──
provider = _create_provider()


def build_navbar(pathname='/'):
    """Navigation bar with active state highlighting."""
    links = [
        ('/', '操控面板'),
        ('/trend', '趋势分析'),
    ]
    link_els = []
    for href, label in links:
        is_active = (pathname == href)
        cls = 'nav-link active' if is_active else 'nav-link'
        link_els.append(dcc.Link(label, href=href, className=cls))
    return html.Nav([
        html.Div([
            html.Span('⚛', className='brand-icon'),
            html.Span('PWR-SIM', className='brand-text'),
        ], className='navbar-brand'),
        html.Div(link_els, className='navbar-links'),
    ], id='navbar', className='navbar')


# ── Dash App ──
app = dash.Dash(__name__, title='PWR-SIM — 核电站仿真引擎')
app.config.suppress_callback_exceptions = True

app.layout = html.Div([
    dcc.Location(id='url', refresh=False),
    build_navbar('/'),
    html.Div(id='page-content'),
    dcc.Store(id='sim-state', data={}),
    dcc.Store(id='sim-running', data=False),
    dcc.Store(id='sim-speed', data=50),
    dcc.Interval(id='fast-interval', interval=200),     # 200ms: flow diagram + gauges
    dcc.Interval(id='slow-interval', interval=1000),    # 1s: curves
    dcc.Interval(id='very-slow-interval', interval=2000),  # 2s: 3D core
])


# ── Page Routing ──
@app.callback(
    Output('page-content', 'children'),
    Input('url', 'pathname'),
)
def render_page(pathname):
    if pathname == '/trend':
        return build_trend_tab()
    return build_control_tab()


# ── NavBar active state update ──
@app.callback(
    Output('navbar', 'children'),
    Input('url', 'pathname'),
)
def update_navbar(pathname):
    return build_navbar(pathname).children


# ── Register Callbacks ──
from src.dashboard.callbacks.control_callbacks import register_control_callbacks
register_control_callbacks()
from src.dashboard.callbacks.trend_callbacks import register_trend_callbacks
register_trend_callbacks()

# ── Launch ──
if __name__ == '__main__':
    debug = os.environ.get("PWR_DEBUG", "").strip() in ("1", "true", "yes")
    print(f"PWR-SIM Dashboard starting on http://127.0.0.1:8050 (debug={debug})")
    app.run(debug=debug, host='127.0.0.1', port=8050)
