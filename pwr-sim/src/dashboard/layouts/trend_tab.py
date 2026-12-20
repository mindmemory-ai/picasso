"""Tab 2: 趋势分析 — gauge panel, trend curves, and 3D core visualization."""
from dash import dcc, html


def build_trend_tab():
    """Build the complete trend analysis tab layout.

    Layout:
      - Top: 5 Dash DAQ circular gauges
      - Bottom: sub-tab panel (sensor trends / PINN output / 3D core)
    """
    return html.Div([

        # ── Gauge Panel ──
        html.Div([
            html.Div('📊 关键物理量 — 实时仪表', className='card-header'),
            html.Div(id='gauge-panel-container'),
        ], className='card'),

        # ── Curve Panel with Sub-tabs ──
        html.Div([
            html.Div('📈 趋势曲线', className='card-header'),

            # Sub-tab bar (client-side switching via callback)
            html.Div([
                html.Button('传感器趋势', id='subtab-sensors', n_clicks=0,
                            className='subtab active'),
                html.Button('PINN 输出', id='subtab-pinn', n_clicks=0,
                            className='subtab'),
                html.Button('3D 堆芯', id='subtab-3d', n_clicks=0,
                            className='subtab'),
            ], className='subtab-bar'),

            # Sub-tab content area
            html.Div(id='subtab-content'),

        ], className='card'),

        # Hidden stores
        dcc.Store(id='active-subtab', data='sensors'),

    ], className='page-container')
