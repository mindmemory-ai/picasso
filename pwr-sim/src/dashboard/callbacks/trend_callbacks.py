"""Tab 2 callbacks: gauge updates, sub-tab switching, curve rendering, 3D core."""
from dash import Input, Output, State, callback_context, no_update
from dash import dcc, html
import plotly.graph_objects as go

from src.dashboard.components.gauge_panel import build_gauge_panel

# ── History buffers for trend curves (10 minutes at 1s interval) ──
MAX_HISTORY = 600
_history = {
    't': [], 'P_th': [], 'T_M_avg': [], 'T_out': [],
    'P_elec': [], 'm_dot_steam': [],
    'phi_max': [], 'T_F_peak': [], 'P_SG': [],
}


def _append_history(snap):
    """Append current snapshot values to history buffers."""
    _history['t'].append(snap.t)
    _history['P_th'].append(snap.P_th)
    _history['T_M_avg'].append(snap.T_M_avg)
    _history['T_out'].append(snap.T_out)
    _history['P_elec'].append(snap.P_elec)
    _history['m_dot_steam'].append(snap.m_dot_steam)
    _history['phi_max'].append(snap.phi_max)
    _history['T_F_peak'].append(snap.T_F_peak)
    _history['P_SG'].append(snap.P_SG)

    # Trim overflow
    for key in _history:
        if len(_history[key]) > MAX_HISTORY:
            _history[key] = _history[key][-MAX_HISTORY:]


def _build_sensor_trend_figure():
    """Build sensor trend time-series chart."""
    fig = go.Figure()
    if not _history['t']:
        return fig

    traces = [
        ('P_th', '热功率', 'MW', '#43a047'),
        ('T_M_avg', '冷却剂温度', 'K', '#fb8c00'),
        ('T_out', '热段温度', 'K', '#e53935'),
        ('P_elec', '电功率', 'MWe', '#42a5f5'),
        ('m_dot_steam', '蒸汽流量', 'kg/s', '#ab47bc'),
    ]
    for key, label, unit, color in traces:
        fig.add_trace(go.Scatter(
            x=_history['t'], y=_history[key],
            mode='lines', name=f'{label} ({unit})',
            line=dict(color=color, width=1.5),
        ))

    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=40, r=20, t=20, b=30),
        height=350,
        legend=dict(font=dict(size=11)),
        xaxis_title='时间 (s)',
    )
    return fig


def _build_pinn_trend_figure():
    """Build PINN output trend chart."""
    fig = go.Figure()
    if not _history['t']:
        return fig

    traces = [
        ('phi_max', 'φ_max', 'norm', '#43a047'),
        ('T_F_peak', 'T_F 峰值', 'K', '#fb8c00'),
        ('T_out', 'T_out', 'K', '#e53935'),
        ('P_SG', 'P_SG', 'MPa', '#42a5f5'),
        ('P_elec', 'P_elec', 'MWe', '#ab47bc'),
    ]
    for key, label, unit, color in traces:
        fig.add_trace(go.Scatter(
            x=_history['t'], y=_history[key],
            mode='lines', name=f'{label} ({unit})',
            line=dict(color=color, width=1.5),
        ))

    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=40, r=20, t=20, b=30),
        height=350,
        legend=dict(font=dict(size=11)),
        xaxis_title='时间 (s)',
    )
    return fig


def _build_3d_content(snap):
    """Build 3D core visualization with control bar.

    Renders the analytical flux shape (J0×cosine) as nested isosurfaces
    inside a transparent cylinder boundary, with 24 control rod guide tubes.
    """
    from src.dashboard.components.core3d import build_core3d_figure

    fig = build_core3d_figure(snap)
    return html.Div([
        html.Div([
            html.Span('⚛ 中子通量等值面', style={
                'fontWeight': '600', 'fontSize': '13px',
                'color': 'var(--color-text)',
            }),
            html.Span(' · ', style={'color': 'var(--color-text-muted)'}),
            html.Span('J₀(2.405r/R) × cos(πz/H)', style={
                'fontSize': '12px',
                'color': 'var(--color-text-muted)',
                'fontFamily': 'var(--font-mono)',
            }),
            html.Span(' · ', style={'color': 'var(--color-text-muted)'}),
            html.Span(f'控制棒: {snap.rod_position} steps', style={
                'fontSize': '12px', 'fontWeight': '600',
                'color': 'var(--color-accent)',
                'fontFamily': 'var(--font-mono)',
            }),
        ], className='core3d-controls'),
        dcc.Graph(
            figure=fig,
            id='core-3d-graph',
            config={
                'displayModeBar': True,
                'modeBarButtonsToRemove': ['lasso2d', 'select2d'],
                'displaylogo': False,
                'responsive': True,
                'scrollZoom': True,
            },
            style={'height': '520px'},
        ),
    ])


def register_trend_callbacks():
    """Register all Tab 2 callbacks on the Dash app."""
    from src.dashboard.app import app, provider  # deferred import to break circular dep

    # ── Gauge Panel Update ──
    @app.callback(
        Output('gauge-panel-container', 'children'),
        Input('fast-interval', 'n_intervals'),
        State('sim-running', 'data'),
    )
    def update_gauges(n, running):
        snap = provider.get_snapshot()
        return build_gauge_panel(snap) if running else no_update

    # ── Sub-tab switching ──
    @app.callback(
        Output('active-subtab', 'data'),
        Output('subtab-sensors', 'className'),
        Output('subtab-pinn', 'className'),
        Output('subtab-3d', 'className'),
        Input('subtab-sensors', 'n_clicks'),
        Input('subtab-pinn', 'n_clicks'),
        Input('subtab-3d', 'n_clicks'),
        State('active-subtab', 'data'),
    )
    def switch_subtab(sensors_n, pinn_n, core3d_n, current):
        ctx = callback_context
        if not ctx.triggered:
            return current, 'subtab active', 'subtab', 'subtab'

        trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
        mapping = {
            'subtab-sensors': 'sensors',
            'subtab-pinn': 'pinn',
            'subtab-3d': '3d',
        }
        active = mapping.get(trigger_id, current)

        classes = {
            'sensors': ('subtab active', 'subtab', 'subtab'),
            'pinn': ('subtab', 'subtab active', 'subtab'),
            '3d': ('subtab', 'subtab', 'subtab active'),
        }
        c = classes.get(active, classes['sensors'])
        return active, c[0], c[1], c[2]

    # ── Sub-tab content rendering ──
    @app.callback(
        Output('subtab-content', 'children'),
        Input('active-subtab', 'data'),
        Input('slow-interval', 'n_intervals'),
    )
    def render_subtab_content(active_tab, n):
        snap = provider.get_snapshot()
        _append_history(snap)

        if active_tab == 'pinn':
            return dcc.Graph(
                figure=_build_pinn_trend_figure(),
                id='pinn-trend-chart',
            )
        elif active_tab == '3d':
            return _build_3d_content(snap)
        else:  # sensors (default)
            return dcc.Graph(
                figure=_build_sensor_trend_figure(),
                id='sensor-trend-chart',
            )
