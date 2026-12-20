"""Tab 1: 操控面板 — control panel with flow diagram and equipment controls."""
from dash import dcc, html


def build_control_tab():
    """Build the complete control panel tab layout.

    The layout mirrors a nuclear power plant MCR (Main Control Room):
      - Top: simulation control bar (play/pause/reset, speed, step size)
      - Middle: five-link flow diagram with real-time physics values
      - Left column: reactivity controls (rods, boron, pump)
      - Right column: secondary loop controls (valve, feedwater, power SP)
      - Bottom: SCRAM emergency shutdown button
    """
    return html.Div([

        # ── Simulation Control Bar ──
        html.Div([
            html.Div([
                html.Button('▶ 运行', id='btn-play', n_clicks=0, className='btn btn-play'),
                html.Button('⏸ 暂停', id='btn-pause', n_clicks=0, className='btn btn-pause'),
                html.Button('⏮ 重置', id='btn-reset', n_clicks=0, className='btn btn-reset'),
            ], className='control-group'),
            html.Div([
                html.Label('速度:'),
                dcc.Slider(id='speed-slider', min=1, max=500, step=10, value=50,
                           marks={1: '1x', 100: '100x', 300: '300x', 500: '500x'},
                           tooltip={'placement': 'bottom'}),
            ], className='control-group', style={'flex': '1', 'minWidth': '150px', 'maxWidth': '300px'}),
            html.Div([
                html.Label('步长:'),
                dcc.Dropdown(id='step-size', options=[
                    {'label': '0.01s', 'value': 0.01},
                    {'label': '0.05s', 'value': 0.05},
                    {'label': '0.1s', 'value': 0.1},
                    {'label': '0.5s', 'value': 0.5},
                    {'label': '1.0s', 'value': 1.0},
                ], value=0.1, clearable=False, style={'width': '110px'}),
            ], className='control-group'),
            html.Span(id='sim-status-text', style={
                'fontSize': '13px', 'fontWeight': '600',
                'color': 'var(--color-text-secondary)',
            }),
        ], className='control-bar'),

        # ── Flow Diagram ──
        html.Div([
            html.Div('🔬 五环节流程示意图 — 实时物理状态', className='card-header'),
            html.Div(id='flow-diagram-container'),
        ], className='card'),

        # ── Control Panels (two-column) ──
        html.Div([

            # Left: Reactivity & Primary Loop
            html.Div([
                html.Div([
                    html.Div('⚛ 反应性控制', className='card-header'),

                    html.Label('控制棒位置 (0-228 steps)'),
                    html.Div([
                        dcc.Slider(id='rod-position', min=0, max=228, step=1, value=180,
                                   marks={0: '0', 57: '57', 114: '114', 171: '171', 228: '228'},
                                   tooltip={'placement': 'bottom'}),
                    ]),
                    html.Div([
                        html.Button('+10', id='btn-rod-up', n_clicks=0, className='btn'),
                        html.Button('-10', id='btn-rod-down', n_clicks=0, className='btn'),
                        html.Button('归零', id='btn-rod-zero', n_clicks=0, className='btn'),
                    ], className='control-group', style={'marginTop': '6px', 'marginBottom': '14px'}),

                    html.Label('硼浓度 (ppm)'),
                    html.Div([
                        dcc.Input(id='boron-input', type='number', value=1200,
                                  min=0, max=2500, step=50),
                        html.Button('+50', id='btn-boron-up', n_clicks=0, className='btn'),
                        html.Button('-50', id='btn-boron-down', n_clicks=0, className='btn'),
                    ], className='control-group', style={'marginBottom': '14px'}),

                    html.Label('主泵转速'),
                    html.Div([
                        dcc.Slider(id='pump-speed', min=0, max=100, step=1, value=90,
                                   marks={0: '0%', 50: '50%', 100: '100%'},
                                   tooltip={'placement': 'bottom'}),
                    ]),
                    html.Div(id='pump-rpm-display', style={
                        'fontSize': '12px', 'color': 'var(--color-text-muted)',
                        'textAlign': 'right', 'marginTop': '2px',
                    }, children='3870 rpm'),
                ], className='card'),
            ], className='col-left'),

            # Right: Secondary Loop
            html.Div([
                html.Div([
                    html.Div('💨 二回路控制', className='card-header'),

                    html.Label('进汽阀开度'),
                    html.Div([
                        dcc.Slider(id='valve-opening', min=0, max=100, step=1, value=85,
                                   marks={0: '0%', 50: '50%', 100: '100%'},
                                   tooltip={'placement': 'bottom'}),
                    ]),
                    html.Div([
                        html.Button('+5', id='btn-valve-up', n_clicks=0, className='btn'),
                        html.Button('-5', id='btn-valve-down', n_clicks=0, className='btn'),
                    ], className='control-group', style={'marginTop': '6px', 'marginBottom': '14px'}),

                    html.Label('给水流量设定 (kg/s)'),
                    html.Div([
                        dcc.Input(id='feedwater-input', type='number', value=1640,
                                  min=0, max=2500, step=50),
                    ], className='control-group', style={'marginBottom': '14px'}),

                    html.Label('功率设定值 (%FP)'),
                    html.Div([
                        dcc.Input(id='power-setpoint', type='number', value=100,
                                  min=0, max=100, step=1),
                    ], className='control-group'),
                ], className='card'),
            ], className='col-right'),

        ], className='two-col'),

        # ── SCRAM Button ──
        html.Div([
            html.Button('⏻ SCRAM 紧急停堆', id='btn-scram', n_clicks=0,
                        className='btn btn-scram'),
        ], style={'marginTop': '14px'}),

    ], className='page-container')
