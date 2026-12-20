"""Tab 1 callbacks: simulation controls, flow diagram update, SCRAM."""
from dash import Input, Output, State, callback_context, no_update
from dash import html

from src.dashboard.components.flow_diagram import build_flow_diagram


def register_control_callbacks():
    """Register all Tab 1 callbacks on the Dash app."""
    from src.dashboard.app import app, provider  # deferred import to break circular dep

    # ── Play / Pause / Reset ──
    @app.callback(
        Output('sim-running', 'data'),
        Output('btn-play', 'className'),
        Output('btn-pause', 'className'),
        Input('btn-play', 'n_clicks'),
        Input('btn-pause', 'n_clicks'),
        Input('btn-reset', 'n_clicks'),
        State('sim-running', 'data'),
    )
    def control_simulation(play_clicks, pause_clicks, reset_clicks, running):
        ctx = callback_context
        if not ctx.triggered:
            return running, 'btn btn-play', 'btn btn-pause'

        trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]

        if trigger_id == 'btn-reset':
            provider.reset_scram()
            return False, 'btn btn-play', 'btn btn-pause'

        if trigger_id == 'btn-play':
            return True, 'btn btn-play', 'btn btn-pause'

        if trigger_id == 'btn-pause':
            return False, 'btn btn-play', 'btn btn-pause'

        return running, 'btn btn-play', 'btn btn-pause'

    # ── Speed Slider ──
    @app.callback(
        Output('sim-speed', 'data'),
        Input('speed-slider', 'value'),
    )
    def update_speed(value):
        return value

    # ── SCRAM ──
    @app.callback(
        Output('btn-scram', 'className'),
        Input('btn-scram', 'n_clicks'),
        State('btn-scram', 'className'),
    )
    def trigger_scram(n_clicks, current_class):
        if n_clicks and n_clicks > 0:
            provider.trigger_scram()
            return 'btn btn-scram scram-active'
        return current_class

    # ── Flow Diagram Update ──
    @app.callback(
        Output('flow-diagram-container', 'children'),
        Output('sim-status-text', 'children'),
        Input('fast-interval', 'n_intervals'),
        State('sim-running', 'data'),
    )
    def update_flow_diagram(n, running):
        if not running:
            snap = provider.get_snapshot()  # still update once for initial render
            return build_flow_diagram(snap), '⏸ 已暂停'

        snap = provider.get_snapshot()
        status = f'⏵ 运行中  |  t={snap.t:.1f}s  |  P_th={snap.P_th:.0f} MW'
        return build_flow_diagram(snap), status

    # ── Control Rod Position (slider + buttons) ──
    @app.callback(
        Output('rod-position', 'value'),
        Input('rod-position', 'value'),
        Input('btn-rod-up', 'n_clicks'),
        Input('btn-rod-down', 'n_clicks'),
        Input('btn-rod-zero', 'n_clicks'),
        State('rod-position', 'value'),
    )
    def update_rod_position(slider_val, up_clicks, down_clicks, zero_clicks, current_val):
        ctx = callback_context
        if not ctx.triggered:
            return no_update

        trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]

        if trigger_id == 'btn-rod-zero':
            provider.apply_control(rod=0)
            return 0
        if trigger_id == 'btn-rod-up':
            new_val = min(228, (current_val or 180) + 10)
            provider.apply_control(rod=new_val)
            return new_val
        if trigger_id == 'btn-rod-down':
            new_val = max(0, (current_val or 180) - 10)
            provider.apply_control(rod=new_val)
            return new_val
        if trigger_id == 'rod-position':
            provider.apply_control(rod=slider_val)
            return slider_val

        return no_update

    # ── Boron Concentration (input + buttons) ──
    @app.callback(
        Output('boron-input', 'value'),
        Input('boron-input', 'value'),
        Input('btn-boron-up', 'n_clicks'),
        Input('btn-boron-down', 'n_clicks'),
        State('boron-input', 'value'),
    )
    def update_boron(input_val, up_clicks, down_clicks, current_val):
        ctx = callback_context
        if not ctx.triggered:
            return no_update

        trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
        base = current_val if current_val is not None else 1200

        if trigger_id == 'btn-boron-up':
            new_val = min(2500, base + 50)
            provider.apply_control(boron=new_val)
            return new_val
        if trigger_id == 'btn-boron-down':
            new_val = max(0, base - 50)
            provider.apply_control(boron=new_val)
            return new_val
        if trigger_id == 'boron-input':
            if input_val is not None:
                provider.apply_control(boron=input_val)
            return input_val

        return no_update

    # ── Pump Speed ──
    @app.callback(
        Output('pump-speed', 'value'),
        Output('pump-rpm-display', 'children'),
        Input('pump-speed', 'value'),
    )
    def update_pump_speed(value):
        provider.apply_control(pump=value / 100.0)
        rpm = int(value / 100.0 * 4300)
        return value, f'{rpm} rpm'

    # ── Valve Opening ──
    @app.callback(
        Output('valve-opening', 'value'),
        Input('valve-opening', 'value'),
        Input('btn-valve-up', 'n_clicks'),
        Input('btn-valve-down', 'n_clicks'),
        State('valve-opening', 'value'),
    )
    def update_valve(slider_val, up_clicks, down_clicks, current_val):
        ctx = callback_context
        if not ctx.triggered:
            return no_update

        trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
        base = current_val if current_val is not None else 85

        if trigger_id == 'btn-valve-up':
            new_val = min(100, base + 5)
            provider.apply_control(valve=new_val / 100.0)
            return new_val
        if trigger_id == 'btn-valve-down':
            new_val = max(0, base - 5)
            provider.apply_control(valve=new_val / 100.0)
            return new_val
        if trigger_id == 'valve-opening':
            provider.apply_control(valve=slider_val / 100.0)
            return slider_val

        return no_update

    # ── Feedwater Flow ──
    @app.callback(
        Output('feedwater-input', 'value'),
        Input('feedwater-input', 'value'),
    )
    def update_feedwater(value):
        if value is not None:
            provider.apply_control(feedwater=value)
        return value

    # ── Power Setpoint ──
    @app.callback(
        Output('power-setpoint', 'value'),
        Input('power-setpoint', 'value'),
    )
    def update_power_setpoint(value):
        if value is not None:
            provider.apply_control(power_sp=value)
        return value
