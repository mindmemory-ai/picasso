"""Dash DAQ gauge panel — 5 circular gauges for key plant parameters."""
import dash_daq as daq
from dash import html

GAUGE_CONFIG = {
    'P_th':    {'label': '热功率',   'unit': 'MW',   'max': 3500, 'min': 0},
    'T_m':     {'label': '冷却剂温度','unit': 'K',    'max': 650,  'min': 500},
    'T_out':   {'label': '热段温度',  'unit': 'K',    'max': 650,  'min': 500},
    'P_elec':  {'label': '电功率',    'unit': 'MWe',  'max': 1200, 'min': 0},
    'P_SG':    {'label': '蒸汽压力',  'unit': 'MPa',  'max': 8.0,  'min': 3.0},
}

# Map gauge keys to StateSnapshot field names
GAUGE_FIELD_MAP = {
    'P_th': 'P_th',
    'T_m': 'T_M_avg',
    'T_out': 'T_out',
    'P_elec': 'P_elec',
    'P_SG': 'P_SG',
}


def build_gauge_panel(snap):
    """Build 5 horizontal Dash DAQ gauges from a StateSnapshot.

    Args:
        snap: StateSnapshot instance.

    Returns:
        html.Div containing the gauge grid.
    """
    gauges = []
    for key, cfg in GAUGE_CONFIG.items():
        field = GAUGE_FIELD_MAP[key]
        value = getattr(snap, field, 0)

        gauges.append(html.Div(
            daq.Gauge(
                id=f'gauge-{key}',
                label=cfg['label'],
                labelPosition='bottom',
                max=cfg['max'],
                min=cfg['min'],
                value=value,
                units=cfg['unit'],
                showCurrentValue=True,
                size=180,
                color={
                    'gradient': True,
                    'ranges': {
                        'green': [0, cfg['max'] * 0.75],
                        'yellow': [cfg['max'] * 0.75, cfg['max'] * 0.90],
                        'red': [cfg['max'] * 0.90, cfg['max']],
                    },
                },
                style={'background': 'transparent'},
                className='daq-gauge',
            ),
            className='gauge-item',
        ))

    return html.Div(gauges, className='gauge-grid')
