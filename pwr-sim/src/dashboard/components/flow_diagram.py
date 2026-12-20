"""Five-link flow diagram showing real-time plant state through each PINN stage.

Thresholds derived from parameters.yaml nominal_point:
  - normal: within ±5% of nominal
  - warning: ±5–10%
  - danger: >±10%
"""
from pathlib import Path

import yaml
from dash import html


def _load_thresholds():
    """Load nominal values from parameters.yaml for threshold computation."""
    params_path = Path(__file__).parent.parent.parent.parent / "configs" / "parameters.yaml"
    if not params_path.exists():
        return None
    with open(params_path) as f:
        p = yaml.safe_load(f)
    nom = p.get("nominal_point", {})
    return {
        "P_th": nom.get("P_th", {}).get("value", 3000),
        "T_F_avg": nom.get("T_F_avg", {}).get("value", 900),
        "T_M_avg": nom.get("T_M_avg", {}).get("value", 583),
        "P_SG": 6.5,
        "P_elec": nom.get("P_elec", {}).get("value", 1050),
    }

_NOMINAL = _load_thresholds()


def _node_class(value, key):
    """Determine CSS class based on value deviation from nominal."""
    if _NOMINAL is None or key not in _NOMINAL:
        return 'normal'
    nominal = _NOMINAL[key]
    if nominal == 0:
        return 'normal'
    deviation = abs(value - nominal) / nominal
    if deviation > 0.10:
        return 'danger'
    elif deviation > 0.05:
        return 'warning'
    return 'normal'


def build_flow_diagram(snap):
    """Build the five-link flow diagram from a StateSnapshot.

    Args:
        snap: StateSnapshot instance.

    Returns:
        html.Div containing the flow diagram.
    """
    nodes = [
        {'icon': '⚛', 'label': '中子学',   'value': f'{snap.P_th:.0f}',    'unit': 'MW',   'key': 'P_th'},
        {'icon': '🔥', 'label': '热传导',   'value': f'{snap.T_F_avg:.0f}', 'unit': 'K',    'key': 'T_F_avg'},
        {'icon': '💧', 'label': '热工水力', 'value': f'{snap.T_M_avg:.0f}', 'unit': 'K',    'key': 'T_M_avg'},
        {'icon': '💨', 'label': 'SG',       'value': f'{snap.P_SG:.1f}',    'unit': 'MPa',  'key': 'P_SG'},
        {'icon': '⚡', 'label': '汽轮机',   'value': f'{snap.P_elec:.0f}',  'unit': 'MWe',  'key': 'P_elec'},
    ]

    children = []
    for i, n in enumerate(nodes):
        children.append(html.Div([
            html.Div(n['icon'], className='node-icon'),
            html.Div(n['label'], className='node-label'),
            html.Div(n['value'], className='node-value'),
            html.Div(n['unit'], className='node-unit'),
        ], className=f'flow-node {_node_class(getattr(snap, n["key"], 0), n["key"])}'))

        if i < len(nodes) - 1:
            children.append(html.Span('→', className='flow-arrow'))

    return html.Div([
        html.Div(children, className='flow-diagram'),
        html.Div('↑ T_F 反馈 ──────────── T_M 反馈 ↑',
                 className='feedback-lines'),
    ])
