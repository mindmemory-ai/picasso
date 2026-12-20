"""
Picasso Physical Consistency Verification — Real-Time Dashboard.

Monitors PWR sensor data and displays:
  - Key sensor gauges (P_th, T_m, T_out, P_elec)
  - Physical consistency residuals (bar chart, updated in real-time)
  - Alarm indicators (red when residual exceeds epsilon)
  - Attack profile injection controls
  - Multi-model PINN visualization with model selector
  - PINN model management page with README rendering

Uses Plotly Dash + Dash DAQ for industrial UI widgets.

Usage:
    python dashboard.py
    Then open http://127.0.0.1:8050 in a browser
"""
import sys
import os
import time
import numpy as np
import pandas as pd

_VERIFY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _VERIFY_ROOT)
sys.path.insert(0, os.path.join(_VERIFY_ROOT, 'simulator'))
sys.path.insert(0, os.path.join(_VERIFY_ROOT, 'engine'))
sys.path.insert(0, os.path.join(_VERIFY_ROOT, 'attacks'))
sys.path.insert(0, os.path.join(_VERIFY_ROOT, 'bridge'))
sys.path.insert(0, os.path.join(_VERIFY_ROOT, 'backends'))

from pwr_sim import PWRSolver, recompute_spatial_columns
from residual_engine import ResidualEngine
from dynamic_response import DynamicResponseEngine
from spatial_coupling import SpatialCouplingEngine
from equipment import EquipmentEngine
from attribution import AttributionEngine
from injector import AttackInjector
from data_collector import DataCollector
from correlation import (CorrelationEngine, NODE_NAMES, NODE_POSITIONS, HEALTH_COLORS)
from pinn_engine import pinn_engine

from backends.registry import BackendRegistry
from backends.py_rk import PyRKAdapter
from backends.openmc import OpenMCAdapter, OpenMCJobManager
from backends.modbus_live import ModbusLiveBackend

import dash
from dash import dcc, html, Input, Output, State, callback_context, no_update
import dash_daq as daq
import plotly.graph_objects as go

# ============================================================
# Register backends and initialize simulation
# ============================================================

BackendRegistry.register('py_rk', PyRKAdapter,
                         description='PWR lumped-parameter ODE solver (point kinetics + TH)',
                         config_path='/mnt/d/workspace/picasso/src/backends/py_rk/config.yaml')
BackendRegistry.register('openmc', OpenMCAdapter,
                         description='Monte Carlo neutron transport — offline 3D flux/power',
                         config_path='/mnt/d/workspace/picasso/src/backends/openmc/config.yaml')
BackendRegistry.register('modbus_live', ModbusLiveBackend,
                         description='Live data from pwr-sim via Modbus TCP',
                         config_path=None)

# Global OpenMC job manager instance
openmc_manager = OpenMCJobManager()

# Create default backend (PyRK — full physics)
current_backend = BackendRegistry.create('py_rk')
print(f"Backend: {current_backend.name} — {len(current_backend.get_capabilities())} canonical keys")

engine = ResidualEngine()
dyn_engine = DynamicResponseEngine()
spat_engine = SpatialCouplingEngine()
equip_engine = EquipmentEngine()
attr_engine = AttributionEngine()
corr_engine = CorrelationEngine()
injector = AttackInjector()
collector = DataCollector(source='csv')

# Generate 60 seconds of clean data at 10ms timestep
print("Generating baseline simulation data (60s at 10ms)...")
clean_df = current_backend.generate(t_span=(0, 60), dt=0.01)
print(f"Generated {len(clean_df)} timesteps")

# Keep a fallback solver reference for legacy compatibility
solver = PWRSolver()

# Current state
current_data = clean_df.copy()
current_profile = 'clean'
current_idx = 0
max_idx = len(clean_df) - 1
playback_speed = 50
is_paused = True

# Residual names and labels
residual_names = ['r_mass', 'r_core', 'r_sg', 'r_sg_steam', 'r_turb', 'r_cool', 'r_equil',
               'r_sg_saturation', 'r_reactivity_balance', 'r_subcooling',
               'r_dTf_dt', 'r_dTm_dt', 'r_causal',
               'r_T_mono', 'r_T_axial', 'r_P_cascade', 'r_mdot_dir', 'r_transport',
               'r_fuel_cosine', 'r_coolant_axial', 'r_leg_consistency',
               'r_pump', 'r_valve', 'r_U_sg', 'r_pump_head',
               'r_pzr_pressure', 'r_pzr_level', 'r_xe_balance',
               'r_pinn_spatial_tamper', 'r_pinn_axial_power', 'r_pinn_fuel_radial',
               'r_pinn_loop_th', 'r_pinn_sg_utube']
residual_labels = ['SG质量守恒', '堆芯能量守恒', 'SG一回路', 'SG蒸汽',
                   '汽轮机', '冷却剂回路', '热平衡',
                   'SG蒸汽表', '反应性平衡', '过冷裕度',
                   '燃料温度惯性', '冷却剂温度惯性', '因果时滞',
                   '温度单调性', '轴向温度分布', '压力梯度', '流向校验', '传输延迟',
                   '燃料余弦分布', '冷却剂轴向', '冷热段一致性',
                   '泵特性', '阀特性', 'SG表观U', '泵扬程一致性',
                   '稳压器压力一致性', '稳压器液位一致性', '氙平衡',
                   'PINN空间篡改检测', 'PINN轴向功率偏差', 'PINN燃料径向异常',
                   'PINN全回路热工异常', 'PINN SG U管热工异常']

# Previous values for dynamic engine
prev_sensor_values = None
prev_time = 0.0

# Time-series history buffer
history_buffer = []
MAX_HISTORY = 400
attack_start_time = None

# Frame counter for throttling heavy chart rebuilds
_frame_counter = 0
# Cached heavy figures (rebuilt every N frames)
_cached_corr_fig = go.Figure()
_cached_heatmap_fig = go.Figure()
_cached_corr_summary = ""
_cached_bar_fig = go.Figure()
_cached_pinn_viz_fig = go.Figure()
_cached_pinn_indicator = html.Div()
_cached_attr_fig = go.Figure()
_cached_attr_detail = ""
_cached_attr_results = []
_cached_residuals_hist_fig = go.Figure()
_cached_sensors_hist_fig = go.Figure()
_cached_pinn_score_fig = go.Figure()
_cached_attr_conf_fig = go.Figure()

# ============================================================
# Dash App
# ============================================================
app = dash.Dash(__name__, title="Picasso — Physical Consistency Monitor")
app._favicon = None
app.config.suppress_callback_exceptions = True

# Sensor gauge config
gauge_config = {
    'P_th':    {'label': '热功率',       'unit': 'MW',   'max': 3500, 'min': 0},
    'T_m':     {'label': '冷却剂平均温度', 'unit': '°C',  'max': 400,  'min': 200},
    'T_out':   {'label': '热段温度',      'unit': '°C',  'max': 400,  'min': 200},
    'P_elec':  {'label': '电功率',        'unit': 'MWe', 'max': 1200, 'min': 0},
    'mdot_steam': {'label': '蒸汽流量',   'unit': 'kg/s','max': 2500, 'min': 0},
}

# PINN model display config
PINN_MODEL_CONFIG = {
    'coolant': {
        'label': '冷却剂温度场 T(z) — 空间篡改检测',
        'residual_key': 'r_pinn_spatial_tamper',
        'sigma': pinn_engine.coolant_sigma,
        'threshold_label': '3.0σ',
        'viz_func': 'get_temperature_field',
    },
    'axial_power': {
        'label': '轴向功率分布 ΔF_z — 氙振荡/棒位检测',
        'residual_key': 'r_pinn_axial_power',
        'sigma': 1.0,
        'threshold_label': 'ε=0.15',
        'viz_func': 'get_axial_power_shape',
    },
    'fuel_radial': {
        'label': '燃料径向温度 T(r) — 芯块熔化风险',
        'residual_key': 'r_pinn_fuel_radial',
        'sigma': 350.0,
        'threshold_label': 'ε=350K',
        'viz_func': 'get_fuel_radial_profile',
    },
    'loop_coolant': {
        'label': '全回路温度 T(s) — 全环路热工异常',
        'residual_key': 'r_pinn_loop_th',
        'sigma': 30.0,
        'threshold_label': 'ε=30K',
        'viz_func': 'get_loop_temperature_profile',
    },
    'sg_utube': {
        'label': 'SG U管温度 T_p(x) T_s(x) — 局部传热退化/干涸检测',
        'residual_key': 'r_pinn_sg_utube',
        'sigma': 5.0,
        'threshold_label': 'ε=5K',
        'viz_func': 'get_sg_utube_profile',
    },
}


# ============================================================
# Layout Builders
# ============================================================

def build_navbar(pathname='/'):
    """Navigation bar with active state highlighting. Uses dcc.Link for client-side routing."""
    links = [
        ('/', '监控面板'),
        ('/pinn', 'PINN模型管理'),
        ('/openmc', 'OpenMC'),
    ]
    link_els = []
    for href, label in links:
        is_active = (pathname == href)
        cls = 'nav-link active' if is_active else 'nav-link'
        link_els.append(dcc.Link(label, href=href, className=cls))
    return html.Nav([
        html.Div([
            html.Span('⚛', className='brand-icon'),
            html.Span('Picasso', className='brand-text'),
        ], className='navbar-brand'),
        html.Div(link_els, className='navbar-links'),
    ], id='navbar', className='navbar')


def build_main_page():
    """Main monitoring dashboard page."""
    # Profile dropdown options
    profile_options = [{'label': '无攻击（干净数据）', 'value': 'clean'}] + \
        [{'label': injector.get_profile(n).description[:60], 'value': n}
         for n in injector.list_profiles() if n != 'replay_T_m']

    # PINN model dropdown options
    pinn_options = [
        {'label': cfg['label'], 'value': key}
        for key, cfg in PINN_MODEL_CONFIG.items()
    ]

    return html.Div([

        # Control bar
        html.Div([
            html.Div([
                html.Button('▶ 播放', id='btn-play', n_clicks=0, disabled=False, className='btn btn-play'),
                html.Button('⏸ 暂停', id='btn-pause', n_clicks=0, disabled=False, className='btn btn-pause'),
                html.Button('⏮ 重置', id='btn-reset', n_clicks=0, disabled=False, className='btn btn-reset'),
            ], className='control-group'),
            html.Div([
                html.Label('速度:'),
                dcc.Slider(id='speed-slider', min=1, max=500, step=10, value=50,
                           marks={1:'1x', 100:'100x', 300:'300x', 500:'500x'},
                           tooltip={"placement": "bottom"}),
            ], className='control-group', style={'flex': '1', 'minWidth': '150px', 'maxWidth': '300px'}),
            html.Div([
                html.Label('攻击方案:'),
                dcc.Dropdown(id='profile-dropdown', options=profile_options,
                             value='clean', disabled=False,
                             style={'width': '340px'}),
            ], className='control-group'),
            html.Div([
                html.Label('后端:'),
                dcc.Dropdown(id='backend-dropdown',
                             options=[{'label': b['description'][:50], 'value': b['name']}
                                     for b in BackendRegistry.list_backends()],
                             value='py_rk',
                             style={'width': '220px'}),
            ], className='control-group'),
            html.Span(id='timestep-display', style={'fontSize': '14px', 'fontWeight': '500',
                         'color': 'var(--color-text-secondary)'}),
        ], className='control-bar'),

        # Main two-column content
        html.Div([

            # Left: Gauges + PINN
            html.Div([
                html.Div([
                    html.Div('📊 传感器读数', className='card-header'),
                    html.Div([
                        daq.Gauge(id=f'gauge-{key}',
                                  label=gauge_config[key]['label'],
                                  labelPosition='bottom',
                                  max=gauge_config[key]['max'],
                                  min=gauge_config[key]['min'],
                                  value=gauge_config[key]['min'],
                                  units=gauge_config[key]['unit'],
                                  color={"gradient": True,
                                         "ranges": {
                                             "green": [0, gauge_config[key]['max']*0.8],
                                             "yellow": [gauge_config[key]['max']*0.8,
                                                        gauge_config[key]['max']*0.9],
                                             "red": [gauge_config[key]['max']*0.9,
                                                     gauge_config[key]['max']]}},
                                  className='daq-gauge',
                                  style={'margin': '5px'})
                        for key in gauge_config
                    ], className='gauge-grid'),
                ], className='card'),

                # PINN section
                html.Div([
                    html.Div('🧠 PINN物理信息神经网络验证', className='card-header'),
                    html.Div([
                        html.Label('选择PINN模型:'),
                        dcc.Dropdown(id='pinn-model-select', options=pinn_options,
                                     value='coolant',
                                     style={'width': '100%'}),
                    ], className='pinn-selector'),
                    dcc.Graph(id='pinn-viz-chart', style={'height': '280px'}),
                    html.Div(id='pinn-viz-indicator'),
                ], className='card pinn-section'),

            ], className='col-left'),

            # Right: Residuals + Alarms + Attribution
            html.Div([
                html.Div([
                    html.Div('📐 物理一致性残差', className='card-header'),
                    dcc.Graph(id='residual-bars', style={'height': '260px'}),
                    html.Div(id='alarm-indicators', className='alarm-grid'),
                ], className='card'),

                html.Div([
                    html.Div('🎯 攻击归因分析', className='card-header'),
                    dcc.Graph(id='attribution-bars', style={'height': '220px'}),
                    html.Div(id='attribution-detail', style={'textAlign': 'center',
                             'marginTop': '3px', 'fontSize': '13px', 'color': 'var(--color-text-secondary)'}),
                ], className='card'),

            ], className='col-right'),

        ], className='two-col'),

        # Correlation matrix
        html.Div([
            html.Div('🔗 多维状态关联矩阵 — 约束图与健康热力图', className='card-header'),
            html.Div([
                html.Div([
                    dcc.Graph(id='correlation-graph', style={'height': '420px'}),
                ], className='chart-col'),
                html.Div([
                    dcc.Graph(id='correlation-heatmap', style={'height': '420px'}),
                ], className='chart-col'),
            ], className='charts-row'),
            html.Div(id='correlation-summary', style={'textAlign': 'center', 'marginTop': '8px',
                     'fontSize': '14px', 'fontWeight': 'bold', 'color': 'var(--color-text)'}),
        ], className='card'),

        # Time-series trend charts
        html.Div([
            html.Div('📈 时间序列趋势 — 残差与传感器历史', className='card-header'),
            html.Div([
                html.Div([
                    html.H4('主要残差趋势', style={'textAlign': 'center', 'fontSize': '13px',
                            'color': 'var(--color-text-secondary)', 'marginBottom': '6px'}),
                    dcc.Graph(id='residuals-history', style={'height': '250px'}),
                ], className='chart-col'),
                html.Div([
                    html.H4('关键传感器趋势', style={'textAlign': 'center', 'fontSize': '13px',
                            'color': 'var(--color-text-secondary)', 'marginBottom': '6px'}),
                    dcc.Graph(id='sensors-history', style={'height': '250px'}),
                ], className='chart-col'),
            ], className='charts-row'),
            html.Div([
                html.Div([
                    html.H4('PINN异常分数趋势', style={'textAlign': 'center', 'fontSize': '13px',
                            'color': 'var(--color-text-secondary)', 'marginBottom': '6px'}),
                    dcc.Graph(id='pinn-score-history', style={'height': '200px'}),
                ], className='chart-col'),
                html.Div([
                    html.H4('归因置信度趋势', style={'textAlign': 'center', 'fontSize': '13px',
                            'color': 'var(--color-text-secondary)', 'marginBottom': '6px'}),
                    dcc.Graph(id='attack-confidence-history', style={'height': '200px'}),
                ], className='chart-col'),
            ], className='charts-row'),
        ], className='card'),

    ], className='page-container')


def build_pinn_management_page():
    """PINN model management page with cards and README rendering."""
    try:
        from pinn_framework.registry import ModelRegistry
        models = ModelRegistry.list_models()
    except Exception:
        models = []

    cards = []
    for m in models:
        name = m.get('name', '?')
        desc = m.get('description', '')
        doc_path = m.get('doc_path', '')
        ckpt_path = (doc_path.replace('README.md', '')
                     + 'checkpoints/best_model.pth') if doc_path else ''
        loaded = os.path.exists(ckpt_path) if ckpt_path else False

        # Try to read training metrics
        metrics_text = ''
        if loaded:
            try:
                import torch
                ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
                rmse = ckpt.get('metrics', {}).get('rmse',
                       ckpt.get('training_metrics', {}).get('rmse',
                       ckpt.get('metrics', {}).get('val_rmse', None)))
                if rmse is None:
                    # Try metrics history
                    mh = ckpt.get('metrics_history', [])
                    for entry in reversed(mh):
                        if 'val_rmse' in entry:
                            rmse = entry['val_rmse']
                            break
                epoch = ckpt.get('epoch', '?')
                if rmse is not None:
                    metrics_text = f'RMSE={float(rmse):.4f} · Epoch={epoch}'
                else:
                    metrics_text = f'Epoch={epoch}'
            except Exception:
                metrics_text = '已训练'

        card_id = f"pinn-card-{name.replace('_', '-')}"
        cards.append(html.Div([
            html.Div([
                html.Div(name, className='model-name'),
                html.Div(desc, className='model-desc'),
            ], className='model-card-header'),
            html.Div([
                html.Div([
                    html.Span('状态', className='stat-label'),
                    html.Span('✓ 已加载' if loaded else '✗ 未训练',
                              className='status-badge loaded' if loaded else 'status-badge missing'),
                ], className='model-stat'),
                html.Div([
                    html.Span('残差输出', className='stat-label'),
                    html.Span(f'r_pinn_{name.split("_")[0]}', className='stat-value'),
                ], className='model-stat'),
                html.Div([
                    html.Span('训练指标', className='stat-label'),
                    html.Span(metrics_text or '—', className='stat-value ok' if loaded else 'stat-value error'),
                ], className='model-stat'),
            ], className='model-card-body'),
        ], id=card_id, className='model-card', **{'data-doc': doc_path}))

    return html.Div([
        html.A('← 返回监控面板', href='/', className='btn-back'),
        html.Div([
            html.Div('🧠 PINN模型管理', className='card-header'),
            html.P('共注册 {} 个PINN模型。点击卡片查看模型详情与物理文档。'.format(len(models)),
                   style={'color': 'var(--color-text-secondary)', 'fontSize': '14px',
                          'marginBottom': '16px'}),
            html.Div(cards, className='model-card-grid'),
        ], className='card'),
        html.Div(id='pinn-readme-container'),
    ], className='page-container')


def build_openmc_page():
    """OpenMC Monte Carlo job management page."""
    return html.Div([
        html.A('← 返回监控面板', href='/', className='btn-back'),
        html.Div([
            html.Div('⚛ OpenMC Monte Carlo — 中子输运模拟管理', className='card-header'),
            html.P('管理OpenMC Monte Carlo作业：提交配置、查看队列、浏览输出结果。'
                   '用于生成PINN训练所需的高保真3D通量/功率分布数据。',
                   style={'color': 'var(--color-text-secondary)', 'fontSize': '14px',
                          'marginBottom': '16px'}),
        ], className='card'),

        # Job configuration form
        html.Div([
            html.Div('📋 作业配置', className='card-header'),
            html.Div([
                html.Div([
                    html.Label('热功率 [MW]'),
                    dcc.Input(id='omc-power', type='number', value=2775,
                             min=100, max=5000, step=1,
                             style={'width': '100%', 'padding': '8px',
                                    'borderRadius': '6px', 'border': '1px solid var(--border-color)'}),
                ], style={'flex': '1', 'minWidth': '150px'}),
                html.Div([
                    html.Label('硼浓度 [ppm]'),
                    dcc.Input(id='omc-boron', type='number', value=1200,
                             min=0, max=2500, step=10,
                             style={'width': '100%', 'padding': '8px',
                                    'borderRadius': '6px', 'border': '1px solid var(--border-color)'}),
                ], style={'flex': '1', 'minWidth': '150px'}),
                html.Div([
                    html.Label('粒子数/批次'),
                    dcc.Input(id='omc-particles', type='number', value=100000,
                             min=1000, max=10000000, step=10000,
                             style={'width': '100%', 'padding': '8px',
                                    'borderRadius': '6px', 'border': '1px solid var(--border-color)'}),
                ], style={'flex': '1', 'minWidth': '150px'}),
                html.Div([
                    html.Label('总批次数'),
                    dcc.Input(id='omc-batches', type='number', value=200,
                             min=10, max=1000, step=10,
                             style={'width': '100%', 'padding': '8px',
                                    'borderRadius': '6px', 'border': '1px solid var(--border-color)'}),
                ], style={'flex': '1', 'minWidth': '150px'}),
                html.Div([
                    html.Label('非活跃批次'),
                    dcc.Input(id='omc-inactive', type='number', value=50,
                             min=5, max=200, step=5,
                             style={'width': '100%', 'padding': '8px',
                                    'borderRadius': '6px', 'border': '1px solid var(--border-color)'}),
                ], style={'flex': '1', 'minWidth': '150px'}),
            ], style={'display': 'flex', 'gap': '12px', 'flexWrap': 'wrap',
                      'marginBottom': '16px'}),
            html.Div([
                html.Button('提交作业', id='omc-submit-btn', n_clicks=0,
                           className='btn btn-play',
                           style={'padding': '10px 28px', 'fontSize': '15px'}),
                html.Button('刷新状态', id='omc-refresh-btn', n_clicks=0,
                           className='btn btn-reset',
                           style={'padding': '10px 28px', 'fontSize': '15px',
                                  'marginLeft': '10px'}),
            ]),
            html.Div(id='omc-submit-status', style={'marginTop': '12px',
                     'fontSize': '14px', 'fontWeight': '500'}),
        ], className='card'),

        # Job queue
        html.Div([
            html.Div('📊 作业队列', className='card-header'),
            html.Div(id='omc-job-queue',
                     style={'maxHeight': '320px', 'overflowY': 'auto'}),
        ], className='card'),

        # Results browser
        html.Div([
            html.Div('📈 结果浏览', className='card-header'),
            dcc.Graph(id='omc-results-plot', style={'height': '320px'}),
            html.Div(id='omc-results-info', style={'textAlign': 'center', 'marginTop': '8px',
                     'fontSize': '13px', 'color': 'var(--color-text-secondary)'}),
        ], className='card'),

    ], className='page-container')


# ============================================================
# Root Layout
# ============================================================
app.layout = html.Div([
    dcc.Location(id='url', refresh=False),
    build_navbar('/'),
    html.Div(id='page-content'),
    dcc.Interval(id='playback-interval', interval=800, n_intervals=0, disabled=True),
    dcc.Store(id='state-store', data={'idx': 0, 'paused': True, 'profile': 'clean'}),
    dcc.Store(id='pinn-readme-store', data=''),
])


# ============================================================
# Page Routing Callback
# ============================================================
@app.callback(
    Output('page-content', 'children'),
    Input('url', 'pathname'),
)
def render_page(pathname):
    if pathname == '/pinn':
        return build_pinn_management_page()
    if pathname == '/openmc':
        return build_openmc_page()
    return build_main_page()


# Update navbar active state on page navigation
@app.callback(
    Output('navbar', 'children'),
    Input('url', 'pathname'),
)
def update_navbar(pathname):
    return build_navbar(pathname).children


# ============================================================
# Helper: disabled control states for live vs normal modes
# ============================================================
def _live_controls_disabled():
    """Return (play_btn, pause_btn, reset_btn, profile_dd, speed_style) for live mode."""
    style = {'pointer-events': 'none', 'opacity': '0.5'}
    return True, True, True, True, style


def _normal_controls():
    """Return enabled control states."""
    return False, False, False, False, {}


# ============================================================
# Control Buttons Callback
# ============================================================
@app.callback(
    [Output('playback-interval', 'disabled'),
     Output('btn-play', 'disabled'),
     Output('btn-pause', 'disabled'),
     Output('btn-reset', 'disabled'),
     Output('profile-dropdown', 'disabled'),
     Output('speed-slider', 'style'),
     Output('state-store', 'data')],
    [Input('btn-play', 'n_clicks'),
     Input('btn-pause', 'n_clicks'),
     Input('btn-reset', 'n_clicks'),
     Input('profile-dropdown', 'value'),
     Input('backend-dropdown', 'value')],
    [State('state-store', 'data')]
)
def control_buttons(play_clicks, pause_clicks, reset_clicks, profile, backend_name, state):
    global current_idx, current_data, current_profile, is_paused
    global history_buffer, attack_start_time, current_backend, clean_df

    ctx = callback_context
    triggered = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else ''

    # In live Modbus mode, attack injection is on pwr-sim side.
    # Playback controls ignored — data streams continuously from Modbus.
    if current_backend.name == 'modbus_live' and triggered in (
            'btn-play', 'btn-pause', 'btn-reset', 'profile-dropdown'):
        return (False, *_live_controls_disabled(),
                {'idx': 0, 'paused': False, 'profile': 'live'})

    if triggered == 'btn-reset':
        current_idx = 0
        is_paused = True
        current_profile = profile
        if profile != 'clean':
            current_data = apply_attack_with_recompute(clean_df, profile)
        else:
            current_data = clean_df
        history_buffer = []
        attack_start_time = None
        return (True, *_normal_controls(),
                {'idx': 0, 'paused': True, 'profile': profile})

    elif triggered == 'btn-play':
        is_paused = False
        if profile != current_profile:
            current_profile = profile
            current_idx = 0
            if profile != 'clean':
                current_data = apply_attack_with_recompute(clean_df, profile)
            else:
                current_data = clean_df
            history_buffer = []
            attack_start_time = None
        # Restore attack_start_time for current attack profile (survives reset)
        if current_profile != 'clean' and attack_start_time is None:
            prof = injector.get_profile(current_profile)
            if prof.actions:
                attack_start_time = prof.actions[0].start_t
        return (False, *_normal_controls(),
                {'idx': current_idx, 'paused': False, 'profile': profile})

    elif triggered == 'btn-pause':
        is_paused = True
        return (True, *_normal_controls(),
                {'idx': current_idx, 'paused': True, 'profile': current_profile})

    elif triggered == 'profile-dropdown':
        current_profile = profile
        current_idx = 0
        is_paused = True
        if profile != 'clean':
            current_data = apply_attack_with_recompute(clean_df, profile)
        else:
            current_data = clean_df
        history_buffer = []
        attack_start_time = None
        if profile != 'clean':
            prof = injector.get_profile(profile)
            if prof.actions:
                attack_start_time = prof.actions[0].start_t
        return (True, *_normal_controls(),
                {'idx': 0, 'paused': True, 'profile': profile})

    elif triggered == 'backend-dropdown':
        # Switch backend and regenerate baseline data
        if backend_name and backend_name != current_backend.name:
            try:
                new_backend = BackendRegistry.create(backend_name)
                print(f"Switching backend: {current_backend.name} -> {backend_name}")
                current_backend = new_backend
                if backend_name == 'modbus_live':
                    # Live mode: no pre-generated DataFrame
                    clean_df = None
                    current_data = None
                    is_paused = False
                    ctrls = _live_controls_disabled()
                else:
                    clean_df = current_backend.generate(t_span=(0, 60), dt=0.01)
                    current_data = clean_df.copy()
                    is_paused = True
                    ctrls = _normal_controls()
                current_profile = 'clean'
                current_idx = 0
                history_buffer = []
                attack_start_time = None
            except Exception as e:
                print(f"Failed to switch backend: {e}")
                ctrls = _normal_controls()
        else:
            ctrls = _normal_controls()
        return (True, *ctrls,
                {'idx': 0, 'paused': True, 'profile': 'clean'})

    return (True, *_normal_controls(), state)


# ============================================================
# Status Display Callback (fires on button clicks AND interval ticks)
# ============================================================
@app.callback(
    Output('timestep-display', 'children'),
    Input('state-store', 'data'),
    Input('playback-interval', 'n_intervals'),
)
def update_status_display(state, n_intervals):
    if current_backend.name == 'modbus_live':
        conn = getattr(current_backend, 'connected', False)
        return f"Modbus Live | {'● 已连接' if conn else '● 断开'}"
    paused = state.get('paused', True) if state else True
    prof = state.get('profile', 'clean') if state else 'clean'
    t_sim = current_idx * 0.01  # dt=0.01 per timestep
    return f"t = {t_sim:.2f}s | 方案: {prof} | " \
           f"{'⏸ 暂停' if paused else '▶ 运行中'}"


def apply_attack_with_recompute(clean_df, profile_name):
    """Apply attack and recompute derived spatial columns."""
    tainted = injector.apply(clean_df, profile_name)
    prof = injector.get_profile(profile_name)
    attacked_cols = {a.sensor for a in prof.actions}
    return recompute_spatial_columns(tainted, skip_cols=attacked_cols)


# ============================================================
# Main Update Display Callback
# ============================================================
@app.callback(
    [Output(f'gauge-{key}', 'value') for key in gauge_config] +
    [Output('residual-bars', 'figure'),
     Output('correlation-graph', 'figure'),
     Output('correlation-heatmap', 'figure'),
     Output('correlation-summary', 'children'),
     Output('alarm-indicators', 'children'),
     Output('attribution-bars', 'figure'),
     Output('attribution-detail', 'children'),
     Output('pinn-viz-chart', 'figure'),
     Output('pinn-viz-indicator', 'children'),
     Output('residuals-history', 'figure'),
     Output('sensors-history', 'figure'),
     Output('pinn-score-history', 'figure'),
     Output('attack-confidence-history', 'figure')],
    [Input('playback-interval', 'n_intervals'),
     Input('speed-slider', 'value')],
    [State('pinn-model-select', 'value')]
)
def update_display(n_intervals, speed, pinn_selection):
    global current_idx, is_paused, playback_speed
    global prev_sensor_values, prev_time
    global history_buffer, _frame_counter
    global _cached_corr_fig, _cached_heatmap_fig, _cached_corr_summary
    global _cached_bar_fig, _cached_pinn_viz_fig, _cached_pinn_indicator
    global _cached_attr_fig, _cached_attr_detail, _cached_attr_results
    global _cached_residuals_hist_fig, _cached_sensors_hist_fig
    global _cached_pinn_score_fig, _cached_attr_conf_fig

    _frame_counter += 1
    HEAVY_EVERY_N = 4   # correlation + history: every 4 ticks (3.2s)
    LIGHT_EVERY_N = 2   # bar chart + PINN viz + attribution: every 2 ticks (1.6s)

    playback_speed = speed
    is_live = (current_backend.name == 'modbus_live')

    if not is_live:
        if not is_paused and current_idx < max_idx:
            current_idx = min(current_idx + playback_speed, max_idx - 1)
        row = current_data.iloc[current_idx]
    else:
        row = None

    # Extract canonical sv dict via the active backend adapter
    sv = current_backend.extract(row)
    residuals, epsilons, alarms = engine.evaluate(sv)

    if is_live:
        dt = 0.1  # default dt for live Modbus mode
        cur_time = sv.get('time', prev_time + dt)
    else:
        dt = row['time'] - prev_time if prev_time > 0 else 0.01
        cur_time = row['time']
    dyn_res, dyn_eps, dyn_alarms = dyn_engine.evaluate(sv, prev_sensor_values, dt)
    residuals.update(dyn_res); epsilons.update(dyn_eps); alarms.update(dyn_alarms)

    spat_res, spat_eps, spat_alarms = spat_engine.evaluate(sv)
    residuals.update(spat_res); epsilons.update(spat_eps); alarms.update(spat_alarms)

    equip_res, equip_eps, equip_alarms = equip_engine.evaluate(sv)
    residuals.update(equip_res); epsilons.update(equip_eps); alarms.update(equip_alarms)

    pinn_res, pinn_eps, pinn_alarms = pinn_engine.evaluate(sv)
    residuals.update(pinn_res); epsilons.update(pinn_eps); alarms.update(pinn_alarms)

    prev_sensor_values = sv
    prev_time = cur_time

    # Gauge values
    if is_live:
        gauge_values = [
            sv.get('P_th', 0) / 1e6,
            sv.get('T_m', 583.0) - 273.15,
            sv.get('T_out', 600.0) - 273.15,
            sv.get('P_elec', 0) / 1e6,
            sv.get('mdot_steam', 0),
        ]
    else:
        gauge_values = [
            row['P_th'] / 1e6,
            row['T_m'] - 273.15,
            row['T_out'] - 273.15,
            row['P_elec'] / 1e6,
            row['mdot_steam'],
        ]

    # --- Residual bar chart (rebuild every LIGHT_EVERY_N ticks) ---
    if _frame_counter % LIGHT_EVERY_N == 1:
        _cached_bar_fig = go.Figure()
        r_vals = [residuals.get(rn, 0) for rn in residual_names]
        eps_vals = [epsilons.get(rn, 1e10) for rn in residual_names]
        colors = ['#ff4444' if r_vals[i] > eps_vals[i] else '#44aa44'
                  for i in range(len(r_vals))]
        _cached_bar_fig.add_trace(go.Bar(
            x=residual_labels, y=r_vals, marker_color=colors, name='残差',
            text=[f'{v:.2e}' for v in r_vals], textposition='outside',
        ))
        _cached_bar_fig.add_trace(go.Scatter(
            x=residual_labels, y=eps_vals, mode='markers',
            marker=dict(color='black', symbol='line-ew-open', size=14, line_width=2),
            name='容差阈值',
        ))
        _cached_bar_fig.update_layout(
            yaxis_type='log', yaxis_title='残差值 (对数坐标)',
            showlegend=True, legend=dict(orientation='h', yanchor='bottom', y=1.02),
            margin=dict(l=40, r=20, t=30, b=80), template='plotly_white',
        )
    bar_fig = _cached_bar_fig

    # --- Correlation (heavy: rebuild every N frames) ---
    if _frame_counter % HEAVY_EVERY_N == 1:
        graph = corr_engine.evaluate(alarms, residuals, epsilons)
        _cached_corr_fig = _build_correlation_figure(graph)
        _cached_heatmap_fig = _build_heatmap_figure(graph)
        _cached_corr_summary = f"约束状态: {corr_engine.summary(graph)}"
    corr_fig = _cached_corr_fig
    heatmap_fig = _cached_heatmap_fig
    corr_summary = _cached_corr_summary

    # --- Alarm indicators (lightweight: colored spans instead of daq.Indicator) ---
    alarm_children = []
    any_alarm = False
    for i, rn in enumerate(residual_names):
        is_alarm = alarms.get(rn, False)
        if is_alarm:
            any_alarm = True
        color = '#e53935' if is_alarm else '#43a047'
        bg = '#ffebee' if is_alarm else '#e8f5e9'
        alarm_children.append(
            html.Span(residual_labels[i][:6], className='alarm-item',
                      style={'background': bg, 'color': color,
                             'padding': '3px 7px', 'borderRadius': '4px',
                             'fontSize': '11px', 'fontWeight': '600',
                             'border': f'1px solid {color}'})
        )
    if any_alarm:
        alarm_children.insert(0, html.H4('⚠ 检测到攻击 — 物理一致性违规',
                                         style={'color': '#ff0000', 'textAlign': 'center'}))

    # --- Attribution (rebuild every LIGHT_EVERY_N ticks) ---
    if _frame_counter % LIGHT_EVERY_N == 1:
        _cached_attr_results = attr_engine.evaluate(alarms, residuals, epsilons,
                                            max_suspects=5, min_confidence=0.05,
                                            use_set_cover=True)
        attr_results = _cached_attr_results
        _cached_attr_fig = go.Figure()
        if attr_results:
            sensors = [r.sensor for r in attr_results]
            confidences = [r.confidence for r in attr_results]
            a_colors = ['#e53935' if c > 0.7 else '#fb8c00' if c > 0.3 else '#43a047'
                        for c in confidences]
            hover_text = [
                f"残差覆盖: {', '.join(r.matched_residuals[:5])}<br>匹配率: {r.residual_overlap:.0%}"
                for r in attr_results
            ]
            _cached_attr_fig.add_trace(go.Bar(
                y=sensors, x=confidences, orientation='h', marker_color=a_colors,
                text=[f'{c:.0%}' for c in confidences], textposition='outside',
                hovertext=hover_text, hoverinfo='text',
            ))
            _cached_attr_fig.update_layout(
                xaxis=dict(range=[0, 1.05], title='置信度', tickformat='.0%'),
                margin=dict(l=80, r=50, t=10, b=30), template='plotly_white',
            )
            _cached_attr_detail = f"主要怀疑: {sensors[0]} ({confidences[0]:.0%})"
        else:
            _cached_attr_fig.add_annotation(text="无告警，无需归因", x=0.5, y=0.5,
                                    showarrow=False, font=dict(size=14, color='#999'))
            _cached_attr_fig.update_layout(margin=dict(l=20, r=20, t=10, b=20), template='plotly_white')
            _cached_attr_detail = "系统正常"
    attr_fig = _cached_attr_fig
    detail_text = _cached_attr_detail

    # --- PINN visualization (rebuild every LIGHT_EVERY_N ticks) ---
    pinn_sel = pinn_selection or 'coolant'
    pinn_cfg = PINN_MODEL_CONFIG.get(pinn_sel, PINN_MODEL_CONFIG['coolant'])
    if _frame_counter % LIGHT_EVERY_N == 1:
        _cached_pinn_viz_fig = _build_pinn_viz_figure(pinn_sel, row if not is_live else None)
        _cached_pinn_indicator = _build_pinn_indicator(pinn_cfg, pinn_res, pinn_alarms)
    pinn_fig = _cached_pinn_viz_fig
    pinn_indicator = _cached_pinn_indicator

    # --- Append to history buffer ---
    t_sim = cur_time
    if is_live:
        sensor_dict = {
            'P_th': sv.get('P_th', 0) / 1e6,
            'T_m': sv.get('T_m', 583.0) - 273.15,
            'T_out': sv.get('T_out', 600.0) - 273.15,
            'P_elec': sv.get('P_elec', 0) / 1e6,
            'mdot_steam': float(sv.get('mdot_steam', 0)),
        }
    else:
        sensor_dict = {
            'P_th': row['P_th'] / 1e6,
            'T_m': row['T_m'] - 273.15,
            'T_out': row['T_out'] - 273.15,
            'P_elec': row['P_elec'] / 1e6,
            'mdot_steam': float(row['mdot_steam']),
        }
    history_buffer.append({
        'time': t_sim,
        'residuals': dict(residuals),
        'epsilons': dict(epsilons),
        'sensors': sensor_dict,
        'pinn_score': max(pinn_res.get(pinn_cfg['residual_key'], 0.0), 1e-10),
        'pinn_residual_key': pinn_cfg['residual_key'],
        'pinn_selection': pinn_sel,
        'attr_confidences': [(r.sensor, r.confidence) for r in (_cached_attr_results or [])[:3]],
    })
    if len(history_buffer) > MAX_HISTORY:
        history_buffer.pop(0)

    # --- Time-series charts (heavy: rebuild every N frames) ---
    if _frame_counter % HEAVY_EVERY_N == 1:
        _cached_residuals_hist_fig = _build_residuals_history_figure(history_buffer, attack_start_time)
        _cached_sensors_hist_fig = _build_sensors_history_figure(history_buffer, attack_start_time)
        _cached_pinn_score_fig = _build_pinn_score_history_figure(history_buffer, pinn_cfg, threshold=2.5)
        _cached_attr_conf_fig = _build_attribution_confidence_history_figure(history_buffer)
    residuals_hist_fig = _cached_residuals_hist_fig
    sensors_hist_fig = _cached_sensors_hist_fig
    pinn_score_fig = _cached_pinn_score_fig
    attr_conf_fig = _cached_attr_conf_fig

    return tuple(gauge_values) + (bar_fig, corr_fig, heatmap_fig, corr_summary,
                                   alarm_children, attr_fig, detail_text,
                                   pinn_fig, pinn_indicator,
                                   residuals_hist_fig, sensors_hist_fig,
                                   pinn_score_fig, attr_conf_fig)


# ============================================================
# PINN Viz Helpers
# ============================================================

def _build_pinn_viz_figure(pinn_sel, row):
    """Build the PINN visualization figure based on selected model."""
    if row is None:
        fig = go.Figure()
        fig.update_layout(
            title='PINN visualization not available in live Modbus mode',
            margin=dict(l=60, r=20, t=40, b=40), template='plotly_white',
        )
        return fig
    t_sim = row.get('time', 0.0)

    if pinn_sel == 'coolant':
        pinn_field = pinn_engine.get_temperature_field(t_sim)
        if pinn_field is not None:
            z_fine, t_use, T_pred_z = pinn_field
            z_meas = np.array([0.0, 2.0, 4.0])
            T_meas = np.array([
                row.get('T_in', 563.0),
                row.get('T_m', 583.0),
                row.get('T_out', 598.0),
            ])
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=z_fine, y=T_pred_z, mode='lines',
                name='PINN预测 T(z)', line=dict(color='#1565c0', width=2.5),
            ))
            fig.add_trace(go.Scatter(
                x=z_meas, y=T_meas, mode='markers',
                name='实测值', marker=dict(color='#e53935', size=10, symbol='x'),
            ))
            fig.update_layout(
                title=f'PINN温度场预测 vs 实测 t={t_use:.1f}s',
                xaxis_title='轴向位置 (m)', yaxis_title='温度 (K)',
                margin=dict(l=60, r=20, t=40, b=40), template='plotly_white',
                legend=dict(orientation='h', yanchor='bottom', y=1.02),
            )
            return fig

    elif pinn_sel == 'axial_power':
        result = pinn_engine.get_axial_power_shape(t_sim, rho_ext=row.get('rho_ext', 0.0),
                                                    T_f=row.get('T_f', 900.0),
                                                    T_m=row.get('T_m', 583.0))
        if result is not None:
            z_fine, t_use, dF, F_z, F_cos = result
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=z_fine, y=F_cos, mode='lines',
                name='理想余弦 F_z^cos(z)', line=dict(color='#999', width=1.5, dash='dash'),
            ))
            fig.add_trace(go.Scatter(
                x=z_fine, y=F_z, mode='lines',
                name='PINN预测 F_z(z)', line=dict(color='#1565c0', width=2.5),
            ))
            fig.add_trace(go.Scatter(
                x=z_fine, y=dF, mode='lines',
                name='偏差 ΔF_z(z)', line=dict(color='#e53935', width=1.5),
                yaxis='y2',
            ))
            fig.update_layout(
                title=f'轴向功率分布 t={t_use:.1f}s',
                xaxis_title='轴向位置 (m)',
                yaxis_title='F_z (归一化)',
                yaxis2=dict(title='ΔF_z', overlaying='y', side='right',
                           range=[-0.5, 0.5]),
                margin=dict(l=60, r=60, t=40, b=40), template='plotly_white',
                legend=dict(orientation='h', yanchor='bottom', y=1.02),
            )
            return fig

    elif pinn_sel == 'fuel_radial':
        result = pinn_engine.get_fuel_radial_profile(t_sim)
        if result is not None:
            r_fine, t_use, T_pred, T_analytic = result
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=r_fine * 1000, y=T_pred, mode='lines',
                name='PINN预测 T(r)', line=dict(color='#1565c0', width=2.5),
            ))
            fig.add_trace(go.Scatter(
                x=r_fine * 1000, y=T_analytic, mode='lines',
                name='解析解 (Fourier-Bessel)', line=dict(color='#e53935', width=1.5, dash='dash'),
            ))
            fig.update_layout(
                title=f'燃料芯块径向温度分布 t={t_use:.1f}s',
                xaxis_title='径向位置 (mm)', yaxis_title='温度 (K)',
                margin=dict(l=60, r=20, t=40, b=40), template='plotly_white',
                legend=dict(orientation='h', yanchor='bottom', y=1.02),
            )
            return fig

    elif pinn_sel == 'loop_coolant':
        result = pinn_engine.get_loop_temperature_profile(t_sim)
        if result is not None:
            s_fine, t_use, T_pred, section_ids = result
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=s_fine, y=T_pred, mode='lines',
                name='PINN预测 T(s)', line=dict(color='#1565c0', width=2.5),
            ))
            fig.update_layout(
                title=f'全回路温度分布 t={t_use:.1f}s',
                xaxis_title='回路位置 (m)', yaxis_title='温度 (K)',
                margin=dict(l=60, r=20, t=40, b=40), template='plotly_white',
                legend=dict(orientation='h', yanchor='bottom', y=1.02),
            )
            return fig

    elif pinn_sel == 'sg_utube':
        result = pinn_engine.get_sg_utube_profile(t_sim)
        if result is not None:
            x_fine, t_use, T_p, T_s = result
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=x_fine, y=T_p, mode='lines',
                name='一次侧 T_p(x)', line=dict(color='#e53935', width=2.5),
            ))
            fig.add_trace(go.Scatter(
                x=x_fine, y=T_s, mode='lines',
                name='二次侧 T_s(x)', line=dict(color='#1565c0', width=2.5),
            ))
            fig.update_layout(
                title=f'SG U管温度分布 t={t_use:.1f}s',
                xaxis_title='管长位置 (m)', yaxis_title='温度 (K)',
                margin=dict(l=60, r=20, t=40, b=40), template='plotly_white',
                legend=dict(orientation='h', yanchor='bottom', y=1.02),
            )
            return fig

    # Unavailable fallback
    fig = go.Figure()
    fig.add_annotation(text="PINN模型未加载<br>请训练模型生成checkpoint",
                       x=0.5, y=0.5, showarrow=False,
                       font=dict(size=14, color='#999'))
    fig.update_layout(margin=dict(l=20, r=20, t=40, b=20), template='plotly_white')
    return fig


def _build_pinn_indicator(pinn_cfg, pinn_res, pinn_alarms):
    """Build PINN anomaly indicator for the selected model."""
    res_key = pinn_cfg['residual_key']
    residual_val = pinn_res.get(res_key, 0.0)
    is_alarm = pinn_alarms.get(res_key, False)
    sigma = pinn_cfg.get('sigma', 1.0)
    score = residual_val / max(sigma, 1e-10)
    thresh_label = pinn_cfg.get('threshold_label', '?')

    available = pinn_res.get('pinn_available', 0.0) > 0
    alarm_cls = 'alarm' if is_alarm else 'normal'

    if not available:
        return html.Div('⚠ PINN模型未加载', className='pinn-indicator unavailable')

    if sigma > 100:  # dimensionless residuals
        score_text = f"异常值: {residual_val:.4f} | 阈值: {thresh_label}"
    else:
        score_text = f"异常分数: {score:.2f}σ | 残差: {residual_val:.2f} | 阈值: {thresh_label}"

    status_text = '⚠ 检测到异常' if is_alarm else '✓ 正常'
    return html.Div([
        html.Span(score_text, style={'fontSize': '15px', 'fontWeight': '600'}),
        html.Span('  ' + status_text, style={'color': 'var(--color-danger)' if is_alarm else 'var(--color-success)',
                                              'fontSize': '15px', 'fontWeight': 'bold'}),
    ], className=f'pinn-indicator {alarm_cls}')


# ============================================================
# Helper: build correlation network figure
# ============================================================
def _build_correlation_figure(graph):
    edge_list = corr_engine.to_edge_list(graph)
    from collections import Counter
    pair_count = Counter()
    for seg in edge_list:
        key = tuple(sorted([seg['source'], seg['target']]))
        pair_count[key] += 1
    pair_offset = Counter()

    fig = go.Figure()
    for seg in edge_list:
        src, tgt = seg['source'], seg['target']
        if src == tgt:
            continue
        key = tuple(sorted([src, tgt]))
        count = pair_count[key]
        idx = pair_offset[key]
        pair_offset[key] += 1
        sx, sy = NODE_POSITIONS[src]
        tx, ty = NODE_POSITIONS[tgt]
        offset = (idx - (count - 1) / 2) * 0.04 if count > 1 else 0.0
        mx, my = (sx + tx) / 2, (sy + ty) / 2
        dx, dy = tx - sx, ty - sy
        length = np.sqrt(dx*dx + dy*dy) or 1.0
        px, py = -dy / length, dx / length
        cx, cy = mx + px * offset, my + py * offset
        t_vals = np.linspace(0, 1, 10)
        bx = (1-t_vals)**2 * sx + 2*(1-t_vals)*t_vals * cx + t_vals**2 * tx
        by = (1-t_vals)**2 * sy + 2*(1-t_vals)*t_vals * cy + t_vals**2 * ty
        fig.add_trace(go.Scatter(
            x=bx, y=by, mode='lines',
            line=dict(color=seg['color'], width=seg['width']),
            hoverinfo='text',
            hovertext=f"{seg['residual_name']}: {seg['physical_law']}<br>"
                      f"health={seg['health']}, r={seg['residual_value']:.2e}, eps={seg['epsilon']:.2e}",
            showlegend=False,
        ))
    for node, (x, y) in NODE_POSITIONS.items():
        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode='markers+text',
            marker=dict(size=18, color='#1565c0', line=dict(color='white', width=2)),
            text=node, textposition='top center',
            textfont=dict(size=10, color='#333'), hoverinfo='text',
            hovertext=f"<b>{node}</b>", showlegend=False,
        ))
    fig.update_layout(
        xaxis=dict(range=[-0.02, 1.08], showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(range=[-0.02, 1.08], showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor='#fafafa', margin=dict(l=10, r=10, t=25, b=10), height=420,
    )
    return fig


# ============================================================
# Helper: build health matrix heatmap
# ============================================================
def _build_heatmap_figure(graph):
    adj, row_labels, col_labels = corr_engine.to_adjacency_matrix(graph)
    colorscale = [[0, '#43a047'], [0.5, '#fdd835'], [1, '#e53935']]
    n_nodes = len(adj)
    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        z=adj, x=col_labels, y=row_labels, colorscale=colorscale, zmin=0, zmax=2,
        text=[[f'{adj[i][j]}' for j in range(n_nodes)] for i in range(n_nodes)],
        texttemplate='%{text}', textfont=dict(size=11), hoverongaps=False,
        hovertemplate='<b>%{x}</b> — <b>%{y}</b><br>Health: %{z}<extra></extra>',
        showscale=True,
        colorbar=dict(title='Health', tickvals=[0,1,2],
                      ticktext=['healthy','warning','critical'], len=0.8),
    ))
    fig.update_layout(
        xaxis=dict(tickangle=45, side='bottom', tickfont=dict(size=9)),
        yaxis=dict(autorange='reversed', tickfont=dict(size=9)),
        margin=dict(l=80, r=40, t=25, b=80), height=420,
    )
    return fig


# ============================================================
# Helper: residuals-over-time line chart
# ============================================================
def _build_residuals_history_figure(buffer, attack_start):
    if len(buffer) < 2:
        return go.Figure()
    times = [h['time'] for h in buffer]
    all_names = [rn for rn in residual_names if rn in buffer[-1]['residuals']]
    scores = {}
    for rn in all_names:
        r_vals = [h['residuals'].get(rn, 0) for h in buffer]
        eps_vals = [max(h['epsilons'].get(rn, 1e-10), 1e-10) for h in buffer]
        max_ratio = max(r / eps for r, eps in zip(r_vals, eps_vals)) if r_vals else 0
        scores[rn] = max_ratio
    last_residuals = buffer[-1]['residuals']
    last_epsilons = buffer[-1]['epsilons']
    active_now = [rn for rn in all_names
                  if last_residuals.get(rn, 0) > last_epsilons.get(rn, 1e10)]
    sorted_by_score = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_residuals = [rn for rn, _ in sorted_by_score[:6]]
    for rn in active_now:
        if rn not in top_residuals:
            top_residuals.append(rn)
    top_residuals = top_residuals[:8]
    colors = ['#e53935','#1e88e5','#43a047','#fb8c00','#8e24aa','#00acc1','#d81b60','#3949ab']
    fig = go.Figure()
    for i, rn in enumerate(top_residuals):
        r_vals = [h['residuals'].get(rn, 0) for h in buffer]
        label = residual_labels[residual_names.index(rn)] if rn in residual_names else rn
        fig.add_trace(go.Scatter(
            x=times, y=r_vals, mode='lines', name=label,
            line=dict(color=colors[i % len(colors)], width=1.5),
        ))
    if attack_start is not None and times[0] <= attack_start <= times[-1]:
        fig.add_vline(x=attack_start, line_dash='dot', line_color='red',
                      opacity=0.5, annotation_text='attack')
    fig.update_layout(
        yaxis_type='log', yaxis_title='residual (log)', xaxis_title='time (s)',
        margin=dict(l=50, r=20, t=20, b=40), template='plotly_white',
        showlegend=True, legend=dict(orientation='h', yanchor='bottom', y=1.02, font=dict(size=8)),
    )
    return fig


# ============================================================
# Helper: sensor-value-over-time line chart
# ============================================================
def _build_sensors_history_figure(buffer, attack_start):
    if len(buffer) < 2:
        return go.Figure()
    times = [h['time'] for h in buffer]
    sensor_config = [
        ('P_th', '热功率 (MW)', '#e53935'),
        ('T_m', '冷却剂平均温度 (°C)', '#1e88e5'),
        ('T_out', '热段温度 (°C)', '#43a047'),
        ('P_elec', '电功率 (MWe)', '#fb8c00'),
    ]
    fig = go.Figure()
    for key, label, color in sensor_config:
        vals = [h['sensors'][key] for h in buffer]
        fig.add_trace(go.Scatter(
            x=times, y=vals, mode='lines', name=label,
            line=dict(color=color, width=1.5),
        ))
    if attack_start is not None and times[0] <= attack_start <= times[-1]:
        fig.add_vline(x=attack_start, line_dash='dot', line_color='red', opacity=0.5)
    fig.update_layout(
        yaxis_title='value', xaxis_title='time (s)',
        margin=dict(l=50, r=20, t=20, b=40), template='plotly_white',
        showlegend=True, legend=dict(orientation='h', yanchor='bottom', y=1.02, font=dict(size=9)),
    )
    return fig


# ============================================================
# Helper: PINN anomaly score (sigma) over time
# ============================================================
def _build_pinn_score_history_figure(buffer, pinn_cfg, threshold=2.5):
    if len(buffer) < 2:
        return go.Figure()
    times = [h['time'] for h in buffer]
    sigma = pinn_cfg.get('sigma', 1.0)
    res_key = pinn_cfg.get('residual_key', 'r_pinn_spatial_tamper')

    # Only show score for currently selected model (use sigma from selected model)
    if sigma < 100:  # sigma-unit based
        pinn_vals = [h.get('pinn_score', 0) / max(sigma, 1e-10) for h in buffer]
    else:  # dimensionless or large epsilon
        pinn_vals = [h.get('pinn_score', 0) for h in buffer]

    below = [v if v <= threshold else threshold for v in pinn_vals]
    above = [v if v > threshold else threshold for v in pinn_vals]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=times, y=below, mode='lines', name='normal',
        line=dict(color='#43a047', width=1.5), fill='tozeroy', fillcolor='rgba(67,160,71,0.1)',
    ))
    fig.add_trace(go.Scatter(
        x=times, y=above, mode='lines', name='异常 (>2.5σ)',
        line=dict(color='#e53935', width=2), fill='tozeroy', fillcolor='rgba(229,57,53,0.2)',
    ))
    fig.add_hline(y=threshold, line_dash='dash', line_color='orange',
                  opacity=0.8, annotation_text=f'{threshold}σ')
    fig.update_layout(
        yaxis_title='anomaly (σ)', xaxis_title='time (s)',
        margin=dict(l=50, r=20, t=20, b=40), template='plotly_white',
        showlegend=True, legend=dict(orientation='h', yanchor='bottom', y=1.02, font=dict(size=9)),
    )
    return fig


# ============================================================
# Helper: attribution confidence over time
# ============================================================
def _build_attribution_confidence_history_figure(buffer):
    if len(buffer) < 2:
        return go.Figure()
    times = [h['time'] for h in buffer]
    all_sensors = set()
    for h in buffer:
        for sensor, _ in h['attr_confidences']:
            all_sensors.add(sensor)
    sensor_avg_conf = {}
    for sensor in all_sensors:
        confs = []
        for h in buffer:
            for s, c in h['attr_confidences']:
                if s == sensor:
                    confs.append(c); break
            else:
                confs.append(0.0)
        sensor_avg_conf[sensor] = sum(confs) / len(confs) if confs else 0
    top_5 = sorted(sensor_avg_conf.items(), key=lambda x: x[1], reverse=True)[:5]
    colors = ['#e53935','#1e88e5','#43a047','#fb8c00','#8e24aa']
    fig = go.Figure()
    for i, (sensor, _) in enumerate(top_5):
        confs = []
        for h in buffer:
            found = False
            for s, c in h['attr_confidences']:
                if s == sensor:
                    confs.append(c); found = True; break
            if not found:
                confs.append(0.0)
        fig.add_trace(go.Scatter(
            x=times, y=confs, mode='lines', name=sensor,
            line=dict(color=colors[i % len(colors)], width=1.5),
        ))
    fig.update_layout(
        yaxis=dict(range=[0, 1.05], title='confidence', tickformat='.0%'),
        xaxis_title='time (s)', margin=dict(l=50, r=20, t=20, b=40),
        template='plotly_white', showlegend=True,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, font=dict(size=9)),
    )
    return fig


# ============================================================
# PINN Management Page — README loading callback
# ============================================================
@app.callback(
    Output('pinn-readme-container', 'children'),
    [Input('pinn-card-coolant-pinn', 'n_clicks'),
     Input('pinn-card-axial-power-pinn', 'n_clicks'),
     Input('pinn-card-fuel-radial-pinn', 'n_clicks'),
     Input('pinn-card-loop-coolant-pinn', 'n_clicks'),
     Input('pinn-card-sg-utube-pinn', 'n_clicks')],
    prevent_initial_call=True,
)
def show_readme(clicks_coolant, clicks_axial, clicks_fuel, clicks_loop, clicks_sg):
    ctx = callback_context
    if not ctx.triggered:
        return ''
    triggered_id = ctx.triggered[0]['prop_id'].split('.')[0]

    # Map card ID to model name
    card_to_model = {
        'pinn-card-coolant-pinn': 'coolant_pinn',
        'pinn-card-axial-power-pinn': 'axial_power_pinn',
        'pinn-card-fuel-radial-pinn': 'fuel_radial_pinn',
        'pinn-card-loop-coolant-pinn': 'loop_coolant_pinn',
        'pinn-card-sg-utube-pinn': 'sg_utube_pinn',
    }
    model_name = card_to_model.get(triggered_id)
    if not model_name:
        return ''

    try:
        from pinn_framework.registry import ModelRegistry
        entry = ModelRegistry.get(model_name)
        if entry and entry.get('doc_path'):
            doc_path = entry['doc_path']
            if os.path.exists(doc_path):
                with open(doc_path, 'r', encoding='utf-8') as f:
                    md_content = f.read()
                return html.Div(
                    dcc.Markdown(md_content, mathjax=True),
                    className='readme-container',
                )
    except Exception as e:
        return html.Div(f'加载失败: {e}', style={'color': 'red', 'padding': '20px'})
    return ''


# ============================================================
# OpenMC Page Callbacks
# ============================================================

@app.callback(
    [Output('omc-submit-status', 'children'),
     Output('omc-job-queue', 'children'),
     Output('omc-results-plot', 'figure'),
     Output('omc-results-info', 'children')],
    [Input('omc-submit-btn', 'n_clicks'),
     Input('omc-refresh-btn', 'n_clicks')],
    [State('omc-power', 'value'),
     State('omc-boron', 'value'),
     State('omc-particles', 'value'),
     State('omc-batches', 'value'),
     State('omc-inactive', 'value')]
)
def openmc_controls(submit_clicks, refresh_clicks, power, boron, particles, batches, inactive):
    ctx = callback_context
    triggered = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else ''

    submit_msg = ""
    jobs_table = _build_jobs_table()
    results_fig = go.Figure()
    results_info = ""

    if triggered == 'omc-submit-btn' and submit_clicks > 0:
        config = {
            'power_mw': power or 2775,
            'boron_ppm': boron or 1200,
            'n_particles': particles or 100000,
            'n_batches': batches or 200,
            'n_inactive': inactive or 50,
        }
        try:
            job_id = openmc_manager.submit(config)
            submit_msg = html.Span(
                f"作业已提交: {job_id} — 功率={config['power_mw']}MW, "
                f"硼={config['boron_ppm']}ppm, "
                f"粒子={config['n_particles']}, "
                f"批次={config['n_batches']}",
                style={'color': 'var(--color-success)'}
            )
        except Exception as e:
            submit_msg = html.Span(f"提交失败: {e}",
                                   style={'color': 'var(--color-danger)'})

        jobs_table = _build_jobs_table()

    return submit_msg, jobs_table, results_fig, results_info


def _build_jobs_table():
    """Build an HTML table of OpenMC jobs."""
    jobs = openmc_manager.list_jobs()

    if not jobs:
        return html.Div("暂无作业 — 提交一个Monte Carlo模拟开始",
                        style={'padding': '30px', 'textAlign': 'center',
                               'color': 'var(--color-text-secondary)'})

    status_icons = {
        'pending': '⏳',
        'running': '🔄',
        'done': '✓',
        'failed': '✗',
    }
    status_colors = {
        'pending': 'var(--color-text-secondary)',
        'running': '#1e88e5',
        'done': 'var(--color-success)',
        'failed': 'var(--color-danger)',
    }

    rows = []
    for job in jobs:
        icon = status_icons.get(job['status'], '?')
        color = status_colors.get(job['status'], '#999')
        created = time.strftime('%H:%M:%S', time.localtime(job['created_at']))
        config = job.get('config_summary', {})
        config_text = f"P={config.get('power_mw','?')}MW, B={config.get('boron_ppm','?')}ppm"
        rows.append(html.Tr([
            html.Td(job['job_id'], style={'fontFamily': 'monospace', 'fontSize': '12px'}),
            html.Td(html.Span(f"{icon} {job['status']}",
                    style={'color': color, 'fontWeight': '600'})),
            html.Td(config_text, style={'fontSize': '12px'}),
            html.Td(created, style={'fontSize': '12px', 'color': 'var(--color-text-secondary)'}),
        ]))

    return html.Table([
        html.Thead(html.Tr([
            html.Th('作业ID'), html.Th('状态'), html.Th('配置'), html.Th('创建时间'),
        ])),
        html.Tbody(rows),
    ], style={'width': '100%', 'borderCollapse': 'collapse'})


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("Picasso 仪表盘已启动: http://127.0.0.1:8050")
    print("  /       — 监控面板")
    print("  /pinn   — PINN模型管理")
    print("  /openmc — OpenMC Monte Carlo")
    print("=" * 60)
    app.run(debug=False, host='127.0.0.1', port=8050)
