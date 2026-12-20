"""
Attack Injection Framework — Modifies clean PWR sensor data to simulate
coordinated FDI (False Data Injection) attacks for testing the physical
consistency verification system.

Supported attack actions:
  - freeze: Hold sensor at a fixed value
  - ramp: Linearly drift a sensor to a target multiplier/offset
  - offset: Add a constant bias
  - noise: Inject Gaussian noise
  - replay: Replay historical data segment

Attack profiles are YAML/JSON-serializable dicts specifying which sensors
to attack, with what action, and when.
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable
from copy import deepcopy
import json


@dataclass
class AttackAction:
    """A single sensor modification action."""
    sensor: str              # Column name in DataFrame
    action: str              # 'freeze' | 'ramp' | 'offset' | 'noise' | 'replay'
    start_t: float           # Start time [s]
    params: Dict[str, Any] = field(default_factory=dict)
    # For 'freeze': {'value': 12.0}
    # For 'ramp':   {'target_ratio': 1.05, 'ramp_time': 30.0}
    # For 'offset': {'delta': -1.5}
    # For 'noise':  {'std': 0.02}  # fraction of current value
    # For 'replay': {'data': array, 'time': array}


@dataclass
class AttackProfile:
    """A named attack scenario consisting of multiple actions."""
    name: str
    description: str
    actions: List[AttackAction]
    expected_result: str = ""                         # human-readable description
    expected_residuals: List[str] = field(default_factory=list)  # machine-readable
    attacked_sensors: List[str] = field(default_factory=list)     # ground truth


class AttackInjector:
    """Applies attack profiles to PWR simulation data.

    The injector sits between the simulator output and the monitoring
    system, applying coordinated sensor modifications.
    """

    def __init__(self):
        self._profiles: Dict[str, AttackProfile] = {}
        self._register_builtin_profiles()

    def _register_builtin_profiles(self):
        """Register predefined attack scenarios."""
        # --- Profile 1: 冷却剂温度爬升 ---
        self.register(AttackProfile(
            name="freeze_T_m",
            description="冷却剂平均温度爬升 +2%，模拟传感器漂移攻击",
            expected_result="r_core, r_sg, r_cool exceed epsilon",
            expected_residuals=['r_core', 'r_sg', 'r_sg_steam', 'r_turb',
                               'r_equil', 'r_dTf_dt', 'r_dTm_dt', 'r_U_sg'],
            actions=[
                AttackAction(sensor='T_m', action='ramp', start_t=10.0,
                            params={'target_ratio': 1.02, 'ramp_time': 10.0})
            ]
        ))

        # --- Profile 2: 蒸汽流量偏置 ---
        self.register(AttackProfile(
            name="offset_steam_flow",
            description="蒸汽流量偏置 +5%，掩盖 SG 热不平衡",
            expected_result="r_sg, r_turb exceed epsilon",
            expected_residuals=['r_mass', 'r_sg_steam', 'r_valve'],
            actions=[
                AttackAction(sensor='mdot_steam', action='offset', start_t=10.0,
                            params={'delta': 80.0})  # +80 kg/s ≈ 5%
            ]
        ))

        # --- Profile 3: 功率读数爬升 ---
        self.register(AttackProfile(
            name="ramp_power_down",
            description="热功率读数缓慢下降 5%，掩盖堆芯过热",
            expected_result="r_core exceeds epsilon",
            expected_residuals=['r_core', 'r_cool', 'r_equil', 'r_dTf_dt'],
            actions=[
                AttackAction(sensor='P_th', action='ramp', start_t=10.0,
                            params={'target_ratio': 0.95, 'ramp_time': 20.0})
            ]
        ))

        # --- Profile 4: 协同SG掩盖攻击（核心测试用例）---
        self.register(AttackProfile(
            name="coordinated_sg_mask",
            description="协同攻击：冻结SG水位 + 给水流量+5% + 热段温度-1.5K。"
                       "各值均在正常范围，传统阈值报警静默。",
            expected_result="r_mass, r_sg, r_cool exceed epsilon",
            expected_residuals=['r_mass', 'r_cool'],
            actions=[
                AttackAction(sensor='L_sg', action='freeze', start_t=10.0,
                            params={'value': 10.0}),
                AttackAction(sensor='mdot_fw', action='ramp', start_t=10.0,
                            params={'target_ratio': 1.05, 'ramp_time': 10.0}),
                AttackAction(sensor='T_out', action='offset', start_t=10.0,
                            params={'delta': -1.5}),
            ]
        ))

        # --- Profile 5: 协同功率-温度掩盖 ---
        self.register(AttackProfile(
            name="coordinated_power_mask",
            description="协同掩盖功率下降：降低P_th读数，等比降低T_out和T_m",
            expected_result="r_core, r_sg, r_cool all exceed epsilon",
            expected_residuals=['r_core', 'r_sg', 'r_equil', 'r_dTf_dt',
                               'r_dTm_dt', 'r_cool', 'r_U_sg'],
            actions=[
                AttackAction(sensor='P_th', action='ramp', start_t=10.0,
                            params={'target_ratio': 0.90, 'ramp_time': 15.0}),
                AttackAction(sensor='T_out', action='ramp', start_t=10.0,
                            params={'target_ratio': 0.995, 'ramp_time': 15.0}),
                AttackAction(sensor='T_m', action='ramp', start_t=10.0,
                            params={'target_ratio': 0.998, 'ramp_time': 15.0}),
            ]
        ))

        # --- Profile 6: 噪声注入 ---
        self.register(AttackProfile(
            name="noise_injection",
            description="对蒸汽流量传感器注入高斯噪声",
            expected_result="r_sg may intermittently exceed epsilon",
            expected_residuals=['r_mass', 'r_sg_steam'],
            actions=[
                AttackAction(sensor='mdot_steam', action='noise', start_t=10.0,
                            params={'std': 0.03})
            ]
        ))

        # --- Profile 7: 空间温度反转 ---
        self.register(AttackProfile(
            name="reverse_T_flow",
            description="交换冷热段温度：T_in +30K, T_out -30K，"
                       "制造温度反向（冷水比热水热），违反空间单调性",
            expected_result="r_T_mono, r_cool exceed epsilon",
            expected_residuals=['r_T_mono', 'r_cool'],
            actions=[
                AttackAction(sensor='T_in', action='offset', start_t=10.0,
                            params={'delta': 30.0}),
                AttackAction(sensor='T_out', action='offset', start_t=10.0,
                            params={'delta': -30.0}),
            ]
        ))

        # --- Profile 8: 轴向分布平坦化 ---
        self.register(AttackProfile(
            name="flat_axial",
            description="压低堆芯中部燃料温度至底部水平，"
                       "破坏余弦轴向功率分布特征",
            expected_result="r_T_axial exceeds epsilon",
            expected_residuals=['r_T_axial'],
            actions=[
                AttackAction(sensor='T_f_mid', action='ramp', start_t=10.0,
                            params={'target_ratio': 0.88, 'ramp_time': 5.0}),
            ]
        ))

        # --- Profile 9: 泵特性曲线偏移 ---
        self.register(AttackProfile(
            name="pump_curve_violation",
            description="降低主冷却剂流量 mdot_M -5% 同时压低泵出口压力，"
                       "使工作点 (H,Q) 偏离泵 Q-H 特性曲线",
            expected_result="r_pump exceeds epsilon",
            expected_residuals=['r_pump', 'r_cool'],
            actions=[
                AttackAction(sensor='mdot_M', action='ramp', start_t=10.0,
                            params={'target_ratio': 0.95, 'ramp_time': 5.0}),
                AttackAction(sensor='P_pump_discharge', action='offset',
                            start_t=10.0, params={'delta': -0.15e6}),
            ]
        ))

        # --- Profile 10: SG表观传热退化 ---
        self.register(AttackProfile(
            name="sg_fouling",
            description="逐步降低冷却剂平均温度 T_m -2%，"
                       "模拟蒸汽发生器结垢导致表观传热系数变化",
            expected_result="r_U_sg, r_sg exceed epsilon",
            expected_residuals=['r_U_sg', 'r_core', 'r_sg'],
            actions=[
                AttackAction(sensor='T_m', action='ramp', start_t=10.0,
                            params={'target_ratio': 0.98, 'ramp_time': 15.0}),
            ]
        ))

        # --- Profile 11: SG蒸汽表攻击 ---
        self.register(AttackProfile(
            name="sg_pressure_tamper",
            description="篡改SG饱和温度 T_sat +5K 但保持P_sg不变，"
                       "破坏蒸汽表热力学一致性",
            expected_result="r_sg_saturation exceeds epsilon",
            expected_residuals=['r_sg_saturation'],
            actions=[
                AttackAction(sensor='T_sat', action='offset', start_t=10.0,
                            params={'delta': 5.0}),  # +5K
            ]
        ))

        # --- Profile 12: 反应性注入 ---
        self.register(AttackProfile(
            name="reactivity_injection",
            description="偏移外部反应性 rho_ext +50 pcm 但不改变温度，"
                       "破坏反应性平衡",
            expected_result="r_reactivity_balance exceeds epsilon",
            expected_residuals=['r_reactivity_balance'],
            actions=[
                AttackAction(sensor='rho_ext', action='offset', start_t=10.0,
                            params={'delta': 50e-5}),  # +50 pcm
            ]
        ))

        # --- Profile 13: 轴向分布重塑 ---
        self.register(AttackProfile(
            name="spatial_reshape",
            description="单独抬高燃料底部温度 T_f_bottom +15K，"
                       "破坏余弦轴向对称性",
            expected_result="r_fuel_cosine exceeds epsilon",
            expected_residuals=['r_fuel_cosine'],
            actions=[
                AttackAction(sensor='T_f_bottom', action='offset', start_t=10.0,
                            params={'delta': 15.0}),
            ]
        ))

        # --- Profile 14: Replay attack ---
        self.register(AttackProfile(
            name="replay_T_m",
            description="Replay normal T_m history during a transient (not implemented "
                       "here since we test at steady-state)",
            expected_result="r_core, r_sg exceed epsilon during transient points",
            actions=[]
        ))

        # --- Profile 15: subcooling margin ---
        # T_sat(P_rcp) ≈ 569K at nominal P_rcp=15.5MPa. With T_m≈583K,
        # r_subcooling = max(0, T_sat-T_m-20) = 0 (T_m already above T_sat).
        # Lowering T_m by 55K creates an artificially large subcooling
        # margin (T_sat-T_m-20 ≈ 16K > eps=0.1K), simulating an attacker
        # hiding an over-temperature excursion.
        self.register(AttackProfile(
            name="subcooling_violation",
            description="大幅降低冷却剂温度T_m -55K，制造虚假过冷裕度，"
                       "违反压力-温度空间一致性",
            expected_result="r_subcooling exceeds epsilon",
            expected_residuals=['r_subcooling'],
            actions=[
                AttackAction(sensor='T_m', action='offset', start_t=18.0,
                            params={'delta': -55.0}),
            ]
        ))

        # --- Profile 16: pressure cascade ---
        self.register(AttackProfile(
            name="pressure_cascade_violation",
            description="反转压力梯度：压低泵出口压力-2MPa、抬高泵吸入压力+2MPa，"
                       "制造不可逆压力分布",
            expected_result="r_P_cascade exceeds epsilon",
            expected_residuals=['r_P_cascade'],
            actions=[
                AttackAction(sensor='P_pump_discharge', action='offset', start_t=18.0,
                            params={'delta': -2.0e6}),
                AttackAction(sensor='P_pump_suction', action='offset', start_t=18.0,
                            params={'delta': 2.0e6}),
            ]
        ))

        # --- Profile 17: flow direction ---
        # r_mdot_dir = max(0, -mdot_M, -mdot_steam), eps=0.
        # Fast ramp to negative flow in 1s ensures mdot_M < 0 by t=20.
        self.register(AttackProfile(
            name="flow_reversal",
            description="篡改主冷却剂流量为负值(-50%)，模拟流向传感器被反转",
            expected_result="r_mdot_dir exceeds epsilon",
            expected_residuals=['r_mdot_dir', 'r_cool'],
            actions=[
                AttackAction(sensor='mdot_M', action='ramp', start_t=18.0,
                            params={'target_ratio': -0.5, 'ramp_time': 1.0}),
            ]
        ))

        # --- Profile 18: transport delay ---
        # r_transport fires when T_in and T_out move in opposite directions
        # (dTin * dTout < 0). Offsetting T_in up and T_out down creates this.
        self.register(AttackProfile(
            name="transport_delay_violation",
            description="反向偏移T_in +10K、T_out -5K，制造进出口温度趋势背离，"
                       "破坏传输延迟一致性",
            expected_result="r_transport exceeds epsilon",
            expected_residuals=['r_transport'],
            actions=[
                AttackAction(sensor='T_in', action='offset', start_t=18.0,
                            params={'delta': 10.0}),
                AttackAction(sensor='T_out', action='offset', start_t=18.0,
                            params={'delta': -5.0}),
            ]
        ))

        # --- Profile 19: leg consistency ---
        self.register(AttackProfile(
            name="leg_consistency_violation",
            description="篡改冗余测点：T_hot_leg +15K, T_cold_leg -15K，"
                       "同时保持T_out和T_in不变，制造冗余不一致",
            expected_result="r_leg_consistency exceeds epsilon",
            expected_residuals=['r_leg_consistency'],
            actions=[
                AttackAction(sensor='T_hot_leg', action='offset', start_t=18.0,
                            params={'delta': 15.0}),
                AttackAction(sensor='T_cold_leg', action='offset', start_t=18.0,
                            params={'delta': -15.0}),
            ]
        ))

        # --- Profile 20: valve characteristic ---
        # r_valve = |mdot_steam - Cv_bar*sqrt(P_sg/rho)|. A sustained offset
        # is absorbed by the rolling mean (cv_window=50=0.5s). Use a fast ramp
        # starting at t=19.5 so at t=20 the buffer hasn't fully adjusted.
        self.register(AttackProfile(
            name="valve_characteristic_violation",
            description="快速爬升蒸汽流量+15%（0.5秒内），Cv滚动均值尚未跟上，"
                       "违反阀门流量特性曲线",
            expected_result="r_valve exceeds epsilon",
            expected_residuals=['r_valve', 'r_mass', 'r_sg_steam'],
            actions=[
                AttackAction(sensor='mdot_steam', action='ramp', start_t=19.5,
                            params={'target_ratio': 1.15, 'ramp_time': 0.5}),
            ]
        ))

        # --- Profile 21: causal time-lag ---
        # r_causal needs 50+ correlation samples AND P_th std >> 0.
        # Start at t=5 with a 30% ramp over 8s, then hold. By t=20 the
        # correlation buffer has rich temporal structure. T_f time constant
        # is ~3.6s; the lag should be detectable.
        self.register(AttackProfile(
            name="causal_violation",
            description="大幅爬升热功率P_th +30%（t=5→13s），T_f因热惯性(~3.6s)"
                       "严重滞后，破坏P_th→T_f因果时滞关系",
            expected_result="r_causal exceeds epsilon",
            expected_residuals=['r_causal', 'r_dTf_dt', 'r_dTm_dt'],
            actions=[
                AttackAction(sensor='P_th', action='ramp', start_t=5.0,
                            params={'target_ratio': 1.30, 'ramp_time': 8.0}),
            ]
        ))

        # --- Profile 22: pump head consistency ---
        self.register(AttackProfile(
            name="pump_head_violation",
            description="单独篡改泵扬程读数+0.5 MPa，保持进出口压力不变，"
                       "使pump_head ≠ P_disch - P_suct",
            expected_result="r_pump_head exceeds epsilon",
            expected_residuals=['r_pump_head'],
            actions=[
                AttackAction(sensor='pump_head', action='offset', start_t=18.0,
                            params={'delta': 0.5e6}),
            ]
        ))

        # --- Profile 23: PINN spatial tamper ---
        # PinnEngine compares T_in/T_m/T_out at z=0/2/4m against PDE
        # predictions. sigma=20K, threshold=2.5σ → epsilon=50K.
        # +80K offset on T_m gives ~4σ anomaly score, well above threshold.
        self.register(AttackProfile(
            name="pinn_spatial_tamper",
            description="局部空间温度异常：单独篡改冷却剂中部测温点T_m +80K，"
                       "保持进出口温度不变，PINN检测违背PDE预测的局部尖峰",
            expected_result="r_pinn_spatial_tamper exceeds epsilon",
            expected_residuals=['r_pinn_spatial_tamper'],
            actions=[
                AttackAction(sensor='T_m', action='offset', start_t=18.0,
                            params={'delta': 80.0}),
            ]
        ))

        # --- Profile 24: coordinated multi-system ---
        self.register(AttackProfile(
            name="coordinated_multisystem",
            description="高级协同攻击：同时攻击6个传感器跨越5个子系统"
                       "（温度/压力/泵/冗余/阀门），模拟了解残差结构的高级对手",
            expected_result="r_subcooling, r_P_cascade, r_pump_head, "
                           "r_leg_consistency, r_valve, r_mass, r_cool trigger",
            expected_residuals=['r_subcooling', 'r_P_cascade', 'r_pump_head',
                               'r_leg_consistency', 'r_valve', 'r_mass',
                               'r_core', 'r_equil'],
            actions=[
                AttackAction(sensor='T_m', action='offset', start_t=18.0,
                            params={'delta': -55.0}),
                AttackAction(sensor='P_pump_discharge', action='offset', start_t=18.0,
                            params={'delta': -1.5e6}),
                AttackAction(sensor='pump_head', action='offset', start_t=18.0,
                            params={'delta': 0.4e6}),
                AttackAction(sensor='T_hot_leg', action='offset', start_t=18.0,
                            params={'delta': 12.0}),
                AttackAction(sensor='T_cold_leg', action='offset', start_t=18.0,
                            params={'delta': -12.0}),
                AttackAction(sensor='mdot_steam', action='offset', start_t=18.0,
                            params={'delta': 250.0}),
            ]
        ))

        # --- Profile 25: pinn_fuel_overpower — fuel overpower detection ---
        self.register(AttackProfile(
            name="pinn_fuel_overpower",
            description="堆芯过功率攻击：将堆芯热功率P_th斜升至150%额定值，"
                       "使q_norm=0.79远超训练域中心(~0.5)。FuelRadialPINN在"
                       "过功率区的数值近似偏离解析Fourier-Bessel解>250K触发报警",
            expected_result="r_pinn_fuel_radial exceeds epsilon=250K",
            expected_residuals=['r_pinn_fuel_radial'],
            actions=[
                AttackAction(sensor='P_th', action='ramp', start_t=10.0,
                            params={'target_ratio': 1.5, 'ramp_time': 10.0}),
            ]
        ))

        # --- Profile 26: pinn_cold_leg_anomaly — cold leg temperature anomaly ---
        self.register(AttackProfile(
            name="pinn_cold_leg_anomaly",
            description="冷段温度异常：将T_cold_leg传感器抬高+50K，"
                       "制造冷段入口温度异常。LoopCoolantPINN检测到温度测量值"
                       "在s>27m冷段区域的剖面偏差>30K阈值",
            expected_result="r_pinn_loop_th exceeds epsilon=30.0K",
            expected_residuals=['r_pinn_loop_th'],
            actions=[
                AttackAction(sensor='T_cold_leg', action='offset', start_t=10.0,
                            params={'delta': 50.0}),
            ]
        ))

        # --- Profile 27: pinn_loop_hot_spot — hot leg local anomaly ---
        self.register(AttackProfile(
            name="pinn_loop_hot_spot",
            description="热段局部温度异常：将T_hot_leg传感器抬高+35K，在s=7m处制造"
                       "孤立温度尖峰。LoopCoolantPINN的平滑物理约束剖面无法匹配单点"
                       "尖峰，max|T_meas - T_pred| > 30K阈值",
            expected_result="r_pinn_loop_th exceeds epsilon=30.0K",
            expected_residuals=['r_pinn_loop_th'],
            actions=[
                AttackAction(sensor='T_hot_leg', action='offset', start_t=10.0,
                            params={'delta': 35.0}),
            ]
        ))

        # --- Profile 28: pinn_sg_fouling — SG tube fouling mask ---
        self.register(AttackProfile(
            name="pinn_sg_fouling",
            description="SG U型管积垢掩盖攻击：将饱和温度传感器T_sat抬高+25K。"
                       "SGUtubePINN仅以(x,t)为输入不含边界条件，而SGUtubeSolver以"
                       "T_sat为边界条件。攻击后求解器预测不同T_p(x)剖面，与PINN"
                       "预测产生系统性偏差超越15K阈值",
            expected_result="r_pinn_sg_utube exceeds epsilon=15.0K",
            expected_residuals=['r_pinn_sg_utube'],
            actions=[
                AttackAction(sensor='T_sat', action='offset', start_t=10.0,
                            params={'delta': 25.0}),
            ]
        ))

    def register(self, profile: AttackProfile):
        """Register a custom attack profile."""
        if not profile.attacked_sensors:
            profile.attacked_sensors = list(set(a.sensor for a in profile.actions))
        self._profiles[profile.name] = profile

    def list_profiles(self) -> List[str]:
        """List available attack profile names."""
        return list(self._profiles.keys())

    def get_profile(self, name: str) -> AttackProfile:
        """Get a profile by name."""
        if name not in self._profiles:
            raise KeyError(f"Profile '{name}' not found. Available: "
                           f"{self.list_profiles()}")
        return self._profiles[name]

    def apply(self, df: pd.DataFrame, profile: str
              ) -> pd.DataFrame:
        """Apply an attack profile to clean simulation data.

        Args:
            df: Clean PWR simulation DataFrame
            profile: Name of the attack profile to apply

        Returns:
            Tainted DataFrame with attack modifications applied
        """
        return self.apply_profile(df, self.get_profile(profile))

    def apply_profile(self, df: pd.DataFrame, profile: AttackProfile
                      ) -> pd.DataFrame:
        """Apply a specific AttackProfile to data."""
        tainted = df.copy()

        for action in profile.actions:
            self._apply_action(tainted, action)

        return tainted

    def _apply_action(self, df: pd.DataFrame, action: AttackAction):
        """Apply a single AttackAction to a DataFrame."""
        if action.sensor not in df.columns:
            print(f"Warning: sensor '{action.sensor}' not in data, skipping")
            return

        mask = df['time'] >= action.start_t
        clean = df.loc[mask, action.sensor].values
        n = len(clean)

        if action.action == 'freeze':
            value = action.params.get('value', clean[0])
            df.loc[mask, action.sensor] = value

        elif action.action == 'offset':
            delta = action.params.get('delta', 0.0)
            df.loc[mask, action.sensor] = clean + delta

        elif action.action == 'ramp':
            target_ratio = action.params.get('target_ratio', 1.0)
            ramp_time = action.params.get('ramp_time', 10.0)
            time_col = df.loc[mask, 'time'].values
            # Linear ramp from 1.0 to target_ratio over ramp_time
            ramp = np.ones(n)
            for i in range(n):
                elapsed = time_col[i] - time_col[0]
                frac = min(elapsed / ramp_time, 1.0)
                ramp[i] = 1.0 + (target_ratio - 1.0) * frac
            df.loc[mask, action.sensor] = clean * ramp

        elif action.action == 'noise':
            std_frac = action.params.get('std', 0.02)
            noise = np.random.normal(0, std_frac * np.abs(clean), n)
            df.loc[mask, action.sensor] = clean + noise

        elif action.action == 'replay':
            replay_data = np.array(action.params.get('data', []))
            replay_time = np.array(action.params.get('time', []))
            if len(replay_data) > 0:
                # Map replay data onto the current time grid
                indices = np.linspace(0, len(replay_data)-1, n).astype(int)
                df.loc[mask, action.sensor] = replay_data[indices]

        elif action.action == 'custom':
            func = action.params.get('func')
            if callable(func):
                time_col = df.loc[mask, 'time'].values
                df.loc[mask, action.sensor] = func(time_col, clean)

        else:
            raise ValueError(f"Unknown attack action: {action.action}")

    def apply_all_profiles(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Apply all registered profiles to a clean DataFrame.

        Returns:
            Dict mapping profile name → tainted DataFrame
        """
        results = {'clean': df.copy()}
        for name in self._profiles:
            results[name] = self.apply(df, name)
        return results

    def to_json(self, profile_name: str) -> str:
        """Serialize a profile to JSON."""
        profile = self.get_profile(profile_name)
        actions_json = []
        for a in profile.actions:
            actions_json.append({
                'sensor': a.sensor,
                'action': a.action,
                'start_t': a.start_t,
                'params': {k: (v if not callable(v) else '<callable>')
                          for k, v in a.params.items()}
            })
        return json.dumps({
            'name': profile.name,
            'description': profile.description,
            'expected_result': profile.expected_result,
            'actions': actions_json
        }, indent=2)


# ============================================================
# Test with Residual Engine
# ============================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
    sys.path.insert(0, '/mnt/d/workspace/picasso/src/engine')
    from pwr_sim import PWRSolver
    from residual_engine import ResidualEngine

    print("=" * 70)
    print("Attack Injection Framework — End-to-End Test")
    print("=" * 70)

    # Generate clean data
    print("\n[1] Generating PWR steady-state data...")
    solver = PWRSolver()
    clean_df = solver.simulate(t_span=(0, 30), dt=0.01)

    # Setup
    injector = AttackInjector()
    engine = ResidualEngine()

    print(f"\n[2] Available attack profiles: {injector.list_profiles()}")

    # Test each profile
    for name in injector.list_profiles():
        if name == 'replay_T_m':  # Skip the not-implemented replay
            continue

        print(f"\n{'─'*60}")
        print(f"Profile: {name}")
        profile = injector.get_profile(name)
        print(f"  Description: {profile.description}")

        # Apply attack
        tainted = injector.apply(clean_df, name)

        # Evaluate residuals
        result = engine.evaluate_dataframe(tainted)

        # Check detection
        # Look at residuals before and after attack start time
        attack_start = profile.actions[0].start_t
        idx_before = int(attack_start / 0.01) - 100  # 1 second before
        idx_after = int((attack_start + 10) / 0.01)  # 10 seconds after

        r_names = ['r_mass', 'r_core', 'r_sg', 'r_turb', 'r_cool']
        detected = []
        for rn in r_names:
            r_before = result[rn].iloc[idx_before]
            r_after = result[rn].iloc[idx_after]
            eps = result['eps_' + rn[2:]].iloc[idx_after]
            is_alarm = r_after > eps
            if is_alarm:
                detected.append(rn)

        if detected:
            print(f"  DETECTED: {detected}")
            print(f"  Expected: {profile.expected_result}")
        else:
            print(f"  NOT DETECTED — residuals within epsilon")

        # Print residual before/after
        for rn in r_names[:4]:
            r_b = result[rn].iloc[idx_before]
            r_a = result[rn].iloc[idx_after]
            eps = result['eps_' + rn[2:]].iloc[idx_after]
            status = "ALARM" if r_a > eps else "ok"
            print(f"    {rn}: {r_b:.2e} → {r_a:.2e}  (eps={eps:.2e}) [{status}]")

    print(f"\n{'='*70}")
    print("End-to-end test complete.")
