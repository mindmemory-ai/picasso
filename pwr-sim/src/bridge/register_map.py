"""
Modbus Register Map — Standard register layout definitions.

Defines the four register zones used by pwr-sim's Modbus TCP server.
"""
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass
class RegisterZone:
    """Descriptor for a contiguous register zone."""
    name: str
    start: int
    end: int
    direction: str   # 'R' (read-only), 'W' (write-only), 'R/W'
    description: str


# Four register zones (see design.md §五)
REGISTER_ZONES: Dict[str, RegisterZone] = {
    "control_inputs": RegisterZone(
        name="控制指令",
        start=40001, end=40050,
        direction="R/W",
        description="外部→仿真: 控制棒位置、主泵转速、阀门开度、硼浓度、功率设定值",
    ),
    "simulation_outputs": RegisterZone(
        name="仿真结果",
        start=30001, end=30100,
        direction="R",
        description="仿真→外部: 堆芯功率、燃料温度、冷却剂温度、蒸汽压力、电功率",
    ),
    "scenario_params": RegisterZone(
        name="工况参数",
        start=40051, end=40080,
        direction="R/W",
        description="外部→仿真: 初始工况参数（功率水平、燃耗、控制棒初始位置）",
    ),
    "simulation_control": RegisterZone(
        name="仿真控制",
        start=1, end=10,    # Coils 00001-00010
        direction="R/W",
        description="外部→仿真: 启动/停止/暂停/步进/复位/SCRAM/加速因子",
    ),
}

# Individual coil definitions
COIL_MAP: Dict[int, Tuple[str, str]] = {
    1: ("start",     "启动仿真"),
    2: ("stop",      "停止仿真"),
    3: ("pause",     "暂停仿真"),
    4: ("step",      "单步执行"),
    5: ("scram",     "SCRAM 紧急停堆"),
    6: ("reset",     "复位"),
    7: ("fast_mode", "加速模式"),
}

# Holding register detail (40001-40006)
HOLDING_REGISTER_MAP: Dict[int, Tuple[str, int, int, str]] = {
    40001: ("控制棒步数",   0,   228, "steps"),
    40002: ("硼浓度",       0,  2500, "ppm"),
    40003: ("主泵转速",     0,  1000, "0.1%"),
    40004: ("进汽阀开度",   0,  1000, "0.1%"),
    40005: ("给水流量",     0,  2500, "kg/s"),
    40006: ("功率设定值",   0,   100, "%FP"),
}

# Input register detail (30001-30012)
INPUT_REGISTER_MAP: Dict[int, Tuple[str, str]] = {
    30001: ("P_th",        "MW"),
    30002: ("T_F_avg",     "K"),
    30003: ("T_M_avg",     "K"),
    30004: ("T_out",       "K"),
    30005: ("P_SG",        "MPa"),
    30006: ("P_elec",      "MWe"),
    30007: ("m_dot_steam", "kg/s"),
    30008: ("m_dot_primary","kg/s"),
    30009: ("p_primary",   "MPa"),
    30010: ("alpha_sg",    "-"),
    30011: ("omega",       "-"),
    30012: ("k_eff",       "-"),
}
