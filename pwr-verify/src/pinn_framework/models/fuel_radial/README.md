# FuelRadialPINN — 1D燃料芯块径向热传导PINN

## 物理域与PDE

### PDE方程

$$\rho_f c_{p,f} \frac{\partial T_f}{\partial t} = \frac{1}{r} \frac{\partial}{\partial r} \left(r k_f \frac{\partial T_f}{\partial r}\right) + q'''(r,z,t)$$

其中：
- $T_f(r,z,t)$：燃料温度分布（待求解）
- $r \in [0, R_{pellet}]$：芯块径向位置 ($R_{pellet}=4.1$mm)
- $q'''(r,z,t)$：体积释热率 (W/m³)
- $\rho_f$：UO2密度 (10970 kg/m³)
- $c_{p,f}$：UO2比热容 (300 J/(kg·K))
- $k_f$：UO2热导率 (3.5 W/(m·K))

### 边界条件
- 中心对称：$\partial T_f/\partial r|_{r=0} = 0$
- 表面传热：$-k_f \partial T_f/\partial r|_{r=R} = h_{gap} (T_f(R) - T_{clad})$

### 在核电站中的位置

```
燃料棒截面
┌──────────────────────────────┐
│  包壳 (T_clad ~ 620K)        │
│  ┌────────────────────────┐  │
│  │ 间隙 (h_gap)            │  │ ← 间隙导热可能退化
│  │ ┌────────────────────┐ │  │
│  │ │ UO2 芯块            │ │  │
│  │ │  r=0: T_centerline  │ │  │ ← 中心温度最高 (~2800K)
│  │ │  r→R: T_surface     │ │  │
│  │ │  T(r) = 抛物线分布   │ │  │
│  │ └────────────────────┘ │  │
│  └────────────────────────┘  │
└──────────────────────────────┘
```

**作用**：检测燃料芯块中心线熔化风险和间隙导热退化。芯块中心温度超过2800K（UO2熔点约3120K）时存在熔化风险。

### 解析解 (Fourier-Bessel)

稳态均匀释热圆柱体：
$$T(r) = T_{surface} + \frac{q'''}{4k_f} (R^2 - r^2)$$

中心线温度：
$$T_{centerline} = T_{surface} + \frac{q''' R^2}{4k_f}$$

## 网络结构

```
输入: (r/R, z/H, t/t_max, q'''/q_max)
   │
   ▼
Fourier Feature Encoding (r,z,t)
  γ(v) = [cos(2^i·π·v), sin(2^i·π·v)], i=0..5
  L=6, 3输入 → 36维
   │
   ├── 拼接q'''标量 → 37维
   │
   ▼
MLP (6层 × 128)
  ├─ Input projection: 37 → 128
  ├─ Hidden layers: 6 × (Linear + LayerNorm + Swish)
  ├─ Skip connections: 每2层拼接原始37维输入
  └─ Output: 128 → 1, 缩放: T_offset + raw * T_range
   │
   ▼
输出: T_f(r,z,t) [K]
```

| 组件 | 规格 |
|------|------|
| Fourier编码 | L=6频率，3输入(r,z,t) |
| q'''输入 | 归一化到[0,1]，concat到编码特征 |
| 隐藏层 | 6层 × 128神经元 |
| 激活函数 | Swish (SiLU) |
| 归一化 | LayerNorm each layer |
| 输出缩放 | T_scale=(700, 2800) → ~700-3500K |
| 总参数量 | ~195K |

## 训练超参数

| 参数 | 值 | 理由 |
|------|-----|------|
| n_frequencies | 6 | 平衡空间频率表达 |
| hidden_dim | 128 | 足够表达径向非线性温度场 |
| n_layers | 6 | 适中的网络深度 |
| n_epochs | 5000 | 合成数据收敛较快 |
| batch_size | 2048 | 大数据集提高吞吐量 |
| lr | 1e-3 | AdamW初始学习率 |
| lambda_pde | 0.1→1.0 | PDE物理约束逐步增强 |

## 训练数据

- **来源**: Fourier-Bessel解析解 — 圆柱体稳态热传导
- **公式**: $T(r) = T_{surface} + (q'''/4k_f)(R^2 - r^2)$
- **参数范围**:
  - $r \in [0, 4.1]$mm, 50点
  - $q''' \in [1.0\times10^8, 5.0\times10^8]$ W/m³, 15级
  - $z \in [0, 4]$m, 8轴向点
  - $t \in [0, 20]$s, 60时间点
- **瞬态扰动**: q'''(t)有小幅正弦波动模拟功率变化
- **数据量**: 15×8×60×50 = 360K 理论最大点，~50K实际训练点

## 独特检测能力

### 集总残差无法检测的场景

1. **燃料中心线熔化风险**
   - 集总残差只监测$T_f$均值 → 中心温度可能远超均值
   - FuelRadialPINN：预测完整$T(r)$分布，检测$T(0) > 2800$K

2. **间隙导热退化 (Gap Conductance Degradation)**
   - 包壳-芯块间隙热阻增大导致芯块温度整体抬升
   - 表面温度可能正常但内部温度显著升高
   - PINN检测：温度剖面$T(r)$比解析解偏高

3. **局部功率峰因子异常**
   - 某轴向位置$q'''$异常高导致局部热点
   - 集总功率测量无法定位轴向位置

### 检测输出

- **残差名称**: `r_pinn_fuel_radial`
- **计算方法**: max(|T_measured(r_i) - T_pred(r_i)|)
- **阈值**: epsilon = 80K（芯块温度测量不确定性）
- **误报率**: 稳态下 < 1%

## 使用方法

```bash
# 训练
cd /mnt/d/workspace/picasso
python -c "
from pinn_framework.registry import ModelRegistry
model, trainer, config = ModelRegistry.create('fuel_radial_pinn')
result = trainer.train()
"

# 推理
from pinn_framework.models.fuel_radial.model import FuelRadialPINN
# model loaded from checkpoint...
# T_f = model(r_norm, z_norm, t_norm, q_norm)
```

## 参考文献

1. Todreas & Kazimi, Nuclear Systems Volume I, Ch.4 — Fuel Rod Heat Conduction
2. Fourier-Bessel series solutions for cylindrical heat conduction with internal heat generation
3. Wang et al., "Understanding and mitigating gradient flow pathologies in PINNs," SIAM J. Sci. Comput., 2021.
