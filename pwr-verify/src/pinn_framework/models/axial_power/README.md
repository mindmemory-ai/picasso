# AxialPowerPINN — 1D轴向功率分布PINN

## 物理域与PDE

### 物理模型

$$F_z(z,t) = F_z^{\cos}(z) + \Delta F_z(z,t; \rho_{ext}, T_f, T_m)$$

其中：
- $F_z^{\cos}(z) = \cos(\pi(z - H/2) / H_{ext})$：理想余弦轴向功率分布
- $\Delta F_z(z,t)$：偏离余弦形状的偏差（PINN求解）
- $\rho_{ext}$：外部反应性 (pcm)
- $T_f$：燃料温度 (K)
- $T_m$：冷却剂温度 (K)

### 在核电站中的位置

```
反应堆压力容器
┌─────────────────────────────┐
│ 堆芯轴向功率分布             │
│ ┌─────────────────────────┐ │
│ │ 顶部 z=H                │ │
│ │   ██                    │ │ ← F_z^cos(z): 余弦形状
│ │   ████                  │ │
│ │   ██████  ← 功率峰值    │ │ ← ΔF_z(z,t): 偏离检测
│ │   ████                  │ │
│ │   ██                    │ │
│ │ 底部 z=0                │ │
│ └─────────────────────────┘ │
└─────────────────────────────┘
```

**作用**：监测轴向功率分布形状，检测氙振荡（轴向功率倾斜）和控制棒位置失配。

### 物理约束
- 平滑性约束：$\partial^2 F_z / \partial z^2$ 有界（中子扩散理论）
- 归一化约束：$\int_0^H F_z(z,t) dz = H$（总功率不变）
- 对称性：在无扰动的理想条件下 $F_z$ 关于 $z=H/2$ 对称

## 网络结构

### 整体架构

```
输入: (z/H, t/t_max, ρ_ext/ρ_range, (T_f-T_f_nom)/T_f_range, (T_m-T_m_nom)/T_m_range)
   │
   ▼
Fourier Feature Encoding (仅对z,t)
  γ(v) = [cos(2^i·π·v), sin(2^i·π·v)], i=0..5
  L=6, 2输入 → 24维
   │
   ├── 拼接3个标量参数 → 27维
   │
   ▼
MLP (6层 × 128)
  ├─ Input projection: 27 → 128
  ├─ Hidden layers: 6 × (Linear + LayerNorm + Swish)
  ├─ Skip connections: 每2层拼接原始27维输入
  └─ Output: 128 → 1
   │
   ▼
输出: ΔF_z(z,t) [dimensionless]
```

### 关键技术细节

| 组件 | 规格 |
|------|------|
| Fourier编码 | L=6频率，仅(z,t) |
| 标量输入 | ρ_ext, T_f, T_m（归一化到[-1,1]） |
| 隐藏层 | 6层 × 128神经元 |
| 激活函数 | Swish (SiLU) |
| 归一化 | LayerNorm each layer |
| 跳连接 | 每2层拼接原始27维输入 |
| 总参数量 | ~165K |

## 训练超参数

| 参数 | 值 | 理由 |
|------|-----|------|
| n_frequencies | 6 | 轴向空间频率足够(余弦+低次谐波) |
| hidden_dim | 128 | 适中容量，ΔF_z是平滑函数 |
| n_layers | 6 | 比CoolantPINN少2层，问题更简单 |
| n_epochs | 5000 | 合成数据收敛快 |
| batch_size | 1024 | 平衡速度和稳定性 |
| lr | 1e-3 | AdamW初始学习率 |
| lambda_pde_init | 0.01 | PDE损失初始权重 |
| lambda_pde_final | 0.5 | PDE损失最终权重(低于CoolantPINN) |

## 训练数据

- **来源**: 合成数据生成器 — 基于余弦形状 + 参数化扰动
- **扰动模型**: $\Delta F_z = A(\rho, T_f) \sin(2\pi z/H) + B(T_m) \sin(\pi z/H)$
- **参数范围**: ρ_ext ∈ [-200, 200] pcm, T_f ∈ [850, 950] K, T_m ∈ [553, 613] K
- **采样**: 80空间点 × ~65时间点 = ~5000样本
- **预处理**: 所有标量归一化到[-1,1]

## 独特检测能力

### 集总残差无法检测的场景

1. **氙振荡 (Xenon Oscillation)**
   - 轴向功率缓慢倾斜，但总功率不变
   - 集总残差：无法检测（P_th总量不变）
   - AxialPowerPINN：检测到轴向ΔF_z偏离余弦形状

2. **控制棒位置失配**
   - 单组控制棒插入深度错误导致轴向功率不对称
   - 总功率可通过反馈调整回正常范围
   - PINN检测：轴向功率形状异常，ΔF_z呈现非对称模式

3. **局部燃耗异常**
   - 燃料组件局部燃耗不均匀导致功率分布畸变

### 检测输出

- **残差名称**: `r_pinn_axial_power`
- **计算方法**: max(|ΔF_z_measured(z_i) - ΔF_z_pred(z_i)|)
- **阈值**: epsilon = 0.15（无量纲，基于余弦振幅归一化）
- **误报率**: 稳态下 < 1%

## 使用方法

```bash
# 训练
cd /mnt/d/workspace/picasso
python -c "
from pinn_framework.registry import ModelRegistry
model, trainer, config = ModelRegistry.create('axial_power_pinn')
result = trainer.train()
print(f'Trained {result[\"final_epoch\"]} epochs, best metric={result[\"best_metric\"]:.4f}')
"

# 推理
from pinn_framework.models.axial_power.model import AxialPowerPINN
# model = ... (load from checkpoint)
# delta_F = model(z_norm, t_norm, rho_norm, Tf_norm, Tm_norm)
```

## 参考文献

1. Todreas & Kazimi, Nuclear Systems Volume I, Ch.5 — Neutron Diffusion and Axial Flux Shapes
2. Stacey, Nuclear Reactor Physics, Ch.8 — Reactivity Feedback and Xenon Dynamics
3. Wang et al., "Understanding and mitigating gradient flow pathologies in PINNs," SIAM J. Sci. Comput., 2021.
