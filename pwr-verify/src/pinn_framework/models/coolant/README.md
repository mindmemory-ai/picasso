# CoolantPINN — 1D冷却剂对流传热PINN

## 物理域与PDE

### PDE方程

$$\rho c_p \frac{\partial T}{\partial t} + \frac{\dot{m} c_p}{A} \frac{\partial T}{\partial z} = U (T_f(z,t) - T(z,t))$$

其中：
- $T(z,t)$：冷却剂温度（待求解）
- $T_f(z,t)$：燃料芯块表面温度（余弦轴向分布）
- $\rho$：冷却剂密度 (740 kg/m³)
- $c_p$：冷却剂比热容 (5400 J/(kg·K))
- $\dot{m}$：冷却剂质量流量 (约 15000 kg/s)
- $U$：等效传热系数 (50000 W/(m·K))

### 在核电站中的位置

```
反应堆压力容器
┌─────────────────────────┐
│ 堆芯 (z=0→H=4m)        │
│ ┌─────────────────────┐ │
│ │ 燃料棒 (~900K)      │ │ ← T_f(z): 余弦轴向分布
│ │   ↓ 传热 U          │ │
│ │ 冷却剂 (560-600K)   │ │ ← T(z,t): PINN求解 → 一回路热段
│ │   → 流向: z=0→H    │ │
│ └─────────────────────┘ │
└─────────────────────────┘
         │
         ▼
   蒸汽发生器 (SG)
```

**作用**：验证冷却剂通道内的温度分布是否符合对流传热物理规律。这是核电站一回路最核心的热量传输环节——燃料产生的热量通过冷却剂传输到蒸汽发生器。

### 边界条件
- 入口 (z=0)：$T(0,t) = T_{in}(t)$（Dirichlet，冷段温度约563K）
- 出口 (z=H)：$\partial T/\partial z \approx 0$（充分发展流）

## 网络结构

### 整体架构

```
输入: (z/H, t/t_max) ∈ [0,1]²
   │
   ▼
Fourier Feature Encoding
  γ(v) = [cos(2^i·π·v), sin(2^i·π·v)], i=0..5
  L=6, 输入2维 → 编码26维
   │
   ▼
Modified MLP (8层 × 128)
  ├─ Input projection: 26 → 128
  ├─ Hidden layers: 8 × (Linear + LayerNorm + Swish)
  ├─ Skip connections: 每2层拼接原始输入
  └─ Output: 128 → 1
   │
   ▼
输出: T(z,t) = raw · 350 + 550 [K]
```

### 关键技术细节

| 组件 | 规格 |
|------|------|
| Fourier编码 | L=6频率，2^0..2^5 × π |
| 隐藏层 | 8层 × 128神经元 |
| 激活函数 | Swish (SiLU) |
| 归一化 | LayerNorm each layer |
| 跳连接 | 每2层拼接原始26维输入 |
| 输出缩放 | T_scale=(550.0, 350.0) → 范围~550-900K |
| 总参数量 | ~530K (529,921) |

### Modified MLP变换 (Wang et al. 2021)

```python
Ux = U(x)    # 可学习的元素级变换
Vx = V(x)
h = input_layer(x)
h = h * Ux + (1 - h) * Vx   # 门控机制
```

## 训练超参数

| 参数 | 值 | 理由 |
|------|-----|------|
| n_frequencies | 6 | 平衡表达能力与过拟合 |
| hidden_dim | 128 | 足够的容量表达非线性温度场 |
| n_layers | 8 | 深网络 + skip connections 缓解梯度消失 |
| n_windows | 10 | 因果时间推进：10个时间窗口 |
| epochs_per_window | 2000 | 每个窗口2000轮，总计20000轮 |
| batch_size | 2000 | 每批采样2000个协同点 |
| lr | 1e-3 | AdamW初始学习率 |
| weight_decay | 1e-5 | 轻微正则化防止过拟合 |
| lambda_pde_init | 0.01 | PDE损失初始权重（从小开始避免数据主导）|
| lambda_pde_final | 1.0 | PDE损失最终权重 |
| lr_schedule | CosineAnnealing | 平滑衰减，eta_min = lr * 0.01 |

### 因果时间推进 (Causal Time-Marching)

```
窗口1: t ∈ [0, 6s]   — 学习早期物理
窗口2: t ∈ [0, 12s]  — 逐步扩展时间范围
...
窗口10: t ∈ [0, 60s] — 完整时间域

每个窗口内：λ_pde 线性递增（0.01 → 1.0）
```

## 训练数据

- **来源**: `ConvectionPDESolver` — 1D MOL求解器，80节点空间网格
- **时间范围**: 0-60s，输出间隔 0.5s → 121时间步 × 80空间点 = 9680点
- **入口边界**: T_in(t) = 563 + 2·sin(2πt/60) K
- **燃料温度**: T_f(t) = 900 + 10·sin(2πt/30) K，余弦轴向分布
- **预处理**: 每2点下采样 → ~4840 训练点；归一化 z→z/H, t→t/t_max

## 独特检测能力

### 集总残差无法检测的场景

1. **空间局部温度篡改（核心场景）**
   - 攻击者单独篡改堆芯中部温度传感器 (z=2m, T_m +80K)
   - 保持进出口温度不变 → 空间均值不变
   - **集总残差**: 无法检测（T_avg不变，守恒方程满足）
   - **CoolantPINN**: 检测到z=2m处偏离PDE预测 > 阈值

2. **轴向温度分布平坦化**
   - 攻击者压低峰值温度、抬高低谷温度 → 余弦形状被破坏
   - 单个传感器值均在正常范围，但相对关系违反PDE

3. **冷却剂流量异常**
   - 流速v变化会影响温度上升斜率 ∂T/∂z
   - PINN从温度场中隐含检测流速变化

### 检测输出

- **残差名称**: `r_pinn_spatial_tamper`
- **计算方法**: max(|T_measured(z_i) - T_pred(z_i)|) × sigma
- **阈值**: epsilon = 2.5 × sigma (sigma ≈ 10K，经过校准)
- **误报率**: 稳态下 < 1%

## 使用方法

```bash
# 训练新模型
cd /mnt/d/workspace/picasso
python -c "
from pinn_framework.registry import ModelRegistry
model, trainer, config = ModelRegistry.create('coolant_pinn')
result = trainer.train()
print(f'Trained {result[\"final_epoch\"]} epochs, best metric={result[\"best_metric\"]:.4f}')
"

# 从中断点恢复
python -c "
from pinn_framework.registry import ModelRegistry
model, trainer, config = ModelRegistry.create('coolant_pinn')
trainer.train(resume=True)
"

# 继续训练额外5000轮
python -c "
from pinn_framework.registry import ModelRegistry
model, trainer, config = ModelRegistry.create('coolant_pinn')
trainer.continue_training(additional_epochs=5000)
"

# 推理 (单点预测)
from pinn_framework.models.coolant.infer import predict
T = predict(model, z=2.0, t=30.0, H=4.0, t_max=60.0)
```

## 参考文献

1. Raissi et al., "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations," J. Comp. Physics, 2019.
2. Wang et al., "Understanding and mitigating gradient flow pathologies in physics-informed neural networks," SIAM J. Sci. Comput., 2021.
3. Tancik et al., "Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains," NeurIPS, 2020.
4. Todreas & Kazimi, Nuclear Systems Volume I: Thermal Hydraulic Fundamentals, 3rd ed., CRC Press, 2021.
