# LoopCoolantPINN — 全回路一维热工水力对流传热PINN

## 物理域与PDE

### PDE方程

$$\rho c_p \frac{\partial T}{\partial t} + \frac{\dot{m} c_p}{A} \frac{\partial T}{\partial s} = Q(s, T)$$

其中：
- $T(s,t)$：冷却剂温度（待求解），沿弧长 $s$ 分布
- $s$：一回路弧长坐标，$s \in [0, L_{\text{total}}]$，$L_{\text{total}} = 37\text{ m}$
- $\rho$：冷却剂密度 (740 kg/m³)
- $c_p$：冷却剂比热容 (5400 J/(kg·K))
- $\dot{m}$：冷却剂质量流量 (18000 kg/s)
- $A$：流通截面面积 (0.8 m²)
- $Q(s, T)$：分段热源项，根据回路位置不同而变化

### 分段热源模型

$$Q(s, T) = \begin{cases}
U_{\text{core}} \cdot (T_f - T) & \text{堆芯段 } s \in [0, 4) \\
0 & \text{热段/过渡段/冷段} \\
-U_{\text{sg}} \cdot (T - T_{\text{sg,ref}}) & \text{SG一次侧 } s \in [10, 20) \\
0 & \text{主泵段/堆芯入口段}
\end{cases}$$

| 段号 | 名称 | 弧长范围 | 热源类型 | 传热系数 |
|------|------|---------|---------|---------|
| 0 | 堆芯 (Core) | 0–4 m | 加热：$U_{\text{core}}(T_f - T)$ | $U_{\text{core}} = 50000$ W/(m·K) |
| 1 | 热段 (Hot Leg) | 4–10 m | 绝热 | $Q = 0$ |
| 2 | SG一次侧 (SG Primary) | 10–20 m | 冷却：$-U_{\text{sg}}(T - T_{\text{sg,ref}})$ | $U_{\text{sg}} = 50000$ W/(m·K) |
| 3 | 过渡段 (Crossover) | 20–25 m | 绝热 | $Q = 0$ |
| 4 | 主泵 (Pump) | 25–27 m | 绝热 | $Q = 0$ |
| 5 | 冷段 (Cold Leg) | 27–33 m | 绝热 | $Q = 0$ |
| 6 | 堆芯入口 (Core Inlet) | 33–37 m | 绝热 | $Q = 0$ |

### 在核电站中的位置

```
一回路完整环路 (37m)
┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  堆芯 (0-4m)          热段 (4-10m)      SG一次侧 (10-20m)   │
│  ┌──────────┐        ┌──────────┐      ┌──────────────┐    │
│  │ 燃料~900K│  →     │ 绝热输送  │  →   │ ← 向二次侧传热  │    │
│  │ ↓ 加热   │        │ T≈591K   │      │ T: 591→563K   │    │
│  │ T: 563→  │        │          │      │ T_sg_ref=554K │    │
│  │    591K  │        └──────────┘      └──────────────┘    │
│  └──────────┘                              │                │
│       ↑                                    ▼                │
│  堆芯入口             冷段 (27-33m)      过渡段 (20-25m)     │
│  (33-37m)            ┌──────────┐      ┌──────────┐        │
│  ┌──────────┐        │ 绝热输送  │  ←   │ 绝热管道  │  ←     │
│  │ T≈563K  │  ←     │ T≈563K   │      │          │        │
│  └──────────┘        └──────────┘      └──────────┘        │
│                           ↑                                 │
│                      主泵 (25-27m)                           │
│                      ┌──────────┐                           │
│                      │ 绝热     │                            │
│                      └──────────┘                           │
└─────────────────────────────────────────────────────────────┘
```

**作用**：验证一回路全流程冷却剂温度分布是否符合分段对流传热物理规律。与 CoolantPINN 仅覆盖堆芯段 (0-4m) 不同，LoopCoolantPINN 覆盖整个 37m 一回路，能够检测热段、SG、冷段等全部区域的温度异常。

### 边界条件

- **周期性边界**：$T(0, t) \approx T(L_{\text{total}}, t) \approx T_{\text{in}}$（回路闭合，堆芯入口温度约 563K）
- 周期边界通过损失函数中的惩罚项强制：$\mathcal{L}_{\text{periodic}} = \frac{1}{2}\sum_{s \in \{0, L\}} (T(s) - T_{\text{in}})^2$

## 网络结构

### 整体架构

```
输入: (s/L_total, t/t_max) ∈ [0,1]²  +  section_id ∈ {0,...,6}
       │                                        │
       ▼                                        ▼
Fourier Feature Encoding              Section Embedding
  γ(v) = [cos(2ⁱ·π·v), sin(2ⁱ·π·v)]      Embedding(7, 8)
  i=0..5, L=6                               7类 → 8维
  2输入 → 24维                                │
       │                                      │
       └────────────┬─────────────────────────┘
                    ▼
           拼接: 24 + 8 = 32维
                    │
                    ▼
         Modified MLP (8层 × 128)
  ├─ Input projection: 32 → 128
  ├─ U, V 门控变换: 32 → 128 (各一个)
  ├─ Hidden layers: 8 × (Linear + LayerNorm + Swish)
  ├─ Skip connections: 每2层拼接原始32维输入
  └─ Output: 128 → 1
                    │
                    ▼
         输出: T(s,t) = raw · 10 + 560 [K]
```

### 关键技术细节

| 组件 | 规格 |
|------|------|
| Fourier编码 | L=6频率，$2^0, 2^1, \dots, 2^5 \times \pi$ |
| Section Embedding | Embedding(7, 8)，7个回路段各映射到8维可学习向量 |
| 输入维度 | 24 (Fourier) + 8 (Section) = 32维 |
| 隐藏层 | 8层 × 128神经元 |
| 激活函数 | Swish (SiLU) |
| 归一化 | LayerNorm 每层 |
| 跳连接 | 每2层拼接原始32维输入 |
| 输出缩放 | T_offset=560.0, T_scale=10.0 → 范围约 560–620K |
| 总参数量 | ~159K |

### Modified MLP 门控变换 (Wang et al. 2021)

```python
Ux = U(x)    # 可学习的逐元素变换 (32 → 128)
Vx = V(x)
h = input_layer(x)
h = h * Ux + (1 - h) * Vx   # 门控机制，增强梯度流动
```

### Section Embedding 的作用

7个回路段的物理行为截然不同（堆芯加热、SG冷却、其余绝热）。Section Embedding 为每个段学习一个8维特征向量，使网络感知当前位置所处的物理区域，无需显式编码分段热源函数。这等价于让网络自动学习：

$$Q(s, T) \approx f_{\theta}\big(\text{Fourier}(s,t),\; \text{Embedding}(\text{section})\big)$$

## 训练超参数

| 参数 | 值 | 理由 |
|------|-----|------|
| n_frequencies | 6 | 平衡表达能力与过拟合 |
| hidden_dim | 128 | 足够容量表达7段不同物理域 |
| n_layers | 8 | 深网络 + skip connections 缓解梯度消失 |
| n_sections | 7 | 对应一回路7个物理段 |
| n_epochs | 20000 | 充分收敛 |
| batch_size | 2000 | 每批采样2000个数据点 |
| lr | $10^{-3}$ | AdamW 初始学习率 |
| weight_decay | $10^{-5}$ | 轻微正则化防止过拟合 |
| lambda_pde_init | 0.01 | PDE损失初始权重（从小开始） |
| lambda_pde_final | 1.0 | PDE损失最终权重（线性递增） |
| lambda_periodic | 0.1 | 周期边界条件损失权重 |
| lr_schedule | CosineAnnealing | 平滑衰减至 $\text{lr} \times 0.01$ |

### PDE损失权重调度

$$\lambda_{\text{pde}}(\text{epoch}) = \lambda_{\text{init}} + (\lambda_{\text{final}} - \lambda_{\text{init}}) \cdot \frac{\text{epoch}}{N_{\text{epochs}}}$$

训练初期以数据拟合为主（$\lambda_{\text{pde}}$ 小），逐步增加物理约束权重，避免训练早期因PDE损失过大导致的收敛困难。

## 训练数据

- **来源**: `LoopPDESolver.generate_from_simulator()` — 全回路MOL求解器
- **空间网格**: 120节点沿37m弧长，下采样取60点/快照
- **时间范围**: 0–200s，采样 stride=20，每轮最多100个时间快照
- **扰动画像**: baseline (ρ_ext=0)、正阶跃 (+30pcm)、负阶跃 (-30pcm)
- **PWR模拟器**: 每个画像运行完整的点堆+热工水力仿真
- **总数据量**: 3画像 × ~100快照 × 60节点 ≈ 18,000 训练样本
- **预处理**: 归一化 $s \to s/L_{\text{total}}$，$t \to t/t_{\text{max}}$

### 训练损失函数

$$\mathcal{L} = \underbrace{\frac{1}{N}\sum_{i}(T_{\text{pred},i} - T_{\text{true},i})^2}_{\text{数据损失}} + \lambda_{\text{pde}} \cdot \underbrace{\frac{1}{M}\sum_{j}\big(\rho c_p \frac{\partial T}{\partial t} + \frac{\dot{m}c_p}{A}\frac{\partial T}{\partial s} - Q_j\big)^2}_{\text{PDE残差损失}} + \lambda_{\text{periodic}} \cdot \underbrace{\frac{1}{2}\sum_{s\in\{0,L\}}(T(s) - T_{\text{in}})^2}_{\text{周期边界损失}}$$

其中PDE残差通过 `torch.autograd.grad` 对 $(s,t)$ 求偏导计算。

## 独特检测能力

### 集总残差无法检测的场景

1. **SG一次侧局部传热退化**
   - 攻击者单独篡改SG出口温度传感器（+15K偏移）
   - 保持SG进出口温度不变 → 集总能量平衡满足
   - **LoopCoolantPINN**: 检测到SG段 $s \in [10,20]$ 温度曲线偏离PDE预测

2. **热段温度异常**
   - 攻击者在热段 $(s \in [4,10])$ 插入虚假温度
   - 热段绝热 → $dT/ds \approx 0$，任何空间梯度都是非物理的
   - PINN从温度场中隐含检测异常梯度

3. **回路闭路不一致**
   - 攻击导致堆芯入口 $(s=0)$ 与出口附近 $(s \approx 37)$ 温度不匹配
   - 周期边界被破坏 → 周期损失增大
   - 集总残差只检查能量守恒，不检查回路闭合

4. **多段协同攻击**
   - 同时篡改堆芯出口温度 ($s=4$) 和SG入口温度 ($s=10$)
   - 每段单独看温度值都在正常范围
   - 但两段之间的温差/梯度关系违反PDE

### 检测输出

- **残差名称**: `r_pinn_loop_th`
- **计算方法**: $\max_s |T_{\text{measured}}(s_i) - T_{\text{pred}}(s_i)|$（9个测量点）
- **阈值**: $\varepsilon = 30.0$ K（约 3× RMSE 11.1K）
- **测量点**: 9个位置覆盖全回路（堆芯入口/中间/出口、热段、SG中间/出口、过渡段、冷段、堆芯入口附近）

## 使用方法

```bash
# 训练新模型
cd /mnt/d/workspace/picasso
python -c "
from pinn_framework.registry import ModelRegistry
model, trainer, config = ModelRegistry.create('loop_coolant_pinn')
result = trainer.train()
print(f'Trained {result[\"total_epochs\"]} epochs, best metric={result[\"best_metric\"]:.4f}')
"

# 从中断点恢复
python -c "
from pinn_framework.registry import ModelRegistry
model, trainer, config = ModelRegistry.create('loop_coolant_pinn')
trainer.train(resume=True)
"

# 推理 (单点预测)
from pinn_framework.models.loop_coolant.infer import predict
T = predict(model, s_val=15.0, t_val=100.0, section_id=2,
            L_total=37.0, t_max=200.0)

# 全回路温度剖面
from pinn_framework.models.loop_coolant.infer import predict_loop_profile
T_profile = predict_loop_profile(model, t_val=100.0, L_total=37.0, t_max=200.0)

# 多点异常评分
from pinn_framework.models.loop_coolant.infer import compute_loop_anomaly_scores
scores = compute_loop_anomaly_scores(model, s_meas, t_meas, T_meas,
                                     section_ids, L_total=37.0, t_max=200.0)
```

## 参考文献

1. Raissi et al., "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations," J. Comp. Physics, 2019.
2. Wang et al., "Understanding and mitigating gradient flow pathologies in physics-informed neural networks," SIAM J. Sci. Comput., 2021.
3. Tancik et al., "Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains," NeurIPS, 2020.
4. Todreas & Kazimi, *Nuclear Systems Volume I: Thermal Hydraulic Fundamentals*, 3rd ed., CRC Press, 2021.
