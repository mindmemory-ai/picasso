# SGUtubePINN — SG U型管逆流传热PINN

## 物理域与PDE

### PDE方程

$$\dot{m}_p c_{p,p} \frac{dT_p}{dx} = -U(x) \cdot \pi D_i \cdot \big(T_p(x) - T_s(x)\big)$$

其中：
- $T_p(x)$：一次侧（管内）冷却剂温度，沿管长方向 $x$ 分布
- $T_s(x)$：二次侧（管外）工质温度
- $\dot{m}_p$：单管一次侧质量流量 (1.8 kg/s，总流量 18000 kg/s 分配至约 10000 根等效管)
- $c_{p,p}$：一次侧冷却剂比热容 (5400 J/(kg·K))
- $D_i$：U型管内径 (0.017 m)
- $U(x)$：局部总传热系数，根据二次侧相区变化

### 两区二次侧模型

二次侧沿管长分为两个相区，通过自洽迭代确定沸腾-省煤器转换点 $x_{\text{sat}}$：

$$T_s(x) = \begin{cases}
T_{\text{sat}} & x < x_{\text{sat}} \quad \text{(沸腾区，饱和汽水混合物)} \\
T_{\text{sat}} - \dfrac{x - x_{\text{sat}}}{L_{\text{tube}} - x_{\text{sat}}} \cdot (T_{\text{sat}} - T_{\text{fw}}) & x \geq x_{\text{sat}} \quad \text{(省煤器，过冷水加热)}
\end{cases}$$

$$U(x) = \begin{cases}
U_{\text{boiling}} = 11000\ \text{W/(m²·K)} & x < x_{\text{sat}} \\
U_{\text{single}} = 5000\ \text{W/(m²·K)} & x \geq x_{\text{sat}}
\end{cases}$$

总传热系数 $U$ 由三个串联热阻决定：

$$\frac{1}{U} = \frac{1}{h_p} + \frac{D_i}{2k_w}\ln\frac{D_o}{D_i} + \frac{D_i}{D_o \cdot h_s}$$

| 参数 | 符号 | 值 | 说明 |
|------|------|-----|------|
| 一次侧强制对流 | $h_p$ | 50000 W/(m²·K) | Dittus-Boelter 关联式 |
| 二次侧沸腾 | $h_{s,\text{boil}}$ | 60000 W/(m²·K) | 核态沸腾 |
| 二次侧单相 | $h_{s,\text{single}}$ | 8000 W/(m²·K) | 过冷水对流 |
| 管壁导热 | $k_w$ | 15 W/(m·K) | Inconel-690 |
| 管外径 | $D_o$ | 0.019 m | — |
| 管内径 | $D_i$ | 0.017 m | — |
| 管长 | $L_{\text{tube}}$ | 20 m | 单根U型管展开长度 |

### $x_{\text{sat}}$ 自洽求解

省煤器段需要的换热量由给水加热到饱和温度决定：

$$Q_{\text{econ}} = \dot{m}_{\text{fw}} \cdot c_{p,\text{fw}} \cdot (T_{\text{sat}} - T_{\text{fw}})$$

其中 $\dot{m}_{\text{fw}} = \dot{m}_{\text{steam}} / N_{\text{tubes}}$，$T_{\text{fw}} = 500$ K。

迭代过程：初始猜测 $x_{\text{sat}} = 0.85 L_{\text{tube}}$，求解 $T_p(x)$ 后校验省煤器段实际传热量，根据偏差调整 $x_{\text{sat}}$，直至相对误差 $< 1\%$。

### 在核电站中的位置

```
蒸汽发生器 (SG)
┌─────────────────────────────────────────────┐
│                                             │
│   一次侧 (管内)                              │
│   x=0 (热段入口)  ────────────────→  x=L (冷段出口)  │
│   T_p ≈ 591K                       T_p ≈ 563K      │
│   ════════════════════════════════→               │
│        ↑ 传热 U(x)·π·D_i·(T_p - T_s) ↓             │
│   ─────────────────────────────────→               │
│   二次侧 (管外, 壳侧)                            │
│   ← 逆流方向                                    │
│   沸腾区 (x < x_sat)    │  省煤器 (x ≥ x_sat)     │
│   T_s = T_sat ≈ 554K   │  T_s: 554→500K         │
│   给水入口 ←─────────────────────────── 蒸汽出口  │
│                                             │
└─────────────────────────────────────────────┘
         │                              │
         ▼                              ▼
    从热段来                        到冷段去
   (反应堆出口)                    (反应堆入口)
```

**作用**：检测SG U型管内局部传热异常。真实的PWR蒸汽发生器有约5000-10000根U型管并行运行。本模型将全部管束等效为单根代表性U型管（平均流量），捕获逆流传热的本质物理特性。

### 边界条件

- **一次侧入口 (x=0)**：$T_p(0) = T_{\text{hot leg}} \approx 591$ K（热段温度）
- **一次侧出口 (x=L)**：$T_p(L) = T_{\text{cold leg}} \approx 563$ K（冷段温度）
- **二次侧沸腾区**：$T_s(x) = T_{\text{sat}} \approx 554$ K（对应 $P_{\text{sg}} \approx 6.5$ MPa）
- **二次侧省煤器出口 (x=L)**：$T_s(L) = T_{\text{fw}} \approx 500$ K（给水温度）

### 稳态温度剖面 (标称工况)

| 位置 | $x$ [m] | $T_p$ [K] | $T_s$ [K] | $\Delta T$ [K] |
|------|---------|-----------|-----------|----------------|
| 入口 (热段) | 0 | ~591 | 554 (沸腾) | ~37 |
| 1/4管长 | 5 | ~584 | 554 (沸腾) | ~30 |
| 中点 | 10 | ~576 | 554 (沸腾) | ~22 |
| 3/4管长 | 15 | ~569 | 554 (沸腾) | ~15 |
| 出口 (冷段) | 20 | ~563 | 500 (给水) | ~63 |

## 网络结构

### 整体架构

```
输入: (x/L_tube, t/t_max) ∈ [0,1]²
       │
       ▼
Fourier Feature Encoding
  γ(v) = [cos(2ⁱ·π·v), sin(2ⁱ·π·v)], i=0..5
  L=6, 2输入 → 24维
       │
       ▼
Modified MLP (8层 × 128)
  ├─ Input projection: 24 → 128
  ├─ U, V 门控变换: 24 → 128 (各一个)
  ├─ Hidden layers: 8 × (Linear + LayerNorm + Swish)
  ├─ Skip connections: 每2层拼接原始24维输入
  └─ Shared trunk → Dual output heads
       │
       ├──────────────────┐
       ▼                  ▼
  T_p Head            T_s Head
  128 → 1             128 → 1
       │                  │
       ▼                  ▼
T_p = raw_p · 20 + 560  T_s = raw_s · 20 + 520
     [K]                      [K]
```

### 关键技术细节

| 组件 | 规格 |
|------|------|
| Fourier编码 | L=6 频率，$2^0, 2^1, \dots, 2^5 \times \pi$ |
| 隐藏层 | 8层 × 128神经元 |
| 激活函数 | Swish (SiLU) |
| 归一化 | LayerNorm 每层 |
| 跳连接 | 每2层拼接原始24维输入 |
| 输出头 | 双头解耦：T_p 和 T_s 各自独立的 Linear(128,1) |
| T_p 缩放 | offset=560.0, scale=20.0 → 范围约 560–600K |
| T_s 缩放 | offset=520.0, scale=20.0 → 范围约 500–560K |
| 总参数量 | ~153K |

### 双输出头设计

与 CoolantPINN 和 LoopCoolantPINN 的单输出不同，SGUtubePINN 同时输出一次侧和二次侧温度：

```python
# 共享躯干提取特征 → 各自独立预测
T_p = output_Tp(shared_features) * T_p_scale + T_p_offset
T_s = output_Ts(shared_features) * T_s_scale + T_s_offset
```

这种设计强制两个输出共享傅里叶特征和空间表示，确保 $T_p(x)$ 和 $T_s(x)$ 在物理上自洽（管内外温度通过传热耦合）。

## 训练超参数

| 参数 | 值 | 理由 |
|------|-----|------|
| n_frequencies | 6 | 平衡表达能力与过拟合 |
| hidden_dim | 128 | 足够容量表达双温度场 |
| n_layers | 8 | 深网络 + skip connections |
| n_epochs | 15000 | 充分收敛 |
| batch_size | 1000 | 每批从~18000样本中采样 |
| lr | $10^{-3}$ | AdamW 初始学习率 |
| weight_decay | $10^{-5}$ | 轻微正则化 |
| lambda_bc | 5.0 | 边界条件损失权重（强制端点温度） |
| lr_schedule | CosineAnnealing | 平滑衰减至 $\text{lr} \times 0.01$ |
| t_span | [0, 60] s | PWR模拟器时间跨度 |

### 训练策略：纯监督学习

本模型采用**纯监督学习**策略，未使用PDE残差损失。原因：PDE残差

$$\mathcal{L}_{\text{PDE}} = \left(\dot{m}_p c_{p,p} \frac{dT_p}{dx} + U \pi D_i (T_p - T_s)\right)^2$$

存在一个"平凡解"作弊路径：$T_p \approx T_s \approx \text{const}$ 使两项同时趋于零，模型无需学习真实的 ~28K 温度梯度即可最小化 PDE 损失。

**解决方案**：训练数据由 `SGUtubeSolver` 生成，求解器已严格满足PDE物理约束。直接用这些物理一致的数据进行监督学习，模型隐式学习物理规律，无需显式PDE损失。

## 训练数据

- **来源**: `SGUtubeSolver.generate_from_simulator()` — 自洽MOL求解器
- **空间网格**: 60节点沿20m管长
- **时间范围**: 0–60s，采样 stride=2 → ~30个时间快照/画像
- **扰动画像**: 5种反应性扰动
  - baseline ($\rho_{\text{ext}} = 0$)
  - 正阶跃 (+30 pcm, $t \in [20,80]$)
  - 缓慢上升 (线性增长至 +30 pcm)
  - 缓慢下降 (线性衰减至 -30 pcm)
  - 负阶跃 (-15 pcm, $t \in [25,55]$)
- **PWR模拟器**: 每种画像运行完整的15状态ODE仿真
- **总数据量**: 5画像 × 30快照 × 60节点 ≈ 18,300 训练样本
- **预处理**: 归一化 $x \to x/L_{\text{tube}}$，$t \to t/t_{\text{max}}$

### 训练损失函数

$$\mathcal{L} = \underbrace{\frac{1}{N}\sum_i \Big[(T_{p,\text{pred},i} - T_{p,\text{true},i})^2 + (T_{s,\text{pred},i} - T_{s,\text{true},i})^2\Big]}_{\text{数据损失}} + \lambda_{\text{bc}} \cdot \mathcal{L}_{\text{bc}}$$

其中边界与物理约束项 $\mathcal{L}_{\text{bc}}$ 包含：

$$\begin{aligned}
\mathcal{L}_{\text{bc}} = &\underbrace{(T_p(0) - T_{\text{hot}})^2 + (T_p(L) - T_{\text{cold}})^2}_{\text{端点强制}} \\
+ &\underbrace{\frac{1}{|M_{\text{boil}}|}\sum_{x \in M_{\text{boil}}} (T_s(x) - T_{\text{sat}})^2}_{\text{沸腾区} T_s \text{一致性}} \\
+ &\underbrace{\frac{1}{|M_{\text{econ}}|}\sum_{x \in M_{\text{econ}}} \big(T_s(x) - T_{s,\text{econ,target}}(x)\big)^2}_{\text{省煤器} T_s \text{线性上升}} \\
+ &\underbrace{\frac{1}{N}\sum_i \max(0, T_s(x_i) - T_p(x_i))^2}_{\text{物理约束: } T_p > T_s \text{ 处处成立}}
\end{aligned}$$

### 训练结果

| 指标 | 值 |
|------|-----|
| 最终 RMSE | 0.17 K |
| $T_p(0)$ 预测 | 591.0 K (目标 591K) |
| $T_p(L)$ 预测 | 563.0 K (目标 563K) |
| $\Delta T_p$ | 28.0 K (目标~28K) |
| $T_s$ 沸腾区 | 554.0 K (目标 554K) |
| $T_s$ 出口 | 500.0 K (目标 500K) |

## 独特检测能力

### 集总残差无法检测的场景

当前集总残差 `r_U_sg` 通过总传热系数 $U_{\text{sg}}$ 的能量平衡检测整体SG异常。它完全无法检测以下局部问题：

1. **局部管壁积垢 (核心场景)**
   - 单根或局部U型管结垢 → $U(x)$ 在特定 $x$ 处降低 50%
   - SG 总体换热量变化微小（其余管束补偿）
   - **集总 r_U_sg**: 无法检测（总能量平衡基本不变）
   - **SGUtubePINN**: 检测到局部 $T_p(x)$ 偏离正常曲线 → 报警

2. **二次侧流场分布不均**
   - 局部二次侧流量过低 → 局部 $h_s$ 下降 → 局部 $U(x)$ 降低
   - 管束不同区域的 $T_p(x)$ 剖面出现差异化
   - 单根代表性管的 $T_p$ 剖面出现非预期平坦/陡峭段

3. **局部蒸干 (Dry-out)**
   - 二次侧水位下降，上部管束裸露于蒸汽中
   - $T_s$ 偏离 $T_{\text{sat}}$ → $T_p$ 异常过热
   - 裸露段 $U$ 急剧下降（蒸汽传热远差于沸腾水）

4. **SGTR前兆 (蒸汽发生器传热管破裂)**
   - 一次侧向二次侧泄漏 → 局部流量/压力/温度异常
   - 破裂管的一次侧流量突然增大 → $dT_p/dx$ 异常平坦
   - **早期检测**可防止小漏扩大为严重事故

### 检测输出

- **残差名称**: `r_pinn_sg_utube`
- **计算方法**: $\max_{x \in \{0, L/4, L/2, 3L/4, L\}} |T_{p,\text{pred}}(x) - T_{p,\text{solver}}(x)|$
- **参考基准**: `SGUtubeSolver.solve_steady()` 根据当前工况 (T_hot_leg, T_sat, mdot_steam) 求解的理论温度剖面
- **阈值**: $\varepsilon = 15.0$ K

### 与 SGUtubeSolver 的关系

```
PWRSolver (15 ODE 状态)
     │
     ├──→ SGUtubeSolver.solve_steady()  → 理论 T_p(x) 参考值
     │         (自洽 x_sat + 两区 U 模型)
     │
     └──→ SGUtubePINN (神经推理)        → 预测 T_p(x), T_s(x)
              (Fourier + MLP, ~0.17K RMSE)
              
     残差 = max|T_p_PINN(x) - T_p_solver(x)|
```

PINN 的优势：单次推理 < 1ms（vs. 求解器迭代 ~1ms），且能内插到求解器网格之外的任意 $x$ 位置。

## 使用方法

```bash
# 训练新模型
cd /mnt/d/workspace/picasso
python scripts/train_sg_utube.py

# 或用注册接口
python -c "
from pinn_framework.registry import ModelRegistry
model, trainer, config = ModelRegistry.create('sg_utube_pinn')
result = trainer.train()
print(f'Trained {result[\"total_epochs\"]} epochs, best RMSE={result[\"best_metric\"]:.4f} K')
"

# 推理 — U型管温度剖面
from pinn_framework.models.sg_utube.infer import predict_utube_profile
import torch

# 需先加载模型权重
ckpt = torch.load('src/pinn_framework/models/sg_utube/checkpoints/best_model.pth',
                   map_location='cpu')
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

x, T_p, T_s = predict_utube_profile(model, L_tube=20.0, t_sim=30.0,
                                     t_max=60.0, n_points=100)
# x:  shape (100,)  空间坐标 [m]
# T_p: shape (100,)  一次侧温度 [K]
# T_s: shape (100,)  二次侧温度 [K]

# 单点预测
from pinn_framework.models.sg_utube.infer import predict
T_p, T_s = predict(model, x_norm=0.5, t_norm=0.5)

# 多点异常评分
from pinn_framework.models.sg_utube.infer import compute_utube_anomaly_scores
deviations = compute_utube_anomaly_scores(
    model, T_meas, x_positions, t_sim=30.0,
    L_tube=20.0, t_max=60.0)
```

## 参考文献

1. Raissi et al., "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations," J. Comp. Physics, 2019.
2. Wang et al., "Understanding and mitigating gradient flow pathologies in physics-informed neural networks," SIAM J. Sci. Comput., 2021.
3. Tancik et al., "Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains," NeurIPS, 2020.
4. Todreas & Kazimi, *Nuclear Systems Volume I: Thermal Hydraulic Fundamentals*, 3rd ed., CRC Press, 2021.
5. Collier & Thome, *Convective Boiling and Condensation*, 3rd ed., Oxford University Press, 1994.
6. Chen, "Correlation for Boiling Heat Transfer to Saturated Fluids in Convective Flow," *I&EC Process Design and Development*, 1966.
