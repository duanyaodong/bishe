# 三个优化目标的 Kriging 代理模型

当前模型：`out/corner_stage3/surrogate/models`，训练数据 446 条。

## 1. 概览

| 目标 | 输入特征 | 变换 | 趋势 | R² | CV MedAPE | CV P90 |
|---|---|---|---:|---:|---:|---:|
| `mass_total_g` | wheelbase,a_ratio,c_ratio,n,arm_t,arm_w | log | linear | 0.9305 | 1.47% | 6.35% |
| `u_avg_mm` | wheelbase,arm_t,arm_w,compliance | log | linear | 0.9800 | 5.99% | 14.72% |
| `Cd` | a_ratio,c_ratio,n | log | linear | 1.0000 | 0.0025% | 0.0183% |

所有模型：

```
各向异性 Matérn 5/2
输入归一化 [0,1]
nugget = 0.01
3×3 CV
```

## 2. 说明

### 质量

- 质量由 CAD 体积计算：
  ```
  mass_total_g = (V_body+V_frame)·ρ_PLA·1000 + 4·m_motor
  ```
- 是几何量的确定性函数，所以精度最高；
- 当前 L/D 固定，实际 6 维。

### 位移 u

- u 是机架 FEA 响应，只使用机架变量；
- **不能加入 a/c/n**；
- 已有 holdout 44 点：
  ```
  MedAPE 6.12%，P90 16.72%，max 29.04%
  ```
- 已接受 max≈29%，不再追点精度。

### Cd

- Cd 当前是经验公式，不是 CFD；
- Kriging 只是拟合经验公式，R²≈1 不代表真实气动精度；
- 论文中必须标注 provisional。

## 3. u 训练结果图

5 折 OOF（446 条）：

```
n=446
R²=0.981
MedAPE=6.00%
P90=14.64%
max=78.59%
>15%: 39/446
```

![u training](figures/fig_u_training.png)

图：

- (a) OOF 预测-真实；
- (b) 符号相对误差；
- (c) APE 分布；
- (d) APE 随 arm_t。

说明：

- OOF max 78.6% 是训练集里的极端点；
- 外部 holdout max 是 29.04%；
- 两者不能混用。

## 4. 文件

- 图：`docs/figures/fig_u_training.png`
- 数据：`docs/figures/u_training_oof.csv`
- 指标：`docs/figures/u_training_metrics.json`
- 脚本：`analysis_u_training_fig.py`
