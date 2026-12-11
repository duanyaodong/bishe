# 完整工作流端到端记录（方案 B）

## 1. 用户输入

```
L=300，D=60，采 240 个，建个模型，然后做多目标优化
```

## 2. 采样

- 两层采样：35% 全局 OLHS + 65% 先验；
- 240 个样本：BASE 84 / GOOD 35 / RISK 64 / FILL 57；
- 产物：`out/chat/full_workflow/sample/samples.csv`。

## 3. 建模

- `aircraft.py --from-csv ... --out out/chat/full_workflow/runs`；
- 240/240 合格，生成 480 个 STEP。

## 4. FEA + Cd

- sm=1；
- 成功 238，失败 2；
- Cd：min 0.0978 / median 0.1066 / max 0.1165（经验公式）。

## 5. 训练（新 238 单独）

| 响应 | R² | MedAPE |
|---|---:|---:|
| u_avg_mm | 0.9138 | 6.48% |
| mass | 0.9455 | 1.95% |
| Cd | 0.9999 | 0.006% |

问题：新采样里 `arm_t 4.5–6` 只有 18 条，低于局部模型 20 条阈值，混合 u 模型没有启用。

## 6. 数据累积后重训

把新 240 并入已有 334：**572 条**（2 条失败自动过滤）。

| 响应 | R² | MedAPE |
|---|---:|---:|
| u_avg_mm | 0.9357 | 6.49% |
| mass | 0.9617 | 0.98% |
| Cd | 1.0000 | 0.003% |

- u 局部模型：`arm_t 4.5–6`，n=71，nugget=1e-3；
- 产物：`out/chat/full_workflow/surrogate_full`。

## 7. Pareto

```
NSGA-II pop=150 gen=200 LCB k=1.5
```

knee：

```
wheelbase=198.37
a_ratio=0.35
c_ratio=0.2467
n=1.30
arm_t=3.193
arm_w=15.0

mass=264.6 g
u=0.0392 mm
Cd=0.0990
```

## 8. 新独立点验证

| 点 | arm_t | mass 误差 | u 误差 | σ_max |
|---|---:|---:|---:|---:|
| knee | 3.19 | −5.4% | **−11.1%** | 0.814 MPa |
| min mass | 3.00 | −5.4% | **+3.9%** | 0.951 MPa |
| min u | 18.00 | −2.8% | **−3.6%** | 0.035 MPa |
| min Cd | 3.00 | −1.1% | **−5.8%** | 1.340 MPa |

方案 B 验收：

- u 4/4 ≤15%，最大 11.1%；
- mass 4/4 <10%，最大 5.4%；
- σ_max 远低于 PLA 许用。

## 9. 结论

- 完整链路可运行：采样 → 建模 → FEA → Cd → 训练 → Pareto → 独立验证；
- 新数据单独训练时薄臂局部模型样本不足，验证失败（u 最大 −28%）；
- **数据累积到 572 条后，薄臂局部模型启用，u 最大 11.1%，满足 15% 工程接受度**；
- 这说明工作流里的“新批次并入 registry、重训、再优化”步骤是必要的。

## 10. 产物

```
out/chat/full_workflow/
├─ sample/samples.csv
├─ runs/20261211-194124-01/
├─ registry_full/
├─ surrogate_full/
├─ optimization_full/pareto_front.csv
└─ validation_full/validation_points.csv
out/fullval2/fea_results.csv
```
