# u_avg 特征消融试验报告

**日期**：2026-12-08  
**数据**：clean240，239/240 有效（本次 240 全 ok）  
**模型**：Kriging，log(u)，linear trend，nugget=1e-3，5 折 × 5 次 CV  
**指标**：R²、MedAPE；另看薄臂区（arm_t<5）和高位移区（u>0.05）

## 1. 特征组合

```
compliance = wheelbase³ / (arm_w · arm_t³)
```

| 组 | 特征 |
|---|---|
| A_raw6 | wheelbase、arm_t、arm_w、Ka、Kc、n |
| B_raw+t3+comp | A + arm_t³ + compliance |
| C_no_t+t3+comp | 去掉 arm_t，加 arm_t³ + compliance |
| D_no_t_no_W+t3+comp | 再去掉 wheelbase |
| E_raw+comp | A + compliance |
| F_raw+t3 | A + arm_t³ |
| G_no_t_log | 去掉 arm_t，用 log(arm_t) + log(compliance) |

## 2. 结果

| 组 | 全体 R² | 全体 MedAPE | 薄臂 R² | 薄臂 MedAPE | 高 u R² | 高 u MedAPE |
|---|---:|---:|---:|---:|---:|---:|
| A_raw6 | 0.9751 | 6.88% | 0.9582 | 8.23% | 0.9578 | 6.86% |
| B_raw+t3+comp | 0.9722 | 6.80% | 0.9533 | 8.85% | 0.9528 | 6.99% |
| C_no_t+t3+comp | 0.8636 | 7.06% | 0.7680 | 9.87% | 0.7681 | 8.02% |
| D_no_t_no_W+t3+comp | 异常 | 20.34% | 异常 | 41.83% | 异常 | 30.69% |
| **E_raw+comp** | **0.9751** | **6.48%** | **0.9583** | **7.68%** | **0.9577** | **6.49%** |
| F_raw+t3 | 0.9756 | 7.00% | 0.9592 | 9.21% | 0.9587 | 6.86% |
| G_no_t_log | **0.9827** | 7.15% | **0.9716** | 8.03% | **0.9707** | 6.57% |

> D 组出现异常负数 R²，说明去掉 `wheelbase` 和 `arm_t` 后特征严重不足/病态，不能作为模型。

## 3. 解读

### 3.1 只加 `compliance` 最好（E）

- 全体 MedAPE：6.88% → **6.48%**；
- 薄臂 MedAPE：8.23% → **7.68%**；
- 高 u MedAPE：6.86% → **6.49%**；
- R² 与原始 6 维基本持平。

说明 `compliance` 把 W、w、t 的联合柔度关系编码进去，**在薄臂区有实际收益**，且没有引入太多共线。

### 3.2 同时加 `arm_t³` + `compliance` 反而略差（B）

- 全体 R² 0.9751→0.9722；
- 薄臂 MedAPE 8.23%→8.85%。

原因：`arm_t³` 与 `compliance` 里的 `1/t³` 方向相反，且与原始 `arm_t` 强共线；在 240 样本下增加了模型负担。

### 3.3 去掉原始 `arm_t` 明显变差（C）

- 全体 R² 0.9751→0.8636；
- 薄臂 R² 0.9582→0.7680。

说明真实 FEA 不是纯悬臂：中心盘、电机座、臂根过渡、剪切变形都需要原始 `arm_t` 的线性/局部信息。**不能只留 `arm_t³`。**

### 3.4 去掉 `wheelbase` 更差（D）

直接病态，说明 `wheelbase` 不能删；`compliance` 不能替代所有几何效应。

### 3.5 log 特征（G）R² 最高，但 MedAPE 不是最好

- 全体 R² 0.9827，薄臂 0.9716，都是最高；
- 但全体 MedAPE 7.15%，比 E 的 6.48% 差；
- 说明 log 特征更擅长解释大范围方差，但对小 u 的相对误差不一定更好。

## 4. 推荐

### 主推荐：E 组

```
wheelbase, arm_t, arm_w, Ka, Kc, n, compliance
```

即：

**保留原始 6 维，只加 `wheelbase³/(arm_w·arm_t³)` 这一个派生特征。**

理由：

- MedAPE 和薄臂区都最好；
- 只多 1 维，共线性可控；
- 工程解释清楚：compliance 是悬臂柔度主项。

### 备选：G 组

如果论文更看重 R² / 大范围解释能力，可用：

```
wheelbase, arm_w, Ka, Kc, n, log(arm_t), log(compliance)
```

但 MedAPE 不如 E，且要让优化器同步算 log 特征。

### 不建议

- 同时加 `arm_t³` + `compliance`（B）；
- 去掉原始 `arm_t`（C）；
- 去掉 `wheelbase`（D）。

## 5. 注意

1. 这是**同一数据集上的 CV 消融**，不是独立验证；最终还要用新点验证薄臂区；
2. E 组只是把薄臂 MedAPE 从 8.2% 降到 7.7%，**没有质变**；要显著改善仍需定点补 `arm_t 3–5` 样本；
3. 加特征后，`nsga2.py`/`evaluate.py`/`infill.py` 必须用同一个特征构造器，否则训练/预测特征对不上；
4. `compliance` 的数量级很大，必须用物理边界归一化，不能直接塞进 Kriging。

## 6. 产物

脚本：`surrogate/feature_ablation.py`  
结果：`out/_feature_ablation.json`
