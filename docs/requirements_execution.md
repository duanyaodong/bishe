# 《1.docx》要求执行报告

**日期**：2026-12-07  
**对象**：`C:\Users\34849\Desktop\1.docx` 的 8 条要求  
**原则**：能落地的改代码；与当前设计冲突或已删除的量标记“不执行”，并给出替代方案。

---

## 1. 逐条执行状态

| # | 文档要求 | 状态 | 处理说明 |
|---|---|---|---|
| 1 | FEA 训练目标与网格无关性口径对齐 | **已执行** | `u_max_mm` 已是电机座中心位移（与网格无关性 `u_tip` 同一目标）；训练只用 `u`、`mass`、`Cd` |
| 2 | 总样本量 = 可变变量数 × 40；maximin OLHS；分区/收缩边界不变 | **已执行** | 默认样本数由 150 改为 `自由变量数 × 40`（固定 L、D 时 6×40=240）；maximin 选点与分区逻辑沿用原 `domain_zones` |
| 3 | 挑 knee、最小 mass、最小 σ、最小 Cd 共 3–5 点验证 | **部分执行/标记不执行** | 选点脚本已写；**“最小 σ”不执行**（σ_max 已按后续要求从 FEA/训练移除），用“最小 u（刚度最好）”替代；实际 FEA/CFD 尚未跑 |
| 4 | 5 折交叉验证重复 5 次，输出 R²/MAE/MedAPE 分布，替代单次留出 | **已执行** | `train_surrogate.py` 改为 5×5 CV，输出 mean/std/min/max/P10/P90；不再用单次 15% 留出 |
| 5 | 模型诊断：残差分布、正态性、方差齐性；物理变换替代纯 log；CV 校准 nugget | **部分执行** | 残差图、Shapiro 正态性、残差-拟合 Spearman 方差齐性已实现；`u/mass/Cd` 均为正量，log 作为保正变换保留；**nugget CV 未实现**，当前仍固定 1e-8；“应力取绝对值”不执行（σ 已移除） |
| 6 | 优化目标用 LCB：mean − k·std（k=1~2） | **已执行** | `nsga2.py` 增加 `--lcb-k`，默认 1.0；排序和 Pareto 输出均为 LCB |
| 7 | “优化—验证—更新”闭环，1~2 轮 | **部分执行** | 选点、合并、重训、重优化工具链已具备；**完整自动化编排未运行**，本轮只做了代码准备 |
| 8 | 四维指标：IGD、HV、Spacing、最大 spread | **已执行** | `evaluate.py` 增加 `max_spread`；与 HV/IGD/Spacing 一起输出 |

---

## 2. 标记“不执行”的内容

### 2.1 “最小 σ”验证点
- 文档第 3 条要求选“最小 σ”点；
- 但上一轮已明确 **σ_max、ε_max 从 FEA 输出和训练中移除**；
- 当前 Pareto 表里没有 σ，无法选取；
- 替代：选 **最小 u**（刚度最好）作为第 3 个验证点，并在 `validation_report.json` 的 `not_executed` 中记录。

### 2.2 “应力取绝对值”变换
- 文档第 5 条举例“应力取绝对值”；
- 但应力已不在训练目标中，故不执行；
- 当前三个响应 `mass`、`u`、`Cd` 均为正量，log 变换同时起“保正 + 压缩量级”作用，是物理上可解释的变换。

### 2.3 自动闭环
- 第 7 条要求 1~2 轮“优化—验证—更新”；
- 代码组件齐全，但本轮没有实际跑 FEA/CFD 验证与回填，故标为“部分执行”；
- 已给出可执行步骤（见第 5 节），不把未跑的结果写成已完成。

---

## 3. 代码改动

| 文件 | 改动 |
|---|---|
| `sample_from_nl.py` | 默认样本量改为 `可变变量数 × 40`；显式 `--n` 仍可覆盖 |
| `surrogate/train_surrogate.py` | 5 折 × 5 次 CV；输出 R²/MAE/MedAPE 分布；残差诊断图与正态/方差齐性检验；保留 `--log-y auto` |
| `surrogate/kriging.py` | `metrics` 增加 MAE |
| `optimization/nsga2.py` | `--lcb-k`（默认 1.0），目标 = mean − k·std；JSON 记录 `lcb_k` |
| `optimization/evaluate.py` | 增加 `max_spread`；与 HV/IGD/Spacing/边界/可行率一起输出 |
| `optimization/validate_pareto.py` | 新增：选 knee、min mass、min u、min Cd，输出 `validation_points.csv`；记录 min σ 不执行 |
| `docs/surrogate_plan.md`、README | 同步口径 |

---

## 4. 验证结果

### 4.1 5×5 CV（180 样本）

| 响应 | CV R² mean±std | CV MAE | CV MedAPE |
|---|---:|---:|---:|
| Cd | 1.000 ± 0.000 | 0.0 | 0.0005% |
| u_max | 0.817 ± 0.271 | 0.0066 | 13.13% |
| mass | 0.765 ± 0.156 | 13.05 | 1.19% |

结论：CV 比之前的 LOO/单次留出更保守，说明之前的高 Q² 有乐观偏差；u 的方差很大，模型还不够稳。

### 4.2 LCB 冒烟测试（pop=20，gen=5，k=1）

```
Pareto 20 点
mass 283.1 ~ 497.3 g
u    0.00173 ~ 0.2895 mm
Cd   0.1026 ~ 0.1097
可行率 100%
max_spread 1.344
```

### 4.3 FEA 输出检查

新 CSV 表头已无 σ/ε：

```
case,L,D,wheelbase,a_ratio,c_ratio,arm_t,arm_w,
mass_frame_g,mass_total_g,F_net_N,u_max_mm,u_max_global_mm,nodes,elems,ok,error
```

---

## 5. 闭环操作步骤（待执行）

```powershell
# 1) 用新口径重跑 FEA（240 个基础样本）
.venv_fea\Scripts\python.exe fea\run_frames_batch.py --manifest <run>\manifest.json

# 2) 经验 Cd（或 CFD 收敛结果）
.venv\Scripts\python.exe aero\empirical_cd.py --manifest <run>\manifest.json

# 3) 5×5 CV 训练
.venv\Scripts\python.exe surrogate\train_surrogate.py ^
    --manifest <run>\manifest.json --empirical --cd-file <run>\cd_empirical.csv ^
    --out <run>\surrogate --cv-folds 5 --cv-repeats 5

# 4) LCB 优化
.venv\Scripts\python.exe optimization\nsga2.py ^
    --manifest <run>\manifest.json --models <run>\surrogate\models ^
    --out <run>\optimization --lcb-k 1.0 --pop 200 --gen 300

# 5) 选验证点
.venv\Scripts\python.exe optimization\validate_pareto.py ^
    --pareto <run>\optimization\pareto_front.csv

# 6) 验证点建模 + FEA/CFD，合并后重训，再回到第 4 步（1~2 轮）
```

---

## 6. 仍需补的项

1. **240 样本实际重跑**：代码默认值已改，但本轮未跑新样本；
2. **Pareto 高保真验证**：选点脚本已就绪，FEA/CFD 尚未执行；
3. **nugget CV**：当前仍固定 1e-8，未做网格搜索校准；
4. **闭环自动化**：目前是工具链，未封装成一条 `loop.py`；
5. **CFD 标定 Cd**：仍用经验公式，最终需 CFD 校准。

---

**结论**：8 条要求中 5 条已代码落地，3 条部分执行；其中“最小 σ”和“应力取绝对值”与“移除 σ/ε”的既定口径冲突，已明确标记不执行并给出替代。当前 CV 结果说明模型精度被高估，下一步应优先补样本和做 Pareto 验证，而不是继续堆优化轮数。

---

## 7. 240 样本实测更新（2026-12-07）

- 用 maximin 从 180 补 60 点到 240；FEA 成功 239（1 例失败）；
- nugget 用 5 折 CV 网格校准：
  - u：nugget=1e-4，linear，log，CV R²=0.9824±0.0099，MedAPE=8.33%；
  - mass：nugget=1e-3，constant，log，CV R²=0.8683±0.0785，MedAPE=1.48%；
  - Cd：nugget=1e-8，linear，CV R²=1.0；
- 3 目标 LCB NSGA-II（pop=200，gen=300）：
  - 199 个 Pareto 点，可行率 100%；
  - HV=0.960，IGD=0.101，Spacing=0.0258，max_spread=1.358；
  - 边界聚集 86.9%（仍偏高）。
- 3 场景 pilot：
  - 轻量化：169 个可行点，最小 mass=266.3 g；
  - 高刚度：126 个可行点，最小 u=0.00213 mm；
  - 低阻：104 个可行点，最小 Cd=0.09833；
- 结论：u 的精度明显提升；mass 的 Q² 仍 0.868，未到 0.9；边界聚集高，说明当前边界内最优大量贴边。
