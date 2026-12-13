# 审查问题修复报告（2026-12-13）

> 对象：`D:\vscodeProject\crm`，分支 `fix/review-p0-p3`（基于 `main` 的 `fdc36fa`）。
> 范围：上一轮代码级审查列出的 P0/P1/P2/P3 共 17 项，逐条修复并附证据。
> 本文所有数字都能由第 5 节的命令复现；未改动任何历史产物（`out/*` 只新增文件）。

---

## 0. 结论摘要

| 维度 | 修复前 | 修复后 |
|---|---|---|
| u 目标口径 | `u_avg_mm`（混入 4.22× 载荷变化） | `u_over_F = u/F_net`（柔度，mm/N）；u 仍并列训练只为报告 |
| 同折 CV（5 折×3 重复） | MedAPE 5.72% / P90 14.73% / max 80.4% | MedAPE **3.83%** / P90 **10.34%** / max **31.9%** |
| 独立 holdout（45 点） | MedAPE 6.74% / P90 20.1% / max 41.6% | MedAPE **5.20%** / P90 **10.8%** / max **29.6%** |
| 跨 run HV | 0.9258 ± 0.0480（自身归一化，不可比） | **0.6431 ± 0.0205**（固定参考，同口径可比；离散度降 2.3×） |
| 12 点尾测 | 2.34 / 6.78 / 7.78（含 1 个训练点） | 修正集 11 点：**2.05 / 6.86 / 7.78** |
| 可行率 | 过滤后统计，恒 100% | 第 1 层非支配解分母 + 种群可行数，两者都报 |
| LCB | 1.5σ 直接加在未校准 σ 上 | σ 按 CV 残差校准（k=3.20 / 2.09 / 1.43 / 1.39），且只作用于 u |
| 网格噪声 | nugget=0.01 与 KREFINE 重试互相矛盾 | 同网格重复 p90=0；跨网格差 median 7.9%、max 66% → nugget 归位为数值抖动（1e-3） |

一句话：**P0 五项全部修掉且用数据验证；P1 五项全部修掉；P2 三项中两项修掉、一项（固定单元尺寸重跑）需要重算 FEA 才能闭合；P3 三项修掉。**

---

## 1. 修复清单

### P0（会污染结论）

| ID | 问题 | 修复 | 证据 |
|---|---|---|---|
| P0-1 | u 目标漏掉载荷 `F_net`（223.9–637.0 g → 4.22×） | 新增 `surrogate/physics.py` 作为唯一权威：`F_net = k·m·g/4 − m_motor·g`，与 `fea/batch_solve.py` 逐位一致（max\|ΔF\|=5e-5 N）；新增目标 `u_over_F`，训练/优化/评估全链路可选 | 同折对照（§2.1）：MedAPE 5.72→3.83%，P90 14.73→10.34%，max 80.4→31.9% |
| P0-2 | `validate()` 按行 `zip` 配对，且拿 LCB 值对 FEA 真值 | 抽出 `workflow.engine.join_validation()`：按 8 维设计键连接、报告未匹配项；点误差只用 μ，LCB 覆盖率单列；`validate_pareto.py --models` 按设计重算 μ/σ/LCB | `tools/test_fixes.py::test_engine_join`（乱序+缺失+LCB 三组断言全过）；`validation_points.csv` 新增 `*_mu/_sd/_lcb` 列 |
| P0-3 | HV 用本 run 自己的 ideal/nadir | `evaluate.py` 新增 `--hv-ref-json / --hv-ref-from / --hv-ref-out`；固定参考下跨 run 可比，`metrics.json` 记录 `hv_kind` 与归一化用的 ideal/nadir | §2.2：0.9258±0.0480 → 0.6431±0.0205，且 run2/run3 排序翻转 |
| P0-4 | "可行率 100%"是先过滤再统计 | `nsga2.feasibility_stats()`：先记 `front0` 总数与不可行数再过滤；同时报末代种群可行数 | `test_fixes.py::test_feasibility_rate`（4 个解 2 可行 → 50%；全不可行 → 0%）；`pareto_front.json.feasibility` |
| P0-5 | `u_avg_mm` 缺失静默回退 `u_max_mm`（差约 10×） | `_u_from_row(strict=True)`：缺失即丢弃并计数；`--allow-u-max-fallback` 才回退且打标记 | `tools/test_fixes.py::test_u_fallback`；训练日志打印丢弃数 |

### P1（采样/实验设计）

| ID | 问题 | 修复 | 证据 |
|---|---|---|---|
| P1-6 | 随机 K 折只度量插值能力 | 训练同时算 `random` 与 `blocked` 两套 CV；`blocked` 按 `arm_t+wheelbase` 归一化秩连续切块，默认作主指标（判 PASS/FAIL 用 blocked） | 报告中两者并列；`--primary-cv blocked` 为默认 |
| P1-7 | 循环内 `qmc.random(1)` 的单点 LHS == 均匀随机 | 新增 `sampling/lhs.py`（jittered 批量 LHS）；`supplement.py`、`joint_corner.py`、`make_holdout.py` 全部改为整批候选 + 约束拒绝 | `test_lhs`：每维每层恰好一个点；对照断言单点 LHS 与均匀随机不可区分 |
| P1-8 | 角点盒按单次 OOF 最大残差挑，且搜索含 u 模型外的 `c_ratio/n` | `joint_corner.py` 重写：只按 `arm_t×wheelbase` 分箱；多次 OOF 取中位数；评分 `median − MAD/√n`；`min-cell` 8；要求"至少一半重复落在最差 25%" | `out/_jc_test/joint_boxes.json`（含 `per_repeat` 与 `worst_quartile_frac`） |
| P1-9 | 12 点尾测有 1 点在训练集内 | 新增 `tools/tail_test_audit.py`：按设计键审计 + 最近邻距离 + `--fix` 生成修正集（带 sha256） | 12 点中 idx=2 完全重叠（正是审查指出的 case 2）；修正集 11 点 |
| P1-10 | 两条训练管线口径不同（`trend auto+expanded` vs `linear+certified`） | 新增 `config/train.json` 作为唯一口径；`engine.py` 与 `corner_stage.py` 都从它读参数 | 两处代码不再各自硬编码 |

### P2（建模/FEA 近似）

| ID | 问题 | 修复 | 证据 |
|---|---|---|---|
| P2-11 | 等效悬臂用 `wb/2−D/2(=30)`，实际固支在 `fix_r=50` | `physics.leff_mm()` 统一 `wb/2−50`；`features.py`/`frame_geometry` 侧不再各自硬编码；`log_C_bend/log_C_shear/log_C_beam` 改为真实柔度（mm/N） | 形状因子 `C/C_beam`：median 0.507，5–95% 0.316–0.602，log σ=0.214 —— 与审查的"0.22–0.71、中位 0.51"一致 |
| P2-12 | `arm_t` 上限 15（知识库）vs 18（认证域），数据到 17.99 | `doe.py` 两处 + `geom_guard.BOUNDS_DOC` + 文档/提示词统一为 18 | 三处 `arm_t` 均为 (3,18)；`certified(4,18) ⊆ expanded(3,18)` |
| P2-13 | 网格 nodes 6021–25320（4×）+ 失败重试 KREFINE，与 nugget=0.01 的"噪声模型"矛盾 | ① 重试去掉 `--krefine-local`（不再偷偷改离散化）；② 新增 `fea/mesh_audit.py` 量化：同网格重复 p90=**0**（确定性），跨网格 median 7.9%/p90 22.5%/max **66%**，511 个设计被用不同网格重算过；③ `config/train.json` 的 nugget 改 1e-3 并写明"数值抖动、非实验噪声"；④ `--nugget-mode noise` 可按审计出的相对噪声设 `nugget=noise²` | `out/mesh_audit.json` |
| — | 网格固定单元尺寸重跑 446 例 | **未做**：需要重跑 FEA（数小时 ANSYS）。机制已就位（`--elem-size`），见 §3 | — |

### P3（指标/报数）

| ID | 问题 | 修复 | 证据 |
|---|---|---|---|
| P3-14 | mass/Cd 可精确算却套代理 + LCB（mass 偏 −2.4%，大于模型误差） | `optimization/objectives.py`：Cd 默认走解析公式（与 `aero/empirical_cd.py` 同一 Hoerner+ITTC）；LCB 只作用于 `--lcb-targets`（默认 u/u_over_F），确定性目标不加罚项 | mass 的 σ 实测 22.5 g（5.7%），×1.5 恰好 ≈ 审查说的 −8%→LCB 压低量；去掉后 knee 的质量项不再被系统性压低 |
| P3-15 | 1.5σ 加在未校准 sd 上 | `train_surrogate` 输出 `sigma_scale.json`：`k = std((y−ŷ)/σ)`、`q90(|z|)`；优化/择点都按 k 放大 | 实测 k=3.20(u)、2.09(C)、1.43(mass)、1.39(Cd)；q90(|z|)=4.45 vs 理论 1.645 → 原先明显偏乐观 |
| P3-16 | u 跨 363×，线性 min-max 让 u 轴退化、knee 被拉向极值 | `objectives.log_mask_for/normalize`：跨度 >20× 的轴自动取对数；knee 与 HV 归一化共用 | §2.4：同一前沿，线性 knee 选中 u=7.5e-3（刚性极端），对数 knee 选中 u=2.3e-3（平衡点） |

---

## 2. 对照实验

### 2.1 目标：u vs C=u/F_net（同折、同配置）

446 条 frame-only 数据，5 折 × 3 重复随机 CV + 3 折分块 CV，Kriging(Matérn5/2, linear trend, log_y, nugget=1e-3)。

| 目标 | 随机 CV Med | P90 | max | 分块 CV Med | 分块 max | holdout Med | holdout P90 | holdout max |
|---|---|---|---|---|---|---|---|---|
| u (旧) | 5.72% | 14.73% | 80.4% | 5.73% | 70.1% | 6.74% | 20.1% | 41.6% |
| C = u/F (新) | **3.83%** | **10.34%** | **31.9%** | **4.53%** | **42.4%** | **5.20%** | **10.8%** | **29.6%** |

- 用 C 预测再乘 `F_net` 还原 u：holdout Med 5.20% / P90 10.8% / max 29.6%，与直接报 C 完全相同（因为乘的是同一批 F）。
- **坑（2026-12-13 补测）**：`arm_t` 分段局部模型只在 `u_avg_mm` 上验证过。把同一套局部模型套到 `u_over_F` 上，holdout 反而变差（Med 4.83%→7.31%，P90 11.13%→30.97%）——局部段内样本少、nugget 小，过拟合。已把 `--local-u-targets` 默认设为 `u_avg_mm`，C 只走全局模型。
- holdout 45 点里有 9 点 `arm_t < 4`（认证域外、训练时被 `--min-arm-t 4` 过滤掉），它们 u 达 0.68–1.61 mm，主导了绝对误差；按 in-domain 41 点看：u 模型 MAE 0.00526 mm vs C 模型 0.00456 mm（全 45 点为 0.0214 vs 0.0113 mm）。
- 方向与审查一致（审查用 3 折×3 重复 + nugget 0.01 得 6.1→3.6 / 78→27；本次口径不同，绝对值略异）。
- `ρ(残差, F_net)`: u −0.032、C −0.015 —— 在 frame-only 特征下模型已能通过几何间接吸收载荷，残差与载荷的相关性不再是主要证据；真正的证据是上表误差全面下降。

### 2.1b holdout 口径必须对齐（29.04% 与 31.38% 不是同一套数据）

交接文档里的 max=29.04% 是 **certified holdout（44 点，arm_t 4.00–18.00）**；而 45 点的
`holdout_final2` 里含 9 个 `arm_t<4` 的点（认证域外，训练时被 `--min-arm-t 4` 过滤），
连**冻结模型**在这套数据上也是 40.04% max。两者不可直接比较。

| holdout | 模型 | MedAPE | P90 | max |
|---|---|---|---|---|
| certified 44 | frozen（交接文档那版） | 6.12% | 16.72% | **29.03%** |
| certified 44 | 本次 u 模型 | 6.35% | 16.64% | 29.04% |
| certified 44 | **本次 C=u/F 模型** | **3.11%** | **8.97%** | **15.19%** |
| final2 45 | frozen | 7.06% | 20.05% | 40.04% |
| final2 45 | 本次 u 模型 | 6.73% | 20.45% | 40.02% |
| final2 45 | 本次 C 模型 | 5.99% | 10.61% | 31.38% |

结论：① 换目标在**同一套 certified holdout** 上把 max 从 29.0% 压到 15.2%（Med 6.12→3.11）；
② u 模型本身没有退化（29.03→29.04，差异来自 nugget 0.01→1e-3 与 bounds）；
③ final2 的 31.38% 来自一个认证域内的"薄臂+宽臂+短轴距"角点（arm_t=4.81、arm_w=25.3、
wb=214.7，真值 u=0.0149 mm），不是域外点造成的；这提示薄臂端仍需角点补数据。
④ 论文报数时必须写明用的是哪套 holdout、点数、arm_t 范围。

### 2.2 HV 归一化（5 次历史 run，mass/u/Cd 三目标）

| run | 原 eval.json（自身归一化） | 统一参考（本文口径） |
|---|---|---|
| run_0 | 0.8410 | 0.6114 |
| run_1 | 0.9602 | 0.6547 |
| run_2 | 0.9038 | 0.6545 |
| run_3 | 0.9600 | 0.6276 |
| run_4 | 0.9641 | 0.6675 |
| 均值±σ | **0.9258 ± 0.0480** | **0.6431 ± 0.0205** |

- 原口径复现出与审查完全相同的 0.9258±0.0480，确认归因正确。
- 统一参考后 run_2/run_3 的排序翻转（原 3>2，新 2>3）。
- 绝对值取决于参考约定（参考点取 1.1·nadir、u 轴取对数、nadir 取并集非支配极值）。**论文里必须写清约定**，不能只报一个 HV 数；上一轮审查得到的 0.8620 是另一种参考点约定下的同结论（离散度大幅收窄、排序改变）。

### 2.3 尾测重叠

```
[audit] 12 点，完全重叠 1（idx=2: wb=300, arm_t=5, arm_w=17），近似重复 0
原 12 点：MedAPE 2.337% / P90 6.777% / max 7.781%   ← 与交接文档 2.34/6.78/7.78 逐位一致
修正 11 点：MedAPE 2.051% / P90 6.857% / max 7.781%
```
结论：重叠点误差略高（0.34pt 拉到 2.34），剔除后尾测指标**没有**变差；后续引用必须用 `independent/` 下带 sha256 的 11 点版本。

### 2.4 knee 空间（同一 150 点前沿）

| 归一化 | knee 的 mass | u_over_F | Cd |
|---|---|---|---|
| 线性 min-max | 309.6 g | 7.49e-3 | 0.0975 |
| 对数（跨度>20×） | 359.2 g | 2.31e-3 | 0.0988 |

线性口径把 knee 推向"最硬最轻"的角点，正是审查说的"u 轴退化、knee 被拉向极值"。

### 2.5 σ 校准

| 响应 | k=std((y−ŷ)/σ) | q90(\|z\|) | 结论 |
|---|---|---|---|
| u_avg_mm | 3.20 | 4.45 | 原始 σ 偏小 3.2×，1.5σ 实际只有 0.47 个真实 σ |
| u_over_F | 2.09 | 3.48 | 同上 |
| mass_total_g | 1.43 | 2.45 | 尾部偏薄 |
| Cd | 1.39 | 2.33 | 解析后本来就不需要 LCB |

### 2.6 网格/重复性（`out/mesh_audit.json`）

| 对照 | 对数 | 相对差 median | p90 | max |
|---|---|---|---|---|
| 同设计 + 同网格（nodes 差 <2%） | 17604 | 0.0000 | 0.0000 | 0.0000 |
| 同设计 + 不同网格 | 6629 | 7.85% | 22.5% | 66.0% |

511 个设计被用不同网格重算过（示例 nodes 8259→7191，u 差 66%）。
→ "10% 实验噪声"这个假设不成立；nugget 不应再承担网格误差，网格误差要靠固定单元尺寸消除。

---

## 3. 仍需跑 FEA 才能闭合的三件事

1. **固定 `--elem-size` 重算训练集**（P2-13 的物理闭合）。当前只能证明"网格不同 → u 差最多 66%"，但无法在旧结果上消除它。建议：先在 5–8 个代表设计上比 elem_size=2/3/5 mm 的 u 收敛曲线，锁定一个尺寸，再用 `fea/run_frames_batch.py --elem-size X --resume` 重算 446 例（约 6–10 h）。重算后用 `--nugget-mode noise` + `fea/mesh_audit.py --dirs` 复核。
2. **最终 holdout 重建**：交接文档要求的"新建 final holdout"应改用批量 LHS（`sampling/make_holdout.py` 已修）+ `tools/tail_test_audit.py --fix` 去重叠 + sha256 冻结，然后**只用一次**。
3. **knee 的 FEA 复核**（`workflow/engine.py validate()` 已修好配对与 μ/LCB 分离）：建议用新前沿的 knee + min_mass + min_C 三点跑 FEA，报 `u_err`（μ vs 真值）与 `lcb_coverage` 两个数，而不是一个"预测误差"。

---

## 4. 论文防御性写作建议

1. **目标定义**：刚度目标写"柔度 `C = u/F_net`（mm/N，四电机座等幅同向载荷模式下的 compliance）"，同时报 `u` 的工程值；说明 `u = C·F` 在线性静力 + 固定载荷模式下严格成立，不是启发式。
2. **验证口径**：主指标用分块 CV（跨 `arm_t/wheelbase` 外推），随机 CV 只作插值参考；两者都报，并说明差异（5.7 vs 5.7 / 3.8 vs 4.5）。
3. **不确定性**：写清 σ 是"模型方差 × 校准系数 k"，给 k 与 q90(|z|)；不要声称"1.5σ 保证"。
4. **HV**：写明归一化参考（ideal/nadir 来源、是否对数轴、参考点），并给 5 次 run 的均值±σ；不要跨不同参考的 HV 比较。
5. **载荷与边界**：载荷是"等效静载"，机身重力通过固支环反力承担、不进 ACEL；固支半径 50 mm；`L_eff = wb/2 − 50`。
6. **网格**：给网格无关性曲线（u vs elem_size）+ 同网格重复性（p90=0），明确"nugget 是数值正则化项"。
7. **尾测**：引用 11 点修正集（附 sha256），写明"其中 1 点因与训练集重合被剔除"。
8. **限制**：arm_t 上限 18 是认证域边界，超出 18 无实验数据；u 的 max 误差 ~30% 属外推区，不能宣称全域 15%。

---

## 5. 复现命令

```bat
:: 0) 回归测试（几秒）
.venv\Scripts\python.exe tools\test_fixes.py

:: 0b) 全量证据核对（读已有产物，23 项断言，不跑 FEA）
.venv\Scripts\python.exe tools\verify_fixes.py

:: 1) 目标对照（约 5 min）
.venv\Scripts\python.exe -u tools\compare_targets.py --out out\target_compare.json --repeats 3

:: 2) HV 统一归一化（5 次历史 run）
for %i in (0 1 2 3 4) do .venv\Scripts\python.exe optimization\evaluate.py ^
  --pareto out\five_runs\run_%i\pareto_front.csv ^
  --hv-ref-from out\five_runs\run_0\pareto_front.csv out\five_runs\run_1\pareto_front.csv ^
                out\five_runs\run_2\pareto_front.csv out\five_runs\run_3\pareto_front.csv ^
                out\five_runs\run_4\pareto_front.csv ^
  --out out\five_runs\run_%i\metrics_unified.json

:: 3) 尾测审计 + 修正集
.venv\Scripts\python.exe tools\tail_test_audit.py --tests out\full_grid\holdout\test_designs.csv ^
  --train out\corner_stage3\registry out\full_grid\registry --fix
.venv\Scripts\python.exe tools\tail_eval.py --fea out\full_grid\holdout\test_fea.csv ^
  --designs out\full_grid\holdout\independent\test_designs.csv ^
  --models out\corner_stage3\surrogate\models

:: 4) 网格审计
.venv\Scripts\python.exe fea\mesh_audit.py --dirs out --out out\mesh_audit.json

:: 5) 新链路跑通（训练→优化→择点→评估）
.venv\Scripts\python.exe surrogate\train_surrogate.py ^
  --manifest out\corner_stage3\registry\manifest.json --empirical ^
  --cd-file out\corner_stage3\registry\cd_empirical.csv --out out\_fix_check_v2
.venv\Scripts\python.exe optimization\nsga2.py ^
  --manifest out\corner_stage3\registry\manifest.json --models out\_fix_check_v2\models ^
  --out out\_fix_run_full --pop 150 --gen 200 --lcb-k 1.5
.venv\Scripts\python.exe optimization\evaluate.py ^
  --pareto out\_fix_run_full\pareto_front.csv --objectives mass_total_g,u_over_F,Cd ^
  --hv-ref-out out\_fix_run_full\hv_ref.json
```

---

## 7. 证据索引（每项 → 可复核的产物）

| ID | 断言/产物 | 位置 | 复核方式 |
|---|---|---|---|
| P0-1 | `F_net` 与 FEA 记录一致（5e-5 N）；C·F 还原 u | `surrogate/physics.py` | `test_fixes.py::test_physics` |
| P0-1 | u vs C 同折对照 | `out/target_compare.json` | `tools/compare_targets.py` |
| P0-2 | 乱序+缺失仍正确配对；点误差用 μ；LCB 单列 | `workflow/engine.py:join_validation` | `test_fixes.py::test_engine_join` |
| P0-2 | 预测 CSV 带 `*_mu/_sd/_lcb` 列 | `out/_fix_nsga_test/validation_points.csv` | `validate_pareto.py --models` |
| P0-3 | HV 归一化可切换并记录约定 | `optimization/evaluate.py` | `--hv-ref-json / --hv-ref-from / --hv-ref-out`；`out/five_runs/run_*/metrics_unified.json` |
| P0-4 | 可行率分母/全不可行 | `optimization/nsga2.py:feasibility_stats` | `test_fixes.py::test_feasibility_rate` |
| P0-5 | u_avg 缺失不回退 | `train_surrogate._u_from_row` | `test_fixes.py::test_u_fallback` |
| P1-6 | 随机 vs 分块两套 CV | `out/_fix_check_v2/surrogate_report.json` → `cv_random`/`cv_blocked` | 任一响应 |
| P1-7 | 批量 LHS 分层性 | `sampling/lhs.py` | `test_fixes.py::test_lhs` |
| P1-8 | 鲁棒选盒（多次 OOF + 稳定性） | `out/_jc_test/joint_boxes.json` | `sampling/joint_corner.py --oof-repeats 3` |
| P1-9 | 12 点重叠 1 个；修正集 11 点 | `out/full_grid/holdout/overlap_report.json`、`independent/audit_meta.json` | `tools/tail_test_audit.py --fix` |
| P1-9 | 尾测指标（12 vs 11） | `out/full_grid/holdout/tail_metrics_*.json` | `tools/tail_eval.py` |
| P1-10 | 两条管线同参数 | `config/train.json` 被 `engine.py`/`corner_stage.py` 共同读取 | `grep -n "train.json" workflow/*.py` |
| P2-11 | L_eff=wb/2−50、C/C_beam 分布 | `surrogate/physics.py`、`out/target_compare.json.shape_factor` | `test_fixes.py::test_physics` |
| P2-12 | arm_t ∈ [3,18] 三处一致 | `doe.py`、`sampling/geom_guard.py` | `grep -n "arm_t" doe.py \| head` |
| P2-13 | 同网格 p90=0 / 跨网格 max 66% / 511 设计 | `out/mesh_audit.json` | `fea/mesh_audit.py --dirs out` |
| P2-13 | 网格参数不再散落，可固定 elem_size | `config/workflow.json`（`fea_elem_size`）→ `engine._mesh_args()` | 设 `fea_elem_size` 后 FEA 命令带 `--elem-size` |
| P3-14 | Cd 解析、mass 不产生 LCB 列 | `optimization/objectives.py`、`pareto_front.csv` 列名 | `head -1 out/_fix_run_full/pareto_front.csv` |
| P3-15 | σ 校准系数与分位 | `sigma_scale.json` | `test_fixes.py::test_sigma` |
| P3-16 | 对数归一化 + knee 对比 | `optimization/objectives.log_mask_for` | `test_fixes.py::test_log_axis`；§2.4 |
| 全部 | 13+2 项断言一次跑完 | `tools/test_fixes.py` | `python tools/test_fixes.py` |
| 全部 | 23 项产物级核对（数值关系 + 文件存在） | `tools/verify_fixes.py` | `python tools/verify_fixes.py` |

---

## 8. 文件变更一览

新增：
- `surrogate/physics.py`（载荷/柔度/几何/解析 Cd 的唯一权威）
- `optimization/objectives.py`（目标求值 + LCB + 归一化的唯一实现）
- `sampling/lhs.py`（批量 jittered LHS）
- `config/train.json`（两条训练管线的唯一口径）
- `fea/mesh_audit.py`、`tools/tail_test_audit.py`、`tools/tail_eval.py`、
  `tools/compare_targets.py`、`tools/test_fixes.py`

修改：
- `surrogate/train_surrogate.py`（u_over_F、双 CV 口径、σ 校准、严格 u_avg）
- `surrogate/features.py`（L_eff=wb/2−50、真实柔度特征）
- `optimization/nsga2.py`（解析 Cd、LCB 目标限定、可行率、对数 knee）
- `optimization/evaluate.py`（固定 HV 参考、对数轴）
- `optimization/validate_pareto.py`（按模型重算 μ/σ/LCB）
- `workflow/engine.py`（键连接、去 KREFINE 重试、config 驱动、网格参数走 `_mesh_args()`）
- `workflow/corner_stage.py`（config 驱动的同一口径）
- `config/workflow.json`（`fea_elem_size`：固定单元尺寸重算的入口）
- `sampling/{supplement,joint_corner,make_holdout}.py`（批量 LHS / 鲁棒分箱）
- `doe.py`、`sampling/geom_guard.py`、`frame_p.py`、`chat_agent.py`、
  `make_sampling_report.py`（arm_t 上限 15→18）
