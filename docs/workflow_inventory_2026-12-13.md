# 工作流全貌 + 无效措施清单（2026-12-13）

> 目的：把当前生产链路讲清楚，并把"试过但没起作用"的措施逐条列出（附证据、代码位置、
> 是否仍在链路里），由项目负责人决定删除/归档/保留。
> 代码状态用两种标记：**[链路]** = 生产入口会调用；**[独立]** = 只能手工 CLI 跑，无人 import。

---

## 1. 当前生产链路

```
采样            sample_from_nl.py ──► doe.py ──► sampling/domain_zones.py
                    │                              └─► sampling/geom_guard.py（13 条几何约束，唯一判定）
                    ├─（方案 C）active_learn.py → sampling/active_learn.py
                    └─ 补点 sampling/supplement.py / sampling/lhs.py
建模            aircraft.py（CadQuery）→ STEP + manifest.json
FEA             fea/run_frames_batch.py → fea/batch_solve.py（SOLID187, sm=1, fix_r=50）
阻力            aero/empirical_cd.py（Hoerner+ITTC）→ cd_empirical.csv
合并            surrogate/registry.py（跨批次去重、排除 holdout）
训练            surrogate/train_surrogate.py
                    ├─ features.py + physics.py（L_eff、F_net、柔度）
                    ├─ kriging.py（Matérn 5/2 + linear trend + log_y）
                    ├─ hybrid_u.py（u 的 arm_t 分段局部模型，仅 u）
                    └─ sigma_scale.json（LCB 的 σ 校准）
优化            optimization/nsga2.py → objectives.py（解析 Cd、LCB 只作用 u/C）
评估            optimization/evaluate.py（固定参考 HV/IGD、边界/可行率）
择点            optimization/validate_pareto.py（knee/min_mass/min_Cd，按模型重算 μ/σ/LCB）
复核            workflow/engine.py::join_validation → tools/validation_report.py
                （按设计键容差配对；μ 对 FEA 真值，LCB 覆盖率单列）
```

**四个目标**：`mass_total_g`、`u_over_F`（柔度 C，优化主目标）、`u_avg_mm`（工程响应）、`Cd`（解析）。
**配置**：`config/train.json`（训练/优化口径唯一来源）、`config/workflow.json`（FEA 网格、失败率）。
**口径**：主指标=分块 CV 的 MedAPE；独立验证=`data/holdout_certified`（44 点）+ 11 点尾测；
优化前用 registry 排除 holdout，验证后不再回头调参。

**当前实测**（446 条 frame-only，2026-12-13）：
- C：分块 CV 4.36 / 13.19 / 33.38%；certified 44 → 3.11 / 8.97 / 15.19%
- u：分块 CV 6.30 / 17.66 / 71.95%；certified 44 → 6.35 / 16.64 / 29.04%
- FEA 复核 3 点：C 中位 5.3%、max 9.2%；LCB 覆盖 3/3

---

## 2. 试过但没起作用的措施

### A. 模型类 / 特征 / 参数化

| # | 措施 | 证据（同协议对照） | 代码 | 状态 | 建议 |
|---|---|---|---|---|---|
| A1 | 非 GP 模型（SVR / KernelRidge / MLP / RF / GBM / ExtraTrees） | max 110–145%，全面更差 | `surrogate/model_compare.py`、`model_compare_sklearn.py` | 独立 | 删（结论保留在论文） |
| A2 | 残差 GP / ensemble 叠加 | Med 5.82→5.49、P90 14.98→14.18，max 仍 30–31（无质变） | 同上 | 独立 | 删或归档 |
| A3 | 核函数 Matérn→RBF | max 39.95→38.78（无质变） | `model_compare_sklearn.py` | 独立 | 删 |
| A4 | quadratic 趋势项 | holdout max 216%（过拟合） | `kriging.py` 仍支持 `quadratic` | [链路]可选参数 | 保留代码、训练默认不启用（`--trend auto` 不选它） |
| A5 | 9D taper 参数化（每臂锥度） | 5 种子配对：Med 5.36→6.25、P90 14.12→16.12、max 25.80→29.81，全面退化 | `surrogate/taper_pilot_test.py`、`taper_paired_test.py`、`taper_repeated_holdout.py` | 独立 | 删 |
| A6 | blend_r_k 几何特征 | Med 6.65→6.46，P90/max 无改善 | `surrogate/blend_pilot_test.py` | 独立 | 删 |
| A7 | log 特征组合（log_C_*） | R² 最高但 MedAPE 不是最好 | `feature_ablation.py`、`features.py` 仍算 `log_C_*` | 特征仍在 features.py（未被 FEATURES 使用） | 保留特征函数（诊断价值），删实验脚本 |
| A8 | `arm_t³` + `compliance` 同时加 | 略差 | `feature_ablation.py` | 独立 | 删 |
| A9 | CAD 子模型/局部几何特征 | 4/4 构型 \|Δu\|<1%，对 u 无增量 |  仅 `docs/submodel_pilot.md`（无脚本） | 文档 | 删实验记录或归档 |
| A10 | 角点专家 MoE（CornerMoE） | 每盒 30 点，专家均不如全局，`adopted=[]` | `surrogate/corner_expert.py`、`train_corner_expert.py`、`workflow/corner_stage.py`、`config/corner_experts.json` | **[链路]** `hybrid_u.load_hybrid()` 每次都会 try-import，找不到 `corner_meta.json` 就退回全局 | 建议删（或保留开关但文档标注"未启用"）；删时同步去掉 `hybrid_u.py` 的 try 分支 |
| A11 | 局部 `arm_t` 分段模型 × `u_over_F` | holdout Med 4.83→7.31、P90 11.13→30.97（反而变差） | `hybrid_u.py` + `train_surrogate --local-u-targets` | 已限制为只对 u 启用 | 保留（对 u 有效：中间薄臂区 15/20 点 <10%） |

### B. 采样 / 补点

| # | 措施 | 证据 | 代码 | 状态 | 建议 |
|---|---|---|---|---|---|
| B1 | 全范围 60 点粗网格 | 尾测 max 7.78→10.52%，普通 holdout max 29.04→29.49% | `docs/full_range_grid.md`；数据 `out/full_grid` | 独立 | 删文档/数据保留结论 |
| B2 | 覆盖度 / leverage 选点 | 尾测 max 7.78→9.13%（变差） | `docs/coverage_select.md`、`out/coverage_pick` | 独立 | 删 |
| B3 | 联合角点补点（OOF 残差选盒） | OOF 高误差盒 ≠ 覆盖不足；补点后 CV 无改善，按门槛不保留 | `sampling/joint_corner.py` | 独立（已修成鲁棒评分，但结论仍是"不保留"） | 建议归档到 `experiments/`，或删 |
| B4 | 纯 OLHS（无 LLM 分区） | holdout 8.09/19.46/45.66 vs C/LLM 5.59/15.61/32.32 | `doe.py` 支持 `--no-filter` | 保留（作对照实验） | 保留 |
| B5 | 角点数据（240→446） | 有效：max 44.67→29.04%，Med 7.04→6.12 | 数据在 `out/corner_stage*` | 已用 | 保留（这是正面结果） |
| B6 | 方案 C 主动学习（20% 预算） | 只能支撑"中间区 u≤15%"，薄臂/Pareto 点 15–25% | `sampling/active_learn.py`、`workflow/engine.py` | **[链路]**（仅 `--sampling-scheme c`） | 保留，但默认 `sampling_scheme=legacy` |

### C. 不确定性 / 鲁棒

| # | 措施 | 证据 | 代码 | 状态 | 建议 |
|---|---|---|---|---|---|
| C1 | 绝对 conformal 区间 | 宽度几百 %（u 量级太小） | `surrogate/uncertainty_test.py` | 独立 | 删 |
| C2 | 异方差模型（预测 σ 解释误差尺度） | ρ(σ_pred, \|残差\|)=0.188，无效 | 同上 | 独立 | 删 |
| C3 | 分位数 GBM | 宽度 26–71%，不如相对 conformal | 同上 | 独立 | 删 |
| C4 | 相对 conformal（u_upper = u·(1+q_rel), q≈0.107） | 覆盖 88.6%，尾测 100%，宽度 9.3–11.5% | 同上 | 独立 | 保留结论；若要"硬上界"可提升为工具（当前用 σ 校准 LCB 替代） |

### D. 应力代理

| # | 措施 | 证据 | 代码 | 状态 | 建议 |
|---|---|---|---|---|---|
| D1 | `sigma_max` 代理 | CV max 106%、holdout max 178%，不可用 | `surrogate/stress_test.py`、`fea` 输出 `--validation-stress` | 独立 | 删 |
| D2 | `sigma_avg`（根部平均） | max 44%，只能作名义指标 | 同上 | 独立 | 保留结论（论文可写"应力峰值只能 FEA 后处理"） |

### E. FEA / 网格

| # | 措施 | 证据 | 代码 | 状态 | 建议 |
|---|---|---|---|---|---|
| E1 | sm=2 粗网格 | 明确不可用 | `fea/run_frames_batch.py --smrtsize` | 参数仍在 | 保留参数，文档标注禁用 |
| E2 | 失败重试时 KREFINE 局部加密 | 会静默改变离散化（同一设计 u 差可达 66%） | 原 `engine._retry_failed` | **已删**（2026-12-13 修复） | 已处理 |
| E3 | 固定单元 1.5 mm 网格 | 2/5 构型网格失败，与 sm=1 差 4–19% | `docs/mesh_sm1_conclusion.md` | 参数 `--elem-size` 保留 | 保留（P2-13 收口要用） |

### F. 已被替代的历史做法（都已从链路移除）

| # | 措施 | 替代物 | 状态 |
|---|---|---|---|
| F1 | 目标 `u_avg_mm`（混 4.22× 载荷） | `u_over_F`（柔度） | 仍在训练（报数用），但优化默认用 C |
| F2 | 随机 K 折作主指标 | 分块 CV | 已改，两套都报 |
| F3 | 平均每折指标 | 跨折 pooled 指标 | 已改 |
| F4 | `u_max_mm` 静默回退 | 严格丢弃并计数 | 已改 |
| F5 | `validate()` 按行 zip + LCB 对真值 | 设计键容差配对 + μ 对真值 | 已改 |
| F6 | HV 本 run 自归一化 | 固定参考 | 已改，历史 run 已重算 |
| F7 | corner_stage 用 `trend=linear`、`bounds=certified`、nugget 0.01 | `config/train.json` 统一口径 | 已统一 |
| F8 | 单点 LHS（等价均匀随机） | 批量 jittered LHS | 已改 |

---

## 3. 如果决定清理：建议分三档

**档 1｜已删除（commit `6ba2edd`，无调用者、结论已进文档）**

> 已删脚本：`surrogate/{model_compare, model_compare_sklearn, taper_pilot_test, taper_paired_test,
> taper_repeated_holdout, blend_pilot_test, range_test, stability_test, stress_test, uncertainty_test,
> trend_test, feature_ablation, learning_curve, error_map, eval_u_features, local_u_models,
> ehvi_infill, infill}.py`、`sampling/local_doe.py`、`optimization/{scenario_pilot, loop_policy}.py`。
> 安全性证据：删除前后模型预测 SHA256 与 NSGA-II 输出逐字节一致；24/24 生产模块 import 通过；
> 88 个 py 文件全部编译通过；回归测试全过。
> 注意：本文档与 `docs/*.md` 中指向这些脚本的"复现命令"已失效，但结论与数字仍有效；
> 需要重跑时用 `git show 6ba2edd^:surrogate/<name>.py` 取回。

（以下为原清单，供核对）
- A1/A2/A3：`model_compare*.py`
- A5/A6：`taper_*`、`blend_pilot_test.py`
- A7/A8：`feature_ablation.py`
- C1–C3：`uncertainty_test.py`
- D1/D2：`stress_test.py`
- 其它死脚本：`range_test.py`、`stability_test.py`、`trend_test.py`、`learning_curve.py`、
  `error_map.py`、`eval_u_features.py`、`local_u_models*.py`、`ehvi_infill.py`、`infill.py`、
  `experiment1/2/3.py`、`check_model_sensitivity.py`、`sampling/local_doe.py`

**档 2｜移到 `experiments/`（有价值的负结果/可复跑，但不进主链路）**
- A10：`corner_expert.py` + `train_corner_expert.py` + `corner_stage.py` + `config/corner_experts.json`
  （需同步删 `hybrid_u.py` 的 try-import，或保留 try 但目录为空）
- B3：`sampling/joint_corner.py`（已修成鲁棒版，未来补点可能用）
- `optimization/scenario_pilot.py`、`optimization/loop_policy.py`
- `analysis_make_figs.py`、`analysis_u_training_fig.py`（图表脚本，论文要就留）

**档 3｜保留（在链路或有诊断价值）**
- `kriging.py`（quadratic 仅作能力保留）、`hybrid_u.py`（u 局部模型有效）
- `doe.py --no-filter`（OLHS 对照）、`supplement.py`、`active_learn.py`
- `fea --elem-size`、`--smrtsize`（网格可变，文档约束）
- `uncertainty_test.py` 里相对 conformal 的那段（若论文要写区间，可提成 `tools/conformal.py`）

---

## 4. 删之前要确认的三件事

1. **别删生产链路会 import 的东西**：`hybrid_u.py` 对 `corner_expert` 是 try-import，
   删文件不会报错但会让 MoE 永久静默失效——要么保留文件并在文档标注，要么连 try 一起删。
2. **结论留在文档里**：每条负结果的价值在"结论 + 数字"，不在脚本；删脚本前确认对应
   `docs/*.md` 已保留（本表已给出文档位置）。
3. **git 可回滚**：建议每个档位单独一次 commit（如 `chore: 归档无效实验 A`），
   并保留 `out/` 产物（`.gitignore` 里 `out/` 不入库，不影响）。
