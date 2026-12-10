# 多目标优化（optimization/）

与 `surrogate/` 隔离：这里只放**优化算法**，不包含 Kriging 训练代码。

## NSGA-II

```powershell
.venv\Scripts\python.exe optimization\nsga2.py ^
    --manifest <run>\merged\manifest.json ^
    --models <run>\merged\surrogate_v6\models ^
    --out <run>\merged\optimization_v6 ^
    --pop 100 --gen 150 ^
    --objectives "mass_total_g,u_max_mm,Cd"
```

- 自实现 NSGA-II（非支配排序 + 拥挤度 + SBX + 多项式变异），无 pymoo 依赖；
- 变量：模型特征并集；固定参数（本轮 L、D）保持不变；
- 目标默认 3 个：mass（质量）、u_max_mm（刚度，越小越刚）、Cd，全部最小化；
- 正响应模型用 log 训练，预测值非负兜底；
- 输出 `pareto_front.csv`、`pareto_front.json`（范围、knee、设置）。

## 依赖

- 只从 `surrogate/` **读取**训练好的 `.npz` 模型（`Kriging.load`）；
- 不改写代理模型代码；模型更新只需重新训练并传新的 `--models`。

## 结果评价（optimization/evaluate.py）

```powershell
.venv\Scripts\python.exe optimization\evaluate.py ^
    --pareto <run>\merged\optimization_v6\pareto_front.csv ^
    --models <run>\merged\surrogate_v6\models ^
    --ref-samples 5000 --mc 200000
```

输出 `metrics.json`：

| 指标 | 含义 |
|---|---|
| `HV` | 归一化超体积，Monte Carlo 估计（4 目标适用），越大越好 |
| `IGD` | 参考前沿到 Pareto 的平均最近距离，越小越好；参考前沿由 5000 个代理采样点的非支配集生成 |
| `spacing` | 归一化目标空间最近邻 L1 距离的标准差，越小越均匀 |
| `boundary_ratio` | 任一变量贴上下界的 Pareto 点比例 |
| `feasibility_rate` | 对每个 Pareto 点跑 `geom_guard` 13 条硬约束的通过率 |
| `violation_counts` | 违反的约束及次数 |

注意：HV/IGD 计算时参考点取各目标最差值的 1.1 倍；IGD 的参考前沿是**代理模型生成**的，不是真实物理前沿。

## 约束与评价口径（2026-12-06）

- NSGA-II 对不可行解加 1e6 罚项，最终只输出可行前沿；
- 评价默认 `--ref-samples 20000`，参考点先过 `geom_guard` 硬约束；
- HV/IGD/Spacing/边界比例只在可行 Pareto 子集上计算；
- `metrics.json` 同时给 `n_all`（原始点数）和 `n`（可行点数）。

## LCB、最大 spread、验证点

```powershell
# LCB 优化（mean - k·std）
.venv\Scripts\python.exe optimization\nsga2.py ^
    --manifest <run>\manifest.json --models <run>\surrogate\models ^
    --out <run>\optimization --lcb-k 1.0 --pop 200 --gen 300

# 选 Pareto 验证点（min σ 已移除，用 min u 替代）
.venv\Scripts\python.exe optimization\validate_pareto.py ^
    --pareto <run>\optimization\pareto_front.csv
```

- `evaluate.py` 现在输出 `HV / IGD / spacing / max_spread / 边界聚集 / 可行率`；
- `validate_pareto.py` 输出 `validation_points.csv`，并在 `validation_report.json` 记录 `min_sigma` 不执行。

## 边界 profile（2026-12-07）

```powershell
# 默认 expanded；original/process 需显式指定
.venv\Scripts\python.exe optimization\nsga2.py ^
    --manifest <run>\manifest.json --models <run>\surrogate\models ^
    --out <run>\opt_expanded --bounds-profile expanded --lcb-k 1.0
```

同一套模型可切换 profile 做对照；`evaluate.py` 也支持 `--bounds-profile`。

## 四座平均与验证（2026-12-08）

- 默认刚度目标是 `u_avg_mm`（四座平均），不是单座；
- `validate_pareto.py` 选 knee/min mass/min u/min Cd；
- FEA 验证加 `--validation-stress` 可输出应力/应变，用于后验强度校核。

## 全流程优化（方案 B，2026-12-10）

- 默认 `config/workflow.json`：`u_error_accept=0.15`、`lcb_k=1.5`、`bounds_profile=expanded`；
- `chat_agent.run_optimization` 已接入：自动找/训练模型 → NSGA-II → 返回 knee/范围；
- 手工命令与产物见 `docs/workflow_optimization.md`。
