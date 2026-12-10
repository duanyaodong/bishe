# 优化融入全流程（方案 B：接受 15% u 误差）

## 1. 工作流

```
用户自然语言
  → 参数自检（13 条约束）
  → 两层采样（35% 全局 OLHS + 65% LLM 先验）
  → 建模（aircraft.py，expanded）
  → FEA（sm=1，四座平均 u_avg）
  → 经验 Cd（provisional）
  → Kriging 训练（5×5 CV；u 混合模型）
  → NSGA-II（LCB k=1.5，15% u 误差可接受）
  → Pareto + knee
```

## 2. 配置

`config/workflow.json`：

```json
{
  "bounds_profile": "expanded",
  "samples_per_free": 40,
  "fea_smrtsize": 1,
  "u_error_accept": 0.15,
  "lcb_k": 1.5,
  "objectives": ["mass_total_g", "u_avg_mm", "Cd"]
}
```

- `u_error_accept=0.15`：u 独立验证误差 ≤15% 可接受，优化侧用安全裕度；
- `lcb_k=1.5`：目标 = mean − 1.5·std，保守处理 u 不确定性；
- `fea_smrtsize=1`：已通过局部 KREFINE 验证（<0.21%）。

## 3. 智能体集成

`chat_agent.py` 的 `run_optimization` 已接入：

1. 自动找最新代理模型（优先 `surrogate_hybrid/models`）；
2. 没有模型时，自动用最新 FEA + 经验 Cd 训练；
3. 调 `optimization/nsga2.py`，读 `config/workflow.json`；
4. 返回 Pareto 点数、knee、目标范围、LCB k、u 误差接受度。

用户说“做多目标优化”即可触发；不需要手工跑脚本。

## 4. 手工命令

```powershell
# 全流程（已有采样/建模/FEA 后）
.venv\Scripts\python.exe aero\empirical_cd.py --manifest <run>\manifest.json
.venv\Scripts\python.exe surrogate\train_surrogate.py ^
    --manifest <run>\manifest.json --empirical --cd-file <run>\cd_empirical.csv ^
    --out <run>\surrogate_hybrid --bounds-profile expanded ^
    --cv-folds 5 --cv-repeats 5 --nugget 0.01

.venv\Scripts\python.exe optimization\nsga2.py ^
    --manifest <run>\manifest.json --models <run>\surrogate_hybrid\models ^
    --out <run>\optimization_agent --pop 150 --gen 200 ^
    --lcb-k 1.5 --bounds-profile expanded
```

## 5. 产物

```
<run>/
├─ fea_results.csv
├─ cd_empirical.csv
├─ surrogate_hybrid/
│  ├─ models/u_avg_mm.npz
│  ├─ models/u_avg_mm_local.npz
│  └─ surrogate_report.json
└─ optimization_agent/
   ├─ pareto_front.csv
   └─ pareto_front.json
```

## 6. 验收口径（方案 B）

- mass：独立误差 ≤10%；
- u：独立误差 ≤15% 可接受，优化用 LCB k=1.5；
- Cd：经验公式 provisional，最终需 CFD；
- Pareto：5 seeds，HV/IGD mean±std；
- 网格：sm=1，已通过局部 KREFINE 验证。

## 7. 已验证

- 智能体 `run_optimization` 实际跑通：150 个 Pareto，`lcb_k=1.5`，`u_error_accept=0.15`；
- 输出 `registry_sm1/optimization_agent`。
