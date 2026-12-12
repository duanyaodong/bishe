# 采样方案 C（支线，保留原 35/65）

## 1. 配比

| 层 | 占比 | 做法 |
|---|---:|---|
| 全局 OLHS | 45% | 原 expanded 边界，保证基础覆盖 |
| LLM 先验 | 35% | **沿用原分区 + 收缩域** + 三区配额 |
| 主动学习 | 20% | 从全局候选池按 maximin 选离已有点最远的点 |

原 `main`（35% OLHS + 65% LLM）完全保留。

## 2. 用法

```powershell
# 采样器直接跑
python sample_from_nl.py --pipeline c --n 240 --fixed L=300,D=60

# 走工作流引擎
python workflow/engine.py --sampling-scheme c --fixed L=300,D=60 --n 240
```

智能体：`config/workflow.json` 里把：

```json
"sampling_scheme": "legacy"
```

改成 `"c"` 后，`run_workflow` 会用方案 C。

## 3. 主动学习层说明

当前 20% 是**覆盖驱动**：

- 在全局边界生成候选池；
- 对每个候选计算到已有样本的最小距离；
- 贪心选最大距离点。

不是模型不确定性驱动；后续可替换为 GP 方差/ensemble 方差。

## 4. 冒烟结果（20 点）

```
9 OLHS + 7 LLM + 4 主动
zones: BASE 13 / GOOD 5 / RISK 2 / FILL 0
```

## 5. 注意

- 方案 C 仍然把 LLM 层限制在 35%，不改变全局边界；
- 主动层当前只保证覆盖，不保证模型精度；
- 仍然要用 holdout 做一次性验收，不能用 holdout 调参。

## 6. 主动学习实现（2026-12-12）

方案 C 改为两阶段：

1. 先采 **80%**：
   - 45% 总预算的全局 OLHS（108/240）
   - 35% 总预算的原 LLM 分区/收缩（84/240）
2. 建模 + FEA + Cd + 训练初始代理；
3. `sampling/active_learn.py` 选 **20%**（48/240）：
   - 候选池：全局 expanded 边界；
   - `score = 0.7 * σ_norm + 0.3 * coverage_norm`；
   - `σ` 来自 u 的 GP 后验标准差；
   - coverage 来自到已有样本的最小归一化距离；
   - 贪心选 48 个，更新距离；
4. 主动点建模 + FEA + Cd；
5. 合并训练集，重训；
6. 再优化/验证。

### 代码

- `sample_from_nl.py::run(..., active_frac=0.2)`：只返回初始 80%，并标记 `active_pending`；
- `sampling/active_learn.py`：GP 方差 + 覆盖选点；
- `workflow/engine.py`：
  - `train(1)` 初始模型；
  - `build_active()` 主动选点 + FEA + Cd；
  - `train(2)` 合并重训；
  - `optimize(2)/validate(2)`。

### 用法

```powershell
python workflow/engine.py --sampling-scheme c --fixed L=300,D=60 --n 240
```

或把 `config/workflow.json` 的 `"sampling_scheme"` 改成 `"c"`，用 `run_workflow`。

### 注意

- 主动学习只用训练集模型，不碰 final holdout；
- 当前 σ 用 GP 后验；后续可加 ensemble 方差；
- 20 点冒烟已跑通，240 全量需后台运行。
