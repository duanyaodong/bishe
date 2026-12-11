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
