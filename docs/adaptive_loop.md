# 自适应闭环：registry / 误差图 / 局部补点 / 策略

## 1. 数据流

```
多批次仿真
  → registry（统一 manifest/fea/cd）
  → error_map（OOF + 留一分箱 CV + 独立验证点）
  → loop_policy（回填 / local_doe / model_change / stop）
  → local_doe（高误差区域 maximin 补点）
  → 建模 + FEA/CFD
  → merge 回 registry
  → 重训 → 重优化
```

## 2. 模块

| 模块 | 作用 |
|---|---|
| `surrogate/registry.py` | 把多个批次合并成统一训练集，case 加 `b0_/b1_` 前缀 |
| `surrogate/error_map.py` | 每个响应做 5 折 OOF；再按 `arm_t/wheelbase/arm_w/Ka/Kc/n` 做留一分箱 CV；输出 `bad_regions` |
| `sampling/local_doe.py` | 读取 `bad_regions`，在区域盒内做 maximin 局部补点 |
| `optimization/loop_policy.py` | 读 error_map，决定 backfill / local_doe / model_change / stop |

## 3. 命令

```powershell
# 1) 合并已有批次
.venv\Scripts\python.exe surrogate\registry.py ^
    --batch <run1> <run2> --out <run>\registry

# 2) 误差图（可带独立验证点）
.venv\Scripts\python.exe surrogate\error_map.py ^
    --registry <run>\registry ^
    --val-pred <validation_points.csv> ^
    --val-true <fea_results.csv> ^
    --out <run>\registry\error_map.json

# 3) 策略决策
.venv\Scripts\python.exe optimization\loop_policy.py ^
    --error-map <run>\registry\error_map.json --n-local 30

# 4) 局部补点
.venv\Scripts\python.exe sampling\local_doe.py ^
    --error-map <run>\registry\error_map.json ^
    --response u_avg_mm --n 30 ^
    --out <run>\registry\local_samples.csv
```

之后走原来的：

```
aircraft.py → run_frames_batch.py → empirical_cd.py
→ merge 回 registry → train_surrogate.py → nsga2.py
```

## 4. 策略规则

- `isolated` 里误差 >10% 的点 → `backfill`（已仿真，直接进下一轮训练）；
- `bad_regions` 非空 → `local_doe`，默认 30 点；
- 只有整体误差超标、没有明显区域 → `model_change`；
- 全部达标 → `stop`。

## 5. 关键设计

- **不写死 `arm_t<5`**：误差图按变量分箱自动找区域；
- **随机 OOF + 留一分箱 CV**：前者看平均泛化，后者抓区域外推；
- **独立验证点先算指标再回填**：避免“自己验证自己”；
- **局部 DoE 只补区域，不破坏全局 35% OLHS 基础层**；
- **每轮固定产物**：error_map / decision / local_samples / 新批次。

## 6. 本次 smoke test

- registry：clean240 240 + 独立验证 4 = 244；
- error_map：u 整体 MedAPE 6.61%，bad_regions 3（arm_t 3–5.55、wheelbase 197–216）；
- policy：decision=local_doe，backfill=2；
- local_doe：30 个点，区域 arm_t 3–5.55、wheelbase 197–216。
