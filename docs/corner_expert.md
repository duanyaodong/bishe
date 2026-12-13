# 联合角点专家（Corner MoE）

## 1. 结构

```
u(x) = (1-W)·u_global(x) + Σ w_i(x)·u_corner_i(x)
W = clip(Σ w_i, 0, 1)
```

- `u_global`：主模型（Kriging / HybridU）；
- `u_corner_i`：盒内专家；
- `w_i(x)`：软门控，盒内=1，盒外按归一化距离指数衰减。

## 2. 代码

| 文件 | 作用 |
|---|---|
| `surrogate/corner_expert.py` | `CornerMoE`、门控、保存/加载 |
| `surrogate/train_corner_expert.py` | 盒内训练 + 内部验证 + 只保存通过验证的专家 |
| `workflow/corner_stage.py` | 盒内采样→建模→FEA→合并→训练专家 |
| `config/corner_experts.json` | 角点盒配置 |
| `surrogate/hybrid_u.py` | `load_hybrid` 自动加载 `corner_meta.json` |

## 3. 配置

```json
{
  "tau": 0.15,
  "boxes": [
    {"name": "thin_long", "ranges": {"arm_t": [4,6], "wheelbase": [300,320]}},
    {"name": "thin_wide", "ranges": {"arm_t": [4,6], "arm_w": [15,17]}}
  ]
}
```

盒变量必须在 u 特征里；u 特征目前是：

```
wheelbase, arm_t, arm_w, compliance
```

所以盒子不要用 `a/c/n` 做门控。

## 4. 训练与接入

```powershell
python surrogate\train_corner_expert.py ^
  --manifest <registry>\manifest.json ^
  --boxes config\corner_experts.json ^
  --out <models_dir>
```

- 盒内 75/25 划分；
- 比较 global / expert / blend 的 MedAPE/P90/max；
- 只有 expert 或 blend 的 max 不差于 global（5% 容差）才 adopted；
- 未 adopted 的盒不写 `corner_meta.json`。

完整阶段：

```powershell
python workflow\corner_stage.py ^
  --base-registry <registry> --out <corner_out> --n-per-box 30
```

## 5. 当前结果（使用已有 608 条数据）

| 盒 | n | global max | expert max | adopted |
|---|---:|---:|---:|---|
| thin_long | 10 | 11.88% | 38.69% | ❌ |
| thin_wide | 29 | 18.05% | 121.35% | ❌ |

结论：

- 机制能正确拒绝不合格专家；
- 现有数据下两个盒专家都更差，所以 `adopted=[]`；
- 不应强行把专家接入主模型。

## 6. 什么时候用

- 预采集了足够联合角点数据（每盒 ≥30–50）；
- 盒内内部测试证明专家更好；
- 门控平滑，过渡区不跳变；
- final holdout 不参与盒定义/训练。

## 7. 注意

- 不要用 final holdout 决定盒位置；
- 不要硬切，必须软门控；
- 专家本身也要做 FEA 验证；
- 不通过就退回全局模型。
