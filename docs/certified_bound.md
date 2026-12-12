# 方案 A：arm_t 下界改为 4

## 1. 改动

新增 `doe.BOUNDS_CERTIFIED`：

```
L 200–350
D 40–100
wheelbase 190–320
a_ratio 0.10–0.35
c_ratio 0.10–0.35
n 1.30–3.50
arm_t 4.0–18.0   ← 只改这一项
arm_w 15–27
```

- `PROFILES["certified"]`；
- `ACTIVE_BOUND = certified`；
- `BOUNDS = certified`；
- `config/workflow.json` 的 `bounds_profile = certified`；
- 采样/建模/优化默认 `certified`；
- `expanded/original/process` 仍保留用于历史对照。

## 2. 训练过滤

`train_surrogate.py` 增加：

```
--min-arm-t 4.0
```

训练时过滤 `arm_t < 4` 的旧样本，避免旧薄臂点影响认证域模型。  
需要对照时可传 `--min-arm-t 0`。

## 3. 效果

硬边界试验（旧 holdout 诊断）：

| 范围 | holdout max |
|---|---:|
| 全空间 | 24.86% |
| `arm_t≥4` | **19.83%** |

所以方案 A 能把最坏点压到约 20%，但不能写“≤15%”。

## 4. 用法

```powershell
python sampling/clean_doe.py --n 240 --bounds-profile certified --out samples.csv
python aircraft.py --from-csv samples.csv --out runs --bounds-profile certified
python surrogate/train_surrogate.py ... --bounds-profile certified --min-arm-t 4
python optimization/nsga2.py ... --bounds-profile certified
```

## 5. 注意

- 旧数据里 arm_t<4 的样本默认不参与训练；
- 认证域是新范围，旧 Pareto 不能直接复用；
- 仍需新建 final holdout 验证；
- `arm_w` 仍为 15，不采用 process 的 16（方案 A 只改臂厚下界）。
