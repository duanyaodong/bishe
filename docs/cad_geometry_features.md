# CAD 局部几何描述：实现方式

## 1. 不是再加 a/c/n

特征消融显示：

| 特征 | 模型 | MedAPE | P90 | max |
|---|---|---:|---:|---:|
| C raw6+compliance+无量纲 | GP+残差 | 5.49 | 14.18 | 31.49 |
| F 机架4维+compliance | GP+残差 | 5.63 | 13.99 | 30.59 |
| G 机架4维+局部比值 | GP+残差 | 5.59 | 14.18 | 31.09 |

机架几何主要用 `wheelbase/arm_t/arm_w/D`；a/c/n 对 u 的增量很小。  
所以 CAD 特征必须是**真正的局部几何描述**，不是再换比值。

## 2. 从 CAD 直接提取

在 `aircraft.py` 完成 `build_frame()` 后，对 CadQuery solid 做测量：

```python
shape = frame.val()
bbox = shape.BoundingBox()
vol = shape.Volume()
area = shape.Area()
com = shape.Center()
```

再取局部区域：

```python
# 臂根 box、电机座 box
local = shape.intersect(root_box)
root_vol = local.Volume()
root_area = local.Area()
```

## 3. 推荐字段

```text
L_eff          = rm - ring_od/2
r_blend        = 0.08 * D
r_blend_t      = r_blend / arm_t
pad_d_t        = pad_d / arm_t
pad_area_norm  = pad_area / arm_t^2
root_vol_norm  = root_vol / (arm_w * arm_t * L_eff)
root_area_norm = root_area / (arm_w * arm_t)
I_root         = arm_w * arm_t^3 / 12
compliance_beam= L_eff^3 / (3 * E * I_root)
stress_index   = L_eff / (arm_w * arm_t^2)
```

## 4. 存储与接入

- 每例写 `geometry_features.csv`；
- 与 `fea_results.csv` 按 case 合并；
- `features.py` 增加这些列；
- 用同一套训练 CV 比较 A/B；
- 不碰 final holdout。

## 5. 判断标准

- 只有 P90/max 明显下降才保留；
- 如果只是 MedAPE 小降、max 不变，说明特征仍没抓到薄臂局部效应；
- 下一层才是局部 FEA 子模型（试点已显示 u 对网格 <1%，暂不需要）。
