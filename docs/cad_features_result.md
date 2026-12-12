# CAD 局部几何特征 CV 结果

## 1. 实现

- `surrogate/frame_geometry.py`：从 CadQuery solid 提取
  - 体积/面积/bbox/面数/边数；
  - `L_eff_t/r_blend_t/pad_d_t`；
  - 臂根环段 `root_vol_norm/root_area_norm`；
  - 电机座 `pad_vol_norm/pad_area_norm_cad`；
  - `compliance_beam/stress_index`。
- `aircraft.py`：建模后写入 `geometry` 并保存 `geometry_features.json`；
- `registry.py`：保留 geometry；
- `train_surrogate.load_rows`：合并 geometry；
- `surrogate/extract_geometry.py`：对已有批次补算。

## 2. 同一套训练 CV

| 特征 | 模型 | MedAPE | P90 | max |
|---|---|---:|---:|---:|
| C：raw6+compliance+无量纲 | GP+残差 | **5.49** | **14.18** | 31.49 |
| H：C + 臂根/电机座局部 | GP | 6.28 | 18.69 | 47.02 |
| H | 残差 GP | 6.35 | 16.95 | 38.34 |
| H | GP+残差 | 5.74 | 17.51 | 42.68 |
| I：C + 整体 CAD 量 | GP | 5.52 | 15.21 | 31.45 |
| I | 残差 GP | 5.86 | 14.20 | 30.78 |
| I | GP+残差 | 5.62 | 14.37 | 31.11 |

## 3. 结论

1. **局部 CAD 特征 H 反而更差**：P90 18.7%，max 47%；
2. 整体 CAD 量 I 与现有 C 基本持平，没有降低尾部；
3. CAD 特征仍然主要是 8 个变量的确定性函数；
4. 局部环段/电机座测量没有带来新的独立信息；
5. 继续加这类几何比值收益很低，应停止特征工程。

## 4. 注意

- 集成代码保留，但**不把 H/I 加进生产 FEATURES**；
- 如果以后换几何构型（非当前参数化机架），CAD 特征可能有价值；
- 当前瓶颈仍在：薄臂联合角点外推、模型形式、验收/约束。

## 5. 下一步

- 不再加 CAD 比值；
- 若继续提高 u：缩小适用范围/鲁棒约束，或换几何构型重新采样；
- 真子模型试点已显示 u 差 <1%，也不值得扩。
