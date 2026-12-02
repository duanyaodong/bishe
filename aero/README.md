# 机身阻力系数批量估算（aero/）

## 这是什么

`body_drag_batch.py` 读建模批次的 `manifest.json`，对每例机身（Myring 艏部 + 等直段 + 直锥艉）
在**固定工况**（默认 V = 30 m/s，15 °C 空气）下算阻力系数：

```
Cd = Cf · (S_wet / A_ref) · k
Cf = 0.075 / (log10(Re) − 2)²        # ITTC-1957
k  = 1 + 1.5 (D/L)^1.5 + 7 (D/L)^3   # Hoerner 回转体形状因子
Re = ρ V L / μ,  A_ref = π (D/2)²
```

- **不是 CFD**：这是 Hoerner/ITTC 工程估算，用于 150 个方案的相对比较与优化前置；
  真 CFD（Fluent 2D 轴对称）需要另搭网格管线。
- 假定零侧滑、无旋翼干扰、亚临界湍流边界层；艉部为直锥，无底部面积。
- 参考面积固定为 `πD²/4`，口径写死在脚本里。

## 用法

```powershell
.venv\Scripts\python.exe aero\body_drag_batch.py ^
    --manifest out\chat\model_batch\<批次>\manifest.json --v 30
```

输出（写在批次目录）：

- `aero_results.csv`：case, L, D, L/D, a_ratio, c_ratio, n, V, S_wet, A_ref, Re, Cf, k_form, Cd
- `aero_results.json`：方法、工况、Cd 的 min/median/max、Re 范围

## 注意

- 若采样的 `L/D` 被定死，Cd 的差异会很小（本批 L=300/D=60，Cd 0.103–0.112）；
  要让 Cd 拉开，需要让 L、D 也参与采样。
- 工程估算对钝艉/大分离的构型偏乐观；后续用 Fluent 抽验 2–3 个构型即可给出修正系数。
