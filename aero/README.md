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

## 2D 轴对称 CFD（PyFluent）

```powershell
# 1) 生成每例的 2D 流体域 STEP（需要 .venv 的 cadquery）
.venv\Scripts\python.exe aero\gen_domains.py --manifest <批次>\manifest.json

# 2) 网格 + 求解（需要 .venv_fea 的 PyFluent）
.venv_fea\Scripts\python.exe aero\run_body_cfd.py --manifest <批次>\manifest.json --limit 3
```

- 2D Meshing：Load CAD → 全局尺寸 → 5 层边界层 → 面网格 → 导出 h5
- 求解：轴对称、SST k-ω、入口 30 m/s、出口压力、顶边对称、机身无滑移
- 输出：`<批次>/cfd/cfd_results.csv`（F_d_N, Cd）
- 单例约 90 s；150 例约 3.5–4 h（每例两次 Fluent 启动）
- 当前网格较粗（min 1.5 mm / max 40 mm，5 层 BL），Cd 比工程估算高约 30%；
  论文定稿前建议把 min 降到 0.8、BL 加到 8 层，再抽 2–3 个与文献对比。

## 长会话批量（推荐）

```powershell
# 一个 meshing 会话循环全部案例
.venv_fea\Scripts\python.exe aero\mesh_all.py --manifest <批次>\manifest.json
# 一个 solver 会话循环全部案例
.venv_fea\Scripts\python.exe aero\solve_all.py --manifest <批次>\manifest.json
```

- Fluent 只启动 2 次（不再是 300 次），150 例约 40–60 min。
- 前置：`aero/gen_domains.py` 已生成 `domain.step`。
- 已验证同一 meshing 会话可重复初始化 2D 工作流（case_0000/0001 连续通过）。
- 注意：连续多次启动 Fluent 后，本机可能残留会话/许可证未释放；批量前先 `taskkill /F /IM fluent.exe`。

## 收敛标签与训练数据

- 每例最多 300 步（10 块 × 30 步）；连续两块机身阻力相对变化 < 0.5% → `status=converged`。
- 300 步内未稳定 → `status=not_converged`（仍记录 Cd，但不进训练集）；网格/读取失败 → `status=error`。
- `cfd_results.csv`：全部结果（含未收敛，便于排查）。
- `cfd_results_converged.csv`：**只含 converged 样本，代理模型训练用这份。**

## 经验公式批量 Cd（替代 CFD，供代理训练）

```powershell
.venv\Scripts\python.exe aero\empirical_cd.py ^
    --manifest <批次>\manifest.json --v 30
# -> <批次>\cd_empirical.csv（150 行，含 Cd/Re/Cf/湿面积/形状因子）
```

- 公式：ITTC-1957 摩擦 + Hoerner 回转体形状因子；
- 输出列带 `status=empirical`、`source=Hoerner+ITTC`，训练脚本用 `--empirical` 读取时不做 converged 过滤。

## 定位

- **CFD 高保真通道保留**（mesh_all / solve_all / run_body_cfd）；
- `empirical_cd.py` 是临时快速通道，用于代理模型/优化调试，不替代 CFD；
- 训练报告里经验 Cd 模型会标 `provisional=true`。
