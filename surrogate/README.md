# Kriging 代理模型（surrogate/）

## 文件

- `kriging.py`：各向异性 Matérn 5/2 Kriging（numpy/scipy 自实现）
  - 输入按设计边界归一化到 [0,1]；常数趋势；nugget；
  - 极大似然 + L-BFGS-B + 多起点；
  - 解析 LOO；模型可 `.npz` 保存/加载。
- `train_surrogate.py`：读同一批建模/仿真结果，训练多个响应并出报告。

## 数据来源

```
<run>/manifest.json                 设计参数（含 n）
<run>/fea_results.csv               结构响应（u_max、mass）
<run>/cfd/cfd_results_converged.csv 只含收敛的 CFD Cd
```

- 只用 `converged` 的 CFD 样本；
- 固定参数（默认 `L,D`）不参与训练；
- 同一批仿真，网格/求解器/后处理口径一致。

## 每个响应的特征集

| 响应 | 候选特征 | 固定 L、D 后 |
|---|---|---|
| `Cd` | L、D、a_ratio、c_ratio、n | 3 维（a_ratio、c_ratio、n） |
| `u_avg_mm` | wheelbase、arm_t、arm_w、a_ratio、c_ratio、n、compliance | 7 维（E 组，compliance=W³/(w·t³)） |
| `mass_total_g` | 8 个全变量 | 6 维（去 L、D） |

- 固定参数在训练前剔除；
- 数据里零方差的特征也会被自动剔除并在报告里列出。

## 验证

- 15% 随机留出集 + 训练集解析 LOO；
- 通过标准：`Q²(LOO) ≥ 0.9` 且 `留出集 MAPE ≤ 5%`；
- 报告每个响应的 Q²、R²、RMSE、MAPE 和是否通过。

## 用法

```powershell
# 训练（默认固定 L、D）
.venv\Scripts\python.exe surrogate\train_surrogate.py ^
    --manifest out\chat\model_batch\<批次>\manifest.json

# 全 8 个变量都参与
... --fixed ""

# 只看代码是否正常（合成数据自测，不读项目样本）
.venv\Scripts\python.exe surrogate\train_surrogate.py --synthetic
```

输出：

```
<run>/surrogate/models/<response>.npz   # 模型参数（特征、归一化、theta、mu、s2、nugget、训练数据）
<run>/surrogate/surrogate_report.json   # 指标与通过情况
```

## 注意

- 样本 <10 的响应会跳过；
- Kriging 不适合外推，优化时只应在设计边界内使用；
- 如果固定参数在数据里其实有变化，代码会把它当普通特征，需用 `--fixed` 显式声明。

## 用经验公式 Cd 训练（不跑 CFD）

```powershell
# 1) 生成 150 个经验 Cd
.venv\Scripts\python.exe aero\empirical_cd.py ^
    --manifest out\chat\model_batch\<批次>\manifest.json

# 2) 训练（Cd 读经验文件，不做 converged 过滤）
.venv\Scripts\python.exe surrogate\train_surrogate.py ^
    --manifest out\chat\model_batch\<批次>\manifest.json ^
    --empirical --cd-file out\chat\model_batch\<批次>\cd_empirical.csv
```

- `--empirical`：Cd 来自经验公式；
- 不加则默认读 `cfd\cfd_results_converged.csv`（要求 converged）；
- 经验 Cd 是确定性函数，Kriging 对 Cd 的 Q² 通常接近 1，这是正常的。

## 经验公式的定位（重要）

- **CFD 部分完整保留**：`aero/mesh_all.py`、`aero/solve_all.py`、`aero/run_body_cfd.py` 都还在；
- `--empirical` 只是**临时低保真通道**，用于先把代理模型、NSGA-II、EI 链路调通；
- 用经验 Cd 训练出的模型在 `surrogate_report.json` 里标 `"provisional": true`；
- 最终模型应以 `cfd/cfd_results_converged.csv`（不加 `--empirical`）训练为准。

## 训练选项（2026-12-06）

- `--trend auto|constant|linear`：默认 `auto`，按 LOO Q² 自动选常数/线性趋势；
- `--mass-4d`：mass 只用 4 维（wheelbase、arm_t、arm_w、n）；
- `--accept-metric mape|medape`：默认 `medape`；报告同时给 MAPE、MedAPE、P90APE。

FEA 的 `u_max_mm` 已改为**电机座中心位移**；全局最大位移保留在 `u_max_global_mm`。

## 自适应加点（多响应加权 MMSE + 距离）

```powershell
.venv\Scripts\python.exe surrogate\infill.py ^
    --manifest <批次>\manifest.json ^
    --models <批次>\surrogate_v4\models ^
    --n 30
# -> <批次>\infill\infill_points.csv
```

准则：

```
score(x) = Σ w_i·s_i(x)/σ_i + 0.2·d_existing(x) + 0.3·d_selected(x)
```

- `s_i`：各 Kriging 预测标准差；`σ_i`：训练集原始标准差；
- `--aggregate sum|max`：加权和或最差响应；
- `--weights "Cd=0.15,u_max_mm=0.2,..."`：响应权重；
- `--lambda` / `--lambda-batch`：已有样本/已选点距离权重；
- Cd 也参与（当前经验 Cd 的 std≈0，不会挤占点位；后续换 CFD Cd 后会自动生效）。

输出每行是完整 8 变量设计点，可直接送去 FEA/CFD。

## 把加点转成建模输入并合并批次

```powershell
# 1) infill_points.csv -> samples_infill.csv（8 列）
.venv\Scripts\python.exe aero\infill_to_samples.py ^
    --infill <run>\infill\infill_points.csv

# 2) 建模（UTF-8 控制台）
$env:PYTHONIOENCODING="utf-8"
.venv\Scripts\python.exe aircraft.py --from-csv <run>\infill\samples_infill.csv ^
    --out <run>\infill_runs

# 3) FEA + 经验 Cd
.venv_fea\Scripts\python.exe fea\run_frames_batch.py --manifest <new_run>\manifest.json
.venv\Scripts\python.exe aero\empirical_cd.py --manifest <new_run>\manifest.json

# 4) 合并原批次 + 加点批次
.venv\Scripts\python.exe surrogate\merge_batches.py ^
    --base <run> --infill <new_run> --out <run>\merged

# 5) 重训
.venv\Scripts\python.exe surrogate\train_surrogate.py ^
    --manifest <run>\merged\manifest.json --empirical ^
    --cd-file <run>\merged\cd_empirical.csv --out <run>\merged\surrogate
```

> 多目标优化（NSGA-II）已移到 `optimization/`，见 `optimization/README.md`。

## EHVI 加点（补前沿稀疏区）

```powershell
.venv\Scripts\python.exe surrogate\ehvi_infill.py ^
    --manifest <run>\merged\manifest.json ^
    --models <run>\merged\surrogate_v6\models ^
    --front <run>\merged\data_front.csv ^
    --n 30 --candidates 2000 --mc-points 2000 --mc-samples 30
# -> <run>\merged\ehvi\ehvi_points.csv
```

- 以**已验证数据的非支配集**（`data_front.csv`，29 点）为当前前沿；
- 对每个候选抽 S 个目标样本，MC 估计 HV 改进（EHVI）；
- 输出完整 8 变量 + `ehvi` + 各目标均值/标准差；
- log 模型的预测标准差已用 delta 法换算回原量纲（`sd ≈ mean · sd_log`）。

## 5×5 交叉验证与诊断（2026-12-07）

```powershell
.venv\Scripts\python.exe surrogate\train_surrogate.py ^
    --manifest <run>\manifest.json --empirical --cd-file <run>\cd_empirical.csv ^
    --out <run>\surrogate --cv-folds 5 --cv-repeats 5 --log-y auto
```

- 每次随机划分 5 折，重复 5 次；输出 R²、MAE、MAPE、MedAPE 的 mean/std/min/max/P10/P90；
- 每个响应在 `<out>/diagnostics/` 下生成残差直方图与“残差-拟合”图；
- 报告含 Shapiro 正态性 p 值、残差绝对值与拟合值的 Spearman 相关；
- 默认不再使用单次 15% 留出。

## 边界 profile

训练归一化/建模校验/优化统一用 `doe.PROFILES`：

- `original`：现状；
- `expanded`：wheelbase 190–320、a/c 0.10–0.35、n 1.30–3.50、arm_t 3–18；
- `process`：在 expanded 上 arm_t≥4、arm_w≥16。

三者默认都是 `expanded`；需要对照时显式传 `--bounds-profile original` 或 `process`。

## 四座平均位移与干净 DoE（2026-12-08）

- FEA 输出 `u_avg_mm`（四个电机座中心位移的平均）、`u_max_pad_mm`，训练/优化默认用 `u_avg_mm`；
- 干净 DoE：`sampling/clean_doe.py --n 240 --bounds-profile expanded --out ...`；
- 验证应力：FEA 加 `--validation-stress`，额外输出 `sigma_avg_mpa`、`sigma_max_mpa`、`eps_avg`、`eps_max`（仅验证，不进训练）。
