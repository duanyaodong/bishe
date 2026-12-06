# 多目标优化（optimization/）

与 `surrogate/` 隔离：这里只放**优化算法**，不包含 Kriging 训练代码。

## NSGA-II

```powershell
.venv\Scripts\python.exe optimization\nsga2.py ^
    --manifest <run>\merged\manifest.json ^
    --models <run>\merged\surrogate_v6\models ^
    --out <run>\merged\optimization_v6 ^
    --pop 100 --gen 150 ^
    --objectives "Cd,sigma_max_mpa,eps_max,mass_total_g"
```

- 自实现 NSGA-II（非支配排序 + 拥挤度 + SBX + 多项式变异），无 pymoo 依赖；
- 变量：模型特征并集；固定参数（本轮 L、D）保持不变；
- 目标默认 4 个：Cd、σ_max、ε_max、mass，全部最小化；
- 正响应模型用 log 训练，预测值非负兜底；
- 输出 `pareto_front.csv`、`pareto_front.json`（范围、knee、设置）。

## 依赖

- 只从 `surrogate/` **读取**训练好的 `.npz` 模型（`Kriging.load`）；
- 不改写代理模型代码；模型更新只需重新训练并传新的 `--models`。
