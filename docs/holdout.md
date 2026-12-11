# 独立测试集（holdout）

## 1. 文件

```
data/holdout/
├─ test_designs.csv   45 个设计（6 个 arm_t 带 + 角点）
├─ test_fea.csv       44 个 sm=1 FEA 结果
├─ test_cd.csv        经验 Cd
└─ test_meta.json     sha256/seed/smrtsize
```

- 生成：`sampling/make_holdout.py`；
- 训练：`registry.py --exclude-csv data/holdout/test_designs.csv`；
- 评估：`optimization/evaluate_holdout.py --models <models> --out ...`。

## 2. 初始独立测试结果（警告）

用 `registry_full/surrogate_full` 评估 44 个 holdout 点：

| arm_t | n | u MedAPE | u max |
|---|---:|---:|---:|
| 3–4 | 8 | 15.0% | **293.8%** |
| 4–4.5 | 7 | 3.5% | 11.2% |
| 4.5–6 | 9 | 6.5% | 32.1% |
| 6–10 | 12 | 7.9% | 18.7% |
| 10–18 | 7 | 7.0% | 24.5% |

- 总体 MedAPE 7.5%，但 **max 293.8%**；
- 9/44 点 >15%；
- 独立测试集暴露出之前 4 点验证看不到的薄臂/角点外推问题。

**结论：现有模型不能宣称 15% 全测试集通过；必须针对 arm_t<4 和 4.5–6 的极端点补数据/局部模型，或把 15% 改为带安全裕度的约束。**

## 3. 使用规则

- 训练/调参/局部区间/LCB k 不得使用 holdout；
- 5 seeds 共用同一 `test_designs.csv`；
- 测试集只用一次；如果改模型后复用，需重新生成。
