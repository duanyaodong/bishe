# Kriging 趋势项对比（constant / linear / quadratic）

## 1. 设置

- u 机架特征：`wheelbase, arm_t, arm_w, compliance`
- Matern 5/2，nugget=0.01，log u；
- 5×2 CV；
- certified holdout 44 点。

## 2. 结果

| 趋势 | CV MedAPE | CV P90 | CV max | holdout MedAPE | holdout P90 | holdout max |
|---|---:|---:|---:|---:|---:|---:|
| constant | **5.31%** | 14.68% | 46.07% | 8.88% | 19.61% | 56.95% |
| **linear** | 5.50% | **14.51%** | 46.10% | **7.04%** | **18.17%** | **44.67%** |
| quadratic | 5.64% | 14.67% | 45.97% | 10.87% | 23.70% | **216.08%** |

## 3. 结论

1. **linear 趋势的 holdout 尾部最好**：
   - max 56.95% → **44.67%**；
   - P90 19.61% → 18.17%；
   - MedAPE 8.88% → 7.04%。
2. constant 的 CV MedAPE 略好，但 holdout 尾部更差；
3. **quadratic 明显过拟合**：
   - holdout max 216%；
   - 不要用 quadratic。
4. 说明“Matern 5/2 + linear 趋势”方向是对的，但提升有限，尾部仍 45%。

## 4. 注意

- holdout 已用于诊断，不能据此选择模型；
- 下一版应把 linear 作为候选，用训练集嵌套 CV/新数据确认；
- 不要用 quadratic。
