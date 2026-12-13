# 按子系统拆分 u 代理（机架变量）

## 1. 修正

之前 u 模型错误地使用了：

```
wheelbase, arm_t, arm_w, a_ratio, c_ratio, n, compliance
```

其中 a/c/n 是机身参数，不应作为机架 u 的输入。

改为：

```
u_frame = f(wheelbase, arm_t, arm_w, D, compliance)
```

D 在固定 D=60 时被 train_surrogate 自动去掉，实际模型：

```
wheelbase, arm_t, arm_w, compliance
```

同时：

- mass 仍用全部 8 个变量；
- Cd 仍用 a/c/n。

## 2. 结果

| 模型 | CV MedAPE | CV P90 | holdout MedAPE | holdout P90 | holdout max |
|---|---:|---:|---:|---:|---:|
| 旧 6D（含 a/c/n） | 5.86% | 14.97% | 8.45% | 31.44% | 60.27% |
| **机架变量** | **5.73%** | 15.19% | **7.44%** | 31.26% | **56.95%** |

## 3. 结论

1. 用户指出的参数化问题是正确的；
2. 去掉 a/c/n 后，平均和最大误差都有小幅改善；
3. 但尾部仍 31%/57%，没有质变；
4. 说明：
   - a/c/n 确实是冗余维度；
   - 但 u 尾部不是单纯维度问题；
   - 机架 3–4 维函数本身仍不平滑/数据覆盖不足。

## 4. 架构

```
u_frame  = f(wheelbase, arm_t, arm_w, D, compliance)
mass     = f(L,D,wheelbase,a,c,n,arm_t,arm_w)
Cd       = f(a,c,n)
```

这是正确的子系统拆分；旧的“u 用 8 变量”不再使用。

## 5. 下一步

- 用机架变量模型重新跑 Pareto；
- 若仍不达标，不再加维度；
- 或 u 做鲁棒约束。
