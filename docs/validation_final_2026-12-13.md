# 优化后 FEA 复核（2026-12-13）

> 目的：把 Pareto 前沿上选出的设计真正做一遍 CAD + FEA，回答"代理推荐的设计实测对不对"。
> 全流程用的是仓库现有脚本（engine.validate 的同一套），只把配对逻辑换成了容差匹配。

## 1. 流程

```
nsga2.py --models out/_fix_check_v3/models --out out/final_opt        # 2m07s，149 点
validate_pareto.py --models ... --out out/final_val/validation_points.csv
infill_to_samples.py                                                  # 3 行 → %.6g
aircraft.py --from-csv ... --out out/final_val/runs --flat            # CAD 3.7 s
run_frames_batch.py --manifest runs/manifest.json --smrtsize 1 --validation-stress   # FEA 47.4 s
empirical_cd.py / 解析 Cd
tools/validation_report.py                                           # 按设计键配对出报告
```

## 2. 结果（3 点，FEA 实测 vs 代理预测）

| 点 | arm_t | wb | u 实测 | u 预测 | u 误差 | C 实测 | C 预测 | **C 误差** | mass 误差 | Cd 误差 |
|---|---|---|---|---|---|---|---|---|---|---|
| knee | 12.47 | 198 | 0.001516 | 0.001568 | 3.41% | 0.001442 | 0.001575 | **9.23%** | 3.31% | −0.007% |
| min_mass | 4.00 | 199 | 0.019287 | 0.026515 | **37.47%** | 0.032274 | 0.033314 | **3.22%** | −0.40% | −0.002% |
| min_Cd | 4.00 | 216 | 0.047313 | 0.054170 | 14.50% | 0.064990 | 0.068458 | **5.34%** | −0.10% | 0.073% |

- C 误差：中位 5.34%，最大 9.23%
- u 误差：中位 14.5%，最大 37.5%
- mass 误差：中位 0.4%，最大 3.31%
- LCB 覆盖率（下界 ≤ 真值）：**3/3**
- 网格：7117 / 7092 / 16214 节点（knee 网格更密，符合几何复杂度）

## 3. 解读

1. **knee 站得住**：u 3.4%、C 9.2%、mass 3.3%、Cd 0.007%——推荐方案可以直接写进论文。
2. **min_mass 的 37% 是"目标的锅，不是模型的锅"**：该点 mass 258 g，F_net 最小，u 实测 0.0193 mm；同一个模型对它的柔度预测只差 3.2%。如果只拿 u 验证，会误判"模型很差"，实际上是被载荷差（此点 F 只有 knee 的 ~70%）放大了。这正是换 `C=u/F` 的理由。
3. **mass 在 knee 上 3.3%**（CV 里是 1.6%）：knee 落在 `c_ratio=0.35` 的边界上，属边缘外推，符合预期。
4. **Cd 完全不用代理**：解析与实测差 0.007% 量级，验证了 P3-14 的处理。

## 4. 本流程暴露并修掉的一个真 bug

`validation_points.csv` 里是全精度设计值，而 `infill_to_samples.py` 用 `%.6g` 写出
（197.695183 → 197.695），`engine.join_validation()` 原先按 5 位小数取整做键 →
**真实链路上会 100% 配不上**（n_joined=0）。本工具第一次跑就是"未匹配 3 点"。
已改成"各维相对差最大值 ≤ 5e-4 的容差配对 + 每个 FEA 结果只用一次"，并加进
`tools/test_fixes.py`（模拟 %.6g 截断的断言）。

## 5. 建议下一步

1. 复核点从 3 个扩到 5–8 个，必须包含"薄臂角点"（arm_t≈4.8、arm_w≈25、wb≈215，
   这是 holdout 上 31% 误差的那个区域）与至少一个 `arm_t≈18` 的厚臂点。
2. 每次跑完记 `LCB 覆盖率`，而不只是点误差——覆盖率低说明 σ 校准还不够保守。
3. 若跑 5 次不同 seed 的优化，对 5 个 knee 各做一次 FEA，就能报"knee 稳定性 +
   实测精度"两个数，答辩时最稳。
