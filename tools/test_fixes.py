# -*- coding: utf-8 -*-
"""修复项回归测试（不依赖 FEA/ANSYS，几秒跑完）。

覆盖：
  P0-1 物理量：F_net 与 FEA 记录一致；C = u/F 严格成立
  P0-2 设计键配对：打乱行序后仍能正确匹配（旧 zip 会错配）
  P0-3 HV 归一化：固定参考让不同前沿可比较；自身归一化会随前沿变化
  P0-5 u_avg 缺失不再静默回退
  P1-6 分块 CV 与随机 CV 产生不同划分
  P1-7 批量 LHS 每维每层恰好一个点（单点 LHS 做不到）
  P3-16 跨度大的目标轴用对数归一化
  P3-15 σ 校准系数
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "surrogate"),
          os.path.join(ROOT, "optimization"), os.path.join(ROOT, "sampling")):
    if p not in sys.path:
        sys.path.insert(0, p)

FAIL = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not cond:
        FAIL.append(name)


def test_physics():
    import physics
    rows = list(csv.DictReader(open(os.path.join(
        ROOT, "out/corner_stage3/registry/fea_results.csv"), encoding="utf-8-sig")))
    rows = [r for r in rows if str(r.get("ok", "")).lower() == "true"]
    d = max(abs(float(r["F_net_N"]) - physics.net_force_n(float(r["mass_total_g"])))
            for r in rows)
    check("P0-1 F_net 与 FEA 记录一致", d < 1e-3, f"max|ΔF|={d:.2e} N")
    u = np.array([float(r["u_avg_mm"]) for r in rows])
    F = np.array([float(r["F_net_N"]) for r in rows])
    C = np.array([physics.compliance_mm_per_n(a, b) for a, b in zip(u, F)])
    check("P0-1 C·F 还原 u", np.allclose(C * F, u, rtol=1e-12))
    check("P2-11 L_eff 用 fix_r=50", abs(physics.leff_mm(300) - 100.0) < 1e-9
          and abs(physics.beam_compliance(100, 20, 5) -
                  (4 * 100 ** 3 / (3500 * 20 * 125))) < 1e-9)


def test_key_join():
    designs = [{"L": 300, "D": 60, "wheelbase": 200 + i, "a_ratio": .2,
                "c_ratio": .2, "n": 2.0, "arm_t": 6, "arm_w": 20} for i in range(6)]
    keys = [tuple(round(float(d[k]), 5) for k in
                  ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"])
            for d in designs]
    act = list(reversed(designs))
    akey = {tuple(round(float(d[k]), 5) for k in
                  ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]): d
            for d in act}
    ok = all(akey[k]["wheelbase"] == d["wheelbase"] for k, d in zip(keys, designs))
    check("P0-2 行序打乱后按设计键仍正确配对", ok)
    # 旧 zip 行为：直接配对会把设计 0 和设计 5 配到一起
    old_wrong = any(p["wheelbase"] != a["wheelbase"]
                    for p, a in zip(designs, act))
    check("P0-2 旧 zip 确实会错配（对照组）", old_wrong)


def test_hv_normalization():
    import evaluate as ev
    F1 = np.array([[1.0, 1.0], [2.0, 0.5]])
    F2 = np.array([[10.0, 10.0], [20.0, 5.0]])   # 同形不同量级
    ideal = np.array([0.5, 0.2]); nadir = np.array([25.0, 12.0])
    n1 = ev.objmod.normalize(F1, ideal, nadir, None)
    n2 = ev.objmod.normalize(F2, ideal, nadir, None)
    check("P0-3 固定参考下不同前沿的归一化可比较",
          not np.allclose(n1, n2) and np.all((n1 >= 0) & (n1 <= 1)))
    # 自身归一化：两套点各自 [0,1]，形状被抹平
    self1 = ev.objmod.normalize(F1, F1.min(0), F1.max(0), None)
    self2 = ev.objmod.normalize(F2, F2.min(0), F2.max(0), None)
    check("P0-3 自身归一化会把量级差异抹掉（这就是不可比的原因）",
          np.allclose(self1, self2))


def test_log_axis():
    F = np.array([[1.0, 1e-4], [2.0, 1e-2], [3.0, 1.0]])
    import objectives as om
    m = om.log_mask_for(F)
    check("P3-16 跨 4 个数量级的目标轴自动取对数", bool(m[1]) and not bool(m[0]))
    lin = om.normalize(F, F.min(0), F.max(0), None)
    lg = om.normalize(F, F.min(0), F.max(0), m)
    check("P3-16 对数归一化让第二轴不再退化到 0",
          lg[1, 1] > 0.4 and lin[1, 1] < 0.05,
          f"log={lg[1,1]:.3f} lin={lin[1,1]:.4f}")


def test_lhs():
    from lhs import jittered_lhs
    rng = np.random.default_rng(0)
    n, d = 30, 4
    U = jittered_lhs(n, d, rng)
    ok = True
    for j in range(d):
        bins = np.floor(U[:, j] * n).astype(int)
        ok &= (len(np.unique(bins)) == n)
    check("P1-7 批量 LHS 每维每层恰好一个点", ok)
    # 单点 LHS == 均匀随机（对照）
    from scipy.stats import qmc
    one = [qmc.LatinHypercube(d=1, seed=s).random(1)[0, 0] for s in range(200)]
    check("P1-7 单点 LHS 与均匀随机不可区分（对照组）",
          abs(np.mean(one) - 0.5) < 0.1 and np.std(one) > 0.2)


def test_u_fallback():
    import train_surrogate as ts
    row = {"u_max_mm": "0.5", "ok": "true"}
    u, fb = ts._u_from_row(row, "c0", strict=True)
    check("P0-5 u_avg 缺失时严格模式返回 None（不回退）", u is None and fb is False)
    u2, fb2 = ts._u_from_row(row, "c0", strict=False)
    check("P0-5 显式允许时才回退，并打标记", u2 == 0.5 and fb2 is True)


def test_blocked_cv():
    import train_surrogate as ts

    class A:
        seed = 0; cv_folds = 3; cv_repeats = 1; n_restart = 1
        _block_idx = [0]
    X = np.column_stack([np.linspace(0, 1, 30), np.zeros(30)])
    y = X[:, 0] ** 2
    b = ts._blocks(X, [0], 3)
    rng = np.random.default_rng(0)
    idx = rng.permutation(30)
    r = list(np.array_split(idx, 3))
    check("P1-6 分块 CV 的每折是连续区间（随机 CV 不是）",
          all(np.ptp(np.sort(g)) < 15 for g in b)
          and any(np.ptp(np.sort(g)) > 15 for g in r))


def test_sigma():
    import train_surrogate as ts
    rng = np.random.default_rng(0)
    sd = np.full(200, 0.1)
    err = rng.normal(0, 0.25, 200)
    y = 1 + err
    yhat = np.ones(200)
    cal = ts._sigma_calibration(np.asarray(y), yhat, sd)
    check("P3-15 σ 校准系数 ≈ 2.5（真实误差/模型 sd）",
          cal is not None and abs(cal["k"] - 2.5) < 0.3, f"k={cal and cal['k']}")


def test_engine_join():
    from workflow.engine import join_validation
    def mk(i):
        return {"L": 300, "D": 60, "wheelbase": 200 + i, "a_ratio": .2,
                "c_ratio": .2, "n": 2.0, "arm_t": 6.0 + i, "arm_w": 20}
    pred = []
    for i in range(4):
        d = mk(i)
        pred.append({**{k: str(v) for k, v in d.items()}, "reason": "knee",
                     "u_avg_mm": "1.0", "mass_total_g": "400.0",
                     "u_avg_mm_mu": str(0.1 * (i + 1)),
                     "mass_total_g_mu": "400.0", "u_avg_mm_lcb": "0.05"})
    act = []
    for i in (3, 1, 0):                    # 乱序，且缺 i=2
        d = mk(i)
        act.append({**{k: str(v) for k, v in d.items()}, "ok": "True",
                    "u_avg_mm": "0.1", "mass_total_g": "400.0"})
    act.append({**{k: str(v) for k, v in mk(9).items()}, "ok": "False",
                "u_avg_mm": "9", "mass_total_g": "9"})
    rep = join_validation(pred, act, u_accept_pct=50, mass_accept_pct=10)
    check("P0-2 engine.validate 按设计键配对（乱序+缺失）",
          rep["n_joined"] == 3 and rep["n_unmatched"] == 1)
    errs = {round(r["u_pred_mu"], 3): r["u_err"] for r in rep["points"]}
    check("P0-2 点误差用 μ 而不是 LCB",
          all(abs(errs[0.1 * (i + 1)] - (0.1 * (i + 1) - 0.1) / 0.1 * 100) < 0.5
              for i in (0, 1, 3)), str(errs))
    check("P0-2 LCB 覆盖率单列统计", rep["lcb_points"] == 3
          and rep["lcb_coverage"] is not None)
    # 造一个与真实链路一致的差异：择点值是全精度，FEA 侧是 %.6g 截断后的值
    pred2 = [{**{k: v for k, v in p.items()},
              "wheelbase": str(float(p["wheelbase"]) + 0.0003134),
              "a_ratio": str(float(p["a_ratio"]) + 1.2e-7)}
             for p in pred]
    act2 = [{k: (f"{float(v):.6g}" if k in ("wheelbase", "a_ratio", "arm_t", "arm_w") else v)
             for k, v in a.items()} for a in act if str(a.get("ok")) == "True"]
    rep2 = join_validation(pred2, act2, u_accept_pct=50)
    check("P0-2 容忍 CSV %.6g 截断（真实链路的下标差）",
          rep2["n_joined"] == 3 and rep2["n_unmatched"] == 1,
          f"joined={rep2['n_joined']} unmatched={rep2['n_unmatched']}")


def test_feasibility_rate():
    from optimization.nsga2 import feasibility_stats
    cv = np.array([0.0, 0.0, 1e-9, 0.3, 0.0])
    st = feasibility_stats([0, 1, 2, 3], cv, cv)
    check("P0-4 可行率分母是第 1 层全部解，不是过滤后的解",
          st["front0"] == 4 and st["front0_feasible"] == 2
          and abs(st["rate"] - 0.5) < 1e-9 and st["front0_infeasible"] == 2,
          str(st))
    all_bad = feasibility_stats([0, 1], np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    check("P0-4 全部不可行时返回 0% 而不是崩/报 100%",
          all_bad["rate"] == 0.0 and all_bad["front0_infeasible"] == 2)


def main():
    test_physics()
    test_key_join()
    test_hv_normalization()
    test_log_axis()
    test_lhs()
    test_u_fallback()
    test_blocked_cv()
    test_sigma()
    test_engine_join()
    test_feasibility_rate()
    print()
    if FAIL:
        print(f"失败 {len(FAIL)} 项：{FAIL}")
        sys.exit(1)
    print("全部通过")


if __name__ == "__main__":
    main()
