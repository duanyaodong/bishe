# -*- coding: utf-8 -*-
"""Pareto 前沿健康检查：边界聚集是"本来就该如此"还是"优化器出错"。

回答四件事（对应 review 里 boundary_ratio 的误用）：
  1. 逐变量贴边计数（分上下侧）—— 不是只看"任一变量贴边"的粗比例；
  2. 目标×变量单调性 —— 随机可行点上算 Spearman：
     若某变量只被一个目标单向偏好（没有反向目标），贴边是必然的（目标冗余）；
  3. 局部最优检验 —— 对每个贴边变量向内挪 2%/5%/10%，看能否被支配改进；
     能被改进说明贴边是 SBX 裁剪/未收敛的伪影，不能改进说明是真最优；
  4. 约束与域检查 —— 贴边点是否可行、最紧约束余量、是否落在训练域外。

用法：
  python tools/front_health.py --pareto out/final_opt/pareto_front.csv ^
      --models out/_fix_check_v3/models --objectives mass_total_g,u_over_F,Cd
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "surrogate"), os.path.join(ROOT, "optimization"),
          os.path.join(ROOT, "sampling")):
    if p not in sys.path:
        sys.path.insert(0, p)

import doe  # noqa: E402
import geom_guard  # noqa: E402
import objectives as om  # noqa: E402

V = ["wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
TOL = 1e-6


def base_row(r):
    d = {"L": 300.0, "D": 60.0}
    d.update({v: float(r[v]) for v in V})
    return d


def check_ok(d):
    s = {"L": d["L"], "D": d["D"], "W": d["wheelbase"], "Ka": d["a_ratio"],
         "Kc": d["c_ratio"], "n": d["n"], "arm_t": d["arm_t"], "arm_w": d["arm_w"]}
    return geom_guard.check(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pareto", required=True)
    ap.add_argument("--models", default="")
    ap.add_argument("--objectives", default="mass_total_g,u_over_F,Cd")
    ap.add_argument("--bounds-profile", default="expanded")
    ap.add_argument("--lcb-k", type=float, default=0.0,
                    help="按优化时的 LCB 口径评估（0=纯均值）；贴边检验建议用 0")
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    objs = [s.strip() for s in args.objectives.split(",") if s.strip()]
    B = doe.PROFILES[args.bounds_profile]
    rows = list(csv.DictReader(open(args.pareto, encoding="utf-8-sig")))
    rep = {"pareto": os.path.abspath(args.pareto), "n": len(rows),
           "bounds_profile": args.bounds_profile, "objectives": objs}

    # ---- 1) 逐变量贴边
    per = {}
    for v in V:
        lo, hi = B[v]
        x = np.array([float(r[v]) for r in rows])
        per[v] = {"lo": lo, "hi": hi,
                  "n_lo": int(np.sum(np.abs(x - lo) <= TOL)),
                  "n_hi": int(np.sum(np.abs(x - hi) <= TOL))}
    hit_any = sum(1 for r in rows
                  if any(abs(float(r[v]) - B[v][s]) <= TOL for v in V for s in (0, 1)))
    rep["boundary_ratio"] = round(hit_any / max(1, len(rows)), 4)
    rep["per_var"] = per

    # ---- 4a) 可行性 / 约束余量 / 去重
    slacks, viol = [], 0
    for r in rows:
        res = check_ok(base_row(r))
        if not res.get("ok"):
            viol += 1
        t = res.get("tightest") or {}
        if t.get("slack") is not None:
            slacks.append(float(t["slack"]))
    F = np.array([[float(r[o]) for o in objs] for r in rows])
    rep["infeasible"] = viol
    rep["unique_objectives"] = int(len(np.unique(np.round(F, 9), axis=0)))
    rep["tightest_slack_median"] = round(float(np.median(slacks)), 6) if slacks else None
    rep["n_points_near_constraint"] = int(sum(1 for s in slacks if s < 1e-3))

    # ---- 2) 单调性（随机可行点上）
    if args.models:
        rng = np.random.default_rng(0)
        lo = np.array([B[v][0] for v in V]); hi = np.array([B[v][1] for v in V])
        cand = lo + (hi - lo) * rng.random((args.samples * 4, len(V)))
        X = []
        for u in cand:
            d = {"L": 300.0, "D": 60.0}
            d.update(dict(zip(V, u)))
            if check_ok(d).get("ok"):
                X.append(d)
            if len(X) >= args.samples:
                break
        models = om.load_models(args.models)
        ev = om.evaluate(models, X, objs, lcb_k=0.0, lcb_targets=[],
                         analytic={o: om.physics.analytic_cd for o in objs if o == "Cd"})
        mono = {}
        for j, v in enumerate(V):
            x = np.array([d[v] for d in X])
            mono[v] = {}
            for k, o in enumerate(objs):
                rho = spearmanr(x, ev["mu"][:, k]).statistic
                mono[v][o] = round(float(rho), 3)
        rep["monotonicity"] = mono
        rep["n_random_samples"] = len(X)

        # ---- 3) 局部最优检验
        scales = om.sigma_scales(args.models) if args.lcb_k else {}
        lcb_targets = om.NOISY_TARGETS if args.lcb_k else []
        Y0 = om.evaluate(models, [base_row(r) for r in rows], objs,
                         lcb_k=args.lcb_k, lcb_targets=lcb_targets,
                         analytic={o: om.physics.analytic_cd for o in objs if o == "Cd"},
                         scales=scales)["Y"]
        n_hit = n_improv = 0
        details = []
        for i, r in enumerate(rows):
            for v in V:
                lo_v, hi_v = B[v]
                span = hi_v - lo_v
                x = float(r[v])
                step = None
                if abs(x - lo_v) <= TOL:
                    step = +1
                elif abs(x - hi_v) <= TOL:
                    step = -1
                if step is None:
                    continue
                n_hit += 1
                better = False
                for frac in (0.02, 0.05, 0.10):
                    d = base_row(r); d[v] = x + step * frac * span
                    if not check_ok(d).get("ok"):
                        continue
                    Y1 = om.evaluate(models, [d], objs, lcb_k=args.lcb_k,
                                     lcb_targets=lcb_targets,
                                     analytic={o: om.physics.analytic_cd
                                               for o in objs if o == "Cd"},
                                     scales=scales)["Y"][0]
                    if np.all(Y1 <= Y0[i] + 1e-12) and np.any(Y1 < Y0[i] - 1e-12):
                        better = True
                        break
                if better:
                    n_improv += 1
                    details.append({"idx": i, "var": v})
        rep["bound_hits"] = n_hit
        rep["bound_hits_improvable_inward"] = n_improv
        rep["improvable_frac"] = round(n_improv / max(1, n_hit), 4)
        rep["improvable_details"] = details[:20]

    # ---- 结论
    verdict = []
    if rep.get("infeasible"):
        verdict.append(f"{rep['infeasible']} 个前沿点不可行（应排查）")
    if rep.get("improvable_frac") is not None:
        f = rep["improvable_frac"]
        verdict.append("贴边点可向内改进比例 %.0f%% → %s" % (
            100 * f, "优化器伪影嫌疑大" if f > 0.10 else "贴边是真最优，不是裁剪/未收敛伪影"))
    for v, d in per.items():
        if d["n_lo"] + d["n_hi"] > 0:
            verdict.append(f"{v}: 贴边 lo={d['n_lo']} hi={d['n_hi']}")
    rep["verdict"] = verdict

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(rep, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print(f"[front] {len(rows)} 点；粗边界率 {rep['boundary_ratio']:.1%}；"
          f"不可行 {rep['infeasible']}；去重目标 {rep['unique_objectives']}")
    print(f"{'var':<11}{'n_lo':>6}{'n_hi':>6}   单调性(ρ)")
    for v in V:
        mono = rep.get("monotonicity", {}).get(v, {})
        ms = "  ".join(f"{o}={mono[o]:+.2f}" for o in objs if o in mono)
        print(f"{v:<11}{per[v]['n_lo']:>6}{per[v]['n_hi']:>6}   {ms}")
    if "bound_hits" in rep:
        print(f"[front] 贴边变量 {rep['bound_hits']} 个，向内扰动可被支配改进 "
              f"{rep['bound_hits_improvable_inward']} 个"
              f"（{rep['improvable_frac']:.0%}）")
    print("[front] 结论：")
    for v in rep["verdict"]:
        print("   - " + v)
    if args.out:
        print(f"[front] -> {args.out}")


if __name__ == "__main__":
    main()
