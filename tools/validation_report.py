# -*- coding: utf-8 -*-
"""优化后 FEA 复核报告：把代理预测与 FEA 真值按设计键配对，报 u / C / mass 误差。

对应流程（workflow/engine.py validate 的独立版本，便于手工跑/复现）：
  validate_pareto.py --models  →  validation_points.csv（含 *_mu/_sd/_lcb）
  aircraft.py --from-csv       →  runs/manifest.json
  run_frames_batch.py          →  runs/fea_results.csv
  empirical_cd.py              →  runs/cd_empirical.csv
  → 本脚本

口径（P0-2 的教训）：
  * 按 8 维设计键连接，不按行 zip；
  * 点误差只用 μ，LCB 覆盖率单独统计；
  * 绝对误差用 FEA 真值做分母，C 的真值 = u_true / F_net(true)。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "surrogate"), os.path.join(ROOT, "workflow")):
    if p not in sys.path:
        sys.path.insert(0, p)

import physics  # noqa: E402

ALL8 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
# fea_results.csv 没有 n 列（FIELDS 里就没有），所以配对键只用这 7 维
K7 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "arm_t", "arm_w"]


def key(d):
    return tuple(round(float(d[k]), 5) for k in K7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="validation_points.csv")
    ap.add_argument("--fea", required=True, help="fea_results.csv")
    ap.add_argument("--cd", default="", help="cd_empirical.csv（可选）")
    ap.add_argument("--out", default="", help="输出 JSON")
    args = ap.parse_args()

    pred = list(csv.DictReader(open(args.pred, encoding="utf-8-sig")))
    # 用"容差最近邻"配对：建模 CSV 用 %.6g 写出，与 Pareto 全精度值有 ~1e-6 的
    # 尾数差，直接取整哈希会全部配不上（这正是 P0-2 那类配错/配不上的变体）。
    acts = [r for r in csv.DictReader(open(args.fea, encoding="utf-8-sig"))
            if str(r.get("ok", "")).lower() == "true"]
    tol = 5e-4

    def match(p):
        best, bd = None, 9e9
        for a in acts:
            d = max(abs(float(p[k]) - float(a[k])) / max(abs(float(p[k])), 1e-9)
                    for k in K7)
            if d < bd:
                best, bd = a, d
        return best if bd <= tol else None
    # Cd 用解析公式重算（与 cd_empirical.csv 同一公式，且该 CSV 缺 wheelbase 列）
    def cd_of(r):
        return physics.analytic_cd(r)

    rows, unmatched = [], []
    for p in pred:
        a = match(p)
        if a is None:
            unmatched.append({k: p[k] for k in ALL8})
            continue
        u_true = float(a["u_avg_mm"])
        f_true = float(a["F_net_N"])
        c_true = physics.compliance_mm_per_n(u_true, f_true)
        u_mu = float(p.get("u_avg_mm_mu") or p["u_avg_mm"])
        c_mu = float(p.get("u_over_F_mu") or p["u_over_F"])
        m_mu = float(p.get("mass_total_g_mu") or p["mass_total_g"])
        rows.append({
            "reason": p.get("reason"),
            "arm_t": float(p["arm_t"]), "wheelbase": float(p["wheelbase"]),
            "u_true": round(u_true, 6), "u_pred": round(u_mu, 6),
            "u_err_pct": round(100 * (u_mu - u_true) / u_true, 2),
            "C_true": round(c_true, 6), "C_pred": round(c_mu, 6),
            "C_err_pct": round(100 * (c_mu - c_true) / c_true, 2),
            "C_lcb": (round(float(p["u_over_F_lcb"]), 6) if p.get("u_over_F_lcb") else None),
            "mass_true": float(a["mass_total_g"]), "mass_pred": round(m_mu, 3),
            "mass_err_pct": round(100 * (m_mu - float(a["mass_total_g"])) / float(a["mass_total_g"]), 2),
            "Cd_true": round(cd_of(p), 6),
            "Cd_true_empirical": round(cd_of(p), 6),
            "Cd_pred": round(float(p["Cd_mu"]), 6) if p.get("Cd_mu") else None,
            "nodes": a.get("nodes"), "elems": a.get("elems"),
        })

    def stats(vals):
        if not vals:
            return None
        a = np.abs(np.asarray(vals, float))
        return {"n": int(len(a)), "median_abs": round(float(np.median(a)), 2),
                "max_abs": round(float(a.max()), 2)}

    lcb = [r for r in rows if r["C_lcb"] is not None]
    rep = {"n_pred": len(pred), "n_joined": len(rows), "points": rows,
           "u_err": stats([r["u_err_pct"] for r in rows]),
           "C_err": stats([r["C_err_pct"] for r in rows]),
           "mass_err": stats([r["mass_err_pct"] for r in rows]),
           "C_lcb_points": len(lcb),
           "C_lcb_coverage": (round(sum(1 for r in lcb if r["C_lcb"] <= r["C_true"])
                                    / len(lcb), 3) if lcb else None),
           "unmatched": unmatched}
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(rep, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print(f"{'点':<9}{'arm_t':>7}{'wb':>7}{'u_true':>11}{'u_pred':>11}{'u_err':>9}"
          f"{'C_true':>11}{'C_pred':>11}{'C_err':>9}{'mass_err':>10}")
    for r in rows:
        print(f"{str(r['reason']):<9}{r['arm_t']:7.2f}{r['wheelbase']:7.0f}"
              f"{r['u_true']:11.5f}{r['u_pred']:11.5f}{r['u_err_pct']:8.2f}%"
              f"{r['C_true']:11.6f}{r['C_pred']:11.6f}{r['C_err_pct']:8.2f}%"
              f"{r['mass_err_pct']:9.2f}%")
    print(f"\nu 误差   : {rep['u_err']}")
    print(f"C 误差   : {rep['C_err']}")
    print(f"mass 误差: {rep['mass_err']}")
    print(f"LCB 覆盖 : {rep['C_lcb_coverage']} ({rep['C_lcb_points']} 点)")
    if unmatched:
        print(f"未匹配 {len(unmatched)} 点")
    if args.out:
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
