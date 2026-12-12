# -*- coding: utf-8 -*-
"""在已有样本基础上，用 maximin 补 N 个空间填充点（固定参数保持不变）。"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import qmc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "sampling"))
import doe  # noqa: E402
import geom_guard  # noqa: E402

ALL8 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
FREE = ["wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]


def ok(row):
    s = {"L": row["L"], "D": row["D"], "W": row["wheelbase"],
         "Ka": row["a_ratio"], "Kc": row["c_ratio"], "n": row["n"],
         "arm_t": row["arm_t"], "arm_w": row["arm_w"]}
    return geom_guard.check(s).get("ok", False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--candidates", type=int, default=20000)
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bounds-profile", default="certified",
                    choices=["original", "expanded", "process", "certified"])
    args = ap.parse_args()

    man = json.load(open(args.manifest, encoding="utf-8-sig"))
    designs = [c["design"] for c in man.get("cases", []) if c.get("ok")]
    if not designs:
        raise SystemExit("manifest 没有可用 design")
    fixed = {k: float(designs[0][k]) for k in ("L", "D")}
    for d in designs:
        for k, v in fixed.items():
            if abs(float(d[k]) - v) > 1e-9:
                raise SystemExit(f"{k} 不是常数，无法用固定参数补点")

    profile = doe.PROFILES[args.bounds_profile]
    lo = np.array([profile[f][0] for f in FREE], float)
    hi = np.array([profile[f][1] for f in FREE], float)
    span = hi - lo
    Xex = np.array([[float(d[f]) for f in FREE] for d in designs], float)
    Xexn = (Xex - lo) / span

    U = qmc.LatinHypercube(d=len(FREE), seed=args.seed).random(args.candidates)
    Xc = lo + U * span
    keep = []
    for x in Xc:
        row = {f: float(v) for f, v in zip(FREE, x)}
        row.update(fixed)
        if ok(row):
            keep.append(x)
    if len(keep) < args.n:
        raise SystemExit(f"可行候选不足：{len(keep)} < {args.n}")
    Xk = np.array(keep)
    Uk = (Xk - lo) / span

    d_ex = cdist(Uk, Xexn).min(axis=1)
    selected = []
    d_sel = np.full(len(Xk), np.inf)
    for _ in range(args.n):
        s = np.minimum(d_ex, d_sel)
        s[selected] = -1
        i = int(np.argmax(s))
        selected.append(i)
        d_sel = np.minimum(d_sel, cdist(Uk[i:i + 1], Uk)[0])

    rows = []
    for i in selected:
        row = {f: round(float(v), 6) for f, v in zip(FREE, Xk[i])}
        row.update({k: round(v, 6) for k, v in fixed.items()})
        rows.append(row)

    out = os.path.abspath(args.out or os.path.join(os.path.dirname(args.manifest), "samples_extra.csv"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=ALL8)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in ALL8})
    print(f"[extra] {len(rows)} 点 -> {out}")
    print(f"[extra] 固定 {fixed}；可行候选 {len(keep)}/{args.candidates}")


if __name__ == "__main__":
    main()
