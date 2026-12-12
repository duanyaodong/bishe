# -*- coding: utf-8 -*-
"""一次性 maximin 最优拉丁超立方 DoE（expanded 默认）。

从 20000 个 LHS 候选里过滤 13 条硬约束，再用 maximin 贪心选 n 个点；
不依赖已有样本，保证整套 DoE 是一次生成的。
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import qmc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "sampling"))
import doe  # noqa: E402
import geom_guard  # noqa: E402

ALL8 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
FREE = ["wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]


def feasible(row):
    s = {"L": row["L"], "D": row["D"], "W": row["wheelbase"],
         "Ka": row["a_ratio"], "Kc": row["c_ratio"], "n": row["n"],
         "arm_t": row["arm_t"], "arm_w": row["arm_w"]}
    return geom_guard.check(s).get("ok", False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--candidates", type=int, default=20000)
    ap.add_argument("--L", type=float, default=300.0)
    ap.add_argument("--D", type=float, default=60.0)
    ap.add_argument("--bounds-profile", default="certified",
                    choices=["original", "expanded", "process", "certified"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    prof = doe.PROFILES[args.bounds_profile]
    lo = np.array([prof[f][0] for f in FREE], float)
    hi = np.array([prof[f][1] for f in FREE], float)
    span = hi - lo
    U = qmc.LatinHypercube(d=len(FREE), seed=args.seed).random(args.candidates)
    X = lo + U * span
    keep = []
    for x in X:
        row = {f: float(v) for f, v in zip(FREE, x)}
        row.update({"L": args.L, "D": args.D})
        if feasible(row):
            keep.append(x)
    if len(keep) < args.n:
        raise SystemExit(f"可行候选不足：{len(keep)} < {args.n}")
    Xk = np.array(keep)
    Uk = (Xk - lo) / span

    # 最远点贪心（从离中心最远的点开始）
    cen = np.full(len(FREE), 0.5)
    d0 = ((Uk - cen) ** 2).sum(axis=1)
    first = int(np.argmax(d0))
    selected = [first]
    dmin = ((Uk - Uk[first]) ** 2).sum(axis=1)
    dmin[first] = -1
    for _ in range(args.n - 1):
        i = int(np.argmax(dmin))
        selected.append(i)
        dmin = np.minimum(dmin, ((Uk - Uk[i]) ** 2).sum(axis=1))
        dmin[selected] = -1

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=ALL8)
        w.writeheader()
        for i in selected:
            row = {k: round(float(v), 6) for k, v in zip(FREE, Xk[i])}
            row.update({"L": args.L, "D": args.D})
            w.writerow({k: row[k] for k in ALL8})
    print(f"[clean-doe] {args.n} 点，可行候选 {len(keep)}/{args.candidates} -> {args.out}")


if __name__ == "__main__":
    main()
