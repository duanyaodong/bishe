# -*- coding: utf-8 -*-
"""根据 error_map 的 bad_regions，在高误差区域做局部 maximin DoE。"""
import argparse
import csv
import json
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


def ok(row):
    s = {"L": row["L"], "D": row["D"], "W": row["wheelbase"],
         "Ka": row["a_ratio"], "Kc": row["c_ratio"], "n": row["n"],
         "arm_t": row["arm_t"], "arm_w": row["arm_w"]}
    return geom_guard.check(s).get("ok", False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--error-map", required=True)
    ap.add_argument("--response", default="u_avg_mm")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--pad", type=float, default=0.10, help="区域边界外扩比例")
    ap.add_argument("--bounds-profile", default="certified",
                    choices=["original", "expanded", "process", "certified"])
    ap.add_argument("--L", type=float, default=300.0)
    ap.add_argument("--D", type=float, default=60.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    em = json.load(open(args.error_map, encoding="utf-8"))
    regs = em.get("responses", {}).get(args.response, {}).get("bad_regions", [])
    if not regs:
        raise SystemExit(f"{args.response} 没有 bad_regions")
    prof = doe.PROFILES[args.bounds_profile]

    # 每个变量只取误差最大的分箱，避免并集成全范围
    best = {}
    for r in regs:
        f = r["feature"]
        if f not in FREE:
            continue
        if f not in best or r.get("MedAPE", 0) > best[f].get("MedAPE", 0):
            best[f] = r
    region = {f: [float(r["lo"]), float(r["hi"])] for f, r in best.items()}

    box = {}
    for f in FREE:
        lo, hi = prof[f]
        if f in region:
            a, b = region[f]
            pad = (b - a) * args.pad
            lo, hi = max(lo, a - pad), min(hi, b + pad)
        box[f] = [lo, hi]

    lo = np.array([box[f][0] for f in FREE], float)
    hi = np.array([box[f][1] for f in FREE], float)
    span = hi - lo
    U = qmc.LatinHypercube(d=len(FREE), seed=args.seed).random(max(args.n * 30, 500))
    X = lo + U * span
    keep = []
    for x in X:
        row = {f: float(v) for f, v in zip(FREE, x)}
        row.update({"L": args.L, "D": args.D})
        if ok(row):
            keep.append(x)
    if len(keep) < args.n:
        raise SystemExit(f"局部可行样本不足：{len(keep)} < {args.n}")
    Xk = np.array(keep)
    Uk = (Xk - lo) / span

    first = 0
    selected = [first]
    dmin = ((Uk - Uk[first]) ** 2).sum(axis=1)
    dmin[first] = -1
    for _ in range(args.n - 1):
        i = int(np.argmax(dmin))
        selected.append(i)
        dmin = np.minimum(dmin, ((Uk - Uk[i]) ** 2).sum(axis=1))
        dmin[selected] = -1

    out = os.path.abspath(args.out or os.path.join(os.path.dirname(args.error_map),
                                                   "local_samples.csv"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=ALL8)
        w.writeheader()
        for i in selected:
            row = {f: round(float(v), 6) for f, v in zip(FREE, Xk[i])}
            row.update({"L": args.L, "D": args.D})
            w.writerow({k: row[k] for k in ALL8})
    spec = {"error_map": os.path.abspath(args.error_map), "response": args.response,
            "regions": regs, "box": box, "n": args.n, "out": out}
    with open(os.path.join(os.path.dirname(out), "local_spec.json"), "w",
              encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=2)
    print(f"[local_doe] {args.n} 点；区域 {region} -> {out}")


if __name__ == "__main__":
    main()
