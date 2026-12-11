# -*- coding: utf-8 -*-
"""在指定 arm_t 带内补点（采样覆盖不足时用）。"""
import argparse
import csv
import os
import sys
import numpy as np
from scipy.stats import qmc
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "sampling")); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
import doe  # noqa: E402
import geom_guard  # noqa: E402
from registry import NAMES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", nargs=2, type=float, default=[4.5, 6.0])
    ap.add_argument("--need", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--L", type=float, default=300.0)
    ap.add_argument("--D", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    prof = doe.PROFILES["expanded"]; lo, hi = args.band
    rng = np.random.default_rng(args.seed)
    rows = []
    for _ in range(50000):
        if len(rows) >= args.need:
            break
        u = qmc.LatinHypercube(d=5, seed=int(rng.integers(1 << 30))).random(1)[0]
        r = {"L": args.L, "D": args.D,
             "wheelbase": prof["wheelbase"][0] + u[0]*(prof["wheelbase"][1]-prof["wheelbase"][0]),
             "a_ratio": prof["a_ratio"][0] + u[1]*(prof["a_ratio"][1]-prof["a_ratio"][0]),
             "c_ratio": prof["c_ratio"][0] + u[2]*(prof["c_ratio"][1]-prof["c_ratio"][0]),
             "n": prof["n"][0] + u[3]*(prof["n"][1]-prof["n"][0]),
             "arm_t": lo + u[4]*(hi-lo),
             "arm_w": prof["arm_w"][0] + rng.random()*(prof["arm_w"][1]-prof["arm_w"][0])}
        s = {"L": r["L"], "D": r["D"], "W": r["wheelbase"], "Ka": r["a_ratio"],
             "Kc": r["c_ratio"], "n": r["n"], "arm_t": r["arm_t"], "arm_w": r["arm_w"]}
        if geom_guard.check(s).get("ok", False):
            rows.append(r)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=NAMES); w.writeheader(); w.writerows(rows)
    print(f"[supplement] {len(rows)} 点 band={lo}-{hi} -> {args.out}")


if __name__ == "__main__":
    main()
