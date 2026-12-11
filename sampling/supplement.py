# -*- coding: utf-8 -*-
"""按 arm_t 带或联合盒补点：LHS + 几何约束。"""
import argparse, csv, json, os, sys
import numpy as np
from scipy.stats import qmc
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "sampling")); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
import doe, geom_guard  # noqa: E402
from registry import NAMES  # noqa: E402
FREE = ["wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", nargs=2, type=float, default=None, help="兼容旧用法：只限制 arm_t")
    ap.add_argument("--box", default="", help='JSON，如 {"arm_t":[3,4],"wheelbase":[300,320]}')
    ap.add_argument("--need", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--L", type=float, default=300.0)
    ap.add_argument("--D", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    prof = doe.PROFILES["expanded"]
    box = {}
    if args.box:
        box = {k: list(map(float, v)) for k, v in json.loads(args.box).items()}
    if args.band:
        box["arm_t"] = list(args.band)
    # 合并边界
    lo, hi = [], []
    for f in FREE:
        a, b = prof[f]
        if f in box:
            a, b = max(a, box[f][0]), min(b, box[f][1])
        lo.append(a); hi.append(b)
    lo = np.array(lo); hi = np.array(hi); span = hi - lo
    rng = np.random.default_rng(args.seed)
    rows = []
    for _ in range(50000):
        if len(rows) >= args.need:
            break
        u = qmc.LatinHypercube(d=len(FREE), seed=int(rng.integers(1 << 30))).random(1)[0]
        vals = lo + u * span
        r = {"L": args.L, "D": args.D}
        r.update({f: float(v) for f, v in zip(FREE, vals)})
        s = {"L": r["L"], "D": r["D"], "W": r["wheelbase"], "Ka": r["a_ratio"],
             "Kc": r["c_ratio"], "n": r["n"], "arm_t": r["arm_t"], "arm_w": r["arm_w"]}
        if geom_guard.check(s).get("ok", False):
            rows.append(r)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=NAMES); w.writeheader(); w.writerows(rows)
    print(f"[supplement] {len(rows)} 点 box={box} -> {args.out}")


if __name__ == "__main__":
    main()
