# -*- coding: utf-8 -*-
"""基于 GP 方差 + 覆盖距离的主动选点（u 模型）。"""
import argparse, csv, json, os, sys
import numpy as np
from scipy.spatial.distance import cdist
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "sampling")); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
import geom_guard  # noqa: E402
from hybrid_u import load_hybrid  # noqa: E402
from features import vector  # noqa: E402
from registry import NAMES  # noqa: E402
import sample_from_nl as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", type=int, default=3000)
    ap.add_argument("--w-unc", type=float, default=0.7)
    ap.add_argument("--L", type=float, default=300.0)
    ap.add_argument("--D", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import doe
    man = json.load(open(args.manifest, encoding="utf-8-sig"))
    existing = [c["design"] for c in man.get("cases", []) if c.get("ok")]
    # 候选池：固定 L/D，全局 expanded
    fixed = {"L": args.L, "D": args.D}
    pool = S.sample_global_olhs(fixed, {}, max(args.pool, args.n * 20), seed=args.seed + 9000)
    pool = [p for p in pool if geom_guard.check(
        {"L": p["L"], "D": p["D"], "W": p["wheelbase"], "Ka": p["a_ratio"],
         "Kc": p["c_ratio"], "n": p["n"], "arm_t": p["arm_t"], "arm_w": p["arm_w"]}).get("ok")]
    model = load_hybrid(args.models)
    names = [x for x in NAMES if x not in fixed]
    span = np.array([max(1e-9, doe.BOUND[x][1] - doe.BOUND[x][0]) for x in names])
    E = np.array([[float(r[x]) for x in names] for r in existing])
    P = np.array([[float(r[x]) for x in names] for r in pool])
    dmin = cdist(P / span, E / span).min(axis=1)
    X = np.array([vector(p, model.features) for p in pool])
    mean, std = model.predict(X, return_std=True)
    std = np.asarray(std, float)
    su = (std - std.min()) / (np.ptp(std) + 1e-12)
    sc = (dmin - dmin.min()) / (np.ptp(dmin) + 1e-12)
    score = args.w_unc * su + (1 - args.w_unc) * sc
    picked = []
    chosen = []
    for _ in range(min(args.n, len(pool))):
        s = score.copy()
        s[chosen] = -1
        i = int(np.argmax(s))
        picked.append(pool[i]); chosen.append(i)
        d = cdist(P / span, P[i:i+1] / span).ravel()
        dmin = np.minimum(dmin, d)
        sc = (dmin - dmin.min()) / (np.ptp(dmin) + 1e-12)
        score = args.w_unc * su + (1 - args.w_unc) * sc
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=NAMES, extrasaction="ignore"); w.writeheader(); w.writerows(picked)
    print(f"[active] {len(picked)} 点 -> {args.out}")


if __name__ == "__main__":
    main()
