# -*- coding: utf-8 -*-
"""EHVI 自适应加点：以当前 Pareto 前沿为参考，补前沿稀疏区。

近似 EHVI（Monte Carlo）：
  - 对每个候选点，用 Kriging 的均值/标准差抽 S 个目标样本；
  - 估计“加入该样本后，被前沿支配的随机点比例”的增量，即 HV 改进；
  - 取平均作为 EHVI 分数，选分数最高的 n 个点。
"""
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
sys.path.insert(0, os.path.join(ROOT, "surrogate"))
from kriging import Kriging  # noqa: E402
from features import vector  # noqa: E402
from hybrid_u import load_hybrid  # noqa: E402

ALL8 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
DEFAULT_OBJ = ["mass_total_g", "u_avg_mm", "Cd"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--front", default="", help="当前 Pareto 前沿 CSV")
    ap.add_argument("--objectives", default=",".join(DEFAULT_OBJ))
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--candidates", type=int, default=2000)
    ap.add_argument("--mc-points", type=int, default=800)
    ap.add_argument("--mc-samples", type=int, default=40)
    ap.add_argument("--ref-ratio", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    objectives = [s.strip() for s in args.objectives.split(",") if s.strip()]
    out = os.path.abspath(args.out or os.path.join(os.path.dirname(args.manifest), "ehvi"))
    os.makedirs(out, exist_ok=True)

    man = json.load(open(args.manifest, encoding="utf-8-sig"))
    designs = [c["design"] for c in man.get("cases", []) if c.get("ok")]
    models = {}
    for f in os.listdir(args.models):
        if f.endswith(".npz") and not f.endswith("_local.npz"):
            models[f[:-4]] = Kriging.load(os.path.join(args.models, f))
    if "u_avg_mm" in models:
        models["u_avg_mm"] = load_hybrid(args.models, models["u_avg_mm"])
    missing = [o for o in objectives if o not in models]
    if missing:
        raise SystemExit(f"缺模型：{missing}")

    if not args.front:
        for cand in ("optimization_v7", "optimization_v6", "optimization"):
            p = os.path.join(os.path.dirname(args.manifest), cand, "pareto_front.csv")
            if os.path.exists(p):
                args.front = p
                break
    if not args.front or not os.path.exists(args.front):
        raise SystemExit("找不到 Pareto 前沿，请用 --front 指定")

    fixed = {}
    for f in ALL8:
        vals = {round(float(d[f]), 9) for d in designs if f in d}
        if len(vals) == 1:
            fixed[f] = vals.pop()
    union = [f for f in ALL8 if f not in fixed]

    try:
        import doe
        lo = np.array([doe.BOUND[f][0] for f in union], float)
        hi = np.array([doe.BOUND[f][1] for f in union], float)
    except Exception:
        arr = np.array([[d[f] for f in union] for d in designs], float)
        lo, hi = arr.min(0), arr.max(0)
    span = hi - lo
    span[span < 1e-12] = 1.0

    front = list(csv.DictReader(open(args.front, encoding="utf-8-sig")))
    Ff = np.array([[float(r[o]) for o in objectives] for r in front])
    ideal = Ff.min(0)
    nadir = Ff.max(0)
    fspan = np.maximum(nadir - ideal, 1e-12)
    Fn = (Ff - ideal) / fspan
    ref = np.full(len(objectives), args.ref_ratio)

    rng = np.random.default_rng(args.seed)
    M = args.mc_points
    U = rng.random((M, len(objectives))) * ref
    dom_front = np.any(np.all(Fn[:, None, :] <= U[None, :, :], axis=2), axis=0)

    Xc = lo + qmc.LatinHypercube(d=len(union), seed=args.seed).random(args.candidates) * span
    mus, sds = {}, {}
    full = [dict(fixed, **dict(zip(union, row))) for row in Xc]
    for o in objectives:
        Z = np.array([vector(r, models[o].features) for r in full], float)
        mu, sd = models[o].predict(Z, return_std=True)
        j = objectives.index(o)
        mus[o] = (mu - ideal[j]) / fspan[j]
        sds[o] = sd / fspan[j]
    MU = np.column_stack([mus[o] for o in objectives])
    SD = np.column_stack([sds[o] for o in objectives])

    S = args.mc_samples
    score = np.zeros(len(Xc))
    for i in range(len(Xc)):
        samples = MU[i] + SD[i] * rng.standard_normal((S, len(objectives)))
        dom = np.all(samples[:, None, :] <= U[None, :, :], axis=2)
        new = dom & ~dom_front
        score[i] = float(new.mean())

    order = np.argsort(-score)[:args.n]
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "ehvi_points.csv")
    fields = ALL8 + ["ehvi"] + [f"mu_{o}" for o in objectives] + [f"sd_{o}" for o in objectives]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i in order:
            row = {c: round(float(Xc[i, k]), 6) for k, c in enumerate(union)}
            row.update(fixed)
            row["ehvi"] = round(float(score[i]), 6)
            for j, o in enumerate(objectives):
                row[f"mu_{o}"] = round(float(MU[i, j] * fspan[j] + ideal[j]), 6)
                row["sd_" + o] = round(float(SD[i, j] * fspan[j]), 6)
            w.writerow({k: row.get(k, "") for k in fields})
    report = {"manifest": args.manifest, "front": args.front, "models": args.models,
              "objectives": objectives, "n": len(order), "union": union,
              "fixed": fixed, "mc_points": M, "mc_samples": S,
              "ehvi_csv": path}
    with open(os.path.join(out, "ehvi_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[ehvi] 选 {len(order)} 点；front={args.front}")
    print(f"[ehvi] -> {path}")


if __name__ == "__main__":
    main()
