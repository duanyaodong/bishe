# -*- coding: utf-8 -*-
"""NSGA-II 多目标优化（numpy 自实现，无 pymoo 依赖）。

目标：默认 质量、刚度（u_max_mm 最小化）、Cd；可 --objectives 覆盖。
变量：模型特征并集；固定参数（本轮 L、D）从 manifest 读取并保持不变。
约束：无（按用户文档）。
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import qmc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "surrogate"))
from kriging import Kriging  # noqa: E402
from features import vector  # noqa: E402
from hybrid_u import load_hybrid  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "sampling"))
import geom_guard  # noqa: E402

ALL8 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
DEFAULT_OBJ = ["mass_total_g", "u_avg_mm", "Cd"]   # 质量、刚度（四座平均）、Cd


def dominates(a, b):
    return np.all(a <= b) and np.any(a < b)


def fast_nds(F):
    n = len(F)
    S = [[] for _ in range(n)]
    nd = [0] * n
    fronts = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(F[p], F[q]):
                S[p].append(q)
            elif dominates(F[q], F[p]):
                nd[p] += 1
        if nd[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                nd[q] -= 1
                if nd[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding(F, front):
    d = {i: 0.0 for i in front}
    if len(front) <= 2:
        for i in front:
            d[i] = np.inf
        return d
    for m in range(F.shape[1]):
        order = sorted(front, key=lambda i: F[i, m])
        d[order[0]] = d[order[-1]] = np.inf
        rng = F[order[-1], m] - F[order[0], m]
        if rng <= 1e-15:
            continue
        for k in range(1, len(order) - 1):
            d[order[k]] += (F[order[k + 1], m] - F[order[k - 1], m]) / rng
    return d


def tournament(rank, crowd, rng):
    i, j = rng.integers(0, len(rank), 2)
    if rank[i] < rank[j]:
        return i
    if rank[j] < rank[i]:
        return j
    return i if crowd[i] >= crowd[j] else j


def sbx(p1, p2, lo, hi, rng, eta=15.0):
    u = rng.random(len(lo))
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)),
                   (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
    c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    return np.clip(c1, lo, hi), np.clip(c2, lo, hi)


def mutate(x, lo, hi, rng, pm=None, eta=20.0):
    d = len(x)
    pm = pm or 1.0 / d
    y = x.copy()
    for k in range(d):
        if rng.random() < pm:
            u = rng.random()
            delta = ((2 * u) ** (1 / (eta + 1)) - 1 if u < 0.5
                     else 1 - (2 * (1 - u)) ** (1 / (eta + 1)))
            y[k] += delta * (hi[k] - lo[k])
    return np.clip(y, lo, hi)


def constraint_violation(x, union, fixed):
    d = dict(fixed)
    d.update({c: float(v) for c, v in zip(union, x)})
    s = {"L": d["L"], "D": d["D"], "W": d["wheelbase"],
         "Ka": d["a_ratio"], "Kc": d["c_ratio"], "n": d["n"],
         "arm_t": d["arm_t"], "arm_w": d["arm_w"]}
    res = geom_guard.check(s)
    if res.get("ok"):
        return 0.0
    cv = 0.0
    for v in res.get("violations", []):
        sl = v.get("slack")
        cv += max(0.0, -float(sl)) if sl is not None else 1.0
    return cv + 1e-9


def evaluate(models, X, objectives, union, fixed, lcb_k=0.0):
    full = [dict(fixed, **dict(zip(union, row))) for row in X]
    mus, sds = [], []
    for o in objectives:
        Z = np.array([vector(r, models[o].features) for r in full], float)
        mu, sd = models[o].predict(Z, return_std=True)
        mus.append(mu); sds.append(sd)
    Y = np.column_stack(mus) - lcb_k * np.column_stack(sds)
    Y = np.maximum(Y, 0.0)
    cv = np.array([constraint_violation(x, union, fixed) for x in X])
    return Y, cv   # 物理量非负兜底


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--objectives", default=",".join(DEFAULT_OBJ))
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--gen", type=int, default=200)
    ap.add_argument("--lcb-k", type=float, default=1.0,
                    help="LCB 系数：目标 = mean - k·std（0=纯均值）")
    ap.add_argument("--bounds-profile", default="certified",
                    choices=["original", "expanded", "process", "certified"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    objectives = [s.strip() for s in args.objectives.split(",") if s.strip()]
    out = os.path.abspath(args.out or os.path.join(os.path.dirname(args.manifest), "optimization"))
    os.makedirs(out, exist_ok=True)

    man = json.load(open(args.manifest, encoding="utf-8-sig"))
    designs = [c["design"] for c in man.get("cases", []) if c.get("ok")]
    models = {}
    for f in sorted(os.listdir(args.models)):
        if f.endswith(".npz") and not f.endswith("_local.npz"):
            models[f[:-4]] = Kriging.load(os.path.join(args.models, f))
    if "u_avg_mm" in models:
        models["u_avg_mm"] = load_hybrid(args.models, models["u_avg_mm"])
    missing = [o for o in objectives if o not in models]
    if missing:
        raise SystemExit(f"缺少模型：{missing}")

    fixed = {}
    for f in ALL8:
        vals = {round(float(d[f]), 9) for d in designs if f in d}
        if len(vals) == 1:
            fixed[f] = vals.pop()
    union = [f for f in ALL8 if f not in fixed]

    try:
        import doe
        bmap = doe.PROFILES[args.bounds_profile]
        lo = np.array([bmap[f][0] for f in union], float)
        hi = np.array([bmap[f][1] for f in union], float)
    except Exception:
        arr = np.array([[d[f] for f in union] for d in designs], float)
        lo, hi = arr.min(0), arr.max(0)


    rng = np.random.default_rng(args.seed)
    d = len(union)
    sampler = qmc.LatinHypercube(d=d, seed=args.seed)
    pop = lo + sampler.random(args.pop) * (hi - lo)
    F, cv = evaluate(models, pop, objectives, union, fixed, args.lcb_k)
    Fpen = F + 1e6 * (cv > 0)[:, None]

    for gen in range(args.gen):
        fronts = fast_nds(Fpen)
        rank = np.empty(len(pop), int)
        crowd = np.zeros(len(pop))
        for r, front in enumerate(fronts):
            cd = crowding(Fpen, front)
            for i in front:
                rank[i] = r
                crowd[i] = cd[i]
        off = []
        while len(off) < args.pop:
            i = tournament(rank, crowd, rng)
            j = tournament(rank, crowd, rng)
            c1, c2 = sbx(pop[i], pop[j], lo, hi, rng)
            off.append(mutate(c1, lo, hi, rng))
            if len(off) < args.pop:
                off.append(mutate(c2, lo, hi, rng))
        off = np.array(off[:args.pop])
        Foff, cvoff = evaluate(models, off, objectives, union, fixed, args.lcb_k)
        Foffpen = Foff + 1e6 * (cvoff > 0)[:, None]
        allX = np.vstack([pop, off])
        allF = np.vstack([F, Foff])
        allCv = np.concatenate([cv, cvoff])
        allFpen = np.vstack([Fpen, Foffpen])
        fronts2 = fast_nds(allFpen)
        newX = []
        for front in fronts2:
            if len(newX) + len(front) <= args.pop:
                newX.extend(front)
            else:
                cd = crowding(allFpen, front)
                order = sorted(front, key=lambda i: cd[i], reverse=True)
                newX.extend(order[:args.pop - len(newX)])
                break
        pop = allX[newX]
        F = allF[newX]
        cv = allCv[newX]
        Fpen = allFpen[newX]

    fronts = fast_nds(Fpen)
    front = [i for i in fronts[0] if cv[i] <= 0]
    if not front:
        raise SystemExit("没有可行解：请放宽边界或检查约束")
    Fp = F[front]
    # 去重（目标值四舍五入）
    seen, keep = set(), []
    for k, i in enumerate(front):
        key = tuple(np.round(Fp[k], 6))
        if key not in seen:
            seen.add(key); keep.append(k)
    front = [front[k] for k in keep]
    Fp = F[front]
    order = np.argsort(Fp[:, 0])
    Xp = pop[front][order]
    Fp = Fp[order]

    rows = []
    for x, y in zip(Xp, Fp):
        row = {f: round(float(v), 6) for f, v in zip(union, x)}
        row.update(fixed)
        row.update({o: round(float(v), 6) for o, v in zip(objectives, y)})
        rows.append(row)

    csv_path = os.path.join(out, "pareto_front.csv")
    fields = ALL8 + objectives
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

    Fn = (Fp - Fp.min(0)) / np.maximum(Fp.max(0) - Fp.min(0), 1e-12)
    knee = int(np.argmin(np.linalg.norm(Fn, axis=1)))
    summary = {"manifest": os.path.abspath(args.manifest), "models": args.models,
               "objectives": objectives, "pop": args.pop, "gen": args.gen,
               "lcb_k": args.lcb_k, "bounds_profile": args.bounds_profile,
               "n_front": len(rows), "features": union, "fixed": fixed,
               "knee": {k: rows[knee][k] for k in ALL8 + objectives},
               "objective_ranges": {o: {"min": round(float(Fp[:, j].min()), 6),
                                        "max": round(float(Fp[:, j].max()), 6)}
                                    for j, o in enumerate(objectives)},
               "pareto_csv": csv_path}
    with open(os.path.join(out, "pareto_front.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[nsga2] {len(rows)} 个 Pareto 点；特征 {union}；固定 {fixed}")
    print(f"[nsga2] 目标 {objectives}")
    for j, o in enumerate(objectives):
        print(f"  {o}: {summary['objective_ranges'][o]['min']} ~ {summary['objective_ranges'][o]['max']}")
    print(f"[nsga2] knee: " + ", ".join(f"{k}={v}" for k, v in summary["knee"].items()))
    print(f"[nsga2] -> {csv_path}")


if __name__ == "__main__":
    main()
