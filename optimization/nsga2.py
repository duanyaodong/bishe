# -*- coding: utf-8 -*-
"""NSGA-II 多目标优化（numpy 自实现，无 pymoo 依赖）。

目标（默认）：质量、柔度 u_over_F（=C=u/F_net）、Cd；可用 --objectives 覆盖。
变量：模型特征并集；固定参数（本轮 L、D）从 manifest 读取并保持不变。

与旧版的差异（对应审查 P0/P1/P3）
----------------------------------
* 目标默认用 **u_over_F（柔度）** 而不是 u：u 里混着 4.22× 的载荷变化；
* Cd 默认走解析公式（`--analytic-cd`），mass 不加 LCB（确定性响应）；
* LCB 只作用在 `--lcb-targets`，并用 train_surrogate 输出的 σ 校准系数放大；
* 可行率按"第 1 层非支配解中可行解占比"统计，不再先过滤再说 100%；
* knee 在 **对数归一化** 空间里取，避免 u 轴跨度 330× 时线性 min-max 退化成
  "把 knee 拉向极值"。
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
sys.path.insert(0, os.path.join(ROOT, "optimization"))
import objectives as objmod  # noqa: E402
import physics  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "sampling"))
import geom_guard  # noqa: E402

ALL8 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
DEFAULT_OBJ = ",".join(objmod.DEFAULT_OBJ)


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


def constraint_violation(row):
    s = {"L": row["L"], "D": row["D"], "W": row["wheelbase"],
         "Ka": row["a_ratio"], "Kc": row["c_ratio"], "n": row["n"],
         "arm_t": row["arm_t"], "arm_w": row["arm_w"]}
    res = geom_guard.check(s)
    if res.get("ok"):
        return 0.0
    cv = 0.0
    for v in res.get("violations", []):
        sl = v.get("slack")
        cv += max(0.0, -float(sl)) if sl is not None else 1.0
    return cv + 1e-9


def rows_of(X, union, fixed):
    return [dict(fixed, **{c: float(v) for c, v in zip(union, row)}) for row in X]


def score(models, X, union, fixed, objectives, lcb_k, lcb_targets, analytic, scales):
    rows = rows_of(X, union, fixed)
    ev = objmod.evaluate(models, rows, objectives, lcb_k=lcb_k,
                         lcb_targets=lcb_targets, analytic=analytic, scales=scales)
    cv = np.array([constraint_violation(r) for r in rows])
    return ev["Y"], cv, ev


def feasibility_stats(front0, cv_front0, cv_pop):
    """可行率的正确分母（P0-4）。

    旧写法先把不可行解从第 1 层里删掉、再算"占比"，结果恒为 100%。
    这里保留第 1 层总数与不可行数，另外给出末代种群的可行数。
    """
    n0 = int(len(front0))
    feas = [i for i in front0 if cv_front0[i] <= 0]
    return {"front0": n0,
            "front0_feasible": len(feas),
            "front0_infeasible": n0 - len(feas),
            "rate": round(len(feas) / max(1, n0), 4),
            "population_feasible": int(np.sum(np.asarray(cv_pop) <= 0)),
            "population": int(len(cv_pop))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--objectives", default=DEFAULT_OBJ)
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--gen", type=int, default=200)
    ap.add_argument("--lcb-k", type=float, default=1.0,
                    help="LCB 系数：目标 = mean - k·σ_cal（0=纯均值）")
    ap.add_argument("--lcb-targets", default=",".join(objmod.NOISY_TARGETS),
                    help="哪些目标加 LCB（默认只有 u/u_over_F）；none=全不加")
    ap.add_argument("--analytic-cd", dest="analytic_cd", action="store_true", default=True)
    ap.add_argument("--no-analytic-cd", dest="analytic_cd", action="store_false")
    ap.add_argument("--bounds-profile", default="certified",
                    choices=["original", "expanded", "process", "certified"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    objectives = [s.strip() for s in args.objectives.split(",") if s.strip()]
    lcb_targets = objmod.lcb_targets_from_args(args.lcb_targets)
    out = os.path.abspath(args.out or os.path.join(os.path.dirname(args.manifest), "optimization"))
    os.makedirs(out, exist_ok=True)

    man = json.load(open(args.manifest, encoding="utf-8-sig"))
    designs = [c["design"] for c in man.get("cases", []) if c.get("ok")]
    models = objmod.load_models(args.models)
    analytic = {}
    if args.analytic_cd and "Cd" in objectives:
        analytic["Cd"] = lambda r: physics.analytic_cd(r)
    missing = [o for o in objectives if o not in models and o not in analytic]
    if missing:
        raise SystemExit(f"缺少模型：{missing}")
    scales = objmod.sigma_scales(args.models)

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
    F, cv, _ev = score(models, pop, union, fixed, objectives, args.lcb_k,
                       lcb_targets, analytic, scales)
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
        Foff, cvoff, _ = score(models, off, union, fixed, objectives, args.lcb_k,
                               lcb_targets, analytic, scales)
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
    front0 = fronts[0]
    # P0-4：先记分母，再过滤；不再用"过滤后 100%"冒充可行率
    feasibility = feasibility_stats(front0, cv, cv)
    feasible_front = [i for i in front0 if cv[i] <= 0]
    if not feasible_front:
        raise SystemExit(f"第 1 层非支配解中没有可行解（{feasibility}）："
                         f"请放宽边界或检查约束")
    front = feasible_front
    Fp = F[front]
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

    # P3-16：knee 用对数归一化（跨度 > 20× 的轴取 log）
    log_mask = objmod.log_mask_for(Fp)
    Fn = objmod.normalize(Fp, Fp.min(0), Fp.max(0), log_mask)
    knee = int(np.argmin(np.linalg.norm(Fn, axis=1)))

    # 记录每个点未加 LCB 的均值，便于 validate 直接比对点预测
    rows = []
    ev_front = objmod.evaluate(models, rows_of(Xp, union, fixed), objectives,
                               lcb_k=0.0, lcb_targets=lcb_targets,
                               analytic=analytic, scales=scales)
    for i, (x, y) in enumerate(zip(Xp, Fp)):
        row = {f: round(float(v), 6) for f, v in zip(union, x)}
        row.update(fixed)
        row.update({o: round(float(v), 6) for o, v in zip(objectives, y)})
        for j, o in enumerate(objectives):
            row[f"{o}_mu"] = round(float(ev_front["mu"][i, j]), 6)
            row[f"{o}_sd"] = round(float(ev_front["sd"][i, j]), 6)
        rows.append(row)

    csv_path = os.path.join(out, "pareto_front.csv")
    fields = ALL8 + objectives + [f"{o}_{s}" for o in objectives for s in ("mu", "sd")]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

    summary = {"manifest": os.path.abspath(args.manifest), "models": args.models,
               "objectives": objectives, "pop": args.pop, "gen": args.gen,
               "lcb_k": args.lcb_k, "lcb_targets": lcb_targets,
               "sigma_scales": {o: scales.get(o, 1.0) for o in lcb_targets},
               "analytic": sorted(analytic), "bounds_profile": args.bounds_profile,
               "n_front": len(rows), "features": union, "fixed": fixed,
               "feasibility": feasibility,
               "knee_space": "log" if log_mask.any() else "linear",
               "knee_log_axes": [objectives[j] for j in range(len(objectives)) if log_mask[j]],
               "knee": {k: rows[knee][k] for k in ALL8 + objectives},
               "objective_ranges": {o: {"min": round(float(Fp[:, j].min()), 6),
                                        "max": round(float(Fp[:, j].max()), 6)}
                                    for j, o in enumerate(objectives)},
               "pareto_csv": csv_path}
    with open(os.path.join(out, "pareto_front.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[nsga2] {len(rows)} 个 Pareto 点；特征 {union}；固定 {fixed}")
    print(f"[nsga2] 目标 {objectives}；LCB k={args.lcb_k} 作用于 {lcb_targets}；"
          f"σ 校准 {summary['sigma_scales']}")
    print(f"[nsga2] 可行率 {feasibility['rate']:.1%} "
          f"({feasibility['front0_feasible']}/{feasibility['front0']} 第 1 层)；"
          f"末代种群可行 {feasibility['population_feasible']}/{feasibility['population']}")
    for j, o in enumerate(objectives):
        print(f"  {o}: {summary['objective_ranges'][o]['min']} ~ {summary['objective_ranges'][o]['max']}")
    print(f"[nsga2] knee({'log' if log_mask.any() else 'linear'}): " +
          ", ".join(f"{k}={v}" for k, v in summary["knee"].items()))
    print(f"[nsga2] -> {csv_path}")


if __name__ == "__main__":
    main()
