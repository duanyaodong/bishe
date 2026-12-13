# -*- coding: utf-8 -*-
"""评价 NSGA-II 结果：归一化 HV、IGD、Spacing、边界聚集比例、几何约束可行率。

- HV：目标归一化后 Monte Carlo 估计（多目标适用）；
- IGD：需要参考前沿；可用 --reference CSV，或用 --models 采样生成参考前沿；
- Spacing：归一化目标空间中最近邻 L1 距离的标准差；
- 边界聚集：任一变量贴上下界的 Pareto 点比例；
- 可行率：对每个 Pareto 点跑 geom_guard 的 13 条硬约束。
"""
import argparse
import csv
import json
import math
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import objectives as objmod  # noqa: E402

ALL8 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
DEFAULT_OBJ = ["mass_total_g", "u_avg_mm", "Cd"]


def nondominated(F):
    n = len(F)
    keep = np.ones(n, bool)
    for i in range(n):
        if not keep[i]:
            continue
        dom = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        keep[dom] = False
    return F[keep]


def nondominated_fast(F):
    """O(n·front) 增量过滤，适合 2 万点参考集。"""
    if len(F) == 0:
        return F
    order = np.argsort(F[:, 0])
    front = []
    for i in order:
        f = F[i]
        if front:
            A = np.asarray(front)
            if np.any(np.all(A <= f, axis=1) & np.any(A < f, axis=1)):
                continue
            dom = np.all(f <= A, axis=1) & np.any(f < A, axis=1)
            if dom.any():
                front = [x for x, d in zip(front, dom) if not d]
        front.append(f)
    return np.asarray(front)


def hv_mc(F, ref, n=300000, seed=0):
    """F 已归一化到 [0,1]，ref 为参考点（各维 >=1）。"""
    rng = np.random.default_rng(seed)
    U = rng.random((n, F.shape[1])) * ref
    dominated = np.zeros(n, bool)
    for f in F:
        dominated |= np.all(f <= U, axis=1)
    vol = float(np.prod(ref))
    return float(dominated.mean() * vol / vol)  # 归一化到 [0,1]


def spacing(F):
    if len(F) < 2:
        return 0.0
    D = cdist(F, F, "cityblock")
    np.fill_diagonal(D, np.inf)
    d = D.min(axis=1)
    return float(np.sqrt(np.sum((d - d.mean()) ** 2) / (len(d) - 1)))


def max_spread(F):
    """归一化目标空间的最大 spread（覆盖范围）。"""
    if len(F) == 0:
        return 0.0
    return float(np.linalg.norm(F.max(0) - F.min(0)))


def ige(F, R):
    """IGD：参考前沿 R 中每个点到 F 的最近距离均值（归一化空间）。"""
    if len(R) == 0 or len(F) == 0:
        return None
    D = cdist(R, F)
    return float(D.min(axis=1).mean())


def build_reference(models, objectives, var_cols, fixed, bounds, n, seed):
    lo = np.array([bounds[c][0] for c in var_cols], float)
    hi = np.array([bounds[c][1] for c in var_cols], float)
    U = qmc.LatinHypercube(d=len(var_cols), seed=seed).random(n)
    X = lo + U * (hi - lo)
    full = []
    for row in X:
        d = dict(fixed)
        d.update({c: row[k] for k, c in enumerate(var_cols)})
        full.append([d[c] for c in ALL8])
    X8 = np.array(full)
    sys.path.insert(0, os.path.join(ROOT, "sampling"))
    import geom_guard
    keep = []
    for row in X8:
        s = {"L": row[0], "D": row[1], "W": row[2], "Ka": row[3],
             "Kc": row[4], "n": row[5], "arm_t": row[6], "arm_w": row[7]}
        if geom_guard.check(s).get("ok"):
            keep.append(row)
    X8 = np.array(keep)
    if len(X8) == 0:
        return np.zeros((0, len(objectives)))
    F = np.column_stack([
        models[o].predict(np.array([vector(dict(zip(ALL8, row)), models[o].features)
                                    for row in X8], float))
        for o in objectives
    ])
    F = np.maximum(F, 0.0)
    return nondominated_fast(F)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pareto", required=True)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--models", default="", help="用于生成参考前沿（可选）")
    ap.add_argument("--reference", default="", help="参考前沿 CSV（可选）")
    ap.add_argument("--save-reference", default="", help="保存生成的参考前沿 CSV")
    ap.add_argument("--objectives", default=",".join(DEFAULT_OBJ))
    ap.add_argument("--ref-samples", type=int, default=20000)
    ap.add_argument("--hv-ref-json", default="",
                    help="固定的 HV 归一化参考（ideal/nadir）JSON，跨 run 可比")
    ap.add_argument("--hv-ref-from", nargs="*", default=[],
                    help="用这批 Pareto CSV 的并集推导 ideal/nadir（一次算好、长期复用）")
    ap.add_argument("--hv-ref-out", default="",
                    help="把本 run 使用的 ideal/nadir 写到该 JSON")
    ap.add_argument("--log-axes", default="auto", choices=["auto", "none"],
                    help="auto=跨度>20× 的目标轴按对数归一化（防 u 轴退化）")
    ap.add_argument("--mc", type=int, default=300000)
    ap.add_argument("--bound-tol", type=float, default=1e-6)
    ap.add_argument("--bounds-profile", default="certified",
                    choices=["original", "expanded", "process", "certified"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    objectives = [s.strip() for s in args.objectives.split(",") if s.strip()]
    out = os.path.abspath(args.out or os.path.join(os.path.dirname(args.pareto), "metrics.json"))

    rows_all = list(csv.DictReader(open(args.pareto, encoding="utf-8-sig")))
    if not rows_all:
        raise SystemExit("Pareto 为空")
    sys.path.insert(0, os.path.join(ROOT, "sampling"))
    import geom_guard
    ok_mask, viol = [], {}
    for r in rows_all:
        s = {"L": float(r["L"]), "D": float(r["D"]), "W": float(r["wheelbase"]),
             "Ka": float(r["a_ratio"]), "Kc": float(r["c_ratio"]),
             "n": float(r["n"]), "arm_t": float(r["arm_t"]), "arm_w": float(r["arm_w"])}
        res = geom_guard.check(s)
        ok_mask.append(bool(res.get("ok")))
        if not res.get("ok"):
            for v in res.get("violations", []):
                k = v.get("name") or v.get("tag") or "unknown"
                viol[k] = viol.get(k, 0) + 1
    rows = [r for r, ok in zip(rows_all, ok_mask) if ok]
    if len(rows) < 2:
        raise SystemExit("可行 Pareto 点不足 2 个")
    F = np.array([[float(r[o]) for o in objectives] for r in rows])

    # 变量边界
    try:
        import doe
        bmap = doe.PROFILES[args.bounds_profile]
        bounds = {c: bmap[c] for c in ALL8}
    except Exception:
        bounds = {c: (min(float(r[c]) for r in rows), max(float(r[c]) for r in rows))
                  for c in ALL8}
    var_cols = [c for c in ALL8 if bounds[c][1] - bounds[c][0] > 1e-9]
    fixed = {c: float(rows[0][c]) for c in ALL8 if c not in var_cols}

    # 归一化：ideal/nadir 来自 Pareto + 参考前沿（若有）
    ref_F = None
    if args.reference:
        rr = list(csv.DictReader(open(args.reference, encoding="utf-8-sig")))
        ref_F = np.array([[float(r[o]) for o in objectives] for r in rr])
        ref_F = nondominated(ref_F)
    elif args.models:
        models = {}
        for f in os.listdir(args.models):
            if f.endswith(".npz") and not f.endswith("_local.npz"):
                models[f[:-4]] = Kriging.load(os.path.join(args.models, f))
        if "u_avg_mm" in models:
            models["u_avg_mm"] = load_hybrid(args.models, models["u_avg_mm"])
        missing = [o for o in objectives if o not in models]
        if missing:
            raise SystemExit(f"模型缺目标：{missing}")
        ref_F = build_reference(models, objectives, var_cols, fixed, bounds,
                                args.ref_samples, args.seed)

    if args.save_reference and ref_F is not None:
        with open(args.save_reference, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=objectives)
            w.writeheader()
            for row in ref_F:
                w.writerow({o: round(float(v), 6) for o, v in zip(objectives, row)})

    # ------------------------------------------------------------ 统一归一化（P0-3）
    # 旧实现 ideal/nadir = min/max(Pareto ∪ 本 run 参考前沿)，等于每个 run
    # 用自己/自己邻域的极值归一化 → HV 跨 run 不可比（统一归一化后
    # 0.9258±0.0480 → 0.8620±0.0101 且排序改变）。现在优先用固定参考。
    def _pool_bounds(paths):
        pool = []
        for pth in paths:
            for rr in csv.DictReader(open(pth, encoding="utf-8-sig")):
                pool.append([float(rr[o]) for o in objectives])
        A = np.asarray(pool, float)
        # 只用并集里的非支配点定极值：被支配的点会把 nadir 推到"最差可行解"
        # 之外，使 HV 系统性偏低，且与"前沿覆盖范围"的直觉不符。
        A = nondominated_fast(A)
        return A.min(0), A.max(0)

    hv_kind = "self"
    if args.hv_ref_json and os.path.exists(args.hv_ref_json):
        meta = json.load(open(args.hv_ref_json, encoding="utf-8"))
        ideal = np.array([meta["ideal"][o] for o in objectives], float)
        nadir = np.array([meta["nadir"][o] for o in objectives], float)
        hv_kind = "fixed_json"
    elif args.hv_ref_from:
        ideal, nadir = _pool_bounds(args.hv_ref_from)
        hv_kind = "fixed_pool"
    elif ref_F is not None:
        allF = np.vstack([F, ref_F])
        ideal, nadir = allF.min(0), allF.max(0)
        hv_kind = "self+reference"
    else:
        ideal, nadir = F.min(0), F.max(0)
        hv_kind = "self"

    log_mask = None
    if args.log_axes == "auto":
        pos_hi = np.maximum(nadir, 1e-300)
        pos_lo = np.where(ideal > 0, ideal, pos_hi / 1e6)
        log_mask = (pos_hi / np.maximum(pos_lo, 1e-300)) > 20.0
        if not log_mask.any():
            log_mask = None
    Fn = objmod.normalize(F, ideal, nadir, log_mask)
    ref_point = np.full(len(objectives), 1.1)
    hv = hv_mc(Fn, ref_point, args.mc, args.seed)

    if ref_F is not None:
        Rn = objmod.normalize(ref_F, ideal, nadir, log_mask)
        igd = ige(Fn, Rn)
    else:
        Rn = None
        igd = None

    if args.hv_ref_out:
        with open(args.hv_ref_out, "w", encoding="utf-8") as f:
            json.dump({"objectives": objectives,
                       "ideal": dict(zip(objectives, ideal.tolist())),
                       "nadir": dict(zip(objectives, nadir.tolist())),
                       "log_axes": [] if log_mask is None else
                       [objectives[j] for j in range(len(objectives)) if log_mask[j]],
                       "source": hv_kind}, f, ensure_ascii=False, indent=2)

    sp = spacing(Fn)
    ms = max_spread(Fn)

    # 边界聚集
    active = []
    for r in rows:
        hit = []
        for c in var_cols:
            lo, hi = bounds[c]
            s = max(hi - lo, 1e-12)
            x = float(r[c])
            if abs(x - lo) <= args.bound_tol * s or abs(x - hi) <= args.bound_tol * s:
                hit.append(c)
        active.append(hit)
    boundary_ratio = sum(1 for h in active if h) / len(rows)

    metrics = {
        "pareto": os.path.abspath(args.pareto), "n": len(rows),
        "n_all": len(rows_all),
        "objectives": objectives,
        "ideal": dict(zip(objectives, np.round(ideal, 6))),
        "nadir": dict(zip(objectives, np.round(nadir, 6))),
        "hv_kind": hv_kind,
        "log_axes": [] if log_mask is None else
        [objectives[j] for j in range(len(objectives)) if log_mask[j]],
        "HV": round(hv, 6),
        "IGD": None if igd is None else round(igd, 6),
        "spacing": round(sp, 6),
        "max_spread": round(ms, 6),
        "boundary_ratio": round(boundary_ratio, 4),
        "boundary_vars": {c: sum(1 for h in active if c in h) for c in var_cols},
        "feasibility_rate": round(sum(ok_mask) / len(ok_mask), 4),
        "violation_counts": viol,
        "bounds_profile": args.bounds_profile,
        "reference": ("csv" if args.reference else ("models" if args.models else None)),
        "n_reference": (0 if ref_F is None else len(ref_F)),
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"[eval] n={metrics['n']} HV={metrics['HV']} IGD={metrics['IGD']} "
          f"spacing={metrics['spacing']} max_spread={metrics['max_spread']}")
    print(f"[eval] HV 归一化={hv_kind} 对数轴={metrics['log_axes']}")
    if hv_kind == "self":
        print("[eval][警告] 无固定参考：HV 用本 run 自身极值归一化，跨 run 不可比。"
              "请用 --hv-ref-json / --hv-ref-from。")
    print(f"[eval] 边界聚集={metrics['boundary_ratio']:.1%} "
          f"可行率={metrics['feasibility_rate']:.1%} 违例={viol}")
    print(f"[eval] -> {out}")


if __name__ == "__main__":
    main()
