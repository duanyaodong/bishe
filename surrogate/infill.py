# -*- coding: utf-8 -*-
"""自适应加点：多响应加权 MMSE + 距离。

准则：
  score(x) = aggregate_i [ w_i · s_i(x) / σ_i ] + λ · d_existing(x) + λ_b · d_selected(x)

- s_i(x)：第 i 个 Kriging 的预测标准差；
- σ_i：该响应训练集原始标准差（归一化）；
- d_existing / d_selected：到已有样本 / 已选点的最近距离（归一化空间）；
- aggregate：sum（加权和）或 max（最差响应）。

Cd 也参与加权（为后续改用 CFD Cd 留接口）；经验 Cd 确定性，std≈0，不会挤占点位。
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
DEFAULT_W = {"Cd": 0.15, "u_max_mm": 0.20, "sigma_max_mpa": 0.20,
             "eps_max": 0.20, "mass_total_g": 0.25}


def parse_weights(s):
    w = dict(DEFAULT_W)
    if s:
        w = {}
        for part in s.split(","):
            if not part.strip():
                continue
            k, v = part.split("=")
            w[k.strip()] = float(v)
    return w


def load_models(models_dir):
    models = {}
    for f in sorted(os.listdir(models_dir)):
        if not f.endswith(".npz") or f.endswith("_local.npz"):
            continue
        name = f[:-4]
        try:
            m = Kriging.load(os.path.join(models_dir, f))
            if getattr(m, "features", None):
                models[name] = m
        except Exception as exc:  # noqa: BLE001
            print(f"[infill] 跳过 {f}: {exc}")
    if "u_avg_mm" in models:
        models["u_avg_mm"] = load_hybrid(models_dir, models["u_avg_mm"])
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="")
    ap.add_argument("--models", default="", help="模型目录（含 *.npz）")
    ap.add_argument("--out", default="")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--candidates", type=int, default=5000)
    ap.add_argument("--weights", default="")
    ap.add_argument("--lambda", dest="lam", type=float, default=0.20,
                    help="到已有样本的距离权重")
    ap.add_argument("--lambda-batch", dest="lam_b", type=float, default=0.30,
                    help="到已选点的距离权重")
    ap.add_argument("--aggregate", default="sum", choices=["sum", "max"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not args.manifest:
        root = os.path.join(ROOT, "out", "chat", "model_batch")
        dirs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
        args.manifest = os.path.join(root, dirs[-1], "manifest.json")
    run_dir = os.path.dirname(os.path.abspath(args.manifest))
    if not args.models:
        for cand in ("surrogate_v3", "surrogate_v2", "surrogate"):
            p = os.path.join(run_dir, cand, "models")
            if os.path.isdir(p):
                args.models = p
                break
    if not args.models or not os.path.isdir(args.models):
        raise SystemExit("找不到模型目录，请用 --models 指定")
    args.out = os.path.abspath(args.out or os.path.join(run_dir, "infill"))

    man = json.load(open(args.manifest, encoding="utf-8-sig"))
    designs = [c["design"] for c in man.get("cases", []) if c.get("ok")]
    models = load_models(args.models)
    if not models:
        raise SystemExit("没有可用的 npz 模型")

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

    Xex = (np.array([[d[f] for f in union] for d in designs], float) - lo) / span
    sampler = qmc.LatinHypercube(d=len(union), seed=args.seed)
    U = sampler.random(args.candidates)
    Xc = lo + U * span
    d_ex = cdist(U, Xex).min(axis=1)

    weights = parse_weights(args.weights)
    parts, used = [], {}
    for name, m in models.items():
        w = weights.get(name, 0.0)
        if w <= 0:
            continue
        full = [dict(fixed, **dict(zip(union, row))) for row in Xc]
        Z = np.array([vector(r, m.features) for r in full], float)
        _, sd = m.predict(Z, return_std=True)
        sd_norm = sd / max(getattr(m, "y_std", 1.0), 1e-12)
        parts.append(w * sd_norm)
        used[name] = w
    if not parts:
        raise SystemExit("所有响应权重为 0")
    P = np.column_stack(parts)
    base = P.sum(axis=1) if args.aggregate == "sum" else P.max(axis=1)
    score = base + args.lam * d_ex

    selected, d_sel = [], np.full(len(Xc), np.inf)
    for _ in range(min(args.n, len(Xc))):
        s = score + args.lam_b * d_sel
        s[selected] = -np.inf
        i = int(np.argmax(s))
        selected.append(i)
        d_sel = np.minimum(d_sel, cdist(U[i:i + 1], U)[0])

    # 逐响应标准差（归一化）写入明细
    detail = {}
    for name, m in models.items():
        full = [dict(fixed, **dict(zip(union, row))) for row in Xc[selected]]
        Z = np.array([vector(r, m.features) for r in full], float)
        _, sd = m.predict(Z, return_std=True)
        detail[name] = sd / max(getattr(m, "y_std", 1.0), 1e-12)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "infill_points.csv")
    fields = ALL8 + ["score", "d_existing"] + [f"sd_{k}" for k in models]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for j, i in enumerate(selected):
            row = {f: round(float(Xc[i, k]), 6) for k, f in enumerate(union)}
            row.update(fixed)
            row["score"] = round(float(score[i]), 6)
            row["d_existing"] = round(float(d_ex[i]), 5)
            for name in models:
                row[f"sd_{name}"] = round(float(detail[name][j]), 6)
            w.writerow({k: row.get(k, "") for k in fields})

    report = {"manifest": os.path.abspath(args.manifest),
              "models": args.models, "n": len(selected),
              "union_features": union, "fixed": fixed,
              "weights": used, "lambda": args.lam,
              "lambda_batch": args.lam_b, "aggregate": args.aggregate,
              "candidates": args.candidates, "out_csv": path}
    with open(os.path.join(args.out, "infill_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[infill] 选点 {len(selected)} 个；特征 {union}；固定 {fixed}")
    print(f"[infill] 权重 {used}；lambda={args.lam}/{args.lam_b}；{args.aggregate}")
    print(f"[infill] -> {path}")


if __name__ == "__main__":
    main()
