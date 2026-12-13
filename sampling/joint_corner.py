# -*- coding: utf-8 -*-
"""用训练集 OOF 残差找"弱盒"，盒内批量 LHS 生成补点。

修复（P1-8）
------------
旧实现有两个问题：
1. **搜索维度错**：联合分箱用了 ``c_ratio`` / ``n``，但 u 模型的特征是
   ``wheelbase, arm_t, arm_w, compliance``（frame-only），这两个变量根本
   不在模型输入里 —— 在它们上面找"误差大的格子"只会放大无关噪声；
2. **评分过拟合**：单次 5 折 OOF 的 MedAPE 在 n=3 的格子里就是 3 个样本的
   中位数，直接挑最大值等于挑噪声。现在改成
   * 只按 ``arm_t × wheelbase`` 分箱（u 模型的真实输入）；
   * 多次重复 OOF（--oof-repeats），取 **每次的 MedAPE 的中位数**；
   * 用下界评分 ``score = median − MAD/√n``（越差越优先，但惩罚小样本）；
   * ``--min-cell`` 默认 8，且要求该格在至少一半重复中都属于最差 25%。
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "sampling")); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
import doe, geom_guard  # noqa: E402
from lhs import lhs_points  # noqa: E402
from train_surrogate import load_rows, FEATURES  # noqa: E402
from kriging import Kriging  # noqa: E402
from features import vector  # noqa: E402
from registry import NAMES  # noqa: E402

ARM = [(3, 4), (4, 4.5), (4.5, 6), (6, 10), (10, 18)]
WB = [(190, 220), (220, 250), (250, 280), (280, 320)]


def oof(X, y, repeats=3, seed=0):
    """多次 5 折 OOF，返回 (n_repeats, n) 的预测矩阵。"""
    preds = np.empty((repeats, len(y)))
    for r in range(repeats):
        rng = np.random.default_rng(seed + r)
        idx = rng.permutation(len(y))
        pred = np.empty(len(y))
        for te in np.array_split(idx, 5):
            tr = np.setdiff1d(np.arange(len(y)), te)
            m = Kriging(nugget=1e-3, n_restart=4, seed=seed, log_y=True, trend="linear")
            m.fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        preds[r] = pred
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="out/corner_stage3/registry/manifest.json")
    ap.add_argument("--out-dir", default="out/joint_corner")
    ap.add_argument("--max-boxes", type=int, default=3)
    ap.add_argument("--n-per-box", type=int, default=30)
    ap.add_argument("--min-cell", type=int, default=8)
    ap.add_argument("--oof-repeats", type=int, default=3)
    ap.add_argument("--target", default="u_over_F", choices=["u_avg_mm", "u_over_F"])
    ap.add_argument("--exclude-csv", default="data/holdout_final2/test_designs.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    d = os.path.dirname(args.manifest)
    rows, _, _ = load_rows(args.manifest, os.path.join(d, "fea_results.csv"),
                           os.path.join(d, "cd_empirical.csv"), ["L", "D"], empirical=True)
    data = [r for r in rows if r.get(args.target) is not None]
    X = np.array([vector(r, FEATURES[args.target]) for r in data], float)
    y = np.array([r[args.target] for r in data], float)
    preds = oof(X, y, repeats=args.oof_repeats, seed=args.seed)
    ape = np.abs((preds - y[None, :]) / np.where(y[None, :] != 0, y[None, :], 1)) * 100

    cells = []
    for al, ah in ARM:
        for wl, wh in WB:
            m = np.array([(al <= r["arm_t"] < ah and wl <= r["wheelbase"] < wh)
                          for r in data])
            n = int(m.sum())
            if n < args.min_cell:
                continue
            meds = np.array([np.median(ape[k][m]) for k in range(len(preds))])
            cell_med = float(np.median(meds))
            mad = float(np.median(np.abs(meds - cell_med)))
            # 稳定性：该格在多少比例的重复里落在最差 25%
            cells.append({"box": {"arm_t": [al, ah], "wheelbase": [wl, wh]},
                          "n": n, "MedAPE": round(cell_med, 2),
                          "MedAPE_spread": round(float(meds.max() - meds.min()), 2),
                          "score": round(cell_med - mad / max(1.0, np.sqrt(n)), 3),
                          "per_repeat": [round(float(v), 2) for v in meds]})
    if not cells:
        raise SystemExit("没有满足 min-cell 的格子：请降低 --min-cell 或扩大分箱")
    thresh = np.quantile([c["MedAPE"] for c in cells], 0.75)
    for c in cells:
        c["worst_quartile_frac"] = round(
            float(np.mean([v >= thresh for v in c["per_repeat"]])), 2)
    cells.sort(key=lambda z: (z["worst_quartile_frac"] >= 0.5, z["score"]), reverse=True)
    chosen = []
    for c in cells:
        if all(c["box"] != x["box"] for x in chosen):
            chosen.append(c)
        if len(chosen) >= args.max_boxes:
            break
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump({"chosen": chosen, "all_cells": sorted(cells, key=lambda z: -z["score"])[:30],
               "target": args.target, "min_cell": args.min_cell,
               "oof_repeats": args.oof_repeats},
              open(os.path.join(args.out_dir, "joint_boxes.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    excluded = set()
    if args.exclude_csv and os.path.exists(args.exclude_csv):
        for r in csv.DictReader(open(args.exclude_csv, encoding="utf-8-sig")):
            excluded.add(tuple(round(float(r[k]), 5) for k in NAMES))
    prof = doe.PROFILES["expanded"]
    rng = np.random.default_rng(args.seed)
    allrows = []
    fields6 = ["wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
    for bi, c in enumerate(chosen):
        box = dict(c["box"])
        lo = []; hi = []
        for f in fields6:
            a, b = prof[f]
            if f in box:
                a, b = max(a, box[f][0]), min(b, box[f][1])
            lo.append(a); hi.append(b)
        got = 0
        cand = lhs_points(np.array(lo), np.array(hi), max(args.n_per_box * 20, 200), rng)
        for vals in cand:
            if got >= args.n_per_box:
                break
            r = {"L": 300.0, "D": 60.0}
            r.update({f: float(v) for f, v in zip(fields6, vals)})
            s = {"L": r["L"], "D": r["D"], "W": r["wheelbase"], "Ka": r["a_ratio"],
                 "Kc": r["c_ratio"], "n": r["n"], "arm_t": r["arm_t"], "arm_w": r["arm_w"]}
            key = tuple(round(float(r[k]), 5) for k in NAMES)
            if geom_guard.check(s).get("ok") and key not in excluded:
                excluded.add(key); allrows.append(r); got += 1
        print(f"box {bi} n={got} {box} MedAPE={c['MedAPE']:.1f}% "
              f"score={c['score']:.1f} 稳定={c['worst_quartile_frac']}")
    with open(os.path.join(args.out_dir, "corner_points.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=NAMES); w.writeheader(); w.writerows(allrows)
    print(f"[joint_corner] {len(allrows)} -> {args.out_dir}/corner_points.csv")


if __name__ == "__main__":
    main()
