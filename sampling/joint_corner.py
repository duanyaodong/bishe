# -*- coding: utf-8 -*-
"""用训练集 OOF 残差+联合分箱找弱联合盒，盒内 LHS 生成补点。"""
import argparse, csv, json, os, sys
import numpy as np
from scipy.stats import qmc
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "sampling")); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
import doe, geom_guard
from train_surrogate import load_rows, FEATURES
from kriging import Kriging
from features import vector, add_features
from registry import NAMES

ARM = [(3, 4), (4, 4.5), (4.5, 6), (6, 10), (10, 18)]
WB = [(190, 220), (220, 250), (250, 280), (280, 320)]
CR = [(0.10, 0.20), (0.20, 0.30), (0.30, 0.35)]
NB = [(1.3, 1.8), (1.8, 2.5), (2.5, 3.5)]


def oof(X, y):
    pred = np.empty(len(y)); rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    for te in np.array_split(idx, 5):
        tr = np.setdiff1d(np.arange(len(y)), te)
        m = Kriging(nugget=0.01, n_restart=4, seed=0, log_y=True, trend="linear")
        m.fit(X[tr], y[tr]); pred[te] = m.predict(X[te])
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="out/c_workflow/registry/manifest.json")
    ap.add_argument("--out-dir", default="out/joint_corner")
    ap.add_argument("--max-boxes", type=int, default=3)
    ap.add_argument("--n-per-box", type=int, default=30)
    ap.add_argument("--min-cell", type=int, default=3)
    ap.add_argument("--exclude-csv", default="data/holdout_final2/test_designs.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    d = os.path.dirname(args.manifest)
    rows, _ = load_rows(args.manifest, os.path.join(d, "fea_results.csv"),
                        os.path.join(d, "cd_empirical.csv"), ["L", "D"], empirical=False)
    data = [r for r in rows if r.get("u_avg_mm") is not None]
    X = np.array([vector(r, FEATURES["u_avg_mm"]) for r in data], float)
    y = np.array([r["u_avg_mm"] for r in data], float)
    pred = oof(X, y)
    ape = np.abs((pred - y) / y) * 100
    cells = []
    for al, ah in ARM:
        for wl, wh in WB:
            for cl, ch in CR:
                for nl, nh in NB:
                    m = np.array([(al <= r["arm_t"] < ah and wl <= r["wheelbase"] < wh
                                   and cl <= r["c_ratio"] < ch and nl <= r["n"] < nh)
                                  for r in data])
                    if m.sum() >= args.min_cell:
                        cells.append({"box": {"arm_t": [al, ah], "wheelbase": [wl, wh],
                                              "c_ratio": [cl, ch], "n": [nl, nh]},
                                      "n": int(m.sum()),
                                      "MedAPE": float(np.median(ape[m])),
                                      "max": float(ape[m].max())})
    cells.sort(key=lambda z: (z["MedAPE"], -z["n"]), reverse=True)
    chosen = []
    for c in cells:
        if all(not (c["box"]["arm_t"] == x["box"]["arm_t"] and
                    c["box"]["wheelbase"] == x["box"]["wheelbase"] and
                    c["box"]["c_ratio"] == x["box"]["c_ratio"] and
                    c["box"]["n"] == x["box"]["n"]) for x in chosen):
            chosen.append(c)
        if len(chosen) >= args.max_boxes:
            break
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump({"chosen": chosen, "all_cells": cells[:30]},
              open(os.path.join(args.out_dir, "joint_boxes.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    excluded = set()
    if args.exclude_csv and os.path.exists(args.exclude_csv):
        for r in csv.DictReader(open(args.exclude_csv, encoding="utf-8-sig")):
            excluded.add(tuple(round(float(r[k]), 5) for k in NAMES))
    prof = doe.PROFILES["expanded"]
    rng = np.random.default_rng(args.seed)
    allrows = []
    for bi, c in enumerate(chosen):
        box = dict(c["box"])
        # a_ratio / arm_w 不限制，用 expanded
        lo = []; hi = []
        for f in ["wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]:
            a, b = prof[f]
            if f in box:
                a, b = max(a, box[f][0]), min(b, box[f][1])
            lo.append(a); hi.append(b)
        lo = np.array(lo); hi = np.array(hi); span = hi - lo
        got = 0
        for _ in range(50000):
            if got >= args.n_per_box:
                break
            u = qmc.LatinHypercube(d=6, seed=int(rng.integers(1 << 30))).random(1)[0]
            vals = lo + u * span
            r = {"L": 300.0, "D": 60.0}
            r.update({f: float(v) for f, v in zip(
                ["wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"], vals)})
            s = {"L": r["L"], "D": r["D"], "W": r["wheelbase"], "Ka": r["a_ratio"],
                 "Kc": r["c_ratio"], "n": r["n"], "arm_t": r["arm_t"], "arm_w": r["arm_w"]}
            key = tuple(round(float(r[k]), 5) for k in NAMES)
            if geom_guard.check(s).get("ok") and key not in excluded:
                excluded.add(key); allrows.append(r); got += 1
        print(f"box {bi} n={got} {box} OOF MedAPE={c['MedAPE']:.1f}%")
    with open(os.path.join(args.out_dir, "corner_points.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=NAMES); w.writeheader(); w.writerows(allrows)
    print(f"[joint_corner] {len(allrows)} -> {args.out_dir}/corner_points.csv")


if __name__ == "__main__":
    main()
