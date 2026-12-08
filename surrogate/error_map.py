# -*- coding: utf-8 -*-
"""误差区域图：对每个响应做 5 折 OOF，按变量分箱找高误差区域。

输入 registry（manifest + fea + cd）；输出 error_map.json：
- 每个响应的整体 R2/MedAPE；
- bad_regions：按 base 变量分箱后 MedAPE 超阈值的区域；
- isolated：可选验证集的逐点误差。
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
from train_surrogate import load_rows, FEATURES, _bounds_for  # noqa: E402
from kriging import Kriging, metrics  # noqa: E402
from features import vector  # noqa: E402

BASE_BIN = ["arm_t", "wheelbase", "arm_w", "a_ratio", "c_ratio", "n"]


def oof(X, y, feats, nugget):
    pred = np.empty(len(y))
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    for te in np.array_split(idx, 5):
        tr = np.setdiff1d(np.arange(len(y)), te)
        m = Kriging(nugget=nugget, n_restart=6, seed=0, log_y=True, trend="linear")
        m.fit(X[tr], y[tr], bounds=_bounds_for(feats))
        pred[te] = m.predict(X[te])
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--nugget", type=float, default=1e-3)
    ap.add_argument("--min-n", type=int, default=15)
    ap.add_argument("--threshold-u", type=float, default=10.0)
    ap.add_argument("--threshold-mass", type=float, default=5.0)
    ap.add_argument("--threshold-cd", type=float, default=10.0)
    ap.add_argument("--val-pred", default="", help="验证点预测 CSV（可选）")
    ap.add_argument("--val-true", default="", help="验证点 FEA CSV（可选，按行对应）")
    args = ap.parse_args()
    out = os.path.abspath(args.out or os.path.join(args.registry, "error_map.json"))

    rows, _ = load_rows(os.path.join(args.registry, "manifest.json"),
                        os.path.join(args.registry, "fea_results.csv"),
                        os.path.join(args.registry, "cd_empirical.csv"),
                        ["L", "D"], empirical=True)
    result = {"registry": os.path.abspath(args.registry), "n": len(rows), "responses": {}}
    thresholds = {"u_avg_mm": args.threshold_u, "mass_total_g": args.threshold_mass,
                  "Cd": args.threshold_cd}

    for name, thr in thresholds.items():
        data = [r for r in rows if r.get(name) is not None]
        if len(data) < 20:
            continue
        feats = FEATURES[name]
        X = np.array([vector(r, feats) for r in data], float)
        y = np.array([r[name] for r in data], float)
        pred = oof(X, y, feats, args.nugget)
        overall = metrics(y, pred)
        bad = []
        # 留一分箱 CV：留出整个变量分箱，专门测区域外推
        for f in BASE_BIN:
            if f not in data[0]:
                continue
            vals = np.array([float(r[f]) for r in data])
            qs = np.unique(np.quantile(vals, [0, 0.25, 0.5, 0.75, 1.0]))
            for lo, hi in zip(qs[:-1], qs[1:]):
                mask = (vals >= lo) & (vals <= hi)
                if mask.sum() < args.min_n or mask.sum() == len(y):
                    continue
                tr = ~mask
                m = Kriging(nugget=args.nugget, n_restart=6, seed=0,
                            log_y=True, trend="linear")
                m.fit(X[tr], y[tr], bounds=_bounds_for(feats))
                mt = metrics(y[mask], m.predict(X[mask]))
                if mt["MedAPE"] > thr:
                    bad.append({"feature": f, "lo": float(lo), "hi": float(hi),
                                "n": int(mask.sum()),
                                "MedAPE": round(mt["MedAPE"], 2),
                                "MAPE": round(mt["MAPE"], 2),
                                "R2": round(mt["R2"], 4),
                                "method": "group_cv"})
        for f in BASE_BIN:
            if f not in data[0]:
                continue
            vals = np.array([float(r[f]) for r in data])
            qs = np.unique(np.quantile(vals, [0, 0.25, 0.5, 0.75, 1.0]))
            for lo, hi in zip(qs[:-1], qs[1:]):
                mask = (vals >= lo) & (vals <= hi)
                if mask.sum() < args.min_n:
                    continue
                mt = metrics(y[mask], pred[mask])
                if mt["MedAPE"] > thr:
                    bad.append({"feature": f, "lo": float(lo), "hi": float(hi),
                                "n": int(mask.sum()), "MedAPE": round(mt["MedAPE"], 2),
                                "MAPE": round(mt["MAPE"], 2), "R2": round(mt["R2"], 4)})
        bad.sort(key=lambda z: -z["MedAPE"])
        result["responses"][name] = {"features": feats, "overall": {
            "R2": round(overall["R2"], 4), "MAE": round(overall["MAE"], 5),
            "MAPE": round(overall["MAPE"], 2), "MedAPE": round(overall["MedAPE"], 2)},
            "threshold": thr, "bad_regions": bad[:30]}

    # 可选：独立验证点逐点误差
    if args.val_pred and args.val_true:
        vp = list(csv.DictReader(open(args.val_pred, encoding="utf-8-sig")))
        vt = list(csv.DictReader(open(args.val_true, encoding="utf-8-sig")))
        iso = []
        for p, t in zip(vp, vt):
            item = {"case": t["case"]}
            for name in ("u_avg_mm", "mass_total_g"):
                if p.get(name) and t.get(name):
                    pv, tv = float(p[name]), float(t[name])
                    item[name] = {"pred": pv, "true": tv,
                                  "err_pct": round(100 * (pv - tv) / tv, 2)}
            iso.append(item)
        result["isolated"] = iso

    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[error_map] n={len(rows)} -> {out}")
    for name, r in result["responses"].items():
        print(f"  {name}: overall MedAPE={r['overall']['MedAPE']}%, "
              f"bad_regions={len(r['bad_regions'])}")


if __name__ == "__main__":
    main()
