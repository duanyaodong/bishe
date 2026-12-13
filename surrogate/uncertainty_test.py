# -*- coding: utf-8 -*-
"""异方差 + conformal/quantile 上界实验。"""
import argparse, csv, json, os, sys
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
from train_surrogate import load_rows, FEATURES
from kriging import Kriging
from features import vector

FEATS = [f for f in FEATURES["u_avg_mm"] if f not in ("L", "D")]

def load(path):
    rows, _ = load_rows(f"{path}/manifest.json", f"{path}/fea_results.csv",
                        f"{path}/cd_empirical.csv", ["L", "D"], empirical=False)
    rows = [r for r in rows if r.get("u_avg_mm") is not None]
    return np.array([vector(r, FEATS) for r in rows]), np.array([r["u_avg_mm"] for r in rows])

def load_hold(path):
    d = list(csv.DictReader(open(f"{path}/test_designs.csv", encoding="utf-8-sig")))
    f = {r["case"]: r for r in csv.DictReader(open(f"{path}/test_fea.csv", encoding="utf-8-sig"))}
    X, y = [], []
    for i, r in enumerate(d):
        a = f.get(f"case_{i:04d}")
        if a and a["ok"].lower() == "true":
            X.append(vector(r, FEATS)); y.append(float(a["u_avg_mm"]))
    return np.array(X), np.array(y)

def metrics(y, upper):
    y = np.asarray(y); upper = np.asarray(upper)
    return {"coverage": round(float((y <= upper).mean()) * 100, 2),
            "median_width": round(float(np.median((upper - y) / y)) * 100, 2),
            "mean_width": round(float(np.mean((upper - y) / y)) * 100, 2)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="out/corner_stage3/registry")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--out", default="out/uncertainty_test.json")
    args = ap.parse_args()
    X, y = load(args.registry)
    rng = np.random.default_rng(0); idx = rng.permutation(len(y)); folds = np.array_split(idx, 5)
    oof = np.empty(len(y)); oof_std = np.empty(len(y))
    for te in folds:
        tr = np.setdiff1d(np.arange(len(y)), te)
        m = Kriging(nugget=0.01, n_restart=3, seed=0, log_y=True, trend="linear")
        m.fit(X[tr], y[tr]); p, s = m.predict(X[te], return_std=True)
        oof[te] = p; oof_std[te] = s
    rel = (y - oof) / y
    absrel = np.abs(rel)
    # 异方差尺度：log|相对残差| 的 Kriging
    hm = Kriging(nugget=0.01, n_restart=3, seed=0, log_y=False, trend="linear")
    hm.fit(X, np.log(absrel + 1e-3))
    scale = np.exp(hm.predict(X)); scale = np.clip(scale, 1e-3, None)
    z = rel / scale
    q_abs = float(np.quantile(absrel, 1 - args.alpha))
    q_rel = float(np.quantile(rel, 1 - args.alpha))
    q_z = float(np.quantile(z, 1 - args.alpha))
    # 点模型
    base = Kriging(nugget=0.01, n_restart=5, seed=0, log_y=True, trend="linear")
    base.fit(X, y)
    # quantile GBM（直接 u）
    qm = GradientBoostingRegressor(loss="quantile", alpha=1 - args.alpha,
                                   n_estimators=300, max_depth=2, learning_rate=0.05,
                                   random_state=0)
    qm.fit(X, y)
    res = {}
    for name, path in [("normal", "data/holdout_certified"), ("tail", "out/full_grid/holdout")]:
        H, hy = load_hold(path)
        p = base.predict(H); s = np.exp(hm.predict(H)); s = np.clip(s, 1e-3, None)
        q = qm.predict(H)
        res[name] = {
            "n": int(len(hy)),
            "base_point": {"MedAPE": round(float(np.median(np.abs((p - hy) / hy)) * 100), 2),
                           "max": round(float(np.max(np.abs((p - hy) / hy)) * 100), 2)},
            "abs_conformal": metrics(hy, p + q_abs),
            "rel_conformal": metrics(hy, p * (1 + max(0.0, q_rel))),
            "hetero_conformal": metrics(hy, p + q_z * s),
            "quantile_gbm": metrics(hy, q),
        }
    out = {"n_train": len(y), "alpha": args.alpha,
           "q_abs": q_abs, "q_rel": q_rel, "q_z": q_z,
           "hetero_spearman": round(float(np.corrcoef(np.argsort(np.argsort(scale)), np.argsort(np.argsort(absrel)))[0, 1]), 3),
           "holdout": res}
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
