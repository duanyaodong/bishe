# -*- coding: utf-8 -*-
"""训练集 CV 对比：特征集 × 模型；不看 holdout。"""
import argparse, csv, json, os, sys
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
from train_surrogate import load_rows, FEATURES
from kriging import Kriging
from features import add_features

RAW = ["wheelbase", "arm_t", "arm_w", "a_ratio", "c_ratio", "n"]
BASE = RAW + ["compliance"]
CAD = ["L_eff_t", "r_blend_t", "pad_d_t", "root_vol_norm",
       "root_area_norm", "pad_vol_norm", "compliance_beam", "stress_index"]


def feats_for(row, kind):
    d = add_features(row)
    d["t_over_W"] = d["arm_t"] / d["wheelbase"]
    d["w_over_t"] = d["arm_w"] / d["arm_t"]
    d["W_over_D"] = d["wheelbase"] / d["D"]
    d["a_over_c"] = d["a_ratio"] / d["c_ratio"]
    d["root_over_t"] = (0.08 * d["D"]) / d["arm_t"]
    d["pad_over_t"] = 28.0 / d["arm_t"]
    if kind == "A":
        names = RAW
    elif kind == "B":
        names = BASE
    elif kind == "J":
        names = BASE + ["log_C_bend_eff"]
    elif kind == "K":
        names = BASE + ["log_C_bend_eff", "log_C_shear"]
    elif kind == "L":
        names = BASE + ["log_C_bend_eff", "log_C_shear", "pad_ratio"]
    elif kind == "H":
        names = BASE + CAD
    elif kind == "I":
        names = BASE + ["volume_mm3", "area_mm2", "L_eff_t", "compliance_beam"]
    elif kind == "F":
        names = ["wheelbase", "arm_t", "arm_w", "compliance"]
    elif kind == "G":
        names = ["wheelbase", "arm_t", "arm_w", "compliance",
                 "t_over_W", "w_over_t", "root_over_t", "pad_over_t"]
    else:
        names = BASE + ["t_over_W", "w_over_t", "W_over_D", "a_over_c",
                        "root_over_t", "pad_over_t"]
    return [float(d[n]) for n in names], names


def fit_predict(kind, model, Xtr, ytr, Xte, ctr, cte):
    if model == "gp":
        m = Kriging(nugget=0.01, n_restart=6, seed=0, log_y=True, trend="linear")
        m.fit(Xtr, ytr); return m.predict(Xte)
    if model == "ens":
        p1 = fit_predict(kind, "gp", Xtr, ytr, Xte, ctr, cte)
        p2 = fit_predict(kind, "resid", Xtr, ytr, Xte, ctr, cte)
        return 0.5 * (p1 + p2)
    if model == "resid":
        b1, b0 = np.polyfit(np.log(ctr), np.log(ytr), 1)
        r = np.log(ytr) - (b0 + b1 * np.log(ctr))
        m = Kriging(nugget=0.01, n_restart=6, seed=0, log_y=False, trend="linear")
        m.fit(Xtr, r)
        return np.exp(b0 + b1 * np.log(cte) + m.predict(Xte))
    if model == "gbm":
        m = GradientBoostingRegressor(n_estimators=300, max_depth=2,
                                      learning_rate=0.05, random_state=0)
        m.fit(Xtr, np.log(ytr)); return np.exp(m.predict(Xte))
    if model == "et":
        m = ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2,
                                random_state=0, n_jobs=-1)
        m.fit(Xtr, np.log(ytr)); return np.exp(m.predict(Xte))
    raise ValueError(model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="out/c_workflow/registry/manifest.json")
    ap.add_argument("--out", default="out/model_compare.json")
    ap.add_argument("--geometry", default="")
    args = ap.parse_args()
    rows, _ = load_rows(args.manifest,
                        os.path.join(os.path.dirname(args.manifest), "fea_results.csv"),
                        os.path.join(os.path.dirname(args.manifest), "cd_empirical.csv"),
                        ["L", "D"], empirical=False)
    if args.geometry and os.path.exists(args.geometry):
        g = {r["case"]: r for r in csv.DictReader(open(args.geometry, encoding="utf-8-sig"))}
        for r in rows:
            base = r["case"].split("_", 1)[-1]
            src = g.get(base) or g.get(r["case"]) or {}
            r.update({k: float(v) for k, v in src.items()
                      if k != "case" and v not in ("", None)})
    data = [r for r in rows if r.get("u_avg_mm") is not None]
    y = np.array([r["u_avg_mm"] for r in data], float)
    arm = np.array([r["arm_t"] for r in data], float)
    comp = np.array([add_features(r)["compliance"] for r in data], float)
    rng = np.random.default_rng(0)
    folds = []
    for rep in range(2):
        idx = rng.permutation(len(y))
        for te in np.array_split(idx, 5):
            folds.append((np.setdiff1d(np.arange(len(y)), te), te))
    results = []
    for fk in ("A", "B", "J", "K", "L"):
        X, names = np.array([feats_for(r, fk)[0] for r in data], float), feats_for(data[0], fk)[1]
        for model in ("gp", "resid", "ens"):
            pred = np.empty(len(y))
            for tr, te in folds:
                pred[te] = fit_predict(names, model, X[tr], y[tr], X[te], comp[tr], comp[te])
            ape = np.abs((pred - y) / y) * 100
            bands = []
            for lo, hi in ((3, 4), (4, 4.5), (4.5, 6), (6, 10), (10, 18)):
                m = (arm >= lo) & (arm < hi)
                if m.any():
                    bands.append({"arm_t": [lo, hi], "n": int(m.sum()),
                                  "MedAPE": round(float(np.median(ape[m])), 2),
                                  "P90": round(float(np.percentile(ape[m], 90)), 2),
                                  "max": round(float(ape[m].max()), 2)})
            rec = {"features": fk, "model": model, "n_features": len(names),
                   "MedAPE": round(float(np.median(ape)), 2),
                   "MAPE": round(float(ape.mean()), 2),
                   "P90": round(float(np.percentile(ape, 90)), 2),
                   "max": round(float(ape.max()), 2),
                   "by_arm_t": bands}
            results.append(rec)
            print(fk, model, rec["MedAPE"], rec["P90"], rec["max"], flush=True)
    results.sort(key=lambda x: (x["P90"], x["max"]))
    json.dump({"n": len(y), "folds": len(folds), "results": results},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("BEST", json.dumps(results[0], ensure_ascii=False))


if __name__ == "__main__":
    main()
