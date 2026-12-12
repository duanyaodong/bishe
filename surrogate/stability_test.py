# -*- coding: utf-8 -*-
"""静态 C 的 u 误差稳定性：bootstrap 重训 + 固定 holdout 诊断。"""
import argparse, csv, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
from train_surrogate import load_rows, FEATURES
from kriging import Kriging
from features import vector

FEATS = FEATURES["u_avg_mm"]
BANDS = [(3, 4), (4, 4.5), (4.5, 6), (6, 10), (10, 17), (17, 18)]


def fit_route(Xtr, ytr, armtr, Xte):
    glob = Kriging(nugget=0.01, n_restart=6, seed=0, log_y=True, trend="linear")
    glob.fit(Xtr, ytr)
    locals_ = []
    for lo, hi in BANDS:
        m = (armtr >= lo) & (armtr < hi)
        if m.sum() >= 20:
            k = Kriging(nugget=1e-3, n_restart=6, seed=0, log_y=True, trend="linear")
            k.fit(Xtr[m], ytr[m]); locals_.append((lo, hi, k))
    pred = np.empty(len(Xte)); covered = np.zeros(len(Xte), bool)
    arm = Xte[:, FEATS.index("arm_t")]
    for lo, hi, k in locals_:
        m = (arm >= lo) & (arm < hi) & (~covered)
        if m.any():
            pred[m] = k.predict(Xte[m]); covered |= m
    if (~covered).any():
        pred[~covered] = glob.predict(Xte[~covered])
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="out/c_workflow/registry/manifest.json")
    ap.add_argument("--holdout", default="data/holdout_final")
    ap.add_argument("--boot", type=int, default=20)
    ap.add_argument("--mode", default="bootstrap", choices=["bootstrap", "subsample"])
    ap.add_argument("--frac", type=float, default=0.8)
    ap.add_argument("--out", default="out/c_workflow/stability.json")
    args = ap.parse_args()
    d = os.path.dirname(args.manifest)
    rows, _ = load_rows(args.manifest, os.path.join(d, "fea_results.csv"),
                        os.path.join(d, "cd_empirical.csv"), ["L", "D"], empirical=False)
    data = [r for r in rows if r.get("u_avg_mm") is not None]
    X = np.array([vector(r, FEATS) for r in data], float)
    y = np.array([r["u_avg_mm"] for r in data], float)
    arm = np.array([r["arm_t"] for r in data], float)
    hd = list(csv.DictReader(open(os.path.join(args.holdout, "test_designs.csv"),
                                  encoding="utf-8-sig")))
    hf = {r["case"]: r for r in csv.DictReader(
        open(os.path.join(args.holdout, "test_fea.csv"), encoding="utf-8-sig"))}
    HX, HY, HA = [], [], []
    for i, h in enumerate(hd):
        a = hf.get(f"case_{i:04d}")
        if a and str(a.get("ok", "")).lower() == "true":
            HX.append(vector(h, FEATS)); HY.append(float(a["u_avg_mm"])); HA.append(float(h["arm_t"]))
    HX = np.array(HX); HY = np.array(HY); HA = np.array(HA)
    rng = np.random.default_rng(0)
    recs = []
    for b in range(args.boot):
        if args.mode == "subsample":
            idx = rng.choice(len(y), size=max(20, int(args.frac * len(y))), replace=False)
        else:
            idx = rng.integers(0, len(y), len(y))
        p = fit_route(X[idx], y[idx], arm[idx], HX)
        e = 100 * (p - HY) / HY
        ape = np.abs(e)
        rec = {"boot": b, "MedAPE": float(np.median(ape)), "MAPE": float(ape.mean()),
               "P90": float(np.percentile(ape, 90)), "max": float(ape.max()),
               "n_gt15": int((ape > 15).sum())}
        bands = []
        for lo, hi in BANDS:
            m = (HA >= lo) & (HA < hi)
            if m.any():
                bands.append({"arm_t": [lo, hi], "n": int(m.sum()),
                              "MedAPE": float(np.median(ape[m])),
                              "max": float(ape[m].max())})
        rec["by_arm_t"] = bands
        recs.append(rec)
        print(b, round(rec["MedAPE"], 2), round(rec["P90"], 2), round(rec["max"], 2), rec["n_gt15"])
    def s(k):
        v = np.array([r[k] for r in recs])
        return {"mean": float(v.mean()), "std": float(v.std()),
                "min": float(v.min()), "max": float(v.max()),
                "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95))}
    out = {"n_train": len(y), "n_holdout": len(HY), "boot": args.boot,
           "mode": args.mode, "frac": args.frac,
           "MedAPE": s("MedAPE"), "P90": s("P90"), "max": s("max"),
           "n_gt15": s("n_gt15"), "runs": recs}
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("SUMMARY", json.dumps({k: out[k] for k in ("MedAPE", "P90", "max", "n_gt15")},
                                ensure_ascii=False))


if __name__ == "__main__":
    main()
