# -*- coding: utf-8 -*-
"""学习曲线：固定分层测试集，不同训练量，同一模型。"""
import argparse, csv, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
from train_surrogate import load_rows, FEATURES
from kriging import Kriging
from features import vector

BANDS = [(3, 4), (4, 4.5), (4.5, 6), (6, 10), (10, 18), (18, 99)]


def fit_route(Xtr, ytr, armtr, Xte):
    glob = Kriging(nugget=0.01, n_restart=4, seed=0, log_y=True, trend="linear")
    glob.fit(Xtr, ytr)
    loc = []
    for lo, hi in BANDS:
        m = (armtr >= lo) & (armtr < hi)
        if m.sum() >= 20:
            k = Kriging(nugget=1e-3, n_restart=4, seed=0, log_y=True, trend="linear")
            k.fit(Xtr[m], ytr[m]); loc.append((lo, hi, k))
    p = np.empty(len(Xte)); cov = np.zeros(len(Xte), bool)
    arm = Xte[:, FEATURES["u_avg_mm"].index("arm_t")]
    for lo, hi, k in loc:
        m = (arm >= lo) & (arm < hi) & (~cov)
        if m.any():
            p[m] = k.predict(Xte[m]); cov |= m
    if (~cov).any():
        p[~cov] = glob.predict(Xte[~cov])
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="out/chat/full_workflow/registry_supp/manifest.json")
    ap.add_argument("--sizes", default="80,160,240,320,400,480")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--out", default="out/learning_curve.json")
    args = ap.parse_args()
    d = os.path.dirname(args.manifest)
    rows, _ = load_rows(args.manifest, os.path.join(d, "fea_results.csv"),
                        os.path.join(d, "cd_empirical.csv"), ["L", "D"], empirical=False)
    data = [r for r in rows if r.get("u_avg_mm") is not None]
    y = np.array([r["u_avg_mm"] for r in data])
    arm = np.array([r["arm_t"] for r in data])
    X = np.array([vector(r, FEATURES["u_avg_mm"]) for r in data])
    rng = np.random.default_rng(0)
    # 分层固定测试集
    test = []
    for lo, hi in BANDS:
        idx = np.where((arm >= lo) & (arm < hi))[0]
        rng.shuffle(idx); test.extend(idx[:max(1, int(round(args.test_frac * len(idx))))] if len(idx) else [])
    test = np.array(sorted(set(test))); train_pool = np.setdiff1d(np.arange(len(y)), test)
    print("n", len(y), "test", len(test), "pool", len(train_pool))
    records = []
    for n in [int(x) for x in args.sizes.split(",")]:
        if n > len(train_pool):
            continue
        for s in range(args.seeds):
            r = np.random.default_rng(1000 + s)
            # 按 band 比例抽样
            pick = []
            for lo, hi in BANDS:
                idx = train_pool[(arm[train_pool] >= lo) & (arm[train_pool] < hi)]
                if len(idx) == 0:
                    continue
                k = max(1, int(round(n * len(idx) / len(train_pool))))
                pick.extend(r.choice(idx, size=min(k, len(idx)), replace=False))
            pick = np.array(list(dict.fromkeys(pick)))
            if len(pick) > n:
                pick = r.choice(pick, size=n, replace=False)
            elif len(pick) < n:
                rest = np.setdiff1d(train_pool, pick)
                pick = np.concatenate([pick, r.choice(rest, size=n - len(pick), replace=False)])
            p = fit_route(X[pick], y[pick], arm[pick], X[test])
            ape = np.abs((p - y[test]) / y[test]) * 100
            rec = {"n": int(n), "seed": s, "MedAPE": float(np.median(ape)),
                   "P90": float(np.percentile(ape, 90)), "max": float(ape.max()),
                   "n_gt15": int((ape > 15).sum())}
            records.append(rec); print(rec, flush=True)
    json.dump({"n_total": len(y), "n_test": len(test), "records": records},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
