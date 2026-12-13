# -*- coding: utf-8 -*-
"""按 kNN 覆盖 + leverage + greedy maximin 选补点（不使用测试集）。"""
import argparse, csv, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
import doe, geom_guard
from features import vector
from train_surrogate import load_rows, FEATURES

FIELDS = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="out/corner_stage3/registry")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--pool", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="out/coverage_pick/pick.csv")
    ap.add_argument("--bounds-profile", default="certified")
    args = ap.parse_args()
    doe.set_profile(args.bounds_profile)
    rows, _ = load_rows(f"{args.registry}/manifest.json", f"{args.registry}/fea_results.csv",
                        f"{args.registry}/cd_empirical.csv", ["L", "D"], empirical=False)
    base = [r for r in rows if r.get("u_avg_mm") is not None]
    feats = [f for f in FEATURES["u_avg_mm"] if f not in ("L", "D")]
    B = np.array([vector(r, feats) for r in base], float)
    mu, sd = B.mean(0), B.std(0); sd[sd < 1e-12] = 1
    Zb = (B - mu) / sd
    rng = np.random.default_rng(args.seed)
    fixed = {"L": 300.0, "D": 60.0}
    names = list(doe.BOUND.keys())
    cand = []
    tries = 0
    while len(cand) < args.pool and tries < args.pool * 30:
        tries += 1
        u = rng.random(len(names))
        r = {}
        for k, v in zip(names, u):
            lo, hi = doe.BOUND[k]
            r[k] = lo + (hi - lo) * v
        r.update(fixed)
        rec = geom_guard.judge(r, with_slack=False)
        if rec.get("verdict") == "PASS":
            cand.append(r)
    C = np.array([vector(r, feats) for r in cand], float)
    Zc = (C - mu) / sd
    # kNN 到训练集
    d_base = np.sqrt(((Zc[:, None, :] - Zb[None, :, :]) ** 2).sum(2)).min(1)
    # leverage：二次基 + ridge
    def design(Z):
        cols = [np.ones(len(Z))] + [Z[:, i] for i in range(Z.shape[1])]
        for i in range(Z.shape[1]):
            for j in range(i, Z.shape[1]):
                cols.append(Z[:, i] * Z[:, j])
        return np.column_stack(cols)
    Dm = design(np.vstack([Zb, Zc]))
    H = Dm @ np.linalg.pinv(Dm.T @ Dm, rcond=1e-8) @ Dm.T
    lev = np.clip(np.diag(H)[len(Zb):], 0, None)
    dnorm = (d_base - d_base.min()) / max(d_base.max() - d_base.min(), 1e-12)
    lnorm = (lev - lev.min()) / max(lev.max() - lev.min(), 1e-12)
    score = 0.7 * dnorm + 0.3 * lnorm
    # greedy maximin：先选 score 最高，之后兼顾 dmin
    sel = [int(np.argmax(score))]
    dmin = np.sqrt(((Zc - Zc[sel[0]]) ** 2).sum(1))
    dmin[sel[0]] = -1
    while len(sel) < args.n:
        s = 0.7 * (dmin / max(dmin.max(), 1e-12)) + 0.3 * lnorm
        s[sel] = -1
        i = int(np.argmax(s)); sel.append(i)
        dmin = np.minimum(dmin, np.sqrt(((Zc - Zc[i]) ** 2).sum(1)))
        dmin[sel] = -1
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
        for i in sel:
            w.writerow({k: cand[i][k] for k in FIELDS})
    json.dump({"n_base": len(base), "pool": len(cand), "selected": len(sel),
               "knn_min_mean": float(d_base[sel].mean()),
               "leverage_mean": float(lev[sel].mean())},
              open(os.path.join(os.path.dirname(args.out), "coverage_report.json"), "w"),
              ensure_ascii=False, indent=2)
    print("selected", len(sel), "pool", len(cand), "knn_mean", round(float(d_base[sel].mean()), 3))

if __name__ == "__main__":
    main()
