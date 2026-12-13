# -*- coding: utf-8 -*-
"""训练联合角点专家并做盒内验证；通过才写入 corner_meta.json。"""
import argparse, csv, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
from train_surrogate import load_rows, FEATURES
from kriging import Kriging
from features import vector
from corner_expert import gate_weight, save_expert_meta

def _feats(fixed):
    fx = {s.strip() for s in fixed.split(",") if s.strip()}
    return [f for f in FEATURES["u_avg_mm"] if f not in fx]

def inside(r, ranges):
    return all(lo <= float(r[k]) <= hi for k, (lo, hi) in ranges.items())

def apes(pred, true):
    a = np.abs((np.asarray(pred) - np.asarray(true)) / np.asarray(true)) * 100
    return float(np.median(a)), float(np.percentile(a, 90)), float(a.max())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="out/certified_c/registry/manifest.json")
    ap.add_argument("--boxes", default="config/corner_experts.json")
    ap.add_argument("--out", default="out/certified_c/surrogate_frame4/models")
    ap.add_argument("--min-box", type=int, default=8)
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--tau", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fixed", default="L,D")
    args = ap.parse_args()
    cfg = json.load(open(args.boxes, encoding="utf-8"))
    d = os.path.dirname(args.manifest)
    rows, _ = load_rows(args.manifest, os.path.join(d, "fea_results.csv"),
                        os.path.join(d, "cd_empirical.csv"), ["L", "D"], empirical=False)
    rows = [r for r in rows if r.get("u_avg_mm") is not None]
    feats = _feats(args.fixed)
    X = np.array([vector(r, feats) for r in rows]); y = np.array([r["u_avg_mm"] for r in rows])
    rng = np.random.default_rng(args.seed)
    adopted, report = [], []
    for b in cfg["boxes"]:
        name, ranges = b["name"], b["ranges"]
        idx = np.array([i for i, r in enumerate(rows) if inside(r, ranges)])
        if len(idx) < args.min_box:
            report.append({"name": name, "n": len(idx), "adopted": False,
                           "reason": "样本不足"}); print(name, "skip", len(idx)); continue
        rng.shuffle(idx); nte = max(2, int(round(args.test_frac * len(idx))))
        te, tr_box = idx[:nte], idx[nte:]
        tr_global = np.setdiff1d(np.arange(len(y)), te)
        g = Kriging(nugget=0.01, n_restart=5, seed=0, log_y=True, trend="linear")
        g.fit(X[tr_global], y[tr_global])
        e = Kriging(nugget=1e-3, n_restart=5, seed=0, log_y=True, trend="linear")
        e.fit(X[tr_box], y[tr_box])
        gp = g.predict(X[te]); ep = e.predict(X[te])
        w = np.array([gate_weight(rows[i], ranges, args.tau) for i in te])
        bp = (1 - w) * gp + w * ep
        mg = apes(gp, y[te]); me = apes(ep, y[te]); mb = apes(bp, y[te])
        # 必须比全局好 5% 才启用，避免“略差也 adopted”
        ok = (me[2] <= mg[2] * 0.95) or (mb[2] <= mg[2] * 0.95)
        rec = {"name": name, "n": int(len(idx)), "n_test": int(nte),
               "global": mg, "expert": me, "blend": mb, "adopted": bool(ok)}
        report.append(rec); print(name, rec)
        if ok:
            e2 = Kriging(nugget=1e-3, n_restart=5, seed=0, log_y=True, trend="linear")
            e2.fit(X[idx], y[idx]); e2.features = feats
            e2.save(os.path.join(args.out, f"corner_{name}.npz"))
            adopted.append(name)
    os.makedirs(args.out, exist_ok=True)
    meta = save_expert_meta(args.out, cfg["boxes"], args.tau, adopted)
    json.dump({"report": report, "meta": meta}, open(os.path.join(args.out, "corner_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("adopted", adopted)

if __name__ == "__main__":
    main()
