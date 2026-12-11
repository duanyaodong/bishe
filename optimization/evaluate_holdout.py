# -*- coding: utf-8 -*-
"""在固定 holdout 上评估模型（5 seeds 共用同一测试集）。"""
import argparse, csv, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
from hybrid_u import load_hybrid
from features import vector
from train_surrogate import FEATURES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", default=os.path.join(ROOT, "data/holdout"))
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    designs = list(csv.DictReader(open(os.path.join(args.holdout, "test_designs.csv"),
                                       encoding="utf-8-sig")))
    fea = {r["case"]: r for r in csv.DictReader(
        open(os.path.join(args.holdout, "test_fea.csv"), encoding="utf-8-sig"))}
    um = load_hybrid(args.models)
    mu = None
    try:
        from kriging import Kriging
        mu = Kriging.load(os.path.join(args.models, "mass_total_g.npz"))
    except Exception:
        mu = None
    rows = []
    for i, d in enumerate(designs):
        a = fea.get(f"case_{i:04d}")
        if not a or str(a.get("ok", "")).lower() != "true":
            continue
        pu = float(um.predict(np.array([vector(d, um.features)]))[0])
        tu = float(a["u_avg_mm"])
        item = {"arm_t": float(d["arm_t"]), "u_pred": pu, "u_true": tu,
                "u_err": 100 * (pu - tu) / tu}
        if mu is not None:
            pm = float(mu.predict(np.array([vector(d, mu.features)]))[0])
            tm = float(a["mass_total_g"])
            item.update(mass_pred=pm, mass_true=tm, mass_err=100 * (pm - tm) / tm)
        rows.append(item)
    def stats(key):
        v = np.array([abs(r[key]) for r in rows if key in r])
        return {"n": len(v), "MAE": round(float(v.mean()), 3),
                "MedAPE": round(float(np.median(v)), 3),
                "P90": round(float(np.percentile(v, 90)), 3),
                "max": round(float(v.max()), 3)}
    bands = [(3, 4), (4, 4.5), (4.5, 6), (6, 10), (10, 18)]
    by_band = []
    for lo, hi in bands:
        sub = [r for r in rows if lo <= r["arm_t"] < hi]
        if sub:
            v = np.array([abs(r["u_err"]) for r in sub])
            by_band.append({"arm_t": [lo, hi], "n": len(sub),
                            "u_MedAPE": round(float(np.median(v)), 2),
                            "u_max": round(float(v.max()), 2)})
    rep = {"models": os.path.abspath(args.models), "n": len(rows),
           "u": stats("u_err"), "mass": stats("mass_err"), "by_arm_t": by_band}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(rep, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
