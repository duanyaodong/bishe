# -*- coding: utf-8 -*-
"""u_avg 特征消融试验：同一 5×5 CV 下比较不同物理特征组合。"""
import csv
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
import doe  # noqa: E402
from kriging import Kriging, metrics  # noqa: E402

DATA = os.path.join(ROOT, "out/chat/model_batch/20261206-160937-01/clean240/"
                          "runs/20261208-191856-01/fea_results.csv")
BASE = ["wheelbase", "arm_t", "arm_w", "a_ratio", "c_ratio", "n"]
SETS = {
    "A_raw6": BASE,
    "B_raw+t3+comp": BASE + ["arm_t3", "compliance"],
    "C_no_t+t3+comp": ["wheelbase", "arm_w", "a_ratio", "c_ratio", "n", "arm_t3", "compliance"],
    "D_no_t_no_W+t3+comp": ["arm_w", "a_ratio", "c_ratio", "n", "arm_t3", "compliance"],
    "E_raw+comp": BASE + ["compliance"],
    "F_raw+t3": BASE + ["arm_t3"],
    "G_no_t_log": ["wheelbase", "arm_w", "a_ratio", "c_ratio", "n", "log_arm_t", "log_compliance"],
}
COMP_MIN = doe.BOUND["wheelbase"][0] ** 3 / (doe.BOUND["arm_w"][1] * doe.BOUND["arm_t"][1] ** 3)
COMP_MAX = doe.BOUND["wheelbase"][1] ** 3 / (doe.BOUND["arm_w"][0] * doe.BOUND["arm_t"][0] ** 3)


def add(d):
    d = {k: float(d[k]) for k in BASE}
    d["arm_t3"] = d["arm_t"] ** 3
    d["compliance"] = d["wheelbase"] ** 3 / (d["arm_w"] * d["arm_t"] ** 3)
    d["log_arm_t"] = math.log(d["arm_t"])
    d["log_compliance"] = math.log(d["compliance"])
    return d


def bounds(name):
    if name in doe.BOUND:
        return doe.BOUND[name]
    t_lo, t_hi = doe.BOUND["arm_t"]
    w_lo, w_hi = doe.BOUND["arm_w"]
    b_lo, b_hi = doe.BOUND["wheelbase"]
    return {
        "arm_t3": (t_lo ** 3, t_hi ** 3),
        "compliance": (COMP_MIN, COMP_MAX),
        "log_arm_t": (math.log(t_lo), math.log(t_hi)),
        "log_compliance": (math.log(COMP_MIN), math.log(COMP_MAX)),
    }[name]


def main():
    rows = [r for r in csv.DictReader(open(DATA, encoding="utf-8-sig"))
            if r["ok"].lower() == "true"]
    man = json.load(open(os.path.join(os.path.dirname(DATA), "manifest.json"),
                         encoding="utf-8-sig"))
    designs = {c["case"]: c["design"] for c in man["cases"] if c.get("ok")}
    for r in rows:
        r["n"] = designs[r["case"]]["n"]
    y = np.array([float(r["u_avg_mm"]) for r in rows])
    arm_t = np.array([float(r["arm_t"]) for r in rows])
    out = {"data": DATA, "n": len(rows), "sets": {}}
    rng = np.random.default_rng(0)
    for name, feats in SETS.items():
        X = np.array([[add(r)[f] for f in feats] for r in rows], float)
        lo = np.array([bounds(f)[0] for f in feats], float)
        hi = np.array([bounds(f)[1] for f in feats], float)
        all_true, all_pred = [], []
        for rep in range(5):
            oof = np.empty(len(y))
            idx = rng.permutation(len(y))
            for te in np.array_split(idx, 5):
                tr = np.setdiff1d(np.arange(len(y)), te)
                m = Kriging(nugget=1e-3, n_restart=6, seed=0,
                            log_y=True, trend="linear")
                m.fit(X[tr], y[tr], bounds=(lo, hi))
                oof[te] = m.predict(X[te])
            all_true.append(y.copy()); all_pred.append(oof)
        def score(mask):
            r2s, maes, meds = [], [], []
            for yt, yp in zip(all_true, all_pred):
                mt = metrics(yt[mask], yp[mask])
                r2s.append(mt["R2"]); maes.append(mt["MAE"]); meds.append(mt["MedAPE"])
            return {"R2": float(np.mean(r2s)), "MAE": float(np.mean(maes)),
                    "MedAPE": float(np.mean(meds))}
        res = {"features": feats, "all": score(np.ones(len(y), bool)),
               "thin_arm_lt5": score(arm_t < 5.0),
               "high_u_gt005": score(y > 0.05)}
        out["sets"][name] = res
        a = res["all"]; t = res["thin_arm_lt5"]; h = res["high_u_gt005"]
        print(f"{name:22s} all R2={a['R2']:.4f} MedAPE={a['MedAPE']:.2f}% | "
              f"thin R2={t['R2']:.4f} MedAPE={t['MedAPE']:.2f}% | "
              f"high R2={h['R2']:.4f} MedAPE={h['MedAPE']:.2f}%")
    path = os.path.join(ROOT, "out", "_feature_ablation.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("->", path)


if __name__ == "__main__":
    main()
