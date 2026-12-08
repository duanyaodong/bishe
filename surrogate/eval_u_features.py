# -*- coding: utf-8 -*-
"""用现有 244 仿真数据训练 A/E 两组 u 模型，并在 4 个已仿真独立点上测误差。"""
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
from train_surrogate import load_rows, _bounds_for, FEATURES  # noqa: E402
from kriging import Kriging, metrics  # noqa: E402
from features import vector  # noqa: E402

D = os.path.join(ROOT, "out/chat/model_batch/20261206-160937-01/clean240/merged_validation")
VAL = os.path.join(D, "validation_round2/validation_points.csv")
ACT = os.path.join(ROOT, "out/v2/fea_results.csv")
RAW6 = ["wheelbase", "arm_t", "arm_w", "a_ratio", "c_ratio", "n"]
E7 = RAW6 + ["compliance"]


def cv_score(X, y, feats, nugget):
    rng = np.random.default_rng(0)
    r2s, meds = [], []
    for rep in range(5):
        idx = rng.permutation(len(y))
        for te in np.array_split(idx, 5):
            tr = np.setdiff1d(np.arange(len(y)), te)
            m = Kriging(nugget=nugget, n_restart=6, seed=0, log_y=True, trend="linear")
            m.fit(X[tr], y[tr], bounds=_bounds_for(feats))
            mt = metrics(y[te], m.predict(X[te]))
            r2s.append(mt["R2"]); meds.append(mt["MedAPE"])
    return float(np.mean(r2s)), float(np.mean(meds))


def run(feats, name):
    rows, _ = load_rows(os.path.join(D, "manifest.json"),
                        os.path.join(D, "fea_results.csv"),
                        os.path.join(D, "cd_empirical.csv"), ["L", "D"], empirical=True)
    data = [r for r in rows if r.get("u_avg_mm") is not None]
    X = np.array([vector(r, feats) for r in data], float)
    y = np.array([r["u_avg_mm"] for r in data], float)
    best = None
    for ng in (1e-8, 1e-4, 1e-3, 3e-3):
        r2, med = cv_score(X, y, feats, ng)
        if best is None or r2 > best[0]:
            best = (r2, ng, med)
    _, ng, med = best
    # full 5x5 for the chosen nugget
    r2, med = cv_score(X, y, feats, ng)
    model = Kriging(nugget=ng, n_restart=8, seed=0, log_y=True, trend="linear")
    model.fit(X, y, bounds=_bounds_for(feats))

    vp = list(csv.DictReader(open(VAL, encoding="utf-8-sig")))
    act = list(csv.DictReader(open(ACT, encoding="utf-8-sig")))
    out = []
    for r, a in zip(vp, act):
        pred = float(model.predict(np.array([vector(r, feats)]))[0])
        true = float(a["u_avg_mm"])
        old = float(r["u_avg_mm"])
        out.append({"reason": r["reason"], "pred_new": pred, "true": true,
                    "err_new": 100 * (pred - true) / true,
                    "err_old": 100 * (old - true) / true})
    return {"name": name, "n_train": len(y), "nugget": ng,
            "cv_R2": r2, "cv_MedAPE": med, "validation": out}


res = {"A_raw6": run(RAW6, "A_raw6"), "E_raw6_comp": run(E7, "E_raw6_comp")}
print(json.dumps(res, ensure_ascii=False, indent=2))
with open(os.path.join(ROOT, "out", "_u_feature_test.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
