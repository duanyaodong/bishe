# -*- coding: utf-8 -*-
"""对比全局 E、薄臂局部 Kriging、物理残差 Kriging 在 4 个独立点上的 u 误差。"""
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
from train_surrogate import load_rows, _bounds_for, FEATURES  # noqa: E402
from kriging import Kriging, metrics  # noqa: E402
from features import vector, add_features  # noqa: E402

D = os.path.join(ROOT, "out/chat/model_batch/20261206-160937-01/clean240/registry5")
VAL = os.path.join(ROOT, "out/chat/model_batch/20261206-160937-01/clean240/registry4/validation_round3/validation_points.csv")
ACT = os.path.join(ROOT, "out/v3/rep1.csv")
FEATS = FEATURES["u_avg_mm"]


def main():
    rows, _ = load_rows(os.path.join(D, "manifest.json"),
                        os.path.join(D, "fea_results.csv"),
                        os.path.join(D, "cd_empirical.csv"), ["L", "D"], empirical=True)
    data = [r for r in rows if r.get("u_avg_mm") is not None]
    X = np.array([vector(r, FEATS) for r in data], float)
    y = np.array([r["u_avg_mm"] for r in data], float)
    arm = np.array([r["arm_t"] for r in data], float)
    comp = np.array([r["compliance"] for r in data], float)

    # 全局 E（加载已训练模型）
    glob = Kriging.load(os.path.join(D, "surrogate/models/u_avg_mm.npz"))

    # 薄臂局部 Kriging
    mask = arm < 6.0
    loc = Kriging(nugget=0.01, n_restart=8, seed=0, log_y=True, trend="constant")
    loc.fit(X[mask], y[mask], bounds=_bounds_for(FEATS))

    # 物理残差：log u ~ a + b log(compliance)，Kriging 学残差
    z = np.log(comp); ly = np.log(y)
    b1, b0 = np.polyfit(z, ly, 1)
    resid = ly - (b0 + b1 * z)
    rg = Kriging(nugget=0.01, n_restart=8, seed=0, log_y=False, trend="constant")
    rg.fit(X, resid, bounds=_bounds_for(FEATS))

    vp = list(csv.DictReader(open(VAL, encoding="utf-8-sig")))
    act = list(csv.DictReader(open(ACT, encoding="utf-8-sig")))
    print(f"global/local n: {len(y)}/{mask.sum()}")
    print("point      true     global   err% | local    err% | residual err%")
    out = []
    for r, a in zip(vp, act):
        zz = vector(r, FEATS)
        true = float(a["u_avg_mm"])
        gp = float(glob.predict(np.array([zz]))[0])
        lp = float(loc.predict(np.array([zz]))[0])
        rp = float(np.exp((b0 + b1 * np.log(float(add_features(r)["compliance"]))) +
                          float(rg.predict(np.array([zz]))[0])))
        out.append({"reason": r["reason"], "true": true,
                    "global": gp, "local": lp, "residual": rp,
                    "err_global": 100*(gp-true)/true,
                    "err_local": 100*(lp-true)/true,
                    "err_residual": 100*(rp-true)/true})
        print(f'{r["reason"]:10s} {true:8.5f} {gp:8.5f} {100*(gp-true)/true:6.1f} | '
              f'{lp:8.5f} {100*(lp-true)/true:6.1f} | {rp:8.5f} {100*(rp-true)/true:6.1f}')
    json.dump(out, open(os.path.join(ROOT, "out", "_local_u_models.json"), "w"),
              ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
