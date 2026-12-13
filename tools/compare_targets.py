# -*- coding: utf-8 -*-
"""u 目标 vs u/F_net 目标 的同折对照实验（P0-1 的证据脚本）。

同一批数据、同一套折划分、同一 Kriging 配置，只换目标：
    u     = u_avg_mm
    C     = u_avg_mm / F_net_N        (mm/N)
另外给三个诊断：
    1) 残差与 F_net 的 Spearman 相关（u 模型的残差应该"跟着载荷跑"）；
    2) 除载荷后残余形状因子 C/C_beam 的离散度（代理真正要学的东西）；
    3) 独立 holdout（data/holdout_final2）上的误差，u 由 C·F 还原后比较。

用法：
  python tools/compare_targets.py --registry out/corner_stage3/registry ^
      --holdout data/holdout_final2 --out out/target_compare.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "surrogate"), os.path.join(ROOT, "sampling")):
    if p not in sys.path:
        sys.path.insert(0, p)

import physics  # noqa: E402
from features import vector  # noqa: E402
from kriging import Kriging, metrics  # noqa: E402
from train_surrogate import load_rows, FEATURES, _blocks  # noqa: E402

TARGETS = {"u": "u_avg_mm", "C": "u_over_F"}


def fit_predict(Xtr, ytr, Xte, feats, nugget=1e-3, seed=0):
    m = Kriging(nugget=nugget, n_restart=8, seed=seed, log_y=True, trend="linear")
    m.fit(Xtr, ytr)
    m.features = feats
    return m.predict(Xte)


def cv(X, y, folds_list, feats, nugget=1e-3):
    yt, yh = [], []
    for te in folds_list:
        tr = np.setdiff1d(np.arange(len(y)), te)
        yh.extend(fit_predict(X[tr], y[tr], X[te], feats, nugget))
        yt.extend(y[te])
    return np.asarray(yt), np.asarray(yh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="out/corner_stage3/registry")
    ap.add_argument("--holdout", default="data/holdout_final2")
    ap.add_argument("--out", default="out/target_compare.json")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows, _, info = load_rows(os.path.join(args.registry, "manifest.json"),
                              os.path.join(args.registry, "fea_results.csv"),
                              os.path.join(args.registry, "cd_empirical.csv"),
                              ["L", "D"], empirical=True)
    print(f"训练集 {len(rows)} 行；丢弃缺 u_avg {info['dropped_missing_u_avg']} 行")

    res = {"n": len(rows), "protocol": {"folds": args.folds, "repeats": args.repeats,
                                       "nugget": 1e-3, "trend": "linear", "log_y": True},
           "targets": {}}

    # 固定折：随机 5 折 × repeats，两目标共用同一组划分
    rng = np.random.default_rng(args.seed)
    rand_folds = []
    for _ in range(args.repeats):
        idx = rng.permutation(len(rows))
        rand_folds.append(list(np.array_split(idx, args.folds)))
    X_all = {t: np.array([vector(r, FEATURES[col]) for r in rows], float)
             for t, col in TARGETS.items()}
    Y_all = {t: np.array([r[col] for r in rows], float) for t, col in TARGETS.items()}
    blk = _blocks(X_all["u"], [FEATURES["u_avg_mm"].index("arm_t"),
                               FEATURES["u_avg_mm"].index("wheelbase")], args.folds)
    blk_folds = [[blk]]  # 单次分块

    for t, col in TARGETS.items():
        X, y = X_all[t], Y_all[t]
        entry = {}
        # 随机 CV（合并所有重复）
        yt, yh = [], []
        for fold in rand_folds:
            a, b = cv(X, y, fold, FEATURES[col])
            yt.extend(a); yh.extend(b)
        yt, yh = np.asarray(yt), np.asarray(yh)
        entry["random_cv"] = {k: round(v, 4) for k, v in metrics(yt, yh).items()}
        entry["random_cv"]["MedAPE"] = round(entry["random_cv"]["MedAPE"], 2)
        entry["random_cv"]["P90APE"] = round(entry["random_cv"]["P90APE"], 2)
        apemax = float(np.max(np.abs((yt - yh) / yt) * 100))
        entry["random_cv"]["APE_max"] = round(apemax, 2)
        entry["random_cv"]["n_pred"] = int(len(yt))
        # 残差 vs 载荷（每个 repeat 覆盖全部样本一次，按 repeat 平铺 F）
        F = np.array([r["F_net_N"] for r in rows])
        Frep = np.tile(F, len(rand_folds))[:len(yt)]
        rho, p = spearmanr(Frep, np.abs(yh - yt))
        entry["resid_vs_F_spearman"] = round(float(rho), 4)
        # 分块 CV
        a, b = cv(X, y, blk, FEATURES[col])
        m = metrics(a, b)
        entry["blocked_cv"] = {"R2": round(m["R2"], 4), "MedAPE": round(m["MedAPE"], 2),
                               "P90APE": round(m["P90APE"], 2),
                               "APE_max": round(float(np.max(np.abs((a - b) / a) * 100)), 2)}
        res["targets"][t] = entry
        print(f"[{t}] random MedAPE={entry['random_cv']['MedAPE']}% "
              f"P90={entry['random_cv']['P90APE']}% max={entry['random_cv']['APE_max']}% | "
              f"blocked MedAPE={entry['blocked_cv']['MedAPE']}% "
              f"P90={entry['blocked_cv']['P90APE']}% | ρ(残差,F)={entry['resid_vs_F_spearman']}")

    # 形状因子
    Ctrue = Y_all["C"]
    cb = []
    for r in rows:
        L = physics.leff_mm(r["wheelbase"])
        cb.append(physics.beam_compliance(L, r["arm_w"], r["arm_t"])
                  + physics.shear_compliance(L, r["arm_w"], r["arm_t"]))
    ratio = Ctrue / np.asarray(cb)
    res["shape_factor"] = {"median": round(float(np.median(ratio)), 3),
                           "p05": round(float(np.quantile(ratio, .05)), 3),
                           "p95": round(float(np.quantile(ratio, .95)), 3),
                           "log_std": round(float(np.std(np.log(ratio))), 3)}
    print(f"[形状因子] C/C_beam median={res['shape_factor']['median']} "
          f"5–95%={res['shape_factor']['p05']}–{res['shape_factor']['p95']} "
          f"log σ={res['shape_factor']['log_std']}")

    # ---------------- 独立 holdout ----------------
    hp = os.path.join(args.holdout, "test_designs.csv")
    ht = os.path.join(args.holdout, "test_fea.csv")
    if os.path.exists(hp) and os.path.exists(ht):
        hrows = []
        # test_fea.csv 没有 n 列，必须按设计键从 test_designs.csv 取回 n
        # （仍用键连接，不用按行 zip）
        K7 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "arm_t", "arm_w"]
        dmap = {}
        for d in csv.DictReader(open(hp, encoding="utf-8-sig")):
            dmap[tuple(round(float(d[k]), 5) for k in K7)] = d
        for a in csv.DictReader(open(ht, encoding="utf-8-sig")):
            if str(a.get("ok", "")).lower() != "true":
                continue
            k = tuple(round(float(a[c]), 5) for c in K7)
            d = dmap.get(k)
            if d is None:
                continue
            rec = {c: float(a[c]) for c in K7[:5]}
            rec["n"] = float(d["n"])
            rec.update({c: float(a[c]) for c in K7[5:]})
            rec["u_avg_mm"] = float(a["u_avg_mm"])
            rec["mass_total_g"] = float(a["mass_total_g"])
            rec["F_net_N"] = float(a["F_net_N"])
            rec["compliance"] = rec["wheelbase"] ** 3 / (rec["arm_w"] * rec["arm_t"] ** 3)
            rec["u_over_F"] = physics.compliance_mm_per_n(rec["u_avg_mm"], rec["F_net_N"])
            hrows.append(rec)
        hold = {"n": len(hrows)}
        for t, col in TARGETS.items():
            m = Kriging(nugget=1e-3, n_restart=8, seed=args.seed, log_y=True,
                        trend="linear")
            m.fit(X_all[t], Y_all[t])
            m.features = FEATURES[col]
            Xh = np.array([vector(r, FEATURES[col]) for r in hrows], float)
            pred = m.predict(Xh)
            truth = np.array([r[col] for r in hrows])
            mt = metrics(truth, pred)
            hold[t] = {"R2": round(mt["R2"], 4), "MedAPE": round(mt["MedAPE"], 2),
                       "P90APE": round(mt["P90APE"], 2),
                       "APE_max": round(float(np.max(np.abs((truth - pred) / truth) * 100)), 2)}
            # 用 C 预测还原 u 的工程误差
            if t == "C":
                Fh = np.array([r["F_net_N"] for r in hrows])
                uh = np.array([r["u_avg_mm"] for r in hrows])
                pu = pred * Fh
                mu_ = metrics(uh, pu)
                hold["u_from_C"] = {"R2": round(mu_["R2"], 4),
                                    "MedAPE": round(mu_["MedAPE"], 2),
                                    "P90APE": round(mu_["P90APE"], 2),
                                    "APE_max": round(float(np.max(
                                        np.abs((uh - pu) / uh) * 100)), 2)}
            print(f"[holdout {t}] MedAPE={hold[t]['MedAPE']}% "
                  f"P90={hold[t]['P90APE']}% max={hold[t]['APE_max']}%")
        res["holdout"] = hold

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
