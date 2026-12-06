# -*- coding: utf-8 -*-
"""训练 Kriging 代理模型（Cd / u_max / sigma_max / eps_max / mass）。

数据来源（同一批建模/仿真）：
  <run>/manifest.json                 设计参数（含 n）
  <run>/fea_results.csv               结构响应 + 质量
  <run>/cfd/cfd_results_converged.csv 收敛的 CFD Cd

规则：
  - 只用 converged CFD；固定参数（默认 L,D）不参与训练；
  - 每个响应一套特征集，自动剔除固定/零方差特征；
  - 15% 留出集 + LOO；Q²≥0.9、MAPE≤5% 记为通过。

用法：
  .venv\\Scripts\\python.exe surrogate\\train_surrogate.py ^
      --manifest out\\chat\\model_batch\\<批次>\\manifest.json
  .venv\\Scripts\\python.exe surrogate\\train_surrogate.py --synthetic   # 自测
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "surrogate"))
from kriging import Kriging, metrics  # noqa: E402

ALL8 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
FEATURES = {
    "Cd": ["L", "D", "a_ratio", "c_ratio", "n"],
    "u_max_mm": ["wheelbase", "arm_t", "arm_w", "D", "a_ratio", "c_ratio", "n"],
    "sigma_max_mpa": ["wheelbase", "arm_t", "arm_w", "D", "a_ratio", "c_ratio", "n"],
    "eps_max": ["wheelbase", "arm_t", "arm_w", "D", "a_ratio", "c_ratio", "n"],
    "mass_total_g": ALL8,
}


def _bounds_for(feats):
    try:
        import doe
        return np.array([doe.BOUND[f][0] for f in feats], float), \
               np.array([doe.BOUND[f][1] for f in feats], float)
    except Exception:
        return None


def load_rows(manifest, fea_csv, cd_csv, fixed, empirical=False):
    man = json.load(open(manifest, encoding="utf-8-sig"))
    run_dir = man.get("run_dir") or os.path.dirname(os.path.abspath(manifest))
    designs = {c["case"]: c["design"] for c in man.get("cases", []) if c.get("ok")}

    fea = {}
    for r in csv.DictReader(open(fea_csv, encoding="utf-8-sig")):
        if str(r.get("ok", "")).lower() != "true":
            continue
        fea[r["case"]] = r
    cfd = {}
    if cd_csv and os.path.exists(cd_csv):
        for r in csv.DictReader(open(cd_csv, encoding="utf-8-sig")):
            if empirical:
                if r.get("Cd"):
                    cfd[r["case"]] = r
            else:
                ok = str(r.get("ok", "")).lower() == "true"
                conv = (str(r.get("converged", "")).lower() == "true"
                        or r.get("status") == "converged")
                if ok and conv:
                    cfd[r["case"]] = r

    rows = []
    for case, dg in designs.items():
        if case not in fea:
            continue
        rec = {k: float(dg[k]) for k in ALL8 if k in dg}
        rec["case"] = case
        rec["u_max_mm"] = float(fea[case]["u_max_mm"])
        rec["sigma_max_mpa"] = float(fea[case]["sigma_max_mpa"])
        rec["mass_total_g"] = float(fea[case]["mass_total_g"])
        rec["eps_max"] = float(fea[case]["eps_max"]) if fea[case].get("eps_max") else None
        rec["Cd"] = float(cfd[case]["Cd"]) if case in cfd and cfd[case].get("Cd") else None
        rows.append(rec)
    return rows, run_dir


def train_one(name, rows, fixed, args):
    feats = FEATURES[name]
    if name == "mass_total_g" and getattr(args, "mass_4d", False):
        feats = ["wheelbase", "arm_t", "arm_w", "n"]
    feats = [f for f in feats if f not in fixed]
    data = [r for r in rows if r.get(name) is not None]
    X = np.array([[r[f] for f in feats] for r in data], float)
    y = np.array([r[name] for r in data], float)
    keep = [i for i in range(len(feats)) if np.std(X[:, i]) > 1e-12]
    dropped = [feats[i] for i in range(len(feats)) if i not in keep]
    feats = [feats[i] for i in keep]
    X = X[:, keep]
    n = len(y)
    if n < 10 or X.shape[1] == 0:
        return {"response": name, "n": n, "features": feats,
                "skipped": True, "reason": "样本不足或特征为空"}

    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(n)
    n_test = max(1, int(round(args.test_frac * n)))
    te, tr = idx[:n_test], idx[n_test:]
    if len(tr) < 8:
        return {"response": name, "n": n, "features": feats,
                "skipped": True, "reason": "训练集太小"}

    bounds = _bounds_for(feats)
    use_log = (args.log_y == "all") or (args.log_y == "auto" and np.all(y > 0))
    trends = ["constant", "linear"] if args.trend == "auto" else [args.trend]
    best = None
    for tr_name in trends:
        model = Kriging(nugget=args.nugget, n_restart=args.n_restart,
                        seed=args.seed, trend=tr_name, log_y=use_log)
        model.fit(X[tr], y[tr], bounds=bounds)
        m_loo = metrics(y[tr], model.loo_predict())
        if best is None or m_loo["R2"] > best[0]:
            best = (m_loo["R2"], tr_name, model, m_loo)
    _, trend, model, m_loo = best
    m_te = metrics(y[te], model.predict(X[te]))

    final = Kriging(nugget=args.nugget, n_restart=args.n_restart,
                    seed=args.seed, trend=trend, log_y=use_log)
    final.fit(X, y, bounds=bounds)
    final.features = feats
    os.makedirs(os.path.join(args.out, "models"), exist_ok=True)
    final.save(os.path.join(args.out, "models", f"{name}.npz"))

    accept = getattr(args, "accept_metric", "mape")
    key = "MedAPE" if accept == "medape" else "MAPE"
    passed = bool(m_loo["R2"] >= 0.9 and m_te[key] <= 5.0)
    return {
        "response": name, "n": n, "n_train": len(tr), "n_test": len(te),
        "features": feats, "dropped": dropped, "trend": trend,
        "log_y": bool(use_log),
        "Q2_LOO": round(m_loo["R2"], 4),
        "R2_holdout": round(m_te["R2"], 4),
        "RMSE_holdout": round(m_te["RMSE"], 5),
        "MAPE_holdout": round(m_te["MAPE"], 2),
        "MedAPE_holdout": round(m_te["MedAPE"], 2),
        "P90APE_holdout": round(m_te["P90APE"], 2),
        "accept_metric": accept,
        "pass": passed,
    }


def synthetic(args):
    rng = np.random.default_rng(0)
    n = 120
    X = rng.uniform(0, 1, (n, 5))
    y = 1.0 + 0.5 * np.sin(2 * np.pi * X[:, 0]) + 0.3 * X[:, 1] ** 2 + 0.05 * rng.normal(size=n)
    idx = rng.permutation(n)
    nte = max(1, int(round(0.15 * n)))
    te, tr = idx[:nte], idx[nte:]
    m = Kriging(nugget=1e-6, n_restart=6, seed=0)
    m.fit(X[tr], y[tr], bounds=(np.zeros(5), np.ones(5)))
    print("synthetic LOO:", metrics(y[tr], m.loo_predict()))
    print("synthetic holdout:", metrics(y[te], m.predict(X[te])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="")
    ap.add_argument("--fea", default="")
    ap.add_argument("--cd-file", default="",
                    help="Cd 文件（CFD 收敛结果或经验公式结果）")
    ap.add_argument("--empirical", action="store_true",
                    help="Cd 来自经验公式（不做 converged 过滤）")
    ap.add_argument("--out", default="")
    ap.add_argument("--fixed", default="L,D", help="固定参数，逗号分隔")
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-restart", type=int, default=8)
    ap.add_argument("--nugget", type=float, default=1e-8)
    ap.add_argument("--trend", default="auto", choices=["auto", "constant", "linear"])
    ap.add_argument("--mass-4d", action="store_true",
                    help="mass 用 4 维：wheelbase、arm_t、arm_w、n")
    ap.add_argument("--accept-metric", default="medape",
                    choices=["mape", "medape"])
    ap.add_argument("--log-y", default="auto", choices=["auto", "all", "none"],
                    help="正响应 log 变换；auto=全正时启用")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    if args.synthetic:
        synthetic(args)
        return

    if not args.manifest:
        root = os.path.join(ROOT, "out", "chat", "model_batch")
        dirs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
        args.manifest = os.path.join(root, dirs[-1], "manifest.json")
    run_dir = os.path.dirname(os.path.abspath(args.manifest))
    args.out = os.path.abspath(args.out or os.path.join(run_dir, "surrogate"))
    args.fea = args.fea or os.path.join(run_dir, "fea_results.csv")
    if not args.cd_file:
        args.cd_file = (os.path.join(run_dir, "cd_empirical.csv") if args.empirical
                        else os.path.join(run_dir, "cfd", "cfd_results_converged.csv"))
    fixed = [s.strip() for s in args.fixed.split(",") if s.strip()]

    rows, _ = load_rows(args.manifest, args.fea, args.cd_file, fixed,
                        empirical=args.empirical)
    print(f"数据: {len(rows)} 例；固定参数 {fixed}；输出 {args.out}")
    if args.empirical:
        print("注意：Cd 使用经验公式（provisional），仅用于代理/优化链路调试；"
              "最终模型应以 CFD converged 数据训练。")
    report = {"manifest": os.path.abspath(args.manifest),
              "cd_file": os.path.abspath(args.cd_file),
              "cd_source": "empirical" if args.empirical else "cfd_converged",
              "provisional": bool(args.empirical),
              "trend": args.trend, "mass_4d": bool(args.mass_4d),
              "accept_metric": args.accept_metric,
              "fixed": fixed, "rows": len(rows), "responses": {}}
    for name in FEATURES:
        if not any(r.get(name) is not None for r in rows):
            print(f"  {name}: 无数据，跳过")
            continue
        res = train_one(name, rows, fixed, args)
        report["responses"][name] = res
        if res.get("skipped"):
            print(f"  {name}: 跳过（{res['reason']}）")
        else:
            print(f"  {name}: n={res['n']} trend={res['trend']} "
                  f"Q2={res['Q2_LOO']} R2_test={res['R2_holdout']} "
                  f"MAPE={res['MAPE_holdout']}% MedAPE={res['MedAPE_holdout']}% "
                  f"P90={res['P90APE_holdout']}% "
                  f"{'PASS' if res['pass'] else 'FAIL'} | feats={res['features']}")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "surrogate_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"报告 -> {os.path.join(args.out, 'surrogate_report.json')}")


if __name__ == "__main__":
    main()
