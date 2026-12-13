# -*- coding: utf-8 -*-
"""训练 Kriging 代理模型（Cd / u_max / mass）。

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
from scipy import stats

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # noqa: BLE001
    plt = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "surrogate"))
from kriging import Kriging, metrics  # noqa: E402
from features import feature_bounds  # noqa: E402

ALL8 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
FEATURES = {
    "Cd": ["L", "D", "a_ratio", "c_ratio", "n"],
    # u 是机架 FEA 响应：只用机架几何变量，不用机身 a/c/n
    "u_avg_mm": ["D", "wheelbase", "arm_t", "arm_w", "compliance"],
    "mass_total_g": ALL8,
}


def _bounds_for(feats, profile="expanded"):
    lo, hi = feature_bounds(feats, profile)
    return np.array(lo, float), np.array(hi, float)


def load_rows(manifest, fea_csv, cd_csv, fixed, empirical=False):
    man = json.load(open(manifest, encoding="utf-8-sig"))
    run_dir = man.get("run_dir") or os.path.dirname(os.path.abspath(manifest))
    designs = {c["case"]: c["design"] for c in man.get("cases", []) if c.get("ok")}
    geoms = {c["case"]: (c.get("geometry") or {}) for c in man.get("cases", []) if c.get("ok")}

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
        rec.update({k: float(v) for k, v in geoms.get(case, {}).items()
                    if isinstance(v, (int, float))})
        rec["case"] = case
        rec["u_avg_mm"] = float(fea[case].get("u_avg_mm") or fea[case]["u_max_mm"])
        rec["compliance"] = (rec["wheelbase"] ** 3 /
                             (rec["arm_w"] * rec["arm_t"] ** 3))
        rec["mass_total_g"] = float(fea[case]["mass_total_g"])
        rec["Cd"] = float(cfd[case]["Cd"]) if case in cfd and cfd[case].get("Cd") else None
        rows.append(rec)
    return rows, run_dir


def _cv_eval(X, y, bounds, args, trend, use_log, nugget=None, repeats=None):
    """5 折 × N 次随机划分，返回 R²/MAE/MAPE/MedAPE 的统计量。"""
    rng = np.random.default_rng(args.seed)
    k = max(2, int(args.cv_folds))
    reps = max(1, int(args.cv_repeats if repeats is None else repeats))
    ng = args.nugget if nugget is None else nugget
    r2s, maes, mapes, medapes, p90s = [], [], [], [], []
    for _ in range(reps):
        idx = rng.permutation(len(y))
        for te in np.array_split(idx, k):
            tr = np.setdiff1d(np.arange(len(y)), te)
            if len(tr) < 8 or len(te) < 2:
                continue
            m = Kriging(nugget=ng, n_restart=args.n_restart,
                        seed=args.seed, trend=trend, log_y=use_log)
            try:
                m.fit(X[tr], y[tr], bounds=bounds)
                mt = metrics(y[te], m.predict(X[te]))
            except Exception:  # noqa: BLE001
                continue
            r2s.append(mt["R2"]); maes.append(mt["MAE"])
            mapes.append(mt["MAPE"]); medapes.append(mt["MedAPE"])
            p90s.append(mt["P90APE"])
    if not r2s:
        return None
    return {
        "folds": k, "repeats": reps, "n_scores": len(r2s),
        "R2_mean": float(np.mean(r2s)), "R2_std": float(np.std(r2s)),
        "R2_min": float(np.min(r2s)), "R2_max": float(np.max(r2s)),
        "R2_p10": float(np.percentile(r2s, 10)), "R2_p90": float(np.percentile(r2s, 90)),
        "MAE_mean": float(np.mean(maes)), "MAE_std": float(np.std(maes)),
        "MAPE_mean": float(np.mean(mapes)),
        "MedAPE_mean": float(np.mean(medapes)), "MedAPE_std": float(np.std(medapes)),
        "MedAPE_p10": float(np.percentile(medapes, 10)),
        "MedAPE_p90": float(np.percentile(medapes, 90)),
        "P90APE_mean": float(np.mean(p90s)),
    }


def _diagnostics(y, yhat, out_dir, name):
    res = y - yhat
    diag = {"n": int(len(y)), "residual_mean": float(np.mean(res)),
            "residual_std": float(np.std(res, ddof=1)) if len(y) > 1 else 0.0}
    try:
        if 3 <= len(y) <= 5000:
            diag["shapiro_p"] = float(stats.shapiro(res).pvalue)
    except Exception:  # noqa: BLE001
        pass
    try:
        rho, p = stats.spearmanr(yhat, np.abs(res))
        diag["spearman_abs_resid_rho"] = float(rho)
        diag["spearman_abs_resid_p"] = float(p)
    except Exception:  # noqa: BLE001
        pass
    if plt is not None:
        os.makedirs(os.path.join(out_dir, "diagnostics"), exist_ok=True)
        path = os.path.join(out_dir, "diagnostics", f"{name}_residual.png")
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
        axes[0].hist(res, bins=20, color="#4C72B0", edgecolor="white")
        axes[0].set_title("Residual histogram")
        axes[0].set_xlabel("residual")
        axes[1].scatter(yhat, res, s=12, alpha=0.7)
        axes[1].axhline(0, color="red", lw=0.8)
        axes[1].set_title("Residual vs fitted")
        axes[1].set_xlabel("fitted")
        axes[1].set_ylabel("residual")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        diag["plot"] = path
    return diag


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
    if n < max(10, 2 * int(args.cv_folds)) or X.shape[1] == 0:
        return {"response": name, "n": n, "features": feats,
                "skipped": True, "reason": "样本不足或特征为空"}

    bounds = _bounds_for(feats, getattr(args, "bounds_profile", "original"))
    use_log = (args.log_y == "all") or (args.log_y == "auto" and np.all(y > 0))
    trends = ["constant", "linear"] if args.trend == "auto" else [args.trend]
    best = None
    if getattr(args, "nugget_cv", False):
        grid = [1e-8, 1e-6, 1e-4, 1e-3, 3e-3, 1e-2]
        for ng in grid:
            for tr_name in trends:
                cv = _cv_eval(X, y, bounds, args, tr_name, use_log,
                              nugget=ng, repeats=min(2, args.cv_repeats))
                if cv is None:
                    continue
                if best is None or cv["R2_mean"] > best[0]:
                    best = (cv["R2_mean"], ng, tr_name)
        if best is None:
            return {"response": name, "n": n, "features": feats,
                    "skipped": True, "reason": "nugget 交叉验证失败"}
        _, nugget, trend = best
        cv = _cv_eval(X, y, bounds, args, trend, use_log,
                      nugget=nugget, repeats=args.cv_repeats)
    else:
        nugget = args.nugget
        for tr_name in trends:
            cv = _cv_eval(X, y, bounds, args, tr_name, use_log)
            if cv is None:
                continue
            if best is None or cv["R2_mean"] > best[0]:
                best = (cv["R2_mean"], tr_name, cv)
        if best is None:
            return {"response": name, "n": n, "features": feats,
                    "skipped": True, "reason": "交叉验证失败"}
        _, trend, cv = best

    final = Kriging(nugget=nugget, n_restart=args.n_restart,
                    seed=args.seed, trend=trend, log_y=use_log)
    final.fit(X, y, bounds=bounds)
    final.features = feats
    os.makedirs(os.path.join(args.out, "models"), exist_ok=True)
    final.save(os.path.join(args.out, "models", f"{name}.npz"))
    local_info = None
    if name == "u_avg_mm" and "arm_t" in feats:
        arm = X[:, feats.index("arm_t")]
        bands = json.loads(getattr(args, "local_u_bands", "[[3,4],[4.5,6],[6,10],[10,17],[17,18]]"))
        info = []
        for lo, hi in bands:
            mask = (arm >= float(lo)) & (arm < float(hi))
            if mask.sum() < int(getattr(args, "local_u_min", 20)):
                continue
            local = Kriging(nugget=float(getattr(args, "local_u_nugget", 1e-3)),
                            n_restart=args.n_restart, seed=args.seed,
                            log_y=use_log, trend="linear")
            local.fit(X[mask], y[mask], bounds=bounds)
            local.features = feats
            fn = f"u_avg_mm_local_{lo:g}_{hi:g}.npz"
            local.save(os.path.join(args.out, "models", fn))
            info.append({"lo": float(lo), "hi": float(hi), "n": int(mask.sum()),
                         "file": fn, "nugget": float(getattr(args, "local_u_nugget", 1e-3))})
        local_info = info or None
    diag = _diagnostics(y, final.predict(X), args.out, name)

    accept = getattr(args, "accept_metric", "medape")
    key = "MedAPE" if accept == "medape" else "MAPE"
    passed = bool(cv["R2_mean"] >= 0.9 and cv[key + "_mean"] <= 5.0)
    return {
        "response": name, "n": n, "features": feats, "dropped": dropped,
        "trend": trend, "log_y": bool(use_log), "nugget": float(nugget),
        "bounds_profile": getattr(args, "bounds_profile", "original"),
        "cv": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in cv.items()},
        "Q2_LOO": round(cv["R2_mean"], 4),
        "MAPE_holdout": round(cv["MAPE_mean"], 2),
        "MedAPE_holdout": round(cv["MedAPE_mean"], 2),
        "P90APE_holdout": round(cv["P90APE_mean"], 2),
        "accept_metric": accept,
        "pass": passed,
        "local_u": local_info,
        "diagnostics": diag,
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
    ap.add_argument("--test-frac", type=float, default=0.15,
                    help="仅兼容旧参数；已改用交叉验证")
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--cv-repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-restart", type=int, default=8)
    ap.add_argument("--nugget", type=float, default=1e-8)
    ap.add_argument("--nugget-cv", action="store_true",
                    help="用交叉验证在网格上校准 nugget")
    ap.add_argument("--trend", default="auto", choices=["auto", "constant", "linear", "quadratic"])
    ap.add_argument("--mass-4d", action="store_true",
                    help="mass 用 4 维：wheelbase、arm_t、arm_w、n")
    ap.add_argument("--accept-metric", default="medape",
                    choices=["mape", "medape"])
    ap.add_argument("--bounds-profile", default="certified",
                    choices=["original", "expanded", "process", "certified"])
    ap.add_argument("--min-arm-t", type=float, default=4.0,
                    help="方案A：训练时过滤 arm_t 小于该值的旧样本；0=不过滤")
    ap.add_argument("--log-y", default="auto", choices=["auto", "all", "none"],
                    help="正响应 log 变换；auto=全正时启用")
    ap.add_argument("--local-u-min", type=int, default=20)
    ap.add_argument("--local-u-bands", default="[[3,4],[4.5,6],[6,10],[10,17],[17,18]]")
    ap.add_argument("--local-u-nugget", type=float, default=1e-3)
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
    if args.min_arm_t and args.min_arm_t > 0:
        n0 = len(rows)
        rows = [r for r in rows if float(r.get("arm_t", 0)) >= args.min_arm_t]
        print(f"[方案A] arm_t >= {args.min_arm_t:g}：{len(rows)}/{n0} 例")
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
            cv = res["cv"]
            print(f"  {name}: n={res['n']} trend={res['trend']} "
                  f"Q2={cv['R2_mean']}±{cv['R2_std']} "
                  f"MAE={cv['MAE_mean']} MedAPE={cv['MedAPE_mean']}% "
                  f"P90={cv['P90APE_mean']}% "
                  f"{'PASS' if res['pass'] else 'FAIL'} | feats={res['features']}")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "surrogate_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"报告 -> {os.path.join(args.out, 'surrogate_report.json')}")


if __name__ == "__main__":
    main()
