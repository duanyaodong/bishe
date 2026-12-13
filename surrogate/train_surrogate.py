# -*- coding: utf-8 -*-
"""训练 Kriging 代理模型（Cd / u / u_over_F / mass）。

数据来源（同一批建模/仿真）：
  <run>/manifest.json                 设计参数（含 n）
  <run>/fea_results.csv               结构响应 + 质量 + F_net_N
  <run>/cfd/cfd_results_converged.csv 收敛的 CFD Cd（或 --empirical 的经验 Cd）

规则：
  - 只用 converged CFD；固定参数（默认 L,D）不参与训练；
  - 每个响应一套特征集，自动剔除固定/零方差特征；
  - 交叉验证两份口径：
      random  ：随机 K 折 —— 只度量"插值能力"，会高估外推；
      blocked ：按 arm_t/wheelbase 连续切块 —— 度量"跨区间外推"，是主指标；
  - 通过判据：Q²≥0.9 且主指标 MedAPE≤5%；
  - 同时输出 σ 校准系数（LCB 用），见 --sigma-calibrate。

目标口径（P0-1）
----------------
``u_avg_mm`` 是"载荷 × 柔度"的混合量：F_net 在 446 条数据里变化 4.22 倍，
不除掉它，模型无法把它与几何效应分开。``u_over_F`` = C = u/F_net（mm/N）
是纯几何/材料/边界的柔度，线性静力下 u = C·F 严格成立，除载荷不是启发式。
两个响应都训练：C 用于优化（公平刚度），u 用于工程响应报告。

用法：
  .venv\\\\Scripts\\\\python.exe surrogate\\\\train_surrogate.py ^
      --manifest out\\\\corner_stage3\\\\registry\\\\manifest.json --empirical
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
from features import feature_bounds, FEATURE_VERSION  # noqa: E402
import physics  # noqa: E402

ALL8 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
U_FEATS = ["D", "wheelbase", "arm_t", "arm_w", "compliance"]

FEATURES = {
    "Cd": ["L", "D", "a_ratio", "c_ratio", "n"],
    # u 是机架 FEA 响应：只用机架几何变量，不用机身 a/c/n
    "u_avg_mm": U_FEATS,
    # 柔度 C = u / F_net（mm/N），P0-1 的主目标
    "u_over_F": U_FEATS,
    "mass_total_g": ALL8,
}
TARGET_ORDER = ["u_avg_mm", "u_over_F", "mass_total_g", "Cd"]


def _bounds_for(feats, profile="expanded"):
    lo, hi = feature_bounds(feats, profile)
    return np.array(lo, float), np.array(hi, float)


def _u_from_row(fea_row, case, strict=True):
    """取 u；不再静默回退到 u_max（P0-5）。

    历史数据里 u_avg_mm 与 u_max_mm 在很多 case 上相同（四座等幅），
    一旦不同就说明记录的是峰值位移，量级可能差 10 倍。严格模式下直接丢弃，
    并在报告里计数；需要兼容旧批次时显式加 --allow-u-max-fallback。
    """
    ua = fea_row.get("u_avg_mm")
    um = fea_row.get("u_max_mm")
    if ua not in (None, "", "nan"):
        return float(ua), False
    if strict or um in (None, "", "nan"):
        return None, False
    return float(um), True


def load_rows(manifest, fea_csv, cd_csv, fixed, empirical=False,
              strict_u=True):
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

    rows, dropped_u, fallback_u, dropped_f = [], 0, 0, 0
    for case, dg in designs.items():
        if case not in fea:
            continue
        rec = {k: float(dg[k]) for k in ALL8 if k in dg}
        rec.update({k: float(v) for k, v in geoms.get(case, {}).items()
                    if isinstance(v, (int, float))})
        rec["case"] = case
        u, used_fallback = _u_from_row(fea[case], case, strict=strict_u)
        if u is None:
            dropped_u += 1
            continue
        if used_fallback:
            fallback_u += 1
        rec["u_avg_mm"] = u
        rec["u_max_mm"] = float(fea[case]["u_max_mm"]) if fea[case].get("u_max_mm") else None
        rec["compliance"] = (rec["wheelbase"] ** 3 /
                             (rec["arm_w"] * rec["arm_t"] ** 3))
        rec["mass_total_g"] = float(fea[case]["mass_total_g"])
        # ---- 载荷：优先用 FEA 记录值，缺失时用 physics 公式重建
        f_net = fea[case].get("F_net_N")
        if f_net in (None, "", "nan"):
            f_net = physics.net_force_n(rec["mass_total_g"])
            dropped_f += 1
        rec["F_net_N"] = float(f_net)
        rec["u_over_F"] = physics.compliance_mm_per_n(u, rec["F_net_N"])
        rec["Cd"] = float(cfd[case]["Cd"]) if case in cfd and cfd[case].get("Cd") else None
        rows.append(rec)

    info = {"n": len(rows), "dropped_missing_u_avg": dropped_u,
            "used_u_max_fallback": fallback_u,
            "rebuilt_F_net_from_mass": dropped_f}
    return rows, run_dir, info


# ------------------------------------------------------------------ CV
def _blocks(X, block_idx, n_blocks):
    """按阻塞变量的归一化秩和连续切块（arm_t 主、wheelbase 次）。"""
    if block_idx is None or len(block_idx) == 0:
        block_idx = list(range(min(2, X.shape[1])))
    ranks = np.zeros(len(X))
    for j in block_idx:
        col = X[:, j]
        order = np.argsort(col)
        r = np.empty(len(X))
        r[order] = np.arange(len(X), dtype=float) / max(1, len(X) - 1)
        ranks += r
    order = np.argsort(ranks)
    return [g for g in np.array_split(order, n_blocks) if len(g)]


def _cv_run(X, y, bounds, args, trend, use_log, nugget, scheme="random"):
    """K 折 × N 次；返回 (stats, preds[y_true, y_hat, sd])。"""
    rng = np.random.default_rng(args.seed)
    k = max(2, int(args.cv_folds))
    reps = max(1, int(args.cv_repeats))
    if scheme == "blocked":
        reps = 1                      # 分块 CV 本身没有随机性，不需要重复
    yt, yh, sd = [], [], []
    for _ in range(reps):
        if scheme == "blocked":
            folds = _blocks(X, args._block_idx, k)
        else:
            idx = rng.permutation(len(y))
            folds = list(np.array_split(idx, k))
        for te in folds:
            tr = np.setdiff1d(np.arange(len(y)), te)
            if len(tr) < 8 or len(te) < 2:
                continue
            m = Kriging(nugget=nugget, n_restart=args.n_restart,
                        seed=args.seed, trend=trend, log_y=use_log)
            try:
                m.fit(X[tr], y[tr], bounds=bounds)
                mu, s = m.predict(X[te], return_std=True)
            except Exception:  # noqa: BLE001
                continue
            mt = metrics(y[te], mu)
            yt.extend(list(y[te])); yh.extend(list(mu)); sd.extend(list(s))
    if not yt:
        return None, None
    yt, yh, sd = map(np.asarray, (yt, yh, sd))
    mt = metrics(yt, yh)
    return ({
        "scheme": scheme, "folds": k, "repeats": reps, "n_scores": len(yt),
        "R2_mean": float(mt["R2"]), "R2_std": 0.0, "R2_min": float(mt["R2"]),
        "R2_max": float(mt["R2"]),
        "MAE_mean": float(mt["MAE"]), "MAE_std": 0.0,
        "MAPE_mean": float(mt["MAPE"]),
        "MedAPE_mean": float(mt["MedAPE"]), "MedAPE_std": 0.0,
        "MedAPE_p10": float(mt["MedAPE"]), "MedAPE_p90": float(mt["MedAPE"]),
        "P90APE_mean": float(mt["P90APE"]),
        "APE_max": float(np.max(np.abs((yt - yh) / np.where(yt != 0, yt, 1)) * 100)),
    }, (yt, yh, sd))


def _sigma_calibration(yt, yh, sd):
    """σ 校准系数 k_cal = std((y−ŷ)/σ)（理想值 1）。

    Kriging 的 sd 是模型方差（含 nugget 假设），不是预测误差的分布，
    因此未校准前直接当 LCB 的 σ 会系统性偏乐观/悲观（P3-15）。
    """
    if sd is None or len(sd) < 5:
        return None
    z = (yt - yh) / np.maximum(sd, 1e-12)
    z = z[np.isfinite(z)]
    if len(z) < 5:
        return None
    k = float(np.std(z, ddof=1))
    # 尾部校准：|z| 的 90 分位应 ≈ 1.645
    q90 = float(np.quantile(np.abs(z), 0.9))
    return {"k": round(k, 4), "q90_abs_z": round(q90, 4),
            "q90_expected": 1.645, "n": int(len(z)),
            "method": "std((y-yhat)/sd)"}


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


def _select_trend(X, y, bounds, args, trends, use_log, nugget):
    """按主指标（默认 blocked）选趋势；返回 (trend, cv_random, cv_blocked, preds)。"""
    best = None
    for tr_name in trends:
        cvr, pr = _cv_run(X, y, bounds, args, tr_name, use_log, nugget, "random")
        cvb, pb = _cv_run(X, y, bounds, args, tr_name, use_log, nugget, "blocked")
        if cvr is None and cvb is None:
            continue
        score_key = "MedAPE_mean" if args.primary_cv == "blocked" else "MedAPE_mean"
        score = (cvb if args.primary_cv == "blocked" else cvr or cvb)[score_key]
        if best is None or score < best[0]:
            best = (score, tr_name, cvr, cvb, pr, pb)
    if best is None:
        return None
    _, tr_name, cvr, cvb, pr, pb = best
    return tr_name, cvr, cvb, (pb if args.primary_cv == "blocked" else pr)


def train_one(name, rows, fixed, args):
    feats = list(FEATURES[name])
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
    args._block_idx = [feats.index(v) for v in args.cv_block_vars if v in feats]
    nugget = args.nugget

    sel = _select_trend(X, y, bounds, args, trends, use_log, nugget)
    if sel is None:
        return {"response": name, "n": n, "features": feats,
                "skipped": True, "reason": "交叉验证失败"}
    trend, cv_random, cv_blocked, preds = sel

    final = Kriging(nugget=nugget, n_restart=args.n_restart,
                    seed=args.seed, trend=trend, log_y=use_log)
    final.fit(X, y, bounds=bounds)
    final.features = feats
    os.makedirs(os.path.join(args.out, "models"), exist_ok=True)
    final.save(os.path.join(args.out, "models", f"{name}.npz"))

    local_info = None
    _lt = [x.strip() for x in str(getattr(args, "local_u_targets", "u_avg_mm")).split(",") if x.strip()]
    if name in _lt and "arm_t" in feats:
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
            fn = f"{name}_local_{lo:g}_{hi:g}.npz"
            local.save(os.path.join(args.out, "models", fn))
            info.append({"lo": float(lo), "hi": float(hi), "n": int(mask.sum()),
                         "file": fn, "nugget": float(getattr(args, "local_u_nugget", 1e-3))})
        local_info = info or None

    diag = _diagnostics(y, final.predict(X), args.out, name)
    calib = _sigma_calibration(*preds) if (preds is not None and args.sigma_calibrate) else None

    primary = cv_blocked if args.primary_cv == "blocked" else cv_random
    if primary is None:
        primary = cv_random or cv_blocked
    accept = getattr(args, "accept_metric", "medape")
    key = "MedAPE_mean" if accept == "medape" else "MAPE_mean"
    passed = bool(primary["R2_mean"] >= 0.9 and primary[key] <= 5.0)

    return {
        "response": name, "n": n, "features": feats, "dropped": dropped,
        "trend": trend, "log_y": bool(use_log), "nugget": float(nugget),
        "feature_version": FEATURE_VERSION,
        "bounds_profile": getattr(args, "bounds_profile", "original"),
        "primary_cv": args.primary_cv,
        "cv": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in primary.items()},
        "cv_random": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in (cv_random or {}).items()},
        "cv_blocked": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in (cv_blocked or {}).items()},
        "Q2_LOO": round(primary["R2_mean"], 4),
        "MAPE_holdout": round(primary["MAPE_mean"], 2),
        "MedAPE_holdout": round(primary["MedAPE_mean"], 2),
        "P90APE_holdout": round(primary["P90APE_mean"], 2),
        "APE_max_holdout": round(primary.get("APE_max", float("nan")), 2),
        "accept_metric": accept,
        "pass": passed,
        "sigma_calibration": calib,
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
    ap.add_argument("--cv-block-vars", default="arm_t,wheelbase",
                    help="分块 CV 的阻塞变量（连续切块），默认 arm_t+wheelbase")
    ap.add_argument("--primary-cv", default="blocked", choices=["blocked", "random"],
                    help="主指标用哪种 CV 口径（报告里两套都给）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-restart", type=int, default=8)
    ap.add_argument("--nugget", type=float, default=1e-8)
    ap.add_argument("--nugget-mode", default="fixed", choices=["fixed", "noise"],
                    help="noise=按 --nugget-noise（相对噪声）平方设 nugget，"
                         "与网格审计得到的重复性噪声一致")
    ap.add_argument("--nugget-noise", type=float, default=0.0,
                    help="相对噪声（如 0.01 表示 1%%），nugget=(noise)^2")
    ap.add_argument("--nugget-cv", action="store_true",
                    help="用交叉验证在网格上校准 nugget")
    ap.add_argument("--trend", default="auto", choices=["auto", "constant", "linear", "quadratic"])
    ap.add_argument("--mass-4d", action="store_true",
                    help="mass 用 4 维：wheelbase、arm_t、arm_w、n")
    ap.add_argument("--accept-metric", default="medape", choices=["mape", "medape"])
    ap.add_argument("--bounds-profile", default="certified",
                    choices=["original", "expanded", "process", "certified"])
    ap.add_argument("--min-arm-t", type=float, default=4.0,
                    help="方案A：训练时过滤 arm_t 小于该值的旧样本；0=不过滤")
    ap.add_argument("--log-y", default="auto", choices=["auto", "all", "none"],
                    help="正响应 log 变换；auto=全正时启用")
    ap.add_argument("--allow-u-max-fallback", action="store_true",
                    help="允许 u_avg_mm 缺失时退回 u_max_mm（默认禁止并计数丢弃）")
    ap.add_argument("--sigma-calibrate", action="store_true", default=True,
                    help="输出 LCB 用的 σ 校准系数（默认开）")
    ap.add_argument("--local-u-targets", default="u_avg_mm",
                    help="对哪些响应训练 arm_t 分段局部模型（默认只有 u_avg_mm）。"
                         "u_over_F 是平滑的柔度场，局部模型在 holdout 上实测更差")
    ap.add_argument("--local-u-min", type=int, default=20)
    ap.add_argument("--local-u-bands", default="[[3,4],[4.5,6],[6,10],[10,17],[17,18]]")
    ap.add_argument("--local-u-nugget", type=float, default=1e-3)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    if args.synthetic:
        synthetic(args)
        return

    if args.nugget_mode == "noise" and args.nugget_noise > 0:
        args.nugget = float(args.nugget_noise) ** 2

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
    args.cv_block_vars = [s.strip() for s in args.cv_block_vars.split(",") if s.strip()]

    rows, _, load_info = load_rows(args.manifest, args.fea, args.cd_file, fixed,
                                   empirical=args.empirical,
                                   strict_u=not args.allow_u_max_fallback)
    if load_info["dropped_missing_u_avg"]:
        print(f"[数据] 丢弃 {load_info['dropped_missing_u_avg']} 例：缺 u_avg_mm "
              f"（未回退 u_max_mm）")
    if load_info["used_u_max_fallback"]:
        print(f"[数据][警告] {load_info['used_u_max_fallback']} 例回退了 u_max_mm")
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
              "feature_version": FEATURE_VERSION,
              "trend": args.trend, "mass_4d": bool(args.mass_4d),
              "accept_metric": args.accept_metric,
              "primary_cv": args.primary_cv,
              "cv_block_vars": args.cv_block_vars,
              "nugget": args.nugget, "nugget_mode": args.nugget_mode,
              "local_u_targets": args.local_u_targets,
              "local_u_bands": args.local_u_bands,
              "fixed": fixed, "rows": len(rows), "load_info": load_info,
              "responses": {}}
    for name in TARGET_ORDER:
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
                  f"[{res['primary_cv']}] Q2={cv['R2_mean']} "
                  f"MedAPE={cv['MedAPE_mean']}% P90={cv['P90APE_mean']}% "
                  f"max={res['APE_max_holdout']}% "
                  f"{'PASS' if res['pass'] else 'FAIL'} | feats={res['features']}")
            rb = res["cv_blocked"]
            if res["primary_cv"] != "blocked" and rb:
                print(f"      blocked: Q2={rb['R2_mean']} MedAPE={rb['MedAPE_mean']}% "
                      f"P90={rb['P90APE_mean']}%")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "surrogate_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    cal = {k: v["sigma_calibration"] for k, v in report["responses"].items()
           if isinstance(v, dict) and v.get("sigma_calibration")}
    if cal:
        with open(os.path.join(args.out, "sigma_scale.json"), "w", encoding="utf-8") as f:
            json.dump(cal, f, ensure_ascii=False, indent=2)
        print(f"[sigma] 校准系数 -> {os.path.join(args.out, 'sigma_scale.json')}")
    print(f"报告 -> {os.path.join(args.out, 'surrogate_report.json')}")


if __name__ == "__main__":
    main()
