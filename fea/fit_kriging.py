# -*- coding: utf-8 -*-
"""
fit_kriging.py —— 用 numpy/scipy 自实现 Kriging 代理模型并做留一交叉验证
================================================================================
不依赖 scikit-learn / smt，适合写进论文（算法自实现、可解释）：

  · 各向异性 Matérn 5/2 相关函数
  · 超参数（5 个长度尺度）用极大似然 + L-BFGS-B 优化
  · 留一交叉验证用 Kriging 的解析 LOO 公式（一次拟合即可，无需重拟合 80 次）

输入：out/batch/mass.csv + result.csv
输出：每个响应一份 {R², R²_LOO, RMSE, MAPE} + 模型参数（.npz）

用法：
  .venv_fea\\Scripts\\python.exe fea\\fit_kriging.py --batch out/batch
"""

import argparse
import csv
import json
import os

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

XNAMES = ["a_ratio", "c_ratio", "n", "arm_w", "arm_t"]
YNAMES = {"mass_total_g": "质量 g", "u_max_mm": "最大位移 mm",
          "sigma_max_mpa": "最大应力 MPa", "sigma_root_mpa": "臂根应力 MPa"}
JITTER = 1e-8


# ---------------------------------------------------------------- 核函数
def matern52(r):
    s = np.sqrt(5.0) * r
    return (1.0 + s + 5.0 * r * r / 3.0) * np.exp(-s)


def corr_matrix(X, theta):
    """各向异性 Matérn 5/2 相关矩阵。X 已标准化。"""
    n, d = X.shape
    D = np.zeros((n, n))
    for k in range(d):
        diff = (X[:, k][:, None] - X[:, k][None, :]) / theta[k]
        D += diff ** 2
    return matern52(np.sqrt(D))


def fit_kriging(X, y, n_restart=6, seed=0):
    """拟合并返回模型字典。X:(n,d) 原始, y:(n,)。"""
    rng = np.random.default_rng(seed)
    xm, xs = X.mean(0), X.std(0, ddof=1)
    xs[xs < 1e-12] = 1.0
    ym, ys = y.mean(), y.std(ddof=1)
    if ys < 1e-12:
        ys = 1.0
    Xs = (X - xm) / xs
    z = (y - ym) / ys
    n, d = Xs.shape

    def nll(log_theta):
        theta = np.exp(log_theta)
        K = corr_matrix(Xs, theta) + JITTER * np.eye(n)
        try:
            cf = cho_factor(K, lower=True)
        except Exception:
            return 1e10
        Lmat = cf[0]
        one = np.ones(n)
        Ki1 = cho_solve(cf, one)
        Kiz = cho_solve(cf, z)
        mu = (one @ Kiz) / (one @ Ki1)
        r = z - mu
        Kir = cho_solve(cf, r)
        s2 = max((r @ Kir) / n, 1e-14)
        logdet = 2.0 * np.sum(np.log(np.abs(np.diag(Lmat))))
        return 0.5 * (n * np.log(s2) + logdet)

    best = None
    for _ in range(n_restart):
        x0 = np.log(np.exp(rng.uniform(-1.0, 1.5, d)))
        res = minimize(nll, x0, method="L-BFGS-B",
                       bounds=[(-6, 4)] * d, options={"maxiter": 400})
        if best is None or res.fun < best.fun:
            best = res
    theta = np.exp(best.x)

    K = corr_matrix(Xs, theta) + JITTER * np.eye(n)
    cf = cho_factor(K, lower=True)
    Lmat = cf[0]
    one = np.ones(n)
    Ki1 = cho_solve(cf, one)
    Kiz = cho_solve(cf, z)
    mu = (one @ Kiz) / (one @ Ki1)
    r = z - mu
    Kir = cho_solve(cf, r)
    s2 = max((r @ Kir) / n, 1e-14)

    # 解析 LOO：留一残差 = e_i / (R^-1)_ii
    Kinv = cho_solve(cf, np.eye(n))
    diag = np.diag(Kinv)
    loo_z = mu + (r - Kinv @ r / diag)      # 留一预测（标准化空间）
    loo = loo_z * ys + ym

    return dict(xm=xm, xs=xs, ym=ym, ys=ys, theta=theta, mu=mu, s2=s2,
                Xs=Xs, z=z, Kinv=Kinv, cf=cf, n=n, d=d,
                loo=loo, nll=float(best.fun), n_restart=n_restart)


def predict(model, X):
    xs, xm = model["xs"], model["xm"]
    Xs = (np.atleast_2d(X) - xm) / xs
    theta = model["theta"]
    m = Xs.shape[0]
    R = np.zeros((m, model["n"]))
    for k in range(model["d"]):
        diff = (Xs[:, k][:, None] - model["Xs"][:, k][None, :]) / theta[k]
        R += diff ** 2
    R = matern52(np.sqrt(R))
    alpha = cho_solve(model["cf"], model["z"] - model["mu"])
    zs = model["mu"] + R @ alpha
    return zs * model["ys"] + model["ym"]


def metrics(y, yhat):
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(ss_res / y.size))
    mape = float(np.mean(np.abs((y - yhat) / np.where(np.abs(y) < 1e-12, 1e-12, y))) * 100)
    return dict(r2=r2, rmse=rmse, mape=mape,
                max_err_pct=float(np.max(np.abs((y - yhat) / np.where(np.abs(y) < 1e-12, 1e-12, y))) * 100))


# ---------------------------------------------------------------- 数据
def load(batch_dir):
    mass = {r["case"]: r for r in csv.DictReader(
        open(os.path.join(batch_dir, "mass.csv"), newline="", encoding="utf-8-sig"))}
    res = {r["case"]: r for r in csv.DictReader(
        open(os.path.join(batch_dir, "result.csv"), newline="", encoding="utf-8-sig"))}
    rows = []
    for case, r in res.items():
        if str(r.get("ok", "")).lower() != "true":
            continue
        m = mass.get(case)
        if not m:
            continue
        rec = {k: float(m[k]) for k in XNAMES}
        rec["mass_total_g"] = float(m["mass_total_g"])      # 质量在 mass.csv
        rec["u_max_mm"] = float(r["u_max_mm"])              # 位移/应力在 result.csv
        rec["sigma_max_mpa"] = float(r["sigma_max_mpa"])
        rec["sigma_root_mpa"] = float(r["sigma_root_mpa"])
        rec["case"] = case
        rows.append(rec)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    rows = load(args.batch)
    n = len(rows)
    print(f"样本数 {n}，输入维度 {len(XNAMES)}，响应 {len(YNAMES)}\n")

    X = np.array([[r[k] for k in XNAMES] for r in rows], float)
    out_dir = args.out or args.batch

    summary = {}
    print("=" * 84)
    print(f"{'响应':<14}{'R²(拟合)':>10}{'R²(LOO)':>10}{'RMSE':>12}{'MAPE%':>9}{'最大误差%':>11}")
    print("=" * 84)
    for yname, label in YNAMES.items():
        y = np.array([r[yname] for r in rows], float)
        use_log = yname in ("u_max_mm", "sigma_max_mpa", "sigma_root_mpa")   # 跨数量级的响应用对数变换
        # 力学响应只对臂宽/臂厚敏感（Ka/Kc/n 相关性 <0.15），降维建模更准
        X_use = X          # 降维试验显示 2 维反而更差（R²_LOO 0.93→0.91），保留全 5 维
        y_train = np.log(y) if use_log else y
        mdl = fit_kriging(X_use, y_train)
        yhat_t = predict(mdl, X_use)
        loo_t = mdl["loo"]
        yhat = np.exp(yhat_t) if use_log else yhat_t
        loo = np.exp(loo_t) if use_log else loo_t
        m_fit = metrics(y, yhat)
        m_loo = metrics(y, loo)

        print(f"{label:<14}{m_fit['r2']:>10.4f}{m_loo['r2']:>10.4f}"
              f"{m_loo['rmse']:>12.5g}{m_loo['mape']:>9.2f}{m_loo['max_err_pct']:>11.2f}")

        np.savez(os.path.join(out_dir, f"kriging_{yname}.npz"),
                 theta=mdl["theta"], mu=mdl["mu"], s2=mdl["s2"],
                 xm=mdl["xm"], xs=mdl["xs"], ym=mdl["ym"], ys=mdl["ys"],
                 Xs=mdl["Xs"], z=mdl["z"], Kinv=mdl["Kinv"], n=mdl["n"], d=mdl["d"])
        summary[yname] = dict(label=label, fit=m_fit, loo=m_loo,
                              theta=[float(t) for t in mdl["theta"]],
                              length_scale_norm=[float(t) for t in mdl["theta"]])

    print("=" * 84)
    print("\n各响应的标准化长度尺度（越小 = 该变量影响越剧烈）:")
    print(f"{'响应':<14}" + "".join(f"{k:>10}" for k in XNAMES[3:5]) + "   (力学响应只用臂宽/臂厚)")
    for yname, s in summary.items():
        th = s["length_scale_norm"]
        print(f"{s['label']:<14}" + "".join(f"{t:>10.3f}" for t in th))

    with open(os.path.join(out_dir, "kriging_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n模型与汇总已写入 {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
