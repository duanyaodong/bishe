# -*- coding: utf-8 -*-
"""
analyze.py —— 批量结果的统计诊断
================================================================================
回答「目标函数怎么定」的三个问题：

  ① 各响应的变异系数 CV 够不够（代理模型能否学到东西）
  ② 响应之间相关性如何（哪些目标冗余，哪些是真正的 trade-off）
  ③ 目标空间的真实维度（PCA：前 k 个主成分解释多少方差）

用法：
  .venv_fea\\Scripts\\python.exe fea\\analyze.py --batch out/batch
"""

import argparse
import csv
import os

import numpy as np


def load(batch_dir):
    mass = {r["case"]: r for r in csv.DictReader(
        open(os.path.join(batch_dir, "mass.csv"), newline="", encoding="utf-8-sig"))}
    res = {r["case"]: r for r in csv.DictReader(
        open(os.path.join(batch_dir, "result.csv"), newline="", encoding="utf-8-sig"))}
    rows = []
    for case, r in res.items():
        if str(r.get("ok", "")).lower() != "true":
            continue
        m = mass.get(case, {})
        rows.append(dict(
            case=case,
            a_ratio=float(m.get("a_ratio", "nan")),
            c_ratio=float(m.get("c_ratio", "nan")),
            n=float(m.get("n", "nan")),
            arm_w=float(m.get("arm_w", "nan")),
            arm_t=float(m.get("arm_t", "nan")),
            mass=float(m.get("mass_total_g", "nan")),
            mass_frame=float(m.get("mass_frame_g", "nan")),
            u=float(r.get("u_max_mm", "nan")),
            sigma=float(r.get("sigma_max_mpa", "nan")),
            F_net=float(r.get("F_net_N", "nan")),
        ))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    args = ap.parse_args(argv)

    rows = load(args.batch)
    n = len(rows)
    print(f"有效样本 {n} 例\n")

    keys = ["a_ratio", "c_ratio", "n", "arm_w", "arm_t", "mass", "u", "sigma", "F_net"]
    labels = {"a_ratio": "Ka", "c_ratio": "Kc", "n": "n", "arm_w": "臂宽",
              "arm_t": "臂厚", "mass": "质量", "u": "最大位移",
              "sigma": "最大应力", "F_net": "单电机净力"}
    X = np.array([[r[k] for k in keys] for r in rows], dtype=float)

    print("=" * 78)
    print("① 各量的基本统计（CV = 标准差/均值）")
    print("=" * 78)
    print(f"{'量':<12}{'min':>12}{'max':>12}{'mean':>12}{'std':>12}{'CV%':>8}")
    for i, k in enumerate(keys):
        col = X[:, i]
        mu, sd = col.mean(), col.std(ddof=1)
        cv = 100.0 * sd / mu if abs(mu) > 1e-12 else float("nan")
        print(f"{labels[k]:<12}{col.min():>12.4g}{col.max():>12.4g}"
              f"{mu:>12.4g}{sd:>12.4g}{cv:>8.1f}")

    print()
    print("=" * 78)
    print("② 相关矩阵（Pearson，|r|>0.9 视为冗余）")
    print("=" * 78)
    C = np.corrcoef(X.T)
    head = "        " + "".join(f"{labels[k]:>9}" for k in keys)
    print(head)
    for i, k in enumerate(keys):
        line = f"{labels[k]:<8}" + "".join(f"{C[i, j]:>9.2f}" for j in range(len(keys)))
        print(line)

    print()
    print("=" * 78)
    print("③ 目标 PCA（只对 mass / u / sigma 三个响应）")
    print("=" * 78)
    R = X[:, [keys.index("mass"), keys.index("u"), keys.index("sigma")]]
    Rz = (R - R.mean(axis=0)) / R.std(axis=0, ddof=1)
    cov = np.cov(Rz.T)
    w, _ = np.linalg.eigh(cov)
    w = w[::-1]
    ev = 100.0 * w / w.sum()
    for i, e in enumerate(ev):
        print(f"  PC{i+1}: 解释方差 {e:6.2f}%  累计 {ev[:i+1].sum():6.2f}%")
    k90 = int(np.searchsorted(np.cumsum(ev), 90.0) + 1)
    print(f"\n  → 达到 90% 方差需要 {k90} 个主成分（目标空间实际维度 ≈ {k90}）")

    print()
    print("=" * 78)
    print("④ 设计变量 → 响应 的相关性（谁在控制 u 和 sigma）")
    print("=" * 78)
    for resp in ("u", "sigma", "mass"):
        j = keys.index(resp)
        print(f"\n  [{labels[resp]}]")
        for k in ("a_ratio", "c_ratio", "n", "arm_w", "arm_t"):
            i = keys.index(k)
            r = C[i, j]
            print(f"    {labels[k]:<6} r = {r:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
