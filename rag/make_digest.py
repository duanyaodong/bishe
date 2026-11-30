# -*- coding: utf-8 -*-
"""
make_digest.py —— 把一轮的仿真结果压缩成「LLM 能读懂的摘要」
================================================================================
设计原则：
  · **所有数字由程序计算**（LLM 不擅长算术，让它算相关性必然出错）
  · 摘要要**短**：目标 800~1200 token，适配本地 7B 模型的上下文
  · 只保留决策需要的信息：目标范围、相关结构、PCA、触界、约束裕度、极值解

输出 iteration_digest.json，字段：
  round / designs / objectives / correlation / pca
  boundary_hit_ratio / constraint_margin / anchor / top_solutions / proxy

用法：
  .venv_fea\\Scripts\\python.exe rag\\make_digest.py --batch out/batch150 --round 1
"""

import argparse
import csv
import json
import os

import numpy as np

XNAMES = ["a_ratio", "c_ratio", "n", "arm_w", "arm_t"]
YNAMES = ["mass_total_g", "u_max_mm", "sigma_max_mpa"]
YLABEL = {"mass_total_g": "mass_g", "u_max_mm": "u_mm", "sigma_max_mpa": "sigma_mpa"}
XLABEL = {"a_ratio": "Ka", "c_ratio": "Kc", "n": "n",
          "arm_w": "arm_w", "arm_t": "arm_t"}

# 约束裕度的参考值（与 kb2 的 PERF/强度口径一致）
SIGMA_ALLOW_MPA = 20.0      # PLA 保守许用（抗拉 ~50，取安全系数 2.5）
T_MAX_EACH_N = 13.5         # 2207 + 5 寸 6S 单电机最大静推力
G = 9.81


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
        rec["mass_total_g"] = float(m["mass_total_g"])
        rec["u_max_mm"] = float(r["u_max_mm"])
        rec["sigma_max_mpa"] = float(r["sigma_max_mpa"])
        rec["case"] = case
        rows.append(rec)
    return rows


def safe_stats(a):
    a = np.asarray(a, float)
    return dict(min=round(float(a.min()), 5), max=round(float(a.max()), 5),
                mean=round(float(a.mean()), 5),
                std=round(float(a.std(ddof=1)), 5),
                cv=round(float(a.std(ddof=1) / a.mean()), 3) if a.mean() else None)


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 3)


def pca_ratio(rows):
    R = np.array([[r[y] for y in YNAMES] for r in rows], float)
    Rz = (R - R.mean(0)) / np.where(R.std(0, ddof=1) < 1e-12, 1.0, R.std(0, ddof=1))
    w = np.linalg.eigvalsh(np.cov(Rz.T))[::-1]
    ev = w / w.sum()
    return [round(float(v), 4) for v in ev]


def boundary_hits(rows, bounds):
    out = {}
    for k in XNAMES:
        lo, hi = bounds[k]
        span = hi - lo if hi > lo else 1.0
        vals = np.array([r[k] for r in rows], float)
        n = int(np.sum((vals <= lo + 0.02 * span) | (vals >= hi - 0.02 * span)))
        out[XLABEL[k]] = round(n / len(rows), 3)
    return out


def top_solutions(rows):
    """每个目标的最优/最差各取 1 个，按 case 去重，最多 4 个。"""
    picks = {}
    for y in YNAMES:
        s = sorted(rows, key=lambda r: r[y])
        for tag, r in (("best", s[0]), ("worst", s[-1])):
            key = f"{YLABEL[y]}_{tag}"
            picks[key] = {
                "case": r["case"],
                "vars": {XLABEL[k]: round(r[k], 3) for k in ("arm_w", "arm_t")},
                "obj": {YLABEL[k]: round(r[k], 5) for k in YNAMES},
            }
    return picks


def load_proxy_r2(batch_dir):
    p = os.path.join(batch_dir, "kriging_summary.json")
    if not os.path.exists(p):
        return None
    try:
        s = json.load(open(p, encoding="utf-8"))
        return {k.split("_")[0]: round(v["loo"]["r2"], 3) for k, v in s.items()}
    except Exception:
        return None


def make_digest(batch_dir, round_no, bounds=None, settings=None, anchors=None,
                pareto_rows=None):
    rows = pareto_rows if pareto_rows else load(batch_dir)
    n = len(rows)
    bounds = bounds or {"a_ratio": [0.15, 0.30], "c_ratio": [0.15, 0.30],
                        "n": [1.5, 2.5], "arm_w": [15.0, 27.0], "arm_t": [10.0, 20.0]}

    d = {
        "round": round_no,
        "stage": "sampling" if not pareto_rows else "optimized",
        "designs": {"total": n, "feasible": n,
                    "pareto": len(pareto_rows) if pareto_rows else None},
        "objectives": {YLABEL[y]: safe_stats([r[y] for r in rows]) for y in YNAMES},
        "correlation": {
            "mass↔u": corr([r["mass_total_g"] for r in rows], [r["u_max_mm"] for r in rows]),
            "mass↔sigma": corr([r["mass_total_g"] for r in rows], [r["sigma_max_mpa"] for r in rows]),
            "u↔sigma": corr([r["u_max_mm"] for r in rows], [r["sigma_max_mpa"] for r in rows]),
            "arm_t↔mass": corr([r["arm_t"] for r in rows], [r["mass_total_g"] for r in rows]),
            "arm_t↔u": corr([r["arm_t"] for r in rows], [r["u_max_mm"] for r in rows]),
            "arm_t↔sigma": corr([r["arm_t"] for r in rows], [r["sigma_max_mpa"] for r in rows]),
            "Ka↔u": corr([r["a_ratio"] for r in rows], [r["u_max_mm"] for r in rows]),
            "Kc↔mass": corr([r["c_ratio"] for r in rows], [r["mass_total_g"] for r in rows]),
        },
        "pca_explained": pca_ratio(rows),
        # 注意：采样阶段的「触界比例」反映的是 OLHS 均匀性（上下界各 2% ≈ 4%），
        # 不是优化信号。只有拿到 Pareto 解集后统计它才有诊断意义。
        "sample_boundary_ratio": boundary_hits(rows, bounds),
        "constraint_margin": {
            "sigma_vs_allow": round(1.0 - max(r["sigma_max_mpa"] for r in rows) / SIGMA_ALLOW_MPA, 3),
            "thrust_ratio": round(4 * T_MAX_EACH_N / (max(r["mass_total_g"] for r in rows) * 1e-3 * G), 2),
        },
        "top_solutions": top_solutions(rows),
        "proxy_r2": load_proxy_r2(batch_dir),
        "settings": settings or {},
    }
    if anchors:
        d["anchor"] = anchors
    return d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--out", default="")
    ap.add_argument("--pretty", action="store_true")
    args = ap.parse_args(argv)

    d = make_digest(args.batch, args.round)
    out = args.out or os.path.join(args.batch, "iteration_digest.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)

    txt = json.dumps(d, ensure_ascii=False, indent=2 if args.pretty else None)
    print(txt)
    print(f"\n[写出] {out}")
    print(f"[体积] {len(txt)} 字符 ≈ {len(txt)//3} token（中文+数字估算）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
