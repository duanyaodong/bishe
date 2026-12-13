# -*- coding: utf-8 -*-
"""网格一致性/重复性审计（P2-13）。

要回答的问题
------------
旧流程的 nugget=0.01 等价于"u 有 10% 的实验噪声"，但同时又有
"失败重试时用 KREFINE 局部加密"和"整批网格 nodes 6021–25320 漂移 4 倍"。
这三件事是矛盾的：如果 10% 来自网格，那 nugget 描述的是离散化误差，
而离散化误差可以（也应该）通过固定网格消除，而不是用 nugget 抹平。

本工具量化两件事：
  1. **同设计重复仿真**的一致性：
       同网格（nodes 差 <2%）→ 相对差应 ≈0（确认真确定性）；
       跨网格（nodes 差 ≥2%）→ 相对差就是纯离散化误差；
  2. **批次内 nodes 漂移**：以批次中位数为基准，标出偏离超阈值的行。

输出 ``mesh_audit.json``：``noise_rel``（同网格重复性的 p90，用作
train_surrogate --nugget-noise）与 ``flagged_rows``（建议从训练集剔除/标注）。

用法
----
  python fea/mesh_audit.py --dirs out/corner_stage3/registry out/full_grid/registry ^
      --out out/mesh_audit.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "surrogate"))
from registry import NAMES, design_key  # noqa: E402


def collect(dirs):
    """返回 [(design_key, u, nodes, dir, case)]。"""
    items = []
    files = []
    for d in dirs:
        files += glob.glob(os.path.join(d, "**", "fea_results.csv"), recursive=True)
    for f in files:
        md = os.path.join(os.path.dirname(f), "manifest.json")
        designs = {}
        if os.path.exists(md):
            try:
                man = json.load(open(md, encoding="utf-8-sig"))
                designs = {c["case"]: c["design"] for c in man.get("cases", [])
                           if c.get("ok")}
            except Exception:  # noqa: BLE001
                pass
        try:
            rows = list(csv.DictReader(open(f, encoding="utf-8-sig")))
        except Exception:  # noqa: BLE001
            continue
        for r in rows:
            if str(r.get("ok", "")).lower() != "true":
                continue
            try:
                u = float(r["u_avg_mm"])
                nodes = float(r.get("nodes") or 0)
            except (KeyError, ValueError):
                continue
            dg = designs.get(r["case"])
            if dg is None:
                try:
                    dg = {k: float(r[k]) for k in NAMES}
                except (KeyError, ValueError):
                    continue
            items.append((design_key(dg), u, nodes, os.path.dirname(f), r["case"]))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", default="out/mesh_audit.json")
    ap.add_argument("--same-mesh-tol", type=float, default=0.02,
                    help="nodes 相对差 < 该值算同网格")
    ap.add_argument("--drift-tol", type=float, default=0.30,
                    help="批次内 nodes 偏离中位数超过该比例则标红")
    args = ap.parse_args()

    items = collect(args.dirs)
    if not items:
        raise SystemExit("没有找到 fea_results.csv")
    by_design = defaultdict(list)
    for it in items:
        by_design[it[0]].append(it)

    same, diff = [], []
    for k, v in by_design.items():
        if len(v) < 2:
            continue
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                u1, n1 = v[i][1], v[i][2]
                u2, n2 = v[j][1], v[j][2]
                if min(u1, u2) <= 0:
                    continue
                rel = abs(u1 - u2) / min(u1, u2)
                if n1 and n2 and abs(n1 - n2) / max(n1, n2) < args.same_mesh_tol:
                    same.append(rel)
                else:
                    diff.append(rel)

    def stats(a):
        if not a:
            return None
        a = np.asarray(a, float)
        return {"n": int(len(a)), "median": float(np.median(a)),
                "p90": float(np.percentile(a, 90)), "max": float(a.max())}

    # 同一设计被用不同网格重算过（这是唯一能干净归因于"网格"的信号）
    multi_mesh = []
    for k, v in by_design.items():
        nodes = {round(x[2] / max(1.0, np.median([y[2] for y in v]))) for x in v if x[2] > 0}
        ns = [x[2] for x in v if x[2] > 0]
        if not ns:
            continue
        rel = (max(ns) - min(ns)) / max(ns)
        if rel > args.same_mesh_tol:
            us = [x[1] for x in v]
            multi_mesh.append({
                "design": dict(zip(NAMES, k)), "nodes": ns,
                "u": [round(float(x), 6) for x in us],
                "u_rel_diff": round(float((max(us) - min(us)) / max(min(us), 1e-12)), 4),
                "mesh_rel_diff": round(float(rel), 4)})
    multi_mesh.sort(key=lambda z: -z["u_rel_diff"])

    # 批次内 nodes 跨度（注意：同一批次里几何不同 → nodes 合法地不同，
    # 因此这里只报告跨度，不作为"异常行"证据）
    by_dir = defaultdict(list)
    for it in items:
        by_dir[it[3]].append(it)
    dir_stats = {}
    for d, v in by_dir.items():
        nodes = np.array([x[2] for x in v if x[2] > 0], float)
        if len(nodes) == 0:
            continue
        dir_stats[d] = {"n": int(len(nodes)),
                        "nodes_median": float(np.median(nodes)),
                        "nodes_min": float(nodes.min()), "nodes_max": float(nodes.max()),
                        "span_ratio": float(nodes.max() / max(nodes.min(), 1e-9))}
    same_stats, diff_stats = stats(same), stats(diff)
    noise_rel = same_stats["p90"] if same_stats else 0.0
    report = {
        "n_rows": len(items), "n_designs": len(by_design),
        "same_mesh_repeats": same_stats, "cross_mesh_repeats": diff_stats,
        "noise_rel": round(float(noise_rel), 5),
        "nugget_suggestion": round(float(noise_rel) ** 2, 8),
        "n_designs_multi_mesh": len(multi_mesh),
        "worst_mesh_variants": multi_mesh[:20],
        "per_dir": dir_stats,
        "verdict": (
            "同网格重复=确定性、跨网格差异为主 → nugget 应是数值抖动而非常数 0.01；"
            "不同网格的样本不应混在一起训练（或需记录 elem_size 作为协变量）"
            if (same_stats and same_stats["p90"] <= 0.01 and diff_stats
                and diff_stats["median"] > 0.02) else "混合噪声，需人工确认"),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(report, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[mesh] {len(items)} 行 / {len(by_design)} 个设计")
    if same_stats:
        print(f"[mesh] 同网格重复: n={same_stats['n']} median={same_stats['median']:.4f} "
              f"p90={same_stats['p90']:.4f}")
    if diff_stats:
        print(f"[mesh] 跨网格重复: n={diff_stats['n']} median={diff_stats['median']:.4f} "
              f"p90={diff_stats['p90']:.4f} max={diff_stats['max']:.4f}")
    print(f"[mesh] noise_rel={report['noise_rel']} → nugget≈{report['nugget_suggestion']}")
    print(f"[mesh] 同一设计被不同网格重算：{len(multi_mesh)} 个设计")
    for x in multi_mesh[:3]:
        print(f"        nodes={x['nodes']} u 相对差={x['u_rel_diff']:.1%}")
    print(f"[mesh] -> {args.out}")


if __name__ == "__main__":
    main()
