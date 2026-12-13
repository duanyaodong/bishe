# -*- coding: utf-8 -*-
"""独立测试集/尾测集的重叠审计（P1-9）。

用途
----
"独立尾测"只有在**训练时被真正排除**的前提下才算独立。审查发现 12 点尾测里
有 1 点（case 2）出现在训练注册表里，等于把训练样本算进了泛化指标。

本工具做三件事：
  1. 按 8 维设计键（保留 5 位小数）比对尾测集与一批 registry/run 目录；
  2. 报告重叠点、最近邻距离（如果没完全重叠，说明只是"近似重复"）；
  3. --fix 时输出去掉重叠点后的修正集 + sha256，供训练/评测固定使用。

用法
----
  python tools/tail_test_audit.py --tests out/full_grid/holdout/test_designs.csv ^
      --train out/corner_stage3/registry --train out/full_grid/registry --fix
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "surrogate"))
from registry import NAMES, design_key  # noqa: E402

FIELDS = NAMES


def load_designs_from_dir(d):
    """从一个 registry/run 目录读全部设计（manifest 优先，其次 fea_results）。"""
    out = []
    mp = os.path.join(d, "manifest.json")
    if os.path.exists(mp):
        man = json.load(open(mp, encoding="utf-8-sig"))
        for c in man.get("cases", []):
            if c.get("ok") and all(k in c.get("design", {}) for k in FIELDS):
                out.append({k: float(c["design"][k]) for k in FIELDS})
        if out:
            return out
    fp = os.path.join(d, "fea_results.csv")
    if os.path.exists(fp):
        for r in csv.DictReader(open(fp, encoding="utf-8-sig")):
            if str(r.get("ok", "")).lower() == "true" and all(k in r for k in FIELDS):
                out.append({k: float(r[k]) for k in FIELDS})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", nargs="+", required=True, help="测试集 CSV")
    ap.add_argument("--train", nargs="*", default=[], help="训练 registry/run 目录")
    ap.add_argument("--train-csv", nargs="*", default=[], help="训练设计 CSV")
    ap.add_argument("--fix", action="store_true", help="输出去重叠后的修正集")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--nn-tol", type=float, default=0.02,
                    help="最近邻归一化距离阈值（< 该值视为近似重复），默认 0.02")
    args = ap.parse_args()

    train = []
    for d in args.train:
        train += load_designs_from_dir(d)
    for p in args.train_csv:
        if os.path.exists(p):
            train += [{k: float(r[k]) for k in FIELDS}
                      for r in csv.DictReader(open(p, encoding="utf-8-sig"))]
    keys = {design_key(r) for r in train}
    T = np.array([[r[k] for k in FIELDS] for r in train], float) if train else None
    span = (T.max(0) - T.min(0)) if T is not None and len(T) else None

    report = {"tests": {}, "n_train": len(train)}
    for tp in args.tests:
        rows = list(csv.DictReader(open(tp, encoding="utf-8-sig")))
        overlaps, near = [], []
        keep = []
        for i, r in enumerate(rows):
            d = {k: float(r[k]) for k in FIELDS}
            if design_key(d) in keys:
                overlaps.append({"idx": i, "design": d})
                continue
            if T is not None and len(T):
                dist = np.linalg.norm((T - np.array([d[k] for k in FIELDS])) /
                                      np.maximum(span, 1e-12), axis=1).min()
                if dist < args.nn_tol:
                    near.append({"idx": i, "design": d, "nn_dist": round(float(dist), 5)})
            keep.append(r)
        info = {"n": len(rows), "n_overlap": len(overlaps), "n_near": len(near),
                "overlap_idx": [o["idx"] for o in overlaps],
                "overlap": overlaps, "near": near}
        report["tests"][tp] = info
        print(f"[audit] {tp}: {len(rows)} 点，完全重叠 {len(overlaps)}，近似重复 {len(near)}")
        for o in overlaps:
            print(f"        重叠 idx={o['idx']}: "
                  + ", ".join(f"{k}={o['design'][k]:g}" for k in FIELDS))
        if args.fix:
            out_dir = args.out_dir or os.path.join(os.path.dirname(tp), "independent")
            os.makedirs(out_dir, exist_ok=True)
            op = os.path.join(out_dir, os.path.basename(tp))
            with open(op, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=[c for c in rows[0].keys()])
                w.writeheader(); w.writerows(keep)
            sha = hashlib.sha256(open(op, "rb").read()).hexdigest()
            meta = {"source": os.path.abspath(tp), "n_kept": len(keep),
                    "n_overlap_removed": len(overlaps), "sha256": sha,
                    "train_dirs": [os.path.abspath(d) for d in args.train]}
            json.dump(meta, open(os.path.join(out_dir, "audit_meta.json"), "w",
                                 encoding="utf-8"), ensure_ascii=False, indent=2)
            print(f"[audit] 修正集 -> {op}（{len(keep)} 点，sha256={sha[:16]}）")
    out = os.path.join(args.out_dir or os.path.dirname(os.path.abspath(args.tests[0])),
                       "overlap_report.json")
    json.dump(report, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[audit] 报告 -> {out}")


if __name__ == "__main__":
    main()
