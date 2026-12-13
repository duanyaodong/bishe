# -*- coding: utf-8 -*-
"""在独立尾测集上评测 u 代理（P1-9 的可复现版本）。

支持两套点：
  --designs 原尾测设计（12 点，含 1 个已混入训练集的点）
  或不给 --designs 时，用 --independent-dir 里 tail_test_audit.py 生成的修正集

说明：``test_fea.csv`` 不含 n 列，n 必须按 7 维设计键从 ``test_designs.csv``
取回；任何"按行 zip"的写法都会在过滤掉失败点后错位。

用法：
  python tools/tail_eval.py --fea out/full_grid/holdout/test_fea.csv ^
      --designs out/full_grid/holdout/independent/test_designs.csv ^
      --models out/corner_stage3/surrogate/models
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "surrogate")):
    if p not in sys.path:
        sys.path.insert(0, p)

from kriging import Kriging, metrics  # noqa: E402
from features import vector  # noqa: E402
from hybrid_u import load_hybrid  # noqa: E402

K8 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
K7 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "arm_t", "arm_w"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fea", required=True, help="尾测 FEA 结果 CSV")
    ap.add_argument("--designs", default="", help="尾测设计 CSV（12 点原始或修正集）")
    ap.add_argument("--models", required=True)
    ap.add_argument("--target", default="u_avg_mm")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    designs = {}
    if args.designs:
        for d in csv.DictReader(open(args.designs, encoding="utf-8-sig")):
            designs[tuple(round(float(d[k]), 5) for k in K7)] = d

    rows = []
    for a in csv.DictReader(open(args.fea, encoding="utf-8-sig")):
        if str(a.get("ok", "")).lower() != "true":
            continue
        k = tuple(round(float(a[c]), 5) for c in K7)
        d = designs.get(k)
        if d is None:
            continue
        rec = {c: float(a[c]) for c in K7}
        rec["n"] = float(d["n"])
        rec["u_avg_mm"] = float(a["u_avg_mm"])
        rows.append(rec)

    m = Kriging.load(os.path.join(args.models, f"{args.target}.npz"))
    if args.target in ("u_avg_mm", "u_over_F"):
        m = load_hybrid(args.models, m)
    X = np.array([vector(r, m.features) for r in rows], float)
    y = np.array([r[args.target] for r in rows])
    yhat = m.predict(X)
    mt = metrics(y, yhat)
    ape = np.abs((yhat - y) / y) * 100
    out = {"n": len(rows), "target": args.target,
           "MedAPE": round(mt["MedAPE"], 3), "P90APE": round(mt["P90APE"], 3),
           "maxAPE": round(float(ape.max()), 3), "MAPE": round(mt["MAPE"], 3),
           "per_point": [round(float(v), 3) for v in ape]}
    print(f"[tail] n={len(rows)} MedAPE={out['MedAPE']}% P90={out['P90APE']}% "
          f"max={out['maxAPE']}%")
    if args.out:
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"[tail] -> {args.out}")


if __name__ == "__main__":
    main()
