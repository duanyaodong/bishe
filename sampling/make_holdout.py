# -*- coding: utf-8 -*-
"""生成独立测试集：按 arm_t 分层 + 角点，哈希冻结，训练时用 --exclude-csv 排除。"""
import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "sampling")); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
import doe  # noqa: E402
import geom_guard  # noqa: E402
from lhs import lhs_points  # noqa: E402
from registry import design_key as _dk_impl, NAMES  # noqa: E402

design_key = _dk_impl

BANDS = [(4.0, 4.5), (4.5, 5.5), (5.5, 6.5), (6.5, 10.0), (10.0, 18.0)]


def feasible(row):
    s = {"L": row["L"], "D": row["D"], "W": row["wheelbase"],
         "Ka": row["a_ratio"], "Kc": row["c_ratio"], "n": row["n"],
         "arm_t": row["arm_t"], "arm_w": row["arm_w"]}
    return geom_guard.check(s).get("ok", False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/holdout")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--L", type=float, default=300.0)
    ap.add_argument("--D", type=float, default=60.0)
    ap.add_argument("--exclude-csv", nargs="*", default=[], help="额外排除的设计 CSV")
    args = ap.parse_args()
    prof = doe.PROFILES["expanded"]
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    # 已存在设计（所有 registry）用于排重
    existing = set()
    for base, _d, files in os.walk(os.path.join(ROOT, "out")):
        if "manifest.json" in files and "fea_results.csv" in files and "registry" in base.lower():
            try:
                man = json.load(open(os.path.join(base, "manifest.json"), encoding="utf-8-sig"))
                for c in man.get("cases", []):
                    existing.add(design_key(c["design"]))
            except Exception:  # noqa: BLE001
                pass

    for ep in args.exclude_csv:
        if os.path.exists(ep):
            for r in csv.DictReader(open(ep, encoding="utf-8-sig")):
                existing.add(design_key(r))

    rows = []
    per = max(1, (args.n - 6) // len(BANDS))
    for lo, hi in BANDS:
        got = 0
        # 批量 LHS（P1-7）：单点 LHS == 均匀随机，必须整批分层
        cand = lhs_points(np.zeros(5), np.ones(5), max(per * 40, 400), rng)
        for u in cand:
            if got >= per:
                break
            row = {"L": args.L, "D": args.D,
                   "wheelbase": prof["wheelbase"][0] + u[0] * (prof["wheelbase"][1] - prof["wheelbase"][0]),
                   "a_ratio": prof["a_ratio"][0] + u[1] * (prof["a_ratio"][1] - prof["a_ratio"][0]),
                   "c_ratio": prof["c_ratio"][0] + u[2] * (prof["c_ratio"][1] - prof["c_ratio"][0]),
                   "n": prof["n"][0] + u[3] * (prof["n"][1] - prof["n"][0]),
                   "arm_t": lo + u[4] * (hi - lo),
                   "arm_w": prof["arm_w"][0] + rng.random() * (prof["arm_w"][1] - prof["arm_w"][0])}
            if feasible(row) and design_key(row) not in existing:
                existing.add(design_key(row)); rows.append(row); got += 1
        print(f"[holdout] arm_t {lo}-{hi}: {got}")
    # 角点
    corners = 0
    for _ in range(20000):
        if corners >= args.n - len(rows):
            break
        row = {"L": args.L, "D": args.D,
               "wheelbase": float(rng.choice([prof["wheelbase"][0], prof["wheelbase"][1]])),
               "a_ratio": float(rng.choice([prof["a_ratio"][0], prof["a_ratio"][1]])),
               "c_ratio": float(rng.choice([prof["c_ratio"][0], prof["c_ratio"][1]])),
               "n": float(rng.choice([prof["n"][0], prof["n"][1]])),
               "arm_t": float(rng.choice([4.0, 18.0])),
               "arm_w": float(rng.choice([prof["arm_w"][0], prof["arm_w"][1]]))}
        if feasible(row) and design_key(row) not in existing:
            existing.add(design_key(row)); rows.append(row); corners += 1
    print(f"[holdout] corners: {corners}")

    path = os.path.join(args.out, "test_designs.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=NAMES)
        w.writeheader(); w.writerows(rows)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    meta = {"n": len(rows), "seed": args.seed, "bands": BANDS,
            "bounds_profile": "expanded", "smrtsize": 1,
            "designs_sha256": sha, "file": path}
    json.dump(meta, open(os.path.join(args.out, "test_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"[holdout] {len(rows)} 点 -> {path}  sha256={sha[:16]}")


if __name__ == "__main__":
    main()
