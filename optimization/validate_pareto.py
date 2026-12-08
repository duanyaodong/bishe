# -*- coding: utf-8 -*-
"""从 Pareto 前沿挑 3–5 个高保真验证点（knee / 最小 mass / 最小 u / 最小 Cd）。

说明：文档要求的“最小 σ”在当前流程中不可执行——σ_max/ε_max 已从 FEA 输出和训练移除；
用“最小 u（刚度最好）”替代，并在报告里标记。
"""
import argparse
import csv
import json
import os

import numpy as np

ALL8 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]


def pick(rows, col, mode):
    vals = np.array([float(r[col]) for r in rows])
    i = int(np.argmin(vals) if mode == "min" else np.argmax(vals))
    return i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pareto", required=True)
    ap.add_argument("--knee-json", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--exclude-manifest", default="",
                    help="排除已参与训练的设计，保证独立验证")
    args = ap.parse_args()
    out = os.path.abspath(args.out or os.path.join(os.path.dirname(args.pareto), "validation_points.csv"))
    rows = list(csv.DictReader(open(args.pareto, encoding="utf-8-sig")))
    if not rows:
        raise SystemExit("Pareto 为空")
    excluded = 0
    if args.exclude_manifest:
        man = json.load(open(args.exclude_manifest, encoding="utf-8-sig"))
        def key(d):
            return tuple(round(float(d[k]), 5) for k in ALL8)
        held = {key(c["design"]) for c in man.get("cases", []) if c.get("ok")}
        before = len(rows)
        rows = [r for r in rows if key(r) not in held]
        excluded = before - len(rows)
        if len(rows) < 2:
            raise SystemExit("排除训练点后 Pareto 不足 2 个")

    picks = []
    knee_json = args.knee_json or os.path.join(os.path.dirname(args.pareto), "pareto_front.json")
    if os.path.exists(knee_json):
        meta = json.load(open(knee_json, encoding="utf-8"))
        knee = meta.get("knee") or {}
        for r in rows:
            if all(abs(float(r[k]) - float(knee[k])) < 1e-6 for k in ALL8 if k in knee):
                picks.append((r, "knee")); break
    if not picks:
        obj = [c for c in rows[0] if c not in ALL8]
        F = np.array([[float(r[c]) for c in obj] for r in rows])
        Fn = (F - F.min(0)) / np.maximum(F.max(0) - F.min(0), 1e-12)
        picks.append((rows[int(np.argmin(np.linalg.norm(Fn, axis=1)))], "knee(calc)"))

    if "mass_total_g" in rows[0]:
        picks.append((rows[pick(rows, "mass_total_g", "min")], "min_mass"))
    ucol = "u_avg_mm" if "u_avg_mm" in rows[0] else ("u_max_mm" if "u_max_mm" in rows[0] else None)
    if ucol:
        picks.append((rows[pick(rows, ucol, "min")], f"min_{ucol}"))
    if "Cd" in rows[0]:
        picks.append((rows[pick(rows, "Cd", "min")], "min_Cd"))

    seen, out_rows = set(), []
    for r, why in picks:
        key = tuple(round(float(r[k]), 6) for k in ALL8)
        if key in seen:
            continue
        seen.add(key)
        row = {k: r[k] for k in ALL8}
        row["reason"] = why
        for k in rows[0]:
            if k not in ALL8 and k != "reason":
                row[k] = r[k]
        out_rows.append(row)

    fields = ALL8 + ["reason"] + [k for k in rows[0] if k not in ALL8]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(out_rows)
    report = {"pareto": os.path.abspath(args.pareto), "n": len(out_rows),
              "excluded_training_points": excluded,
              "validation_csv": out,
              "not_executed": ["min_sigma: σ_max/ε_max 已从 FEA 输出/训练移除，无法选取"],
              "rows": out_rows}
    with open(os.path.join(os.path.dirname(out), "validation_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[validate] 选 {len(out_rows)} 点：{[r['reason'] for r in out_rows]}")
    print("[validate] 不执行：min_sigma（σ 已移除）")
    print(f"[validate] -> {out}")


if __name__ == "__main__":
    main()
