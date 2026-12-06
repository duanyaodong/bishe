# -*- coding: utf-8 -*-
"""把 infill_points.csv 转成建模输入 samples.csv（8 列，按 aircraft 的列顺序）。"""
import argparse
import csv
import os

NAMES = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infill", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.infill)),
                                   "samples_infill.csv")
    rows = list(csv.DictReader(open(args.infill, encoding="utf-8-sig")))
    if not rows:
        raise SystemExit("infill 文件为空")
    missing = [k for k in NAMES if k not in rows[0]]
    if missing:
        raise SystemExit(f"缺少列：{missing}")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(NAMES)
        for r in rows:
            w.writerow([f"{float(r[k]):.6g}" for k in NAMES])
    print(f"[infill->samples] {len(rows)} 行 -> {out}")


if __name__ == "__main__":
    main()
