# -*- coding: utf-8 -*-
"""
batch_geo.py —— 批量几何阶段（用 .venv 跑，需要 cadquery）
================================================================================
读 DOE 样本 CSV（doe.py 输出），对每个样本：

  ① 用 assembly7 建立 7 个子模型（机架 / 上下段机身 / 4 电机），不 fuse
  ② 统计每个子模型的体积与质量
  ③ 导出机架 STEP（供有限元只导入机架）
  ④ 把每例质量表汇总到 mass.csv

输出目录结构：
  out/batch/case0000/frame.step
  out/batch/case0000/mass.json
  out/batch/mass.csv          ← 全样本质量表（batch_solve 用）

用法：
  .venv\\Scripts\\python.exe fea\\batch_geo.py --samples out/samples_80.csv ^
      --out out/batch --L 500 --d 100 --wheelbase 230
"""

import argparse
import csv
import json
import os
import sys
import time
import traceback

import cadquery as cq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import assembly7


def load_samples(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_one(row, out_root, L, d, wheelbase, idx):
    case_dir = os.path.join(out_root, f"case{idx:04d}")
    os.makedirs(case_dir, exist_ok=True)

    t0 = time.time()
    res = assembly7.build_parts7(
        L=L, d=d, wheelbase=wheelbase,
        arm_w=float(row["arm_w"]), arm_t=float(row["arm_t"]),
        a_ratio=float(row["a_ratio"]), c_ratio=float(row["c_ratio"]),
        n=float(row["n"]),
    )
    s = assembly7.summary(res)

    step = os.path.join(case_dir, "frame.step")
    # 只导出 Solid（不要 Compound 外壳，否则 SpaceClaim 会拆成 2 个 body）
    _shp = res["parts"]["frame"]["shape"]
    _val = _shp.val() if hasattr(_shp, "val") else _shp
    _sol = _val.Solids()[0] if hasattr(_val, "Solids") and len(_val.Solids()) else _val
    cq.exporters.export(_sol, step)

    rec = dict(
        case=f"case{idx:04d}",
        a_ratio=float(row["a_ratio"]), c_ratio=float(row["c_ratio"]),
        n=float(row["n"]), arm_w=float(row["arm_w"]), arm_t=float(row["arm_t"]),
        mass_frame_g=s["frame_g"], mass_body_g=s["body_g"],
        mass_motor_g=s["motor_g"], mass_total_g=s["total_g"],
        x_top=s["x_top"], x_bottom=s["x_bottom"],
        frame_step=step, ok=True, geo_s=round(time.time() - t0, 1),
    )
    with open(os.path.join(case_dir, "mass.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--L", type=float, default=500.0)
    ap.add_argument("--d", type=float, default=100.0)
    ap.add_argument("--wheelbase", type=float, default=230.0)
    ap.add_argument("--limit", type=int, default=0, help="只做前 N 例（调试用）")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args(argv)

    rows = load_samples(args.samples)
    if args.limit:
        rows = rows[: args.limit]
    os.makedirs(args.out, exist_ok=True)

    out_csv = os.path.join(args.out, "mass.csv")
    recs = []
    t_all = time.time()
    for i, row in enumerate(rows):
        case_dir = os.path.join(args.out, f"case{i:04d}")
        step = os.path.join(case_dir, "frame.step")
        if args.skip_existing and os.path.exists(step):
            mj = os.path.join(case_dir, "mass.json")
            if os.path.exists(mj):
                with open(mj, encoding="utf-8") as f:
                    recs.append(json.load(f))
                print(f"[{i+1}/{len(rows)}] skip case{i:04d}", flush=True)
                continue
        try:
            rec = build_one(row, args.out, args.L, args.d, args.wheelbase, i)
            recs.append(rec)
            print(f"[{i+1}/{len(rows)}] case{i:04d}  "
                  f"frame={rec['mass_frame_g']:.1f}g body={rec['mass_body_g']:.1f}g "
                  f"motor={rec['mass_motor_g']:.1f}g total={rec['mass_total_g']:.1f}g "
                  f"({rec['geo_s']}s)", flush=True)
        except Exception:
            err = traceback.format_exc()[-600:]
            recs.append(dict(case=f"case{i:04d}", ok=False, error=err))
            print(f"[{i+1}/{len(rows)}] case{i:04d} FAILED: {err.splitlines()[-1][:120]}",
                  flush=True)

    fields = ["case", "a_ratio", "c_ratio", "n", "arm_w", "arm_t",
              "mass_frame_g", "mass_body_g", "mass_motor_g", "mass_total_g",
              "x_top", "x_bottom", "frame_step", "ok", "geo_s", "error"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in recs:
            w.writerow(r)

    ok_n = sum(1 for r in recs if r.get("ok"))
    print(f"\n完成 {ok_n}/{len(recs)} 例，总耗时 {time.time()-t_all:.0f}s")
    print(f"质量表：{out_csv}")
    return 0 if ok_n == len(recs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
