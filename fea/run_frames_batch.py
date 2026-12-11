# -*- coding: utf-8 -*-
"""
run_frames_batch.py —— 读建模 manifest，对机架批量做静力仿真（u_max）
================================================================================
输入：<run_dir>/manifest.json（aircraft.build_from_csv 的产物）
      每例 parts.frame.file（frame STEP）+ parts.frame.qc.volume_mm3 + design

流程：
  1) SpaceClaim 一次性把 frame.step 批量转成 frame.x_t（复用 batch_solve.convert_batch）
  2) 单个 MAPDL 会话循环：每例 clear → ~PARAIN 导入 → SOLID187 网格 →
     固定中心盘（r<50, x∈[x_top,x_bottom]）→ 四电机座净力 + ACEL 自重 →
     求解 → 取 u_max（电机座中心位移）
  3) 写 <run_dir>/fea_results.csv + fea_results.json

用法：
  .venv_fea\\Scripts\\python.exe fea\\run_frames_batch.py --manifest out\\chat\\model_batch\\xxx\\manifest.json
  ... --limit 5          # 先算前 5 个
  ... --skip-convert     # x_t 已转换过
"""
import argparse
import csv
import json
import os
import statistics as st
import sys
import time

os.environ.setdefault("AWP_ROOT252", r"D:\Program Files\ANSYS Inc\v252")
# 本机环境里有人设过 NOLICENSECHECK=true，它会让 MAPDL 进入 VERIFICATION 模式；
# 真正做有限元必须先去掉，否则结果不可用。
os.environ.pop("NOLICENSECHECK", None)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_solve as bs  # noqa: E402

PLA_RHO_G_MM3 = 1.24e-3     # 与 aircraft.RHO 一致（g/mm³）
MOTOR_EACH_G = 35.90

FIELDS = ["case", "L", "D", "wheelbase", "a_ratio", "c_ratio", "arm_t", "arm_w",
          "mass_frame_g", "mass_total_g", "F_net_N", "u_max_mm",
          "u_avg_mm", "u_max_pad_mm", "u_max_global_mm",
          "nodes", "elems",
          "ok", "error"]


def load_cases(manifest_path):
    man = json.load(open(manifest_path, encoding="utf-8-sig"))
    run_dir = man.get("run_dir") or os.path.dirname(os.path.abspath(manifest_path))
    run_dir = os.path.abspath(run_dir)
    cases = []
    skipped = 0
    for c in man.get("cases", []):
        if not c.get("ok"):
            skipped += 1
            continue
        parts = c.get("parts") or {}
        frame_rel = (parts.get("frame") or {}).get("file") \
            or (c.get("files") or {}).get("frame")
        if not frame_rel:
            skipped += 1
            continue
        frame_step = os.path.abspath(os.path.join(run_dir, frame_rel))
        if not os.path.exists(frame_step):
            skipped += 1
            continue
        dg = c["design"]
        vf = float(parts["frame"]["qc"]["volume_mm3"])
        vb = float(parts["body"]["qc"]["volume_mm3"]) if parts.get("body") else 0.0
        m_frame = vf * PLA_RHO_G_MM3
        m_total = m_frame + vb * PLA_RHO_G_MM3 + 4 * MOTOR_EACH_G
        cases.append(dict(
            case=c["case"], ok=True, frame_step=frame_step,
            L=float(dg["L"]), D=float(dg["D"]),
            wheelbase=float(dg["wheelbase"]),
            a_ratio=float(dg["a_ratio"]), c_ratio=float(dg["c_ratio"]),
            arm_t=float(dg["arm_t"]), arm_w=float(dg["arm_w"]),
            mass_frame_g=round(m_frame, 2), mass_total_g=round(m_total, 2),
            mass_motor_g=4 * MOTOR_EACH_G,
        ))
    return run_dir, cases, skipped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="按建模 manifest 批量仿真机架")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--limit", type=int, default=0, help="只算前 N 个（0=全部）")
    ap.add_argument("--resume", action="store_true",
                    help="跳过已有 fea_results.csv 中 ok=true 的 case")
    ap.add_argument("--k", type=float, default=1.5, help="悬停拉力系数")
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--smrtsize", type=int, default=1,
                    help="机架网格 smrtsize（越小越密；默认 1 细网格）")
    ap.add_argument("--elem-size", type=float, default=None,
                    help="固定单元尺寸 mm（覆盖 smrtsize，用于细网格检查）")
    ap.add_argument("--krefine-level", type=int, default=0,
                    help="网格生成后再做 KREFINE 局部加密的等级（0=关闭）")
    ap.add_argument("--krefine-local", action="store_true",
                    help="只对四条机臂象限的关键点做局部 KREFINE")
    ap.add_argument("--skip-convert", action="store_true", help="x_t 已存在，跳过转换")
    ap.add_argument("--out", default="", help="输出目录（默认 run_dir）")
    ap.add_argument("--validation-stress", action="store_true",
                    help="额外输出 sigma_avg/sigma_max/eps_avg/eps_max（仅验证用）")
    args = ap.parse_args(argv)

    run_dir, cases, skipped = load_cases(args.manifest)
    existing = []
    if args.resume:
        ep = os.path.join(os.path.abspath(args.out or run_dir), "fea_results.csv")
        if os.path.exists(ep):
            existing = list(csv.DictReader(open(ep, encoding="utf-8-sig")))
            done = {r["case"] for r in existing if str(r.get("ok", "")).lower() == "true"}
            cases = [c for c in cases if c["case"] not in done]
    if args.limit:
        cases = cases[:args.limit]
    print(f"[fea] manifest: {args.manifest}")
    print(f"[fea] 机架 {len(cases)} 个（跳过 {skipped} 个非 ok 样本），k={args.k}")

    t0 = time.time()
    if not args.skip_convert:
        print("[fea] STEP → x_t 转换（SpaceClaim）...", flush=True)
        bs.convert_batch(cases, run_dir)

    ready = []
    for c in cases:
        xt = os.path.join(os.path.dirname(c["frame_step"]), "frame.x_t")
        if os.path.exists(xt):
            ready.append(c)
        else:
            print(f"[fea] {c['case']} 缺少 x_t，跳过")
    if not ready:
        print("[fea] 没有可求解的机架")
        return 2

    from ansys.mapdl.core import launch_mapdl
    work = os.path.join(run_dir, "fea_work")
    os.makedirs(work, exist_ok=True)
    print(f"[fea] 启动 MAPDL（{args.nproc} 核）...", flush=True)
    mapdl = launch_mapdl(run_location=work, jobname="frames", nproc=args.nproc,
                         override=True, loglevel="ERROR")
    results = []
    try:
        for i, c in enumerate(ready):
            out = bs.solve_one(mapdl, c, k=args.k,
                               frame_smrtsize=args.smrtsize,
                               elem_size=args.elem_size,
                               krefine_level=args.krefine_level,
                               krefine_local=args.krefine_local)
            # 输出口径：u_max_mm = 电机座中心位移；全局最大值另存 u_max_global_mm
            out["u_max_global_mm"] = out.get("u_max_mm")
            if out.get("u_tip_mm") is not None:
                out["u_max_mm"] = out["u_tip_mm"]
            out.update({k: c[k] for k in ("L", "D", "wheelbase", "a_ratio",
                                          "c_ratio", "arm_t", "arm_w",
                                          "mass_frame_g", "mass_total_g")})
            results.append(out)
            el = time.time() - t0
            eta = el / (i + 1) * (len(ready) - i - 1)
            if out.get("ok"):
                print(f"[{i + 1}/{len(ready)}] {c['case']}  u={out['u_max_mm']:.6g} mm  "
                      f"(已用 {el:.0f}s, 预计还需 {eta:.0f}s)",
                      flush=True)
            else:
                print(f"[{i + 1}/{len(ready)}] {c['case']}  失败：{str(out.get('error'))[-160:]}",
                      flush=True)
    finally:
        mapdl.exit()

    out_dir = os.path.abspath(args.out or run_dir)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "fea_results.csv")
    fields = FIELDS + (["sigma_avg_mpa", "sigma_max_mpa", "eps_avg", "eps_max"]
                       if args.validation_stress else [])
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in existing + results:
            w.writerow({k: r.get(k) for k in fields})

    ok = [r for r in results if r.get("ok")]
    u = sorted(r["u_max_mm"] for r in ok)
    summary = {
        "manifest": os.path.abspath(args.manifest),
        "run_dir": run_dir,
        "solver": "ansys-mapdl",
        "k": args.k,
        "n_requested": len(cases),
        "n_ready": len(ready),
        "n_ok": len(ok),
        "n_fail": len(results) - len(ok),
        "u_max_mm": ({"min": u[0], "median": round(st.median(u), 6), "max": u[-1]}
                     if u else None),
        "elapsed_s": round(time.time() - t0, 1),
        "results_csv": csv_path,
        "cases": results,
    }
    with open(os.path.join(out_dir, "fea_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[fea] 完成：成功 {len(ok)}，失败 {len(results) - len(ok)}，"
          f"用时 {summary['elapsed_s']} s")
    print(f"[fea] -> {csv_path}")
    return 0 if len(ok) == len(results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
