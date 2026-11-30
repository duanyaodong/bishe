# -*- coding: utf-8 -*-
"""
aircraft.py —— 整机参数化建模（三个输入：机身长度 L、最大直径 d、轴距 wheelbase）
================================================================================
装配思路：机架中心环 = 机身最大直径，装配时**把机身那一段筒壁挖掉、由机环顶替**
（真装配，不是两个实体互相插进去）。

    python aircraft.py                                   # 默认 L=500 d=100 轴距=225
    python aircraft.py --L 480 --d 95 --wheelbase 230 --out out/case01
    python aircraft.py --batch 6 --out out/batch         # 批量（LHS 采样）建模

输出 JSON 摘要（体积/质量/包围盒/有效性），供上层或大模型解析。
"""

import argparse
import csv
import json
import math
import os
import random
import time

import cadquery as cq

import doe
import frame_p as fp
import myring_body_p as mb

RHO = 1.24e-6       # kg/mm^3（PLA），仅用于报质量
PROP_D = 127.0      # 5 寸桨直径 = 5 x 25.4 = 127 mm（桨盘中心与电机座轴线重合）
MIN_GAP = 0.0       # 桨叶之间 / 桨叶与机身之间要求的最小间隙 mm


def check_prop_clearance(wheelbase: float, d: float, prop_d: float = PROP_D,
                         gap: float = MIN_GAP) -> dict:
    """桨叶约束检查（违反直接抛 ValueError）：

      ① 桨叶之间不相撞：相邻两电机中心距 = 轴距/√2 >= 桨直径 + gap
      ② 桨叶与机身不相撞：轴距/2 >= 机身半径 + 桨半径 + gap/2
    """
    rp = prop_d / 2.0
    adj = wheelbase / math.sqrt(2.0)
    if adj < prop_d + gap:
        raise ValueError(
            f"桨叶相撞：相邻电机中心距 {adj:.1f} mm < 桨直径 {prop_d:g} mm"
            f"（轴距需 >= {(prop_d + gap) * math.sqrt(2):.1f} mm）")
    body_gap = wheelbase / 2.0 - d / 2.0 - rp - gap / 2.0
    if body_gap < 0:
        raise ValueError(
            f"桨叶与机身相撞：桨盘内侧到机身表面还差 {-body_gap:.1f} mm"
            f"（轴距需 >= {d + prop_d + gap:.1f} mm）")
    return {
        "prop_d": prop_d,
        "adjacent_center_mm": round(adj, 2),
        "adjacent_clearance_mm": round(adj - prop_d - gap, 2),
        "body_clearance_mm": round(body_gap, 2),
        "min_wheelbase_mm": round(max((prop_d + gap) * math.sqrt(2), d + prop_d + gap), 1),
    }

_OVL = 0.15         # 挖口两端留的搭接量 mm（保证布尔连成一体）


def make_params(L: float = 500.0, d: float = 100.0, wheelbase: float = 225.0,
                **overrides) -> dict:
    """三个主输入 → 整机完整参数（机身 + 机架）。"""
    body_keys = ("a_ratio", "c_ratio", "n", "t")
    frame_keys = ("arm_w", "arm_t")
    bp = mb.make_params(L=L, d=d, **{k: overrides[k] for k in body_keys if k in overrides})
    fpk = fp.make_frame_params(bp, wheelbase=wheelbase,
                               **{k: overrides[k] for k in frame_keys if k in overrides})
    prop = check_prop_clearance(wheelbase, d, overrides.get("prop_d", PROP_D),
                                overrides.get("gap", MIN_GAP))
    return {"body": bp, "frame": fpk, "L": L, "d": d, "wheelbase": wheelbase,
            "prop": prop}


def _body_cutter(bp: dict, fpk: dict) -> cq.Workplane:
    """挖掉机身筒壁的一段，让机架中心环来顶替。"""
    r_in = bp["d"] / 2.0 - bp["t"] - 0.5
    r_out = bp["d"] / 2.0 + 1.0
    x_mid = 0.5 * (fpk["x_top"] + fpk["x_bottom"])
    half = 0.5 * (fpk["x_bottom"] - fpk["x_top"]) - _OVL
    return (cq.Workplane("YZ", origin=(x_mid, 0, 0))
            .circle(r_out).circle(r_in).extrude(half, both=True))


def build_parts(params: dict) -> dict:
    """三个部件：机身（已按机架位置开口）、机架、四个电机（简化圆柱）。"""
    bp, fpk = params["body"], params["frame"]
    body = mb.build_body(bp).cut(_body_cutter(bp, fpk))
    return {"body": body,
            "frame": fp.build_frame(fpk),
            "motors": fp.build_motors(fpk)}


def build_assembly(params: dict, parts: dict = None,
                   include_motors: bool = True) -> cq.Workplane:
    """总装。include_motors=False 时只并机身+机架（有限元用：电机以质量点代替）。"""
    parts = parts or build_parts(params)
    assy = parts["body"].union(parts["frame"], clean=False)
    if include_motors:
        assy = assy.union(parts["motors"], clean=False)
    return assy


def summary(params: dict, parts: dict = None, assy: cq.Workplane = None) -> dict:
    parts = parts or build_parts(params)
    assy = assy if assy is not None else build_assembly(params, parts)
    bp, fpk = params["body"], params["frame"]
    v = {k: parts[k].val().Volume() for k in parts}
    bb = assy.val().BoundingBox()
    return {
        "input": {"L": params["L"], "d": params["d"], "wheelbase": params["wheelbase"]},
        "body": {"a": round(bp["a"], 2), "b": round(bp["b"], 2), "c": round(bp["c"], 2),
                 "n": bp["n"], "theta_cone_deg": round(bp["theta_cone_deg"], 2),
                 "t": round(bp["t"], 3)},
        "prop": params.get("prop"),
        "frame": {"arm_w": fpk["arm_w"], "arm_t": round(fpk["arm_t"], 2),
                  "ring_od": round(fpk["ring_od"], 2), "pad_d": fpk["pad_d"],
                  "x_top": round(fpk["x_top"], 2), "x_bottom": round(fpk["x_bottom"], 2)},
        "volume_mm3": {"body": round(v["body"], 1), "frame": round(v["frame"], 1),
                       "motors": round(v["motors"], 1),
                       "total": round(assy.val().Volume(), 1)},
        # 结构件按 PLA 密度，电机按实称质量折算的等效密度。
        # 结构体积取"装配体总体积 − 电机体积"，避免与机身/机架搭接部分重复计重。
        "mass_g": round((assy.val().Volume() - v["motors"]) * RHO * 1000
                        + v["motors"] * fp.MOTOR_RHO, 2),
        "mass_detail_g": {"structure": round((assy.val().Volume() - v["motors"]) * RHO * 1000, 1),
                          "motors": round(v["motors"] * fp.MOTOR_RHO, 1),
                          "per_motor": round(v["motors"] * fp.MOTOR_RHO / 4.0, 2)},
        "bbox_mm": [round(bb.xlen, 2), round(bb.ylen, 2), round(bb.zlen, 2)],
        "solids": len(assy.val().Solids()),
        "valid": bool(assy.val().isValid()),
    }


# ------------------------------ 显示 / 导出 ------------------------------
def show_in_viewer(parts: dict, show: str = "all") -> bool:
    if show == "none":
        return False
    try:
        from ocp_vscode import show, set_defaults, Camera
    except ImportError:
        print("[viewer] 未安装 ocp_vscode，跳过可视化")
        return False
    try:
        set_defaults(reset_camera=Camera.RESET)
        names = ["机身", "机架", "电机"]
        colors = ["#8fb8dd", "#c9a227", "#b05c5c"]
        alphas = [0.6, 1.0, 1.0]
        if show == "body":
            show(parts["body"], names=names[:1], colors=colors[:1], alphas=[1.0])
        elif show == "frame":
            show(parts["frame"], names=names[1:2], colors=colors[1:2], alphas=[1.0])
        elif show == "motors":
            show(parts["motors"], names=names[2:3], colors=colors[2:3], alphas=[1.0])
        else:
            show(parts["body"], parts["frame"], parts["motors"],
                 names=names, colors=colors, alphas=alphas)
        return True
    except Exception as exc:
        print(f"[viewer] 显示失败（OCP 窗口开了吗？）：{exc}")
        return False


def export_assembly(assy: cq.Workplane, stem: str) -> list:
    os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)
    files = []
    for ext in ("step", "stl"):
        path = f"{stem}.{ext}"
        if ext == "stl":
            cq.exporters.export(assy, path, tolerance=0.1)
        else:
            cq.exporters.export(assy, path)
        files.append(path)
    return files


# ------------------------------ LHS 采样 ------------------------------
def _lhs(n: int, seed: int = 0):
    """最优拉丁超立方（OLHS）采样：返回 n 个设计变量字典，以及质量指标。"""
    X, metrics = doe.olhs(n, seed=seed)
    rows = []
    for u in X:
        row = {}
        for (name, lo, hi), v in zip(doe.BOUNDS, u):
            row[name] = lo + (hi - lo) * v
        rows.append(row)
    return rows, metrics


def _rows_from_samples(samples, L: float, d: float):
    """把物理设计变量补成 CSV 行（a/b/c）。arm_t 已是绝对厚度，直接沿用。"""
    rows = []
    for s in samples:
        r = dict(s)
        r["a"] = r["a_ratio"] * L
        r["c"] = r["c_ratio"] * L
        r["b"] = L - r["a"] - r["c"]
        rows.append(r)
    return rows


def read_samples_csv(csv_path: str):
    """读取 doe.py / --samples 生成的 samples.csv，返回设计变量字典列表。"""
    with open(csv_path, encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        rows = []
        for r in reader:
            rows.append({k: float(r[k]) for k in ("a_ratio", "c_ratio", "n",
                                                  "arm_w", "arm_t")})
    return rows


def read_meta(csv_path: str) -> dict:
    """读取同名 _meta.json（里面有 L / d / wheelbase）。"""
    meta_path = os.path.splitext(csv_path)[0] + "_meta.json"
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def build_from_csv(args) -> int:
    """按 CSV 里的样本逐个建模导出。"""
    rows = read_samples_csv(args.from_csv)
    meta = read_meta(args.from_csv)
    L = args.L if args.L is not None else meta.get("L", 500.0)
    d = args.d if args.d is not None else meta.get("d", 100.0)
    wheelbase = (args.wheelbase if args.wheelbase is not None
                 else meta.get("wheelbase", 225.0))

    if args.limit:
        rows = rows[:args.limit]
    base = os.path.abspath(args.out or "out/batch")
    os.makedirs(base, exist_ok=True)

    print(f"读入 {len(rows)} 个样本：{args.from_csv}")
    print(f"固定输入：L={L:g}  d={d:g}  轴距={wheelbase:g}   输出：{base}")
    print(f"桨直径 {args.prop_d:g} mm")

    cases, n_ok, n_fail, n_skip = [], 0, 0, 0
    t0 = time.time()
    for i, s in enumerate(rows):
        name = f"case_{i:04d}"
        case_dir = os.path.join(base, name)
        if args.resume and os.path.exists(os.path.join(case_dir, f"{name}.step")):
            n_skip += 1
            print(f"[{i + 1}/{len(rows)}] {name} 已存在，跳过")
            continue
        try:
            params = make_params(L, d, wheelbase, prop_d=args.prop_d, gap=args.gap, **s)
            assy = build_assembly(params)
            info = summary(params, assy=assy)
            info["files"] = export_assembly(assy, os.path.join(case_dir, name))
            info["ok"] = True
            info["case"] = name
            info["sample"] = {k: round(v, 5) for k, v in s.items()}
            n_ok += 1
        except Exception as exc:
            info = {"ok": False, "case": name, "error": str(exc), "sample": s,
                    "input": {"L": L, "d": d, "wheelbase": wheelbase}}
            n_fail += 1
        cases.append(info)

        elapsed = time.time() - t0
        eta = elapsed / max(1, (i + 1)) * (len(rows) - i - 1)
        if info["ok"]:
            print(f"[{i + 1}/{len(rows)}] {name}  {info['mass_g']:.1f} g  "
                  f"valid={info['valid']}   (已用 {elapsed:.0f}s, 预计还需 {eta:.0f}s)")
        else:
            print(f"[{i + 1}/{len(rows)}] {name}  失败：{info['error']}")

    manifest = {"input": {"L": L, "d": d, "wheelbase": wheelbase, "prop_d": args.prop_d},
                "csv": os.path.abspath(args.from_csv),
                "n_total": len(rows), "n_ok": n_ok, "n_fail": n_fail, "n_skip": n_skip,
                "elapsed_s": round(time.time() - t0, 1), "cases": cases}
    with open(os.path.join(base, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    print("=" * 60)
    print(f"完成：成功 {n_ok}，失败 {n_fail}，跳过 {n_skip}，用时 {manifest['elapsed_s']} s")
    if n_ok == 0 and n_fail > 0:
        first = next((c for c in cases if not c["ok"]), None)
        print("[提示] 全部失败，先看第一条原因：")
        print("       " + (first["error"] if first else ""))
        print("       常见原因：轴距与桨叶约束不匹配（5 寸桨 + φ100 机身最少 227 mm，"
              "用 --wheelbase 230 试试）")
    print(f"-> {os.path.join(base, 'manifest.json')}")
    return 0 if n_fail == 0 else 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="整机参数化建模（L / d / 轴距）")
    ap.add_argument("--L", type=float, default=500.0, help="机身最大长度 mm")
    ap.add_argument("--d", type=float, default=100.0, help="机身最大直径 mm")
    ap.add_argument("--wheelbase", type=float, default=225.0, help="轴距 mm")
    ap.add_argument("--prop-d", type=float, default=PROP_D, help="桨直径 mm（5 寸 = 127）")
    ap.add_argument("--gap", type=float, default=MIN_GAP, help="桨叶间隙要求 mm")
    ap.add_argument("--out", default="", help="导出前缀，例如 out/case01")
    ap.add_argument("--json", action="store_true", help="只输出 JSON 摘要")
    ap.add_argument("--show", default="all", choices=["all", "body", "frame", "none"],
                    help="OCP CAD Viewer 显示内容")
    ap.add_argument("--from-csv", default="", help="按 samples.csv 批量建模（可直接用 --samples 生成的那个 CSV）")
    ap.add_argument("--limit", type=int, default=0, help="只建前 N 个（调试用）")
    ap.add_argument("--resume", action="store_true", help="跳过已生成的 case")
    ap.add_argument("--samples", type=int, default=0, help="只生成 N 个最优拉丁超立方样本（写 CSV，不建模）")
    ap.add_argument("--batch", type=int, default=0, help="批量 LHS 采样个数（>0 时忽略 --L/--d）")
    ap.add_argument("--seed", type=int, default=0, help="批量采样随机种子")
    args = ap.parse_args(argv)

    if args.from_csv:
        return build_from_csv(args)

    if args.samples > 0:
        base = os.path.abspath(args.out or "out/doe")
        samples, quality = _lhs(args.samples, args.seed)
        path_csv = os.path.join(base, "samples.csv")
        doe.write_csv(_rows_from_samples(samples, args.L, args.d),
                      path_csv,
                      {"n": args.samples, "seed": args.seed, "quality": quality,
                       "L": args.L, "d": args.d, "wheelbase": args.wheelbase})
        print(f"[OLHS] n={args.samples}  Φp={quality['phi_p']}  "
              f"最大|相关|={quality['max_abs_corr']}")
        print(json.dumps({"samples": args.samples, "csv": path_csv, "quality": quality},
                         ensure_ascii=False))
        return 0

    if args.batch > 0:
        base = os.path.abspath(args.out or "out/batch")
        samples, quality = _lhs(args.batch, args.seed)
        print(f"[OLHS] n={args.batch}  Φp={quality['phi_p']}  "
              f"最大|相关|={quality['max_abs_corr']}")
        rows = []
        for i, s in enumerate(samples):
            try:
                params = make_params(args.L, args.d, args.wheelbase,
                                     prop_d=args.prop_d, gap=args.gap, **s)
                assy = build_assembly(params)
                info = summary(params, assy=assy)
                files = export_assembly(assy, os.path.join(base, f"case_{i:04d}"))
                info["files"] = files
                info["ok"] = True
            except Exception as exc:          # 单个样本失败不影响整批
                info = {"ok": False, "case": f"{i:04d}", "error": str(exc),
                        "input": {"L": args.L, "d": args.d, "wheelbase": args.wheelbase}}
                print(f"[{i + 1}/{args.batch}] 跳过：{exc}")
            rows.append(info)
            if info["ok"]:
                print(f"[{i + 1}/{args.batch}] " + json.dumps(info["input"]) +
                      f"  mass={info['mass_g']}g  valid={info['valid']}")
        doe.write_csv(_rows_from_samples(samples, args.L, args.d),
                      os.path.join(base, "samples.csv"),
                      {"n": args.batch, "seed": args.seed, "quality": quality})
        with open(os.path.join(base, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump({"quality": quality, "cases": rows}, fh, ensure_ascii=False, indent=2)
        print(f"-> {base}/manifest.json")
        return 0

    params = make_params(args.L, args.d, args.wheelbase, prop_d=args.prop_d, gap=args.gap)
    parts = build_parts(params)
    assy = build_assembly(params, parts)
    info = summary(params, parts, assy)

    if args.out:
        info["files"] = export_assembly(assy, args.out)
    if args.json:
        print(json.dumps(info, ensure_ascii=False))
    else:
        i, b, f = info["input"], info["body"], info["frame"]
        print("=" * 62)
        print(f"输入：机身长 {i['L']:g}  最大直径 {i['d']:g}  轴距 {i['wheelbase']:g}")
        print(f"机身：a={b['a']:g} b={b['b']:g} c={b['c']:g}  n={b['n']}  "
              f"艉锥角={b['theta_cone_deg']:g}°  "
              f"壁厚 {b['t']} mm")
        print(f"机架：臂宽 {f['arm_w']:g}  臂厚 {f['arm_t']}  中心盘 φ{f['ring_od']:g}  "
              f"电机座 φ{f['pad_d']:g}  位置 x={f['x_top']:g}~{f['x_bottom']:g}")
        print(f"体积：机身 {info['volume_mm3']['body']:,.0f}  机架 {info['volume_mm3']['frame']:,.0f}  "
              f"电机 {info['volume_mm3']['motors']:,.0f}  合计 {info['volume_mm3']['total']:,.0f} mm^3")
        pp = info.get("prop") or {}
        print(f"桨叶：φ{pp.get('prop_d', 0):g}  相邻中心距 {pp.get('adjacent_center_mm', 0):g}  "
              f"相邻间隙 {pp.get('adjacent_clearance_mm', 0):g}  "
              f"桨-机身间隙 {pp.get('body_clearance_mm', 0):g}  "
              f"最小轴距 {pp.get('min_wheelbase_mm', 0):g}")
        print("满足结构要求")
        print(f"质量 {info['mass_g']:.1f} g   包围盒 {' × '.join(str(v) for v in info['bbox_mm'])} mm")
        print(f"实体 {info['solids']}  isValid={info['valid']}")
        print("=" * 62)
        if "files" in info:
            print("-> " + "  ".join(info["files"]))

    show_in_viewer(parts, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
