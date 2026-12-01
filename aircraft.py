# -*- coding: utf-8 -*-
"""
aircraft.py —— 整机参数化建模（8 个设计变量）
================================================================================
设计变量（规范名与 doe.BOUNDS / sampling/geom_guard.py 一致）：

    L           机身最大长度 mm
    D           机身最大直径 mm（历史代码都叫 d，两者等价，内部统一存成 D 和 d）
    wheelbase   轴距 mm
    a_ratio     Ka = 艏部长度 / L
    c_ratio     Kc = 艉部长度 / L
    n           艏部饱和度（Myring 指数，越大越钝）
    arm_t       机臂厚度 mm
    arm_w       机臂宽度 mm

装配思路：机架中心环 = 机身最大直径，装配时**把机身那一段筒壁挖掉、由机环顶替**
（真装配，不是两个实体互相插进去）。

用法：
    python aircraft.py --L 300 --D 60 --wheelbase 250 \\
        --a-ratio 0.22 --c-ratio 0.18 --n 2.0 --arm-t 12 --arm-w 16
        # 单例建模：8 个设计变量必须给全（不再有默认值）
    python aircraft.py --from-csv out\\x\\samples.csv --out out\\cases
        # 逐行建模：每行自带 8 个设计变量，几何随行变化
    python aircraft.py --batch 20 --out out\\batch   # 8 维 OLHS 直接批量建模
    python aircraft.py --samples 20 --out out\\doe   # 只生成 8 维样本 CSV

设计变量由采样阶段在上下限内给出（doe.BOUNDS）；本文件的单例入口不补默认值。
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

# 8 个设计变量的规范名与顺序（与 doe.BOUNDS 完全一致；D 在几何内部叫 d）
DESIGN_VARS = ("L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w")
# 列名别名：CSV / JSON / 命令行里允许的别的写法
_ALIASES = {
    "d": "D", "D": "D",
    "W": "wheelbase", "wb": "wheelbase",
    "Ka": "a_ratio", "ka": "a_ratio",
    "Kc": "c_ratio", "kc": "c_ratio",
}


def canon_name(name: str) -> str:
    """列名/键名 → 规范名（未知名字原样返回）。"""
    name = str(name).strip()
    return _ALIASES.get(name, name)


def _first(*vals, default=None):
    """返回第一个不是 None 的值。"""
    for v in vals:
        if v is not None:
            return v
    return default


def design_dict(**kw) -> dict:
    """只取 8 个设计变量，按规范顺序、保留 5 位小数。"""
    return {k: round(float(kw[k]), 5) for k in DESIGN_VARS if kw.get(k) is not None}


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


class MissingDesignParams(ValueError):
    """8 个设计变量没给全：建模阶段不再补默认值。"""

    def __init__(self, missing):
        self.missing = list(missing)
        values = "、".join(self.missing)
        super().__init__(
            f"缺少设计参数：{values}。建模阶段不再用默认值补齐——"
            "未指定的参数应在上下限内采样补齐（sample_from_nl.py / chat_agent 的 "
            "run_sampling），或用 8 列齐全的 samples.csv 批量建模。")


def make_params(L: float = None, D: float = None, wheelbase: float = None, *,
                d: float = None,
                a_ratio: float = None, c_ratio: float = None, n: float = None,
                arm_t: float = None, arm_w: float = None,
                t: float = None, prop_d: float = None, gap: float = None) -> dict:
    """8 个设计变量 → 整机完整参数（机身 + 机架 + 桨叶间隙检查）。

    **8 个都必须显式给出**，缺哪个就抛 MissingDesignParams——建模层没有默认值。
    未指定的参数应当由采样阶段在上下限内补齐，而不是在这里拍一个数。
    prop_d / gap 是固定工艺量（桨径、间隙要求），不属于设计变量。
    D 允许写成 d（历史接口），两者等价。
    """
    if D is None:
        D = d
    missing = [k for k, v in (("L", L), ("D", D), ("wheelbase", wheelbase),
                              ("a_ratio", a_ratio), ("c_ratio", c_ratio),
                              ("n", n), ("arm_t", arm_t), ("arm_w", arm_w))
               if v is None]
    if missing:
        raise MissingDesignParams(missing)

    L, D, wheelbase = float(L), float(D), float(wheelbase)
    bp = mb.make_params(L=L, d=D, a_ratio=float(a_ratio), c_ratio=float(c_ratio),
                        n=float(n), t=t)
    fpk = fp.make_frame_params(bp, wheelbase=wheelbase,
                               arm_w=float(arm_w), arm_t=float(arm_t))

    prop = check_prop_clearance(wheelbase, D,
                                PROP_D if prop_d is None else float(prop_d),
                                MIN_GAP if gap is None else float(gap))
    return {
        "body": bp,
        "frame": fpk,
        "L": L, "D": D, "d": D, "wheelbase": wheelbase,
        "design": design_dict(L=L, D=D, wheelbase=wheelbase,
                              a_ratio=bp["a_ratio"], c_ratio=bp["c_ratio"], n=bp["n"],
                              arm_t=fpk["arm_t"], arm_w=fpk["arm_w"]),
        "prop": prop,
    }


def params_from_row(row: dict, base: dict = None) -> dict:
    """把一行数据（CSV / JSON，允许别名）转成 make_params 的关键字。

    · 只认 8 个设计变量，其余列（case / zone / plot …）忽略；
    · 缺 L / D / wheelbase 时用 base 兜底（旧 5 列 CSV 依赖这一条）；
    · 缺的其余 5 个变量**不补默认值**——make_params 会报 MissingDesignParams。
    """
    base = base or {}
    kw = {}
    for key, val in (row or {}).items():
        name = canon_name(key)
        if name not in DESIGN_VARS or name in kw:
            continue
        if isinstance(val, (int, float)):
            kw[name] = float(val)
    for k in ("L", "D", "wheelbase"):
        if k not in kw and base.get(k) is not None:
            kw[k] = float(base[k])
    return kw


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
        "design": params.get("design"),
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


def export_assembly(assy: cq.Workplane, stem: str, stl: bool = False) -> list:
    """导出 STEP（有限元/装配用）；STL 按需导出——15 MB/例、十几秒，别在批量里默认开。"""
    os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)
    files = [f"{stem}.step"]
    cq.exporters.export(assy, files[0])
    if stl:
        path = f"{stem}.stl"
        cq.exporters.export(assy, path, tolerance=0.1)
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


def _rows_from_samples(samples, L: float = None, d: float = None):
    """样本 → CSV 行：补派生量 a/b/c，一律用**该行自己的 L**（8 维下行间不同）。"""
    rows = []
    for s in samples:
        r = dict(s)
        if "L" in r:
            Lv = float(r["L"])
        else:
            Lv = float(_first(L, 500.0))
            r["L"] = Lv
        if "D" not in r and d is not None:
            r["D"] = float(d)
        r["a"] = r["a_ratio"] * Lv
        r["c"] = r["c_ratio"] * Lv
        r["b"] = Lv - r["a"] - r["c"]
        rows.append(r)
    return rows


# ------------------------------ CSV 读取 ------------------------------
def read_samples_csv(csv_path: str) -> list:
    """读 samples.csv → 每行一个设计变量字典（缺的列不补，交给上层兜底）。

    只保留 8 个设计变量的数值列；case / zone / margin 等其余列忽略。
    列名接受别名：d→D、W→wheelbase、Ka→a_ratio、Kc→c_ratio。
    """
    rows = []
    with open(csv_path, encoding="utf-8-sig") as fh:
        for raw in csv.DictReader(fh):
            row = {}
            for key, val in raw.items():
                if key is None:
                    continue
                name = canon_name(key)
                if name not in DESIGN_VARS or name in row:
                    continue
                try:
                    row[name] = float(val)
                except (TypeError, ValueError):
                    continue
            rows.append(row)
    return rows


def read_meta(csv_path: str) -> dict:
    """读同名 _meta.json（旧 5 列 CSV 的 L / d / wheelbase 定值放在这里）。"""
    meta_path = os.path.splitext(csv_path)[0] + "_meta.json"
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def build_from_csv(args) -> int:
    """按 CSV 逐行建模：每行自带 8 个设计变量，几何随行变化。

    兼容两类 CSV：
      · 8 列新 CSV（doe.write_csv 的产物）：L / D / wheelbase 逐行生效；
      · 5 列旧 CSV：缺的三列只能由 --L / --D / --wheelbase 或同名 _meta.json **显式**
        兜底；两者都没给则该行直接失败（不再用 500/100/230 之类的默认值）。
    单个样本失败不会中断整批，失败原因写进 manifest。
    """
    rows = read_samples_csv(args.from_csv)
    meta = read_meta(args.from_csv)
    base = {
        "L": _first(args.L, meta.get("L")),
        "D": _first(args.D, meta.get("D"), meta.get("d")),
        "wheelbase": _first(args.wheelbase, meta.get("wheelbase")),
    }
    base = {k: (None if v is None else float(v)) for k, v in base.items()}

    missing = sorted({k for r in rows for k in ("L", "D", "wheelbase") if k not in r})
    if missing:
        no_fallback = [k for k in missing if base.get(k) is None]
        if no_fallback:
            print(f"[警告] CSV 缺列 {missing}，且 {no_fallback} 没有 "
                  "--L/--D/--wheelbase 或 _meta.json 兜底 → 这些行会失败")
        else:
            print(f"[提示] CSV 缺列 {missing}，用显式兜底值 "
                  f"L={base['L']:g} D={base['D']:g} 轴距={base['wheelbase']:g}")

    if args.limit:
        rows = rows[:args.limit]
    out = os.path.abspath(args.out or "out/batch")
    os.makedirs(out, exist_ok=True)

    print(f"读入 {len(rows)} 个样本：{args.from_csv}")
    print(f"逐行几何：L / D / wheelbase 取每行自己的值；输出：{out}")
    print(f"桨直径 {args.prop_d:g} mm，缺口间隙 {args.gap:g} mm")

    cases, n_ok, n_fail, n_skip = [], 0, 0, 0
    t0 = time.time()
    for i, row in enumerate(rows):
        name = f"case_{i:04d}"
        case_dir = os.path.join(out, name)
        stem = os.path.join(case_dir, name)
        if args.resume and os.path.exists(f"{stem}.step"):
            n_skip += 1
            continue

        design = params_from_row(row, base=base)
        try:
            params = make_params(prop_d=args.prop_d, gap=args.gap, **design)
            parts = build_parts(params)
            assy = build_assembly(params, parts)
            info = summary(params, parts, assy)
            info["files"] = export_assembly(assy, stem)
            info["ok"] = True
            info["case"] = name
            info["design"] = params["design"]
            info["sample"] = {k: round(v, 5) for k, v in row.items()}
            with open(os.path.join(case_dir, "params.json"), "w",
                      encoding="utf-8") as fh:
                json.dump({"case": name, "design": params["design"],
                           "input": info["input"], "body": info["body"],
                           "frame": info["frame"], "prop": info["prop"],
                           "volume_mm3": info["volume_mm3"],
                           "mass_g": info["mass_g"], "bbox_mm": info["bbox_mm"],
                           "valid": info["valid"]},
                          fh, ensure_ascii=False, indent=2)
            n_ok += 1
        except Exception as exc:
            info = {"ok": False, "case": name, "error": str(exc),
                    "design": design, "sample": row}
            n_fail += 1
        cases.append(info)

        elapsed = time.time() - t0
        eta = elapsed / max(1, (i + 1)) * (len(rows) - i - 1)
        dg = info.get("design") or {}
        tag = " ".join(f"{k}={dg[k]:g}" for k in ("L", "D", "wheelbase") if k in dg)
        if info["ok"]:
            print(f"[{i + 1}/{len(rows)}] {name}  {tag}  "
                  f"{info['mass_g']:.1f} g  valid={info['valid']}  "
                  f"(已用 {elapsed:.0f}s, 预计还需 {eta:.0f}s)")
        else:
            print(f"[{i + 1}/{len(rows)}] {name}  {tag}  失败：{info['error']}")

    manifest = {
        "csv": os.path.abspath(args.from_csv),
        "base": base,
        "geometry_per_row": not missing,
        "n_total": len(rows), "n_ok": n_ok, "n_fail": n_fail, "n_skip": n_skip,
        "elapsed_s": round(time.time() - t0, 1), "cases": cases,
    }
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    print("=" * 60)
    print(f"完成：成功 {n_ok}，失败 {n_fail}，跳过 {n_skip}，用时 {manifest['elapsed_s']} s")
    if n_fail:
        reasons = {}
        for c in cases:
            if not c["ok"]:
                key = str(c["error"]).split("：")[0][:40]
                reasons[key] = reasons.get(key, 0) + 1
        print("[失败原因分布]")
        for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
            print(f"  {v:4d} 次  {k}")
        print(f"      第一条：{next(c['error'] for c in cases if not c['ok'])}")
        print("      常见原因：轴距与桨叶约束不匹配（5 寸桨 + φ100 机身最少 227 mm）")
    print(f"-> {os.path.join(out, 'manifest.json')}")
    return 0 if n_fail == 0 else 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="整机参数化建模（8 个设计变量）")
    ap.add_argument("--L", type=float, default=None, help="机身最大长度 mm（必填）")
    ap.add_argument("--D", "--d", dest="D", type=float, default=None,
                    help="机身最大直径 mm（必填）")
    ap.add_argument("--wheelbase", type=float, default=None, help="轴距 mm（必填）")
    ap.add_argument("--a-ratio", type=float, default=None,
                    help="Ka = 艏部长度 / L，范围 [0.15, 0.30]（必填）")
    ap.add_argument("--c-ratio", type=float, default=None,
                    help="Kc = 艉部长度 / L，范围 [0.15, 0.30]（必填）")
    ap.add_argument("--n", type=float, default=None,
                    help="艏部饱和度 n，范围 [1.5, 3.0]（必填）")
    ap.add_argument("--arm-t", type=float, default=None,
                    help="机臂厚度 mm，范围 [3, 15]（必填；不再按 0.03·L 派生）")
    ap.add_argument("--arm-w", type=float, default=None,
                    help="机臂宽度 mm，范围 [15, 27]（必填）")
    ap.add_argument("--prop-d", type=float, default=PROP_D, help="桨直径 mm（5 寸 = 127）")
    ap.add_argument("--gap", type=float, default=MIN_GAP, help="桨叶间隙要求 mm")
    ap.add_argument("--out", default="", help="导出前缀，例如 out/case01")
    ap.add_argument("--stl", action="store_true",
                    help="单例导出时是否同时出 STL（默认只出 STEP；批量永远只出 STEP）")
    ap.add_argument("--json", action="store_true", help="只输出 JSON 摘要")
    ap.add_argument("--show", default="all", choices=["all", "body", "frame", "none"],
                    help="OCP CAD Viewer 显示内容")
    ap.add_argument("--from-csv", default="", help="按 samples.csv 逐行批量建模")
    ap.add_argument("--limit", type=int, default=0, help="只建前 N 个（调试用）")
    ap.add_argument("--resume", action="store_true", help="跳过已生成的 case")
    ap.add_argument("--samples", type=int, default=0,
                    help="只生成 N 个 8 维最优拉丁超立方样本（写 CSV，不建模）")
    ap.add_argument("--batch", type=int, default=0, help="批量 LHS 采样并直接建模")
    ap.add_argument("--seed", type=int, default=0, help="批量采样随机种子")
    args = ap.parse_args(argv)

    if args.from_csv:
        return build_from_csv(args)

    if args.samples > 0:
        base = os.path.abspath(args.out or "out/doe")
        samples, quality = _lhs(args.samples, args.seed)
        path_csv = os.path.join(base, "samples.csv")
        doe.write_csv(_rows_from_samples(samples),
                      path_csv,
                      {"n": args.samples, "seed": args.seed, "quality": quality,
                       "geometry": "per_row",
                       "note": "8 维：L/D/wheelbase 逐行给出，无全局定值"})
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
            name = f"case_{i:04d}"
            try:
                params = make_params(prop_d=args.prop_d, gap=args.gap, **s)
                parts = build_parts(params)
                assy = build_assembly(params, parts)
                info = summary(params, parts, assy)
                info["files"] = export_assembly(assy, os.path.join(base, name, name))
                info["design"] = params["design"]
                info["ok"] = True
                info["case"] = name
            except Exception as exc:          # 单个样本失败不影响整批
                info = {"ok": False, "case": name, "error": str(exc),
                        "design": {k: round(v, 5) for k, v in s.items()}}
                print(f"[{i + 1}/{args.batch}] 跳过：{exc}")
            rows.append(info)
            if info["ok"]:
                dg = info["design"]
                print(f"[{i + 1}/{args.batch}] L={dg['L']:.1f} D={dg['D']:.1f} "
                      f"wb={dg['wheelbase']:.1f}  mass={info['mass_g']}g  "
                      f"valid={info['valid']}")
        doe.write_csv(_rows_from_samples(samples), os.path.join(base, "samples.csv"),
                      {"n": args.batch, "seed": args.seed, "quality": quality,
                       "geometry": "per_row"})
        with open(os.path.join(base, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump({"quality": quality, "n_ok": sum(1 for r in rows if r["ok"]),
                       "n_fail": sum(1 for r in rows if not r["ok"]),
                       "cases": rows}, fh, ensure_ascii=False, indent=2)
        print(f"-> {base}/manifest.json")
        return 0

    try:
        params = make_params(args.L, args.D, args.wheelbase,
                             a_ratio=args.a_ratio, c_ratio=args.c_ratio, n=args.n,
                             arm_t=args.arm_t, arm_w=args.arm_w,
                             prop_d=args.prop_d, gap=args.gap)
    except MissingDesignParams as exc:
        print(f"[缺少参数] {exc}")
        print("示例：python aircraft.py --L 300 --D 60 --wheelbase 250 "
              "--a-ratio 0.24 --c-ratio 0.18 --n 2.0 --arm-t 12 --arm-w 20")
        return 2
    parts = build_parts(params)
    assy = build_assembly(params, parts)
    info = summary(params, parts, assy)

    if args.out:
        info["files"] = export_assembly(assy, args.out, stl=args.stl)
    if args.json:
        print(json.dumps(info, ensure_ascii=False))
    else:
        dg, b, f = info["design"], info["body"], info["frame"]
        print("=" * 74)
        print(f"输入：L={dg['L']:g}  D={dg['D']:g}  轴距={dg['wheelbase']:g}  "
              f"Ka={dg['a_ratio']:g}  Kc={dg['c_ratio']:g}  n={dg['n']:g}  "
              f"arm_t={dg['arm_t']:g}  arm_w={dg['arm_w']:g}")
        print(f"机身：a={b['a']:g} b={b['b']:g} c={b['c']:g}  "
              f"艉锥角={b['theta_cone_deg']:g}°  壁厚 {b['t']} mm")
        print(f"机架：臂宽 {f['arm_w']:g}  臂厚 {f['arm_t']}  中心盘 φ{f['ring_od']:g}  "
              f"电机座 φ{f['pad_d']:g}  位置 x={f['x_top']:g}~{f['x_bottom']:g}")
        print(f"体积：机身 {info['volume_mm3']['body']:,.0f}  机架 {info['volume_mm3']['frame']:,.0f}  "
              f"电机 {info['volume_mm3']['motors']:,.0f}  合计 {info['volume_mm3']['total']:,.0f} mm^3")
        pp = info.get("prop") or {}
        print(f"桨叶：φ{pp.get('prop_d', 0):g}  相邻中心距 {pp.get('adjacent_center_mm', 0):g}  "
              f"相邻间隙 {pp.get('adjacent_clearance_mm', 0):g}  "
              f"桨-机身间隙 {pp.get('body_clearance_mm', 0):g}  "
              f"最小轴距 {pp.get('min_wheelbase_mm', 0):g}")
        print(f"质量 {info['mass_g']:.1f} g   包围盒 {' × '.join(str(v) for v in info['bbox_mm'])} mm")
        print(f"实体 {info['solids']}  isValid={info['valid']}")
        print("=" * 74)
        if "files" in info:
            print("-> " + "  ".join(info["files"]))

    if not args.json:
        show_in_viewer(parts, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
