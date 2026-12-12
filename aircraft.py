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
import re
import shutil
import time

import cadquery as cq

import doe
import frame_p as fp
import myring_body_p as mb
from surrogate.frame_geometry import frame_geometry_features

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


# =============================================================================
# 分件导出 + 模型 QC
# =============================================================================
QC_TOL = {
    "volume_mm3": 1e-6,        # 体积低于此值 → 退化实体
    "face_area_mm2": 1e-4,     # 任一面积低于此值 → 碎面/针尖面
    "self_inter_mm3": 1e-6,    # 自交容差（OCC 的 CheckerSI 只给标志，见下）
}


def _as_shape(obj):
    """Workplane / Shape 统一成 Shape。"""
    return obj.val() if hasattr(obj, "val") else obj


def export_shape(shape, stem: str) -> str:
    """导出单个零件为 STEP，返回路径。"""
    os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)
    path = f"{stem}.step"
    cq.exporters.export(_as_shape(shape), path)
    return path


def qc_check(obj, tag: str = "") -> dict:
    """按固定顺序校核一个零件；任一不通过 → ok=False 并立即返回。

    顺序（与用户约定一致）：
      1) isNull         空形体
      2) isValid        BRep 拓扑非法（非流形、拓扑邻接错乱）
      3) Closed         非闭合壳（compound 本身不置 closed 位，按 shell 判）
      4) Volume         < 1e-6 mm³ → 退化实体
      5) Face.Area      任一 < 1e-4 mm² → 碎面
      6) 自交           BOPAlgo_CheckerSI（OCC 自交检查；等价于“相交体积 > 0”）
    """
    shp = _as_shape(obj)
    res = {"tag": tag, "ok": False, "failed": [], "checks": {},
           "volume_mm3": None, "faces": None, "min_face_mm2": None,
           "solids": None, "shells": None}
    try:
        # 1) 空形体
        if shp.wrapped.IsNull():
            res["failed"].append("isNull")
            res["checks"]["isNull"] = False
            return res
        res["checks"]["isNull"] = True

        # 2) BRep 拓扑
        ok_v = bool(shp.isValid())
        res["checks"]["isValid"] = ok_v
        if not ok_v:
            res["failed"].append("isValid")
            return res

        # 3) 闭合实体（按 shell 的 closed 位；solid/compound 自身不置位）
        shells = shp.Shells()
        res["shells"] = len(shells)
        res["solids"] = len(shp.Solids())
        closed = bool(shells) and all(s.wrapped.Closed() for s in shells)
        res["checks"]["closed"] = closed
        if not closed:
            res["failed"].append("closed")
            return res

        # 4) 体积
        vol = abs(float(shp.Volume()))
        res["volume_mm3"] = round(vol, 3)
        res["checks"]["volume"] = vol >= QC_TOL["volume_mm3"]
        if not res["checks"]["volume"]:
            res["failed"].append("volume")
            return res

        # 5) 退化面（碎面/针尖面）
        areas = [f.Area() for f in shp.Faces()]
        res["faces"] = len(areas)
        amin = min(areas) if areas else 0.0
        res["min_face_mm2"] = round(amin, 6)
        res["checks"]["face_area"] = bool(areas) and amin >= QC_TOL["face_area_mm2"]
        if not res["checks"]["face_area"]:
            res["failed"].append("face_area")
            return res

        # 6) 自相交兜底
        from OCP.BOPAlgo import BOPAlgo_CheckerSI
        from OCP.TopTools import TopTools_ListOfShape
        chk = BOPAlgo_CheckerSI()
        lst = TopTools_ListOfShape()
        lst.Append(shp.wrapped)
        chk.SetArguments(lst)
        chk.Perform()
        bad = bool(chk.HasErrors())
        res["checks"]["self_intersection"] = not bad
        if bad:
            res["failed"].append("self_intersection")
            try:
                res["self_inter_report"] = str(chk.GetReport())[:400]
            except Exception:
                pass
            return res

        res["ok"] = True
        return res
    except Exception as exc:
        res["failed"].append("exception")
        res["error"] = f"{type(exc).__name__}: {exc}"
        return res


def new_run_dir(root: str) -> str:
    """在 root 下新建一个 YYYYMMDD-HHMMSS-NN 运行目录（同名自动 +1）。"""
    os.makedirs(root, exist_ok=True)
    base = time.strftime("%Y%m%d-%H%M%S")
    for i in range(1, 100):
        d = os.path.join(root, f"{base}-{i:02d}")
        if not os.path.exists(d):
            os.makedirs(d)
            return d
    raise RuntimeError(f"无法在 {root} 下创建新的运行目录")


def prune_runs(parent: str, keep: int = 5) -> list:
    """只保留 parent 下最近 keep 个「时间戳运行目录」（YYYYMMDD-HHMMSS-NN）。

    只匹配该命名格式，不会误删同级的其他目录（sample/、旧版 batch/ 等）。
    返回被删除的目录名列表。
    """
    keep = max(1, int(keep))
    pat = re.compile(r"^\d{8}-\d{6}-\d{2}$")
    if not parent or not os.path.isdir(parent):
        return []
    runs = sorted((d for d in os.listdir(parent)
                   if pat.match(d) and os.path.isdir(os.path.join(parent, d))),
                  reverse=True)          # 目录名含时间戳，字典序即时间序
    removed = []
    for d in runs[keep:]:
        try:
            shutil.rmtree(os.path.join(parent, d))
            removed.append(d)
        except OSError as exc:
            print(f"[清理] 删除 {d} 失败：{exc}")
    return removed


def _union_bbox(*shapes) -> list:
    boxes = [s.val().BoundingBox() for s in shapes if s is not None]
    if not boxes:
        return [0.0, 0.0, 0.0]
    lo = [min(b.xmin for b in boxes), min(b.ymin for b in boxes), min(b.zmin for b in boxes)]
    hi = [max(b.xmax for b in boxes), max(b.ymax for b in boxes), max(b.zmax for b in boxes)]
    return [round(hi[i] - lo[i], 2) for i in range(3)]


def build_from_csv(args) -> int:
    """按 CSV 逐行建模：**机身、机架分开建、分开导出**，并逐个做 6 项 QC。

    每行用自己的 L/D/wheelbase。默认建**全部**样本（--limit 仅用于调试）；
    --assembly 时额外导出整机装配（保留整机建模代码，供演示）。
    单个样本损坏/异常不会中断整批，结果写进 manifest（ok / rejected / error）。
    """
    doe.set_profile(getattr(args, "bounds_profile", "expanded"))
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
    # 输出：默认每次新建一个时间戳批次目录，只保留最近 keep 个（--flat 时直接写 --out）
    root = os.path.abspath(args.out or "out/model_runs")
    timestamped = not bool(getattr(args, "flat", False))
    out = new_run_dir(root) if timestamped else root
    os.makedirs(out, exist_ok=True)
    args.run_dir = out

    print(f"读入 {len(rows)} 个样本：{args.from_csv}")
    print(f"模式：机身 + 机架分开建模/导出（共 {2 * len(rows)} 个零件）"
          + ("，另导出整机装配" if args.assembly else ""))
    print(f"QC：isNull → isValid → Closed → 体积 → 碎面 → 自交（任一失败即剔除）")
    print(f"输出：{out}")

    cases, n_ok, n_rej, n_fail, n_skip = [], 0, 0, 0, 0
    t0 = time.time()
    for i, row in enumerate(rows):
        name = f"case_{i:04d}"
        case_dir = os.path.join(out, name)
        stem = os.path.join(case_dir, name)
        if args.resume and os.path.exists(f"{stem}_body.step") \
                and os.path.exists(f"{stem}_frame.step"):
            n_skip += 1
            continue

        design = params_from_row(row, base=base)
        try:
            params = make_params(prop_d=args.prop_d, gap=args.gap, **design)
            bp, fpk = params["body"], params["frame"]
            body = mb.build_body(bp)          # 完整机身（装配挖口只在整机演示里做）
            frame = fp.build_frame(fpk)
            qc_b = qc_check(body, "body")
            qc_f = qc_check(frame, "frame")
            geom = {}
            if qc_f.get("ok"):
                try:
                    geom = frame_geometry_features(frame, fpk)
                except Exception as exc:  # noqa: BLE001
                    geom = {"geometry_error": str(exc)[:120]}

            os.makedirs(case_dir, exist_ok=True)
            files = {
                "body": export_shape(body, f"{stem}_body"),
                "frame": export_shape(frame, f"{stem}_frame"),
            }
            if args.assembly:
                parts = build_parts(params)
                assy = build_assembly(params, parts)
                files["assembly"] = export_shape(assy, f"{stem}_assembly")

            rejected = [p for p, q in (("body", qc_b), ("frame", qc_f)) if not q["ok"]]
            vb = qc_b.get("volume_mm3") or 0.0
            vf = qc_f.get("volume_mm3") or 0.0
            info = {
                "ok": not rejected,
                "status": "ok" if not rejected else "rejected",
                "case": name,
                "design": params["design"],
                "input": {"L": params["L"], "d": params["d"],
                          "wheelbase": params["wheelbase"]},
                "prop": params["prop"],
                "files": {k: os.path.relpath(v, out).replace("\\", "/")
                          for k, v in files.items()},
                "parts": {
                    "body": {"file": os.path.relpath(files["body"], out).replace("\\", "/"),
                             "qc": qc_b},
                    "frame": {"file": os.path.relpath(files["frame"], out).replace("\\", "/"),
                              "qc": qc_f},
                },
                "volume_mm3": {"body": round(vb, 1), "frame": round(vf, 1),
                               "total": round(vb + vf, 1)},
                "geometry": geom,
                "mass_est_g": round((vb + vf) * RHO * 1000 + 4 * fp.MOTOR_MASS_G, 1),
                "bbox_mm": _union_bbox(body, frame),
            }
            if rejected:
                info["rejected_parts"] = rejected
            with open(os.path.join(case_dir, "params.json"), "w",
                      encoding="utf-8") as fh:
                json.dump(info, fh, ensure_ascii=False, indent=2)
            if geom:
                with open(os.path.join(case_dir, "geometry_features.json"), "w",
                          encoding="utf-8") as fh:
                    json.dump(geom, fh, ensure_ascii=False, indent=2)
            if rejected:
                n_rej += 1
            else:
                n_ok += 1
        except Exception as exc:
            info = {"ok": False, "status": "error", "case": name,
                    "error": str(exc), "design": design}
            n_fail += 1
        cases.append(info)

        elapsed = time.time() - t0
        eta = elapsed / max(1, (i + 1)) * (len(rows) - i - 1)
        if info["ok"]:
            print(f"[{i + 1}/{len(rows)}] {name}  body✓ frame✓  "
                  f"{info['mass_est_g']:.1f} g  (已用 {elapsed:.0f}s, 预计还需 {eta:.0f}s)")
        elif info["status"] == "rejected":
            bad = info.get("rejected_parts") or []
            why = []
            for p in bad:
                q = info["parts"][p]["qc"]
                why.append(f"{p}:{'/'.join(q['failed'])}")
            print(f"[{i + 1}/{len(rows)}] {name}  ❌ QC 剔除（{'；'.join(why)}）")
        else:
            print(f"[{i + 1}/{len(rows)}] {name}  失败：{info['error']}")

    manifest = {
        "csv": os.path.abspath(args.from_csv),
        "run_dir": out,
        "run_root": root,
        "base": base,
        "geometry_per_row": not missing,
        "mode": "separate_parts",
        "n_total": len(rows), "n_ok": n_ok, "n_rejected": n_rej,
        "n_fail": n_fail, "n_skip": n_skip,
        "n_parts": 2 * (n_ok + n_rej),
        "qc_order": ["isNull", "isValid", "closed", "volume", "face_area", "self_intersection"],
        "qc_tol": dict(QC_TOL),
        "elapsed_s": round(time.time() - t0, 1),
        "cases": cases,
    }
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    keep = int(getattr(args, "keep", 5) or 0)
    removed = prune_runs(root, keep) if (timestamped and keep > 0) else []
    args.pruned = removed

    print("=" * 60)
    print(f"完成：合格 {n_ok}，QC 剔除 {n_rej}，异常 {n_fail}，跳过 {n_skip}；"
          f"零件 STEP {2 * (n_ok + n_rej)} 个，用时 {manifest['elapsed_s']} s")
    if n_rej:
        reasons = {}
        for c in cases:
            if c.get("status") == "rejected":
                for p in c.get("rejected_parts") or []:
                    for f in c["parts"][p]["qc"]["failed"]:
                        k = f"{p}.{f}"
                        reasons[k] = reasons.get(k, 0) + 1
        print("[QC 剔除原因]", reasons)
    if removed:
        print(f"[清理] 删除 {len(removed)} 个更早的批次目录（保留最近 {keep} 个）")
    print(f"-> {os.path.join(out, 'manifest.json')}")
    return 0 if (n_fail == 0 and n_rej == 0) else 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="整机参数化建模（8 个设计变量）")
    ap.add_argument("--L", type=float, default=None, help="机身最大长度 mm（必填）")
    ap.add_argument("--D", "--d", dest="D", type=float, default=None,
                    help="机身最大直径 mm（必填）")
    ap.add_argument("--wheelbase", type=float, default=None, help="轴距 mm（必填）")
    ap.add_argument("--a-ratio", type=float, default=None,
                    help="Ka = 艏部长度 / L；默认 expanded 0.10–0.35（必填）")
    ap.add_argument("--c-ratio", type=float, default=None,
                    help="Kc = 艉部长度 / L；默认 expanded 0.10–0.35（必填）")
    ap.add_argument("--n", type=float, default=None,
                    help="艏部饱和度 n；默认 expanded 1.30–3.50（必填）")
    ap.add_argument("--arm-t", type=float, default=None,
                    help="机臂厚度 mm；默认 expanded 3–18（必填）")
    ap.add_argument("--arm-w", type=float, default=None,
                    help="机臂宽度 mm；默认 expanded 15–27（必填）")
    ap.add_argument("--prop-d", type=float, default=PROP_D, help="桨直径 mm（5 寸 = 127）")
    ap.add_argument("--gap", type=float, default=MIN_GAP, help="桨叶间隙要求 mm")
    ap.add_argument("--out", default="",
                    help="单例：导出前缀；批量（--from-csv）：批次根目录"
                         "（默认 out/model_runs，每次新建时间戳子目录）")
    ap.add_argument("--keep", type=int, default=5,
                    help="批量建模保留最近 N 个批次目录（默认 5；0 = 不清理）")
    ap.add_argument("--flat", action="store_true",
                    help="批量建模时直接写到 --out 目录，不新建时间戳子目录（旧用法）")
    ap.add_argument("--stl", action="store_true",
                    help="单例导出时是否同时出 STL（默认只出 STEP；批量永远只出 STEP）")
    ap.add_argument("--json", action="store_true", help="只输出 JSON 摘要")
    ap.add_argument("--show", default="all", choices=["all", "body", "frame", "none"],
                    help="OCP CAD Viewer 显示内容")
    ap.add_argument("--from-csv", default="", help="按 samples.csv 逐行批量建模")
    ap.add_argument("--limit", type=int, default=0,
                    help="只建前 N 个（调试用；默认 0 = 全部）")
    ap.add_argument("--assembly", action="store_true",
                    help="额外导出整机装配 STEP（演示用；默认只出机身+机架）")
    ap.add_argument("--resume", action="store_true", help="跳过已生成的 case")
    ap.add_argument("--samples", type=int, default=0,
                    help="只生成 N 个 8 维最优拉丁超立方样本（写 CSV，不建模）")
    ap.add_argument("--batch", type=int, default=0, help="批量 LHS 采样并直接建模")
    ap.add_argument("--seed", type=int, default=0, help="批量采样随机种子")
    ap.add_argument("--bounds-profile", default="certified",
                    choices=["original", "expanded", "process", "certified"],
                    help="建模校验使用的边界 profile")
    args = ap.parse_args(argv)
    doe.set_profile(args.bounds_profile)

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
