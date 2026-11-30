# -*- coding: utf-8 -*-
"""
frame_wing.py —— 机架（中心圆环 + X 型等截面圆头四臂）与子弹头
=================================================================
外形按参考图：中间一个**与机身同轴的圆环**，四条**等截面、端部半圆收头**的机臂呈
X 型穿过圆环，臂上开减重孔、端部开 4 个电机螺栓孔；机臂末端立子弹头。

三个主参数（其余尺寸按比例派生）：

    wheelbase  轴距（对角电机中心距） mm   60 ~ 300
    arm_w      机臂宽度 mm                4  ~ 16
    arm_t      机臂厚度（板厚） mm        2  ~ 8

用法：
    import frame_wing as fw
    p = fw.make_params(wheelbase=120, arm_w=8, arm_t=3)
    frame, pods, both = fw.build(p)

    python frame_wing.py                                  # 建模 + 单独显示机架
    python frame_wing.py --show all                       # 机架 + 子弹头
    python frame_wing.py --wheelbase 150 --arm-w 8        # 改参数看效果

坐标：机身轴 = X，艏尖 x=0；飞行姿态"艏部朝上"，即 -X 为上方。机身参数取自 myring_body.BODY。
"""

import argparse
import json
import math

import cadquery as cq

from myring_body import BODY

_D = BODY["d"]                       # 机身直径
_X_JUNC = BODY["a"] + BODY["b"]      # 等直段 / 艉段交接面
_ARM_ANGLES = (45.0, 135.0, 225.0, 315.0)   # X 型布局
_OVL = 0.5

# ============================================================================
#  ★★★ 手动改参数：就改下面这 3 行 ★★★
#      轴距 / 机臂宽度 / 机臂厚度（等截面）
#      改完保存，直接重跑 python assembly.py 即可
# ============================================================================
WHEELBASE = 100.0      # 轴距：对角两个电机中心的距离，mm（60~300）
ARM_W = 10.0           # 机臂宽度（等截面），mm（4~16）
ARM_T = 4.0            # 机臂厚度（板厚），mm（2~8）
# ============================================================================

# 三个主参数（**唯一推荐由外部生成的部分**）
PRIMARY = ("wheelbase", "arm_w", "arm_t")
PARAM_INFO = {
    "wheelbase": (60.0, 300.0, "轴距：对角两电机中心距，mm"),
    "arm_w": (4.0, 16.0, "机臂宽度，mm"),
    "arm_t": (2.0, 8.0, "机臂厚度（板厚），mm"),
}

# 其余参数：默认由主参数派生，需要时可用 **overrides 覆盖
DEFAULTS = {
    "blend_r": 2.0,        # 臂根与中心环外圆的过渡圆弧半径
    "gap_ratio": 0.2,      # 机架底面距交接面的距离 = gap_ratio·d
    "ring_od_k": 2.0,      # 圆环外径 = ring_od_k·arm_w（要比臂宽大，环才露得出来）
    "ring_od": 0.0,        # 直接指定圆环外径，0 = 用 ring_od_k·arm_w
    "ring_hole": 0.0,      # 圆环内孔，0 = 机身内腔直径（环替掉的那段筒壁）
    "lighten_holes": 3,    # 每条臂上的减重孔个数
    "lighten_d": 0.0,      # 减重孔直径，0 = 0.30·arm_w
    "bolt_d": 0.0,         # 电机螺栓孔直径，0 = 0.20·arm_w
    "bolt_bcd": 0.0,       # 螺栓孔分布圆直径，0 = 0.62·arm_w
    "pod_h_k": 1.8,        # 子弹头高 = pod_h_k·子弹头直径
    "pod_nose": 0.65,      # 子弹头椭圆头占整高的比例
    "sl": 1.0,             # 设计变量：径向拉伸系数
    "st": 1.0,             # 设计变量：厚度拉伸系数
}


def make_params(wheelbase: float = WHEELBASE, arm_w: float = ARM_W, arm_t: float = ARM_T,
                **overrides) -> dict:
    """三个主参数 → 完整参数字典（其余按比例派生）。"""
    p = dict(DEFAULTS)
    p.update(wheelbase=float(wheelbase), arm_w=float(arm_w), arm_t=float(arm_t))
    p.update({k: v for k, v in overrides.items() if v is not None})

    for k, (lo, hi, desc) in PARAM_INFO.items():
        if not lo <= p[k] <= hi:
            raise ValueError(f"{k}={p[k]} 超出建议范围 [{lo}, {hi}]（{desc}）")
    if p["arm_w"] >= p["wheelbase"] * 0.5:
        raise ValueError("机臂宽度相对轴距过大，请减小 arm_w 或加大 wheelbase")

    # 派生量
    p["rm"] = p["wheelbase"] / 2.0                       # 电机中心到轴线距离
    p["ring_od"] = p["ring_od"] or p["ring_od_k"] * p["arm_w"]
    p["ring_hole"] = p["ring_hole"] or (_D - 2 * BODY["t"])  # 环内孔=筒身内腔，环正好补上被挖掉的那段筒壁
    p["lighten_d"] = p["lighten_d"] or 0.30 * p["arm_w"]
    p["bolt_d"] = p["bolt_d"] or 0.20 * p["arm_w"]
    p["bolt_bcd"] = p["bolt_bcd"] or 0.62 * p["arm_w"]
    p["pod_d"] = p["arm_w"]                              # 子弹头底面 = 机臂末端圆头
    p["pod_h"] = p["pod_h_k"] * p["pod_d"]
    return p


def params_from_json(text: str) -> dict:
    """从 JSON 字符串/文件内容生成参数，例如 '{"wheelbase":120,"arm_w":8,"arm_t":3}'。"""
    d = json.loads(text)
    primary = {k: d.pop(k) for k in PRIMARY if k in d}
    return make_params(**primary, **d)


def frame_x(p: dict):
    """机架板 (上平面, 底面) 轴向坐标；-X 为上方。"""
    x_bottom = _X_JUNC - p["gap_ratio"] * _D
    return x_bottom - p["arm_t"] * p["st"], x_bottom


def _center_ring(p: dict, x_mid: float) -> cq.Workplane:
    return (cq.Workplane("YZ", origin=(x_mid, 0, 0))
            .circle(p["ring_od"] / 2.0)
            .circle(p["ring_hole"] / 2.0)
            .extrude(p["arm_t"] * p["st"] / 2.0, both=True))


def _root_blend(p: dict, w0: float):
    """臂侧边与圆环外圆相切的过渡圆弧（返回切点与弧中点）。"""
    r_ring = p["ring_od"] / 2.0
    R = p["blend_r"]
    y_line = math.sqrt(max(1e-9, (r_ring + R) ** 2 - (w0 + R) ** 2))
    cy, cz = y_line, w0 + R
    k = r_ring / (r_ring + R)
    ty, tz = k * y_line, k * (w0 + R)
    u1 = ((ty - cy) / R, (tz - cz) / R)
    u2 = (0.0, -1.0)
    bx, bz = u1[0] + u2[0], u1[1] + u2[1]
    n = math.hypot(bx, bz)
    bx, bz = bx / n, bz / n
    return y_line, (ty, tz), (cy + R * bx, cz + R * bz)


def _arm(p: dict, x_mid: float, angle: float) -> cq.Workplane:
    """一条**等截面 + 端部半圆收头**的机臂（无圆座），根部与圆环相切过渡。"""
    w = p["arm_w"] / 2.0
    rm = p["rm"]
    y_line, (ty, tz), (my, mz) = _root_blend(p, w)

    return (cq.Workplane("YZ", origin=(x_mid, 0, 0))
            .moveTo(ty, tz)
            .threePointArc((my, mz), (y_line, w))            # 根部的相切过渡圆弧
            .lineTo(rm, w)                                   # 直边
            .threePointArc((rm + w, 0.0), (rm, -w))          # 端部半圆收头
            .lineTo(y_line, -w)
            .threePointArc((my, -mz), (ty, -tz))             # 另一侧过渡圆弧
            .close()
            .extrude(p["arm_t"] * p["st"] / 2.0, both=True)
            .rotate((0, 0, 0), (1, 0, 0), angle))


def _holes(p: dict, x_mid: float) -> cq.Workplane:
    """单臂的减重孔 + 端部 4 个电机螺栓孔。"""
    t = p["arm_t"] * p["st"] + 2.0
    rm = p["rm"]
    w = p["arm_w"] / 2.0

    cutters = None

    # 减重孔：沿臂长按比例布点（轴距变化时位置自动跟着走）
    n = int(p["lighten_holes"])
    l_arm = rm - p["ring_od"] / 2.0
    r_a = p["ring_od"] / 2.0 + 0.18 * l_arm
    r_b = rm - 0.30 * l_arm - w
    if r_b <= r_a + p["lighten_d"]:
        n = 1 if r_b > r_a else 0
    else:                                   # 孔间距不足就自动减少孔数，避免互相吃掉
        n = min(n, int((r_b - r_a) / (1.8 * p["lighten_d"])) + 1)
    for i in range(max(0, n)):
        r = r_a + (r_b - r_a) * i / max(1, n - 1) if n > 1 else 0.5 * (r_a + r_b)
        c = (cq.Workplane("YZ", origin=(x_mid, 0, 0))
             .moveTo(r, 0).circle(p["lighten_d"] / 2.0).extrude(t / 2.0, both=True))
        cutters = c if cutters is None else cutters.union(c)

    # 端部 4 个螺栓孔（分布在以机臂末端圆心为中心的圆上）
    bcd = p["bolt_bcd"] / 2.0
    for ang in (45.0, 135.0, 225.0, 315.0):
        y = rm + bcd * math.cos(math.radians(ang))
        z = bcd * math.sin(math.radians(ang))
        c = (cq.Workplane("YZ", origin=(x_mid, y, z))
             .moveTo(0, 0).circle(p["bolt_d"] / 2.0).extrude(t / 2.0, both=True))
        cutters = cutters.union(c)

    parts = [cutters.rotate((0, 0, 0), (1, 0, 0), a) for a in _ARM_ANGLES]
    out = parts[0]
    for q in parts[1:]:
        out = out.union(q)
    return out


def build_frame(p: dict) -> cq.Workplane:
    """机架 = 中心圆环 + 4 条 X 型等截面圆头机臂（带孔）。"""
    x_top, x_bottom = frame_x(p)
    x_mid = (x_top + x_bottom) / 2.0
    parts = [_center_ring(p, x_mid)] + [_arm(p, x_mid, a) for a in _ARM_ANGLES]
    frame = parts[0]
    for q in parts[1:]:
        frame = frame.union(q)
    return frame.cut(_holes(p, x_mid)).clean()


def _pod(p: dict, x_base: float) -> cq.Workplane:
    """尖子弹头：短圆柱 + 长椭圆头，底面在 x_base、朝 -X（上）。"""
    r = p["pod_d"] / 2.0
    h = p["pod_h"]
    h_cyl = h * (1.0 - p["pod_nose"])
    h_nose = h - h_cyl
    nose = [(-h_cyl - h_nose * u, r * math.sqrt(max(0.0, 1.0 - u * u)))
            for u in (0.2, 0.4, 0.6, 0.75, 0.88, 0.96, 1.0)]
    prof = (cq.Workplane("XY")
            .moveTo(0.0, 0.0).lineTo(0.0, r).lineTo(-h_cyl, r)
            .spline(nose, includeCurrent=True).close())
    return (prof.revolve(360.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
            .translate((x_base, p["rm"], 0.0)))


def build_pods(p: dict) -> cq.Workplane:
    """4 个尖子弹头（立在机臂末端圆头上）。"""
    x_top, _ = frame_x(p)
    one = _pod(p, x_top + _OVL)
    parts = [one.rotate((0, 0, 0), (1, 0, 0), a) for a in _ARM_ANGLES]
    out = parts[0]
    for q in parts[1:]:
        out = out.union(q)
    return out.clean()


def build(p: dict = None):
    """建整套机架：返回 (frame, pods, frame+pods)。"""
    p = p or make_params()
    frame = build_frame(p)
    pods = build_pods(p)
    return frame, pods, frame.union(pods).clean()


def summary(p: dict, frame=None, pods=None) -> dict:
    """返回 JSON 友好的摘要（体积/质量/包围盒），供上层脚本或大模型读取。"""
    if frame is None or pods is None:
        frame, pods, _ = build(p)
    bb = frame.val().BoundingBox()
    rho = 1.24e-6
    return {
        "params": {k: p[k] for k in ("wheelbase", "arm_w", "arm_t", "ring_od", "pod_d", "pod_h")},
        "volume_mm3": round(frame.val().Volume(), 1),
        "mass_g": round(frame.val().Volume() * rho * 1000, 2),
        "bbox_mm": [round(bb.xlen, 1), round(bb.ylen, 1), round(bb.zlen, 1)],
        "solids": len(frame.val().Solids()),
        "valid": bool(frame.val().isValid()),
    }


def show_in_viewer(frame=None, pods=None, what: str = "frame") -> bool:
    """在 VS Code 的 OCP CAD Viewer 里显示；没装 / 窗口没开就跳过，不影响建模。

    what: "frame" 只看机架 / "pods" 只看子弹头 / "all" 一起看 / "none" 不显示
    """
    if what == "none":
        return False
    try:
        from ocp_vscode import show, set_defaults, Camera
    except ImportError:
        print("[viewer] 未安装 ocp_vscode，跳过可视化。安装：pip install ocp-vscode")
        return False
    try:
        set_defaults(reset_camera=Camera.RESET)
        if what == "pods":
            show(pods, names=["子弹头"], colors=["#5aa469"], alphas=[1.0])
        elif what == "all":
            show(frame, pods, names=["机架", "子弹头"],
                 colors=["#c9a227", "#5aa469"], alphas=[1.0, 1.0])
        else:
            show(frame, names=["机架"], colors=["#c9a227"], alphas=[1.0])
        print(f"[viewer] 已在 OCP CAD Viewer 中显示：{what}")
        return True
    except Exception as exc:
        print(f"[viewer] 显示失败（VS Code 里的 OCP 窗口开了吗？）：{exc}")
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="机架（中心圆环 + X 型等截面圆头四臂 + 子弹头）")
    ap.add_argument("--wheelbase", type=float, default=None, help="轴距 mm（60~300）")
    ap.add_argument("--arm-w", type=float, default=None, help="机臂宽度 mm（4~16）")
    ap.add_argument("--arm-t", type=float, default=None, help="机臂厚度 mm（2~8）")
    ap.add_argument("--params", default="", help="JSON 字符串，例如 '{\"wheelbase\":120,...}'")
    ap.add_argument("--out", default="", help="导出 STEP 前缀，例如 out/airframe")
    ap.add_argument("--show", default="frame", choices=["frame", "pods", "all", "none"],
                    help="在 OCP CAD Viewer 里显示哪部分（默认 frame = 只看机架）")
    args = ap.parse_args(argv)

    kw = {k: v for k, v in (("wheelbase", args.wheelbase), ("arm_w", args.arm_w),
                             ("arm_t", args.arm_t)) if v is not None}
    p = params_from_json(args.params) if args.params else make_params(**kw)

    frame, pods, both = build(p)
    info = summary(p, frame, pods)
    if args.out:
        cq.exporters.export(frame, f"{args.out}_frame.step")
        cq.exporters.export(pods, f"{args.out}_pods.step")
        info["files"] = [f"{args.out}_frame.step", f"{args.out}_pods.step"]
    print(json.dumps(info, ensure_ascii=False, indent=2))

    show_in_viewer(frame, pods, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
