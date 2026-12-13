# -*- coding: utf-8 -*-
"""
frame_p.py —— 参数化机架（中心圆盘 + 四机臂 + 端部电机座）
================================================================================
由机身参数（L, d）和**轴距**驱动，规则取自《利用大语言模型参数化建模的设定》：

  · 中心圆盘：直径 = 机身最大直径 d —— 装配时它**顶替**机身那一段筒壁
    （机身先挖口），不是强行嵌入。
  · 装配位置：等直段/艉段交接面（x=a+b）往艏方向 0.2·b。
  · 机臂宽度 w / 机臂厚度 t_arm：**上下限只来自采样阶段知识库**
    （doe.BOUNDS：arm_w ∈ [15,27]、arm_t ∈ [3,18]），本文件不再自带区间或派生规则。
  · 端部圆形结构（电机座）：φ28（按 2207 电机 + 安全余量）

【2026-11-21 变更】
  1) 删去子弹头（_pod / build_pods）：装配只保留机架板，
     电机安装面仍由机臂端部的 φ28 电机座平面承担。相关函数保留但不再被调用。
  2) 机臂改为实心：周向减重孔不再开（ENABLE_LIGHTEN_HOLES = False）。
  3) 电机座 4 个 M3 螺栓孔也删去（ENABLE_MOTOR_BOLT_HOLES = False），
     端部成为完整的 φ28 实心安装面，供有限元施加约束/载荷。
  4) 新增四个电机的简化模型：圆柱 Φ27.7 × 19.5 mm，装在各电机座 −X 侧，
     单只按 35.9 g 折算等效密度（MOTOR_RHO），作为独立部件参与装配。
"""

import math

import cadquery as cq

_ARM_ANGLES = (45.0, 135.0, 225.0, 315.0)   # X 型
# 电机端面与机架板的过盈量。原为 0.5（布尔 fuse 时避免两面共面失效）；
# 2026-11-22 起装配改为 7 个独立子模型、不 fuse，故置 0 → 严格面接触。
_OVL = 0.0

# 【2026-11-21】孔位开关：按需求把机架板做成完整实体。
#   ENABLE_LIGHTEN_HOLES    —— 臂上沿臂长的周向减重孔
#   ENABLE_MOTOR_BOLT_HOLES —— 电机座 4 个 M3 螺栓通孔（静力仿真无益，且引入网格奇点）
ENABLE_LIGHTEN_HOLES = False
ENABLE_MOTOR_BOLT_HOLES = False

# ---------------- 电机（2207 无刷 / 2050KV / 6S）简化建模 ----------------
MOTOR_D = 27.7          # mm，外径
MOTOR_H = 19.5          # mm，轴向高度
MOTOR_MASS_G = 35.9     # g，实称质量（单个）
# 按"体积 = 圆柱"反算等效密度，保证质量与实称一致
MOTOR_RHO = MOTOR_MASS_G / (math.pi * (MOTOR_D / 2.0) ** 2 * MOTOR_H)   # g/mm^3

# 设计变量上下限**不在本文件维护**：唯一来源是采样阶段知识库 doe.BOUNDS
# （= 宽边界，arm_t ∈ [3,18]、arm_w ∈ [15,27]；arm_t 上限 2026-12-13 由 15 修正）。
# 建模层只做「值是否落在采样边界内」的校验，不再按 0.03·L 派生默认臂厚。
def bound(name: str):
    """设计变量上下限：唯一来源是采样阶段的 doe.BOUNDS。"""
    import doe                      # 延迟导入，避免模块级循环依赖
    return doe.ACTIVE_BOUND[name]


# 结构常数（不是设计变量、也不参与采样）：电机座、螺栓孔、过渡圆弧等
FIXED = {
    "pad_d": 28.0,          # 端部电机座直径（2207 电机 + 余量）
    "bolt_bcd": 22.63,      # 16x16 电机安装孔所在圆的直径
    "bolt_d": 3.2,          # M3 螺栓孔
    "blend_r_k": 0.08,      # 臂根过渡圆弧半径 / d
    "gap_b_ratio": 0.2,     # 机架距交接面的距离 = 0.2·b
    "lighten_holes": 2,     # 每条臂减重孔个数
    "lighten_d_k": 0.35,    # 减重孔直径 / arm_w
    "pod_h_k": 1.5,         # 子弹头高 / 底面直径
    "pod_nose": 0.62,       # 椭圆头占比
}


def make_frame_params(body: dict, wheelbase: float, arm_w: float, arm_t: float,
                      **overrides) -> dict:
    """机身参数 + 轴距 + 臂宽/臂厚 → 机架完整参数字典。

    arm_w / arm_t / wheelbase 必须显式给出：建模层不补默认值，也不做
    「arm_t = 0.03·L」这类派生——未指定的参数应由采样阶段在上下限内补齐。
    """
    d = body["d"]
    t = body["t"]
    for k, v in (("wheelbase", wheelbase), ("arm_w", arm_w), ("arm_t", arm_t)):
        if v is None:
            raise ValueError(f"{k} 必须显式给出（建模阶段不补默认值）")
    for k, v in (("arm_w", arm_w), ("arm_t", arm_t)):
        lo, hi = bound(k)
        if not lo <= float(v) <= hi:
            raise ValueError(f"{k}={v} 超出采样知识库边界 [{lo}, {hi}]")

    p = dict(
        wheelbase=float(wheelbase),
        rm=float(wheelbase) / 2.0,
        arm_w=float(arm_w),
        arm_t=float(arm_t),
        pad_d=FIXED["pad_d"],
        bolt_bcd=FIXED["bolt_bcd"],
        bolt_d=FIXED["bolt_d"],
        blend_r=FIXED["blend_r_k"] * d,
        lighten_holes=FIXED["lighten_holes"],
        lighten_d=FIXED["lighten_d_k"] * arm_w,
        pod_d=FIXED["pad_d"],
        pod_h=FIXED["pod_h_k"] * FIXED["pad_d"],
        pod_nose=FIXED["pod_nose"],
        ring_od=d,
        ring_hole=0.0,          # 实心圆盘，没有中心孔
        d=d,
        t=t,
    )
    # 机架板位置：交接面 (a+b) 往艏 0.2b
    x_junc = body["a"] + body["b"]
    p["x_bottom"] = x_junc - FIXED["gap_b_ratio"] * body["b"]
    p["x_top"] = p["x_bottom"] - p["arm_t"]
    p.update({k: v for k, v in overrides.items() if v is not None})
    return p


def _disc(p: dict, x_mid: float) -> cq.Workplane:
    """机架中心的实心圆盘（直径 = 机身最大直径），装配时顶替那段筒壁。"""
    return (cq.Workplane("YZ", origin=(x_mid, 0, 0))
            .circle(p["ring_od"] / 2.0)
            .extrude(p["arm_t"] / 2.0, both=True))


def _root_blend(p: dict, w0: float):
    r_ring, R = p["ring_od"] / 2.0, p["blend_r"]
    y_line = math.sqrt(max(1e-9, (r_ring + R) ** 2 - (w0 + R) ** 2))
    cy, cz = y_line, w0 + R
    k = r_ring / (r_ring + R)
    ty, tz = k * y_line, k * (w0 + R)
    u1 = ((ty - cy) / R, (tz - cz) / R)
    u2 = (0.0, -1.0)
    bx, bz = u1[0] + u2[0], u1[1] + u2[1]
    n = math.hypot(bx, bz)
    return y_line, (ty, tz), (cy + R * bx / n, cz + R * bz / n)


def _arm(p: dict, x_mid: float, angle: float) -> cq.Workplane:
    """等截面机臂（根部相切过渡）+ 端部 φ28 电机座。"""
    w, rm = p["arm_w"] / 2.0, p["rm"]
    y_line, (ty, tz), (my, mz) = _root_blend(p, w)
    arm = (cq.Workplane("YZ", origin=(x_mid, 0, 0))
           .moveTo(ty, tz)
           .threePointArc((my, mz), (y_line, w))
           .lineTo(rm, w).lineTo(rm, -w).lineTo(y_line, -w)
           .threePointArc((my, -mz), (ty, -tz))
           .close()
           .extrude(p["arm_t"] / 2.0, both=True))
    pad = (cq.Workplane("YZ", origin=(x_mid, 0, 0))
           .moveTo(rm, 0).circle(p["pad_d"] / 2.0)
           .extrude(p["arm_t"] / 2.0, both=True))
    return arm.union(pad).rotate((0, 0, 0), (1, 0, 0), angle)


def _holes(p: dict, x_mid: float) -> cq.Workplane:
    """返回需要从机架板上挖掉的孔（布尔用）。两个开关都关掉时返回 None。"""
    t = p["arm_t"] + 2.0
    rm, w = p["rm"], p["arm_w"] / 2.0
    cutters = None

    # ---------------- 周向减重孔：已停用（2026-11-21） ----------------
    # 按需求把机臂改为实心，不再开沿臂长分布的减重孔。
    # 需要恢复时把 ENABLE_LIGHTEN_HOLES 置为 True 即可，参数 lighten_holes /
    # lighten_d 仍在 make_frame_params 里保留了。
    if ENABLE_LIGHTEN_HOLES:
        n = int(p["lighten_holes"])
        l_arm = rm - p["ring_od"] / 2.0
        r_a = p["ring_od"] / 2.0 + 0.12 * l_arm          # 靠中心盘一侧的边界
        r_b = rm - p["pad_d"] / 2.0 - 0.12 * l_arm      # 靠电机座一侧的边界
        if r_b <= r_a + p["lighten_d"]:
            n = 1 if r_b > r_a else 0
        else:
            n = min(n, int((r_b - r_a) / (1.8 * p["lighten_d"])) + 1)
        for i in range(max(0, n)):
            # 在 [r_a, r_b] 上**等间距**分布：n 个孔把这段分成 n+1 份
            r = r_a + (r_b - r_a) * (i + 1) / (n + 1)
            c = (cq.Workplane("YZ", origin=(x_mid, 0, 0))
                 .moveTo(r, 0).circle(p["lighten_d"] / 2.0).extrude(t / 2.0, both=True))
            cutters = c if cutters is None else cutters.union(c)

    # ---------------- 电机座 4 个螺栓孔：已停用（2026-11-21） ----------------
    # 按需求删去，端部改为完整的 φ28 实心安装面（静力仿真里这 4 个 φ3.2 通孔
    # 只会引入网格奇点，对结果无帮助）。恢复时把 ENABLE_MOTOR_BOLT_HOLES 置 True。
    if ENABLE_MOTOR_BOLT_HOLES:
        bcd = p["bolt_bcd"] / 2.0
        for ang in (45.0, 135.0, 225.0, 315.0):
            y = rm + bcd * math.cos(math.radians(ang))
            z = bcd * math.sin(math.radians(ang))
            c = (cq.Workplane("YZ", origin=(x_mid, y, z))
                 .moveTo(0, 0).circle(p["bolt_d"] / 2.0).extrude(t / 2.0, both=True))
            cutters = c if cutters is None else cutters.union(c)

    if cutters is None:                 # 两个开关都关：机架板上没有任何孔
        return None

    parts = [cutters.rotate((0, 0, 0), (1, 0, 0), a) for a in _ARM_ANGLES]
    out = parts[0]
    for q in parts[1:]:
        out = out.union(q)
    return out


def build_frame(p: dict) -> cq.Workplane:
    x_mid = 0.5 * (p["x_top"] + p["x_bottom"])
    parts = [_disc(p, x_mid)] + [_arm(p, x_mid, a) for a in _ARM_ANGLES]
    frame = parts[0]
    for q in parts[1:]:
        frame = frame.union(q)
    holes = _holes(p, x_mid)
    if holes is not None:
        frame = frame.cut(holes)
    return frame.clean()


def _motor(p: dict, x_base: float, angle: float) -> cq.Workplane:
    """单个电机：简化圆柱 Φ27.7 × 19.5（2207 / 2050KV / 35.9 g）。

    轴线沿 X，装在电机座的 −X 侧（即原来的子弹头所在的那一面），
    端面与机架板**贴合**（_OVL = 0，严格面接触）。
    """
    r = MOTOR_D / 2.0
    return (cq.Workplane("YZ", origin=(x_base + _OVL, p["rm"], 0.0))
            .circle(r)
            .extrude(-MOTOR_H)          # 总长严格等于 19.5，其中 _OVL 埋在机架板里
            .rotate((0, 0, 0), (1, 0, 0), angle))


def build_motors(p: dict) -> cq.Workplane:
    """四个电机（简化圆柱）。独立成体，便于按金属密度单独核算质量。"""
    parts = [_motor(p, p["x_top"], a) for a in _ARM_ANGLES]
    out = parts[0]
    for q in parts[1:]:
        out = out.union(q)
    return out.clean()


def _pod(p: dict, x_base: float) -> cq.Workplane:
    """【已停用 2026-11-21】子弹头单体：圆柱段 + 椭圆头。保留备查，不再参与装配。"""
    r, h = p["pod_d"] / 2.0, p["pod_h"]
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
    """【已停用 2026-11-21】四个子弹头。保留备查，不再参与装配。"""
    one = _pod(p, p["x_top"] + _OVL)
    parts = [one.rotate((0, 0, 0), (1, 0, 0), a) for a in _ARM_ANGLES]
    out = parts[0]
    for q in parts[1:]:
        out = out.union(q)
    return out.clean()


def build(p: dict) -> cq.Workplane:
    """机架总成：只含机架板（中心盘 + 四臂 + φ28 电机座）。
    子弹头（_pod / build_pods）自 2026-11-21 起不再参与装配，函数保留备查。"""
    return build_frame(p).clean()


def summary(p: dict, frame=None) -> dict:
    frame = frame or build_frame(p)
    bb = frame.val().BoundingBox()
    return {
        "wheelbase": p["wheelbase"], "arm_w": p["arm_w"], "arm_t": round(p["arm_t"], 2),
        "ring_od": round(p["ring_od"], 2), "solid_disc": True,
        "pad_d": p["pad_d"], "pod_d": p["pod_d"], "pod_h": p["pod_h"],
        "x_top": round(p["x_top"], 2), "x_bottom": round(p["x_bottom"], 2),
        "volume_mm3": round(frame.val().Volume(), 1),
        "mass_g": round(frame.val().Volume() * 1.24e-6 * 1000, 2),
        "bbox_mm": [round(bb.xlen, 2), round(bb.ylen, 2), round(bb.zlen, 2)],
        "solids": len(frame.val().Solids()),
        "valid": bool(frame.val().isValid()),
    }


if __name__ == "__main__":
    import json

    import myring_body_p as mb

    # 自测只能用显式值（建模层不再补默认值）
    bp = mb.make_params(L=300.0, d=60.0, a_ratio=0.225, c_ratio=0.175, n=2.0)
    fp = make_frame_params(bp, wheelbase=250.0, arm_w=20.0, arm_t=12.0)
    print(json.dumps(summary(fp, build_frame(fp)), ensure_ascii=False, indent=2))
