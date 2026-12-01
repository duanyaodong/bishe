# -*- coding: utf-8 -*-
"""
shell_geo.py —— 生成「壳中面」几何（供 SHELL181 有限元使用）
================================================================================
为什么单独做中面：
  · 实体模型（build_body / build_frame）壁厚 2 mm，四面体网格在批量仿真里
    节点数爆炸（实测 370 万节点 / 265 万单元），80 例不可行。
  · 壳单元只需要中面：机身 = 外表面法向偏置 t/2 的回转面；
    机架 = 板厚中分面（x = x_mid 的平面十字）。

关键几何约定（必须与实体模型一致，否则质量/刚度对不上）：
  · 机身回转面半径  r_mid(x) = r(x) - (t/2)/sqrt(1+k²)
  · 机架中面在 x = x_mid = (x_top + x_bottom)/2 的 YZ 平面内
  · 机架中心盘半径取 **机身筒中面半径 R - t/2**（而非外径 R），
    这样盘边缘与筒中面正好相交，CAD 布尔后共享交线 → 进 MAPDL 后网格自动连通，
    不需要 CEINTF / 接触对。几何上比实体模型少 1 mm，误差可忽略。

输出：
  out/shell/body_mid.step    机身中面（回转面）
  out/shell/frame_mid.step   机架中面（平面十字）
  out/shell/aircraft_mid.step 两者布尔合并后的整体中面（推荐用这个）
"""

import math
import sys
from pathlib import Path

import cadquery as cq
from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import frame_p as fp
import myring_body_p as mb

OUT = Path(__file__).resolve().parents[1] / "out" / "shell"

# 机架中面在 x 方向的偏移量（薄壳无厚度，放在板中分面）
# 机身与机架布尔合并时的容差
TOL = 1e-3


def _revolve_open_wire(wp: cq.Workplane, axis=((0, 0, 0), (1, 0, 0))) -> cq.Shape:
    """把**开放**母线绕轴回转成面（CQ 的 revolve 只支持闭合轮廓，故直接调 OCC）。"""
    w = cq.Wire.assembleEdges(wp.val().Edges())
    ax = gp_Ax1(gp_Pnt(*axis[0]), gp_Dir(*axis[1]))
    shp = BRepPrimAPI_MakeRevol(w.wrapped, ax, 2.0 * math.pi).Shape()
    return cq.Shape.cast(shp)


# ---------------------------------------------------------------- 机身中面
def body_mid_face(p: dict, npts: int = 200) -> cq.Workplane:
    """机身等壁厚壳的中面：外表面法向偏置 t/2 的回转面。"""
    L, t = p["L"], p["t"]
    pts = []
    for i in range(npts + 1):
        x = L * i / npts
        r = mb.radius(p, x)
        k = mb._slope(p, x)
        s = math.hypot(1.0, k) if math.isfinite(k) else 1.0
        rm = r - (t / 2.0) / s
        pts.append((x, max(rm, 0.0)))
    # 两端半径归零，保证回转面闭合到尖点
    pts[0] = (0.0, 0.0)
    pts[-1] = (L, 0.0)

    wp = cq.Workplane("XY").moveTo(*pts[0])
    wp = wp.spline(pts[1:], includeCurrent=True)
    return _revolve_open_wire(wp)


# ---------------------------------------------------------------- 机架中面
def _face_from_wire(wire) -> cq.Face:
    return cq.Face.makeFromWires(wire)


def _disc_face(r: float, x_mid: float):
    """YZ 平面上的圆面。"""
    wire = cq.Workplane("YZ", origin=(x_mid, 0, 0)).circle(r).val()
    return _face_from_wire(wire)


def _arm_face(p: dict, x_mid: float, r_ring: float, angle: float):
    """单条机臂（含根部圆弧过渡）的平面轮廓。"""
    w, rm = p["arm_w"] / 2.0, p["rm"]
    blend = p["blend_r"]
    y_line = math.sqrt(max(1e-9, (r_ring + blend) ** 2 - (w + blend) ** 2))
    cy, cz = y_line, w + blend
    k = r_ring / (r_ring + blend)
    ty, tz = k * y_line, k * (w + blend)
    u1 = ((ty - cy) / blend, (tz - cz) / blend)
    u2 = (0.0, -1.0)
    bx, bz = u1[0] + u2[0], u1[1] + u2[1]
    n = math.hypot(bx, bz)
    my, mz = cy + blend * bx / n, cz + blend * bz / n

    wp = (cq.Workplane("YZ", origin=(x_mid, 0, 0))
          .moveTo(ty, tz)
          .threePointArc((my, mz), (y_line, w))
          .lineTo(rm, w).lineTo(rm, -w).lineTo(y_line, -w)
          .threePointArc((my, -mz), (ty, -tz))
          .close())
    face = _face_from_wire(wp.val())
    return face.rotate((0, 0, 0), (1, 0, 0), angle)


def frame_mid_face(p: dict, x_mid: float) -> cq.Shape:
    """机架中面：中心盘 + 四臂 + 四个 φ28 电机座（全部共面，布尔合并）。"""
    r_ring = p["d"] / 2.0 - p["t"] / 2.0      # 与机身筒中面半径对齐
    faces = [_disc_face(r_ring, x_mid)]
    for ang in (45.0, 135.0, 225.0, 315.0):
        faces.append(_arm_face(p, x_mid, r_ring, ang))
        # 电机座（φ28 圆盘，圆心在 rm 处）
        pad = cq.Workplane("YZ", origin=(x_mid, 0, 0)).moveTo(p["rm"], 0).circle(
            p["pad_d"] / 2.0)
        f = _face_from_wire(pad.val()).rotate((0, 0, 0), (1, 0, 0), ang)
        faces.append(f)
    out = faces[0]
    for f in faces[1:]:
        try:
            out = out.fuse(f)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] fuse failed: {e}")
    return out


# ---------------------------------------------------------------- 主流程
def build(L=500.0, d=100.0, wheelbase=230.0,
          a_ratio=0.225, c_ratio=0.175, n=2.0,
          arm_w=21.0, arm_t=12.0, out_dir: Path = OUT):
    bp = mb.make_params(L=L, d=d, a_ratio=a_ratio, c_ratio=c_ratio, n=n)
    fp_ = fp.make_frame_params(bp, wheelbase=wheelbase, arm_w=arm_w, arm_t=arm_t)
    x_mid = 0.5 * (fp_["x_top"] + fp_["x_bottom"])

    out_dir.mkdir(parents=True, exist_ok=True)

    body = body_mid_face(bp)
    frame = frame_mid_face(fp_, x_mid)

    # 分别导出（便于分步调试）
    for name, shp in (("body_mid", body), ("frame_mid", frame)):
        path = out_dir / f"{name}.step"
        cq.exporters.export(shp, str(path))
        print(f"[out] {path}")

    # 合并：机身筒面 + 机架平面，布尔后共享交线
    comp = body.fuse(frame)
    path = out_dir / "aircraft_mid.step"
    cq.exporters.export(comp, str(path))
    print(f"[out] {path}")

    return dict(
        body=bp, frame=fp_, x_mid=x_mid,
        body_faces=len(body.Faces()),
        frame_faces=len(frame.Faces()),
        comp_faces=len(comp.Faces()),
        comp_area=round(comp.Area(), 1),
        body_area=round(body.Area(), 1),
        frame_area=round(frame.Area(), 1),
        valid=bool(comp.isValid()),
    )


if __name__ == "__main__":
    res = build()
    for k, v in res.items():
        if k in ("body", "frame"):
            continue
        print(f"  {k:12s} = {v}")
