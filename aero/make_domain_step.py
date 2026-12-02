# -*- coding: utf-8 -*-
"""生成 2D 轴对称 CFD 流体域（平面 STEP）：机身轮廓挖孔 + 远场矩形。"""
import argparse
import math
import cadquery as cq


def radius(L, D, a_ratio, c_ratio, n, x):
    a, c, R = a_ratio * L, c_ratio * L, D / 2.0
    b = L - a - c
    x = min(max(x, 0.0), L)
    if x <= a:
        q = 1.0 - ((x - a) / a) ** 2
        return R * q ** (1.0 / n) if q > 0 else 0.0
    if x <= a + b:
        return R
    return max(0.0, R * (1.0 - (x - a - b) / c))


def make_domain(L, D, a_ratio, c_ratio, n, up=1.5, down=3.0, rout=10.0, npts=240):
    R = D / 2.0
    x0, x1 = -up * L, down * L
    y1 = rout * D
    # 单条闭合边界：远场矩形 + 机身母线（机身与轴线相接，无需布尔挖孔）
    pts = [(L * i / npts, radius(L, D, a_ratio, c_ratio, n, L * i / npts))
           for i in range(npts + 1)]
    wp = (cq.Workplane("XY").moveTo(x0, 0).lineTo(0, 0)
          .spline(pts[1:], includeCurrent=True)
          .lineTo(x1, 0).lineTo(x1, y1).lineTo(x0, y1).close())
    return cq.Face.makeFromWires(wp.val())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=float, required=True)
    ap.add_argument("--D", type=float, required=True)
    ap.add_argument("--a-ratio", type=float, required=True)
    ap.add_argument("--c-ratio", type=float, required=True)
    ap.add_argument("--n", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dom = make_domain(args.L, args.D, args.a_ratio, args.c_ratio, args.n)
    cq.exporters.export(dom, args.out)
    shp = dom.val() if hasattr(dom, "val") else dom
    bb = shp.BoundingBox()
    print(f"[domain] {args.out} | faces={len(shp.Faces())} "
          f"| bbox=({bb.xlen:.1f} x {bb.ylen:.1f}) mm | area={shp.Area():.0f} mm2")


if __name__ == "__main__":
    main()
