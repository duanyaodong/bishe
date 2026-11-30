# -*- coding: utf-8 -*-
"""
myring_hull.py  --  基于 Myring 方程的穿越机机身回转体参数化建模（CadQuery 2.x）
================================================================================

单位：长度 mm、角度 °、质量 kg（报告时同时给 g）。

1. 外形母线（x 为自艏尖起沿轴线的坐标，y 为回转半径）
------------------------------------------------------------
   艏部   0 <= x <= a          y = d/2 * [1 - ((x-a)/a)^2]^(1/n)          (1)
   平行段 a <= x <= a+b        y = d/2                                     (2)
   艉部   a+b <= x <= L        y = d/2 - (3d/(2c^2) - tanθ/c)(x-a-b)^2
                                     + (  d/c^3   - tanθ/c^2)(x-a-b)^3    (3)

   其中 L = a + b + c、θ = 艉半角。三条曲线的性质（可在 check() 报告里核对）：
     * x=a 与 x=a+b 处 y 连续且 dy/dx = 0，即三段 C1 光滑相接，无折角；
     * 艉尖 x=L 处 y=0、dy/dx = -tanθ，即艉部半角严格等于 θ；
     * 艏尖 x=0 处 y=0；n>1 时母线在艏尖切线垂直于轴线（钝头），n=1 时为尖锥。

   注：原始 docx 公式(1) 写作 ((x-1)/a)^2，其中 "1" 应为 "a"（否则 x=0 处 y≠0，
   艏部无法收敛到尖点）。这里按 Myring 标准形式 ((x-a)/a) 实现，
   它与 (x/a - 1) 完全等价。

2. 2 mm 等壁厚壳体
------------------------------------------------------------
   内腔 = 外形向内的法向等距偏置（等价于把实体按半径 t=2mm 的球做形态学腐蚀）。
   母线上一点 (x, r)、斜率 r'，单位外法向 n = (-r', 1)/sqrt(1+r'^2)，偏置点

       P_in = (x + t*r'/sqrt(1+r'^2) ,  r - t/sqrt(1+r'^2))

   该偏置在艏尖、艉尖附近会自相交（端部局部曲率半径小于 t），程序自动截取
   y>=0 的有效段，让内腔在轴线上闭合为尖点 —— 这正是"等壁厚 t"的严格解：
   中段壁厚恒为 2mm，艏/艉尖附近是 >= 2mm 的实心过渡（真实结构件同样如此，
   尖部做不出 2mm 均匀薄壁，一般就是补实）。

   壳体 = 外形实体 − 内腔实体（两个回转体布尔差，稳定、适合批量调用）。

3. 坐标约定
------------------------------------------------------------
   回转轴 = 全局 X 轴；艏尖在原点 x=0，艉尖在 x=L；Y/Z 为径向。
   若希望艏部朝 +X（飞行方向），对结果做

       hull.rotate((0, 0, 0), (0, 1, 0), 180)

   即可（绕 Y 轴转 180°，机身沿 -X 伸展、艏尖仍在原点）。

4. 典型用法
------------------------------------------------------------
    >>> import myring_hull as mh
    >>> p = mh.MyringParams()                 # 毕设第一步的初始参数
    >>> shell = mh.hull_shell(p)              # 2mm 壳体（cq.Workplane）
    >>> mh.report(p)                          # 体积/质量/壁厚自检
    >>> mh.export(shell, "out/myring")        # 导出 step + stl

   批量化（LHS 采样 → 批量建模 → 批量有限元）：
    >>> for k, row in enumerate(samples):     # row 形如 dict(a=.., c=.., n=.., theta_deg=..)
    ...     p = mh.MyringParams(**row)
    ...     mh.export(mh.hull_shell(p), f"out/case_{k:04d}")
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import asdict, dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

# Windows 控制台默认 GBK，个别上标符号会让 print 抛 UnicodeEncodeError，这里兜底
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

import cadquery as cq

__all__ = [
    "MyringParams",
    "DESIGN_BOUNDS",
    "radius",
    "radius_and_slope",
    "outer_profile",
    "inner_profile",
    "outer_solid",
    "cavity_solid",
    "hull_shell",
    "check",
    "report",
    "export",
]

# 设计变量上下限（取自 docx 表二；原表"上限/下限"两列写反了，此处按 (下限, 上限) 归一）
DESIGN_BOUNDS: Dict[str, Tuple[float, float]] = {
    "a": (10.0, 20.0),          # 艏部长度 mm
    "c": (10.0, 20.0),          # 艉部长度 mm
    "n": (1.5, 2.5),            # 艏部饱和度（n 越大艏部越钝）
    "theta_deg": (15.0, 35.0),  # 艉半角 °
}

_TINY = 1e-12


# --------------------------------------------------------------------------- #
# 参数
# --------------------------------------------------------------------------- #
@dataclass
class MyringParams:
    """Myring 回转体机身参数。"""

    a: float = 15.0          # 艏部长度 mm
    b: float = 30.0          # 平行段长度 mm
    c: float = 15.0          # 艉部长度 mm
    d: float = 12.0          # 主体直径 mm
    n: float = 1.6           # 艏部饱和度参数
    theta_deg: float = 24.0  # 艉半角 °
    t: float = 2.0           # 壳体壁厚 mm
    rho: float = 1.24e-6     # 材料密度 kg/mm^3（默认 PLA 1.24 g/cm^3，仅用于报质量）
    n_pts: int = 200         # 每段母线采样点数（越大越光顺）

    def __post_init__(self) -> None:
        for k in ("a", "b", "c", "d", "t"):
            v = getattr(self, k)
            if not isinstance(v, (int, float)) or v <= 0:
                raise ValueError(f"参数 {k} 必须为正数，收到 {v!r}")
        if not 0.0 < self.theta_deg < 89.0:
            raise ValueError(f"艉半角 theta_deg 应在 (0, 89) 内，收到 {self.theta_deg}")
        if self.n <= 0.0:
            raise ValueError(f"艏部饱和度 n 必须 > 0，收到 {self.n}")
        if self.t >= self.d / 2.0:
            raise ValueError(
                f"壁厚 t={self.t} 必须小于主体半径 d/2={self.d / 2}（否则没有内腔）"
            )
        if self.rho <= 0:
            raise ValueError("rho 必须 > 0")
        if self.n_pts < 24:
            raise ValueError("n_pts 至少取 24")

    # -- 派生量 ---------------------------------------------------------
    @property
    def R(self) -> float:
        """主体半径 mm。"""
        return self.d / 2.0

    @property
    def L(self) -> float:
        """总长 mm。"""
        return self.a + self.b + self.c

    @property
    def theta(self) -> float:
        """艉半角 rad。"""
        return math.radians(self.theta_deg)

    @property
    def x1(self) -> float:
        """平行段起点 = a。"""
        return self.a

    @property
    def x2(self) -> float:
        """平行段终点 = a + b。"""
        return self.a + self.b

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    def copy(self, **kw) -> "MyringParams":
        return replace(self, **kw)


# --------------------------------------------------------------------------- #
# 母线：半径与斜率
# --------------------------------------------------------------------------- #
def _tail_coeffs(p: MyringParams) -> Tuple[float, float]:
    """艉部三次曲线的两个系数 A、B（见公式 (3)）。"""
    A = 3.0 * p.d / (2.0 * p.c ** 2) - math.tan(p.theta) / p.c
    B = p.d / p.c ** 3 - math.tan(p.theta) / p.c ** 2
    return A, B


def radius(p: MyringParams, x: float) -> float:
    """母线半径 y(x)，x ∈ [0, L]。"""
    x = min(max(x, 0.0), p.L)
    if x <= p.x1:
        u = (x - p.x1) / p.a
        q = 1.0 - u * u
        return p.R * q ** (1.0 / p.n) if q > 0.0 else 0.0
    if x <= p.x2:
        return p.R
    w = x - p.x2
    A, B = _tail_coeffs(p)
    return max(0.0, p.R - A * w * w + B * w ** 3)


def radius_and_slope(p: MyringParams, x: float) -> Tuple[float, float]:
    """返回 (y, dy/dx)，供法向偏置使用。艏尖处斜率取大数（切线垂直于轴线）。"""
    x = min(max(x, 0.0), p.L)
    if x <= p.x1:
        u = (x - p.x1) / p.a
        q = 1.0 - u * u
        if q <= 1e-14:                          # 艏尖极点
            return 0.0, 1e9
        e = 1.0 / p.n
        y = p.R * q ** e
        dy = p.R * e * q ** (e - 1.0) * (-2.0 * u / p.a)
        return y, dy
    if x <= p.x2:
        return p.R, 0.0
    w = x - p.x2
    A, B = _tail_coeffs(p)
    y = p.R - A * w * w + B * w ** 3
    dy = -2.0 * A * w + 3.0 * B * w * w
    return max(y, 0.0), dy


def _inner_point(p: MyringParams, x: float) -> Tuple[float, float]:
    """母线上 (x, y) 点沿内法向偏移 t 后的坐标。"""
    y, dy = radius_and_slope(p, x)
    s = math.hypot(1.0, dy)
    return x + p.t * dy / s, y - p.t / s


def _cos_spacing(x0: float, x1: float, n: int) -> List[float]:
    """[x0,x1] 上的余弦分布采样：两端加密，端点精确落在 x0 / x1。"""
    return [x0 + (x1 - x0) * (1.0 - math.cos(math.pi * i / n)) / 2.0 for i in range(n + 1)]


# --------------------------------------------------------------------------- #
# 母线采样
# --------------------------------------------------------------------------- #
def outer_profile(p: MyringParams) -> List[Tuple[float, float]]:
    """外形母线点列（自艏尖到艉尖，首尾点 y=0）。"""
    n = p.n_pts
    pts: List[Tuple[float, float]] = [(x, radius(p, x)) for x in _cos_spacing(0.0, p.x1, n)]
    n_mid = max(8, n // 4)
    for i in range(1, n_mid + 1):
        x = p.x1 + (p.x2 - p.x1) * i / n_mid
        pts.append((x, p.R))
    for w in _cos_spacing(0.0, p.c, n)[1:]:
        x = p.x2 + w
        pts.append((x, radius(p, x)))
    pts[-1] = (p.L, 0.0)                        # 消除浮点残差，确保艉尖闭合
    return pts


def _find_crossing(p: MyringParams, x_lo: float, x_hi: float, rising: bool,
                   last: bool = False, n_scan: int = 2000) -> float:
    """找内腔偏置曲线 y=0 的根（rising=True 找 -→+ 的根；last=True 取最后一个）。"""
    def hit(f: float) -> bool:
        return f >= 0.0 if rising else f <= 0.0

    xs = [x_lo + (x_hi - x_lo) * i / n_scan for i in range(n_scan + 1)]
    prev_x, prev_f = xs[0], _inner_point(p, xs[0])[1]
    found: Optional[float] = None
    for x in xs[1:]:
        f = _inner_point(p, x)[1]
        if hit(f) and not hit(prev_f):
            a_, b_, fa = prev_x, x, prev_f
            for _ in range(80):                 # 二分细化
                m = 0.5 * (a_ + b_)
                fm = _inner_point(p, m)[1]
                if hit(fm) == hit(fa):
                    a_, fa = m, fm
                else:
                    b_ = m
            found = 0.5 * (a_ + b_)
            if not last:
                return found
        prev_x, prev_f = x, f
    if found is not None:
        return found
    return 0.0 if rising else x_hi


def inner_profile(p: MyringParams, n_pts: Optional[int] = None) -> List[Tuple[float, float]]:
    """内腔母线点列：艏部轴线上一点 → 沿偏置曲线 → 艉部轴线上一点。

    首尾点的 y 恒为 0，与轴线闭合即得内腔回转体。
    """
    nc = n_pts if n_pts is not None else max(160, p.n_pts)
    x_front = _find_crossing(p, 0.0, p.x1, rising=True)     # 艏部内腔尖点
    x_rear = _find_crossing(p, p.x2, p.L, rising=False, last=True)  # 艉部内腔尖点

    xs = _cos_spacing(x_front, x_rear, nc)
    for xj in (p.x1, p.x2):                     # 保证经过两个切点，直线段更准
        if x_front < xj < x_rear:
            xs.append(xj)
    xs = sorted({round(x, 10) for x in xs})

    pts = [_inner_point(p, x) for x in xs]
    pts[0] = (pts[0][0], 0.0)
    pts[-1] = (pts[-1][0], 0.0)
    return pts


# --------------------------------------------------------------------------- #
# 回转建模
# --------------------------------------------------------------------------- #
def _revolve_wire(pts: Sequence[Tuple[float, float]], smooth: bool) -> cq.Workplane:
    """把 (x, y) 点列（首点即末点所在轴线位置）绕 X 轴回转 360°。"""
    wp = cq.Workplane("XY").moveTo(*pts[0])
    if smooth:
        wp = wp.spline(pts[1:], includeCurrent=True)
    else:
        for q in pts[1:]:
            wp = wp.lineTo(*q)
    return wp.close().revolve(360.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))


def outer_solid(p: MyringParams) -> cq.Workplane:
    """实心外形回转体。"""
    prof = outer_profile(p)
    nose = [q for q in prof if q[0] <= p.x1 + 1e-9]
    tail = [(p.x2, p.R)] + [q for q in prof if q[0] > p.x2 + 1e-9]

    return (
        cq.Workplane("XY")
        .moveTo(*nose[0])
        .spline(nose[1:], includeCurrent=True)        # 艏部曲线 (1)
        .lineTo(p.x2, p.R)                            # 平行段 (2)
        .spline(tail[1:], includeCurrent=True)        # 艉部曲线 (3)
        .close()
        .revolve(360.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    )


def cavity_solid(p: MyringParams, smooth: bool = True) -> cq.Workplane:
    """内腔回转体（外形向内法向偏置 t 的有效部分）。"""
    pts = inner_profile(p)
    wp = _revolve_wire(pts, smooth)
    if smooth and not wp.val().isValid():          # 样条失稳时退回折线
        wp = _revolve_wire(pts, False)
    return wp


def hull_shell(p: MyringParams) -> cq.Workplane:
    """等壁厚 t 的机身壳体 = 外形实体 − 内腔实体。"""
    shell = outer_solid(p).cut(cavity_solid(p))
    try:
        shell = shell.clean()
    except Exception:                              # clean 失败不影响几何
        pass
    if not shell.val().isValid():
        raise RuntimeError("布尔运算得到无效实体，请检查参数（壁厚是否过大？）")
    return shell


# --------------------------------------------------------------------------- #
# 校验与报告
# --------------------------------------------------------------------------- #
def _polyline_distance(pts: Sequence[Tuple[float, float]], qx: float, qy: float) -> float:
    """点到折线的最短距离。"""
    best = float("inf")
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = 0.0 if l2 < _TINY else max(0.0, min(1.0, ((qx - ax) * dx + (qy - ay) * dy) / l2))
        best = min(best, math.hypot(qx - (ax + t * dx), qy - (ay + t * dy)))
    return best


def _analytic_volume(p: MyringParams, n: int = 4000) -> float:
    """π∫y²dx，Simpson 复合公式（独立于样条，用于校验）。"""
    h = p.L / n
    ys = [radius(p, p.L * i / n) for i in range(n + 1)]
    s = sum(math.pi * (ys[i] ** 2 + 4.0 * ys[i + 1] ** 2 + ys[i + 2] ** 2) * h / 3.0
            for i in range(0, n, 2))
    return s


def check(p: MyringParams, shape: Optional[cq.Workplane] = None) -> Dict[str, float]:
    """几何自检：体积、质量、壁厚、包围盒。"""
    shell = shape if shape is not None else hull_shell(p)
    v_out = outer_solid(p).val().Volume()
    v_cav = cavity_solid(p).val().Volume()
    v_sh = shell.val().Volume()

    prof = outer_profile(p)[:: max(1, len(outer_profile(p)) // 400)]
    cav = inner_profile(p)
    ds = [_polyline_distance(cav, x, y) for x, y in prof]
    bb = shell.val().BoundingBox()

    return {
        "L": p.L,
        "D": p.d,
        "t_target": p.t,
        "V_outer_mm3": v_out,
        "V_outer_analytic_mm3": _analytic_volume(p),
        "V_cavity_mm3": v_cav,
        "V_shell_mm3": v_sh,
        "V_shell_cm3": v_sh / 1000.0,
        "mass_g": v_sh * p.rho * 1000.0,
        "wall_min_mm": min(ds),
        "wall_max_mm": max(ds),
        "bbox_xlen": bb.xlen,
        "bbox_ylen": bb.ylen,
        "bbox_zlen": bb.zlen,
    }


def report(p: MyringParams, shape: Optional[cq.Workplane] = None) -> str:
    """打印中文自检报告，并返回文本。"""
    r = check(p, shape)
    dev = abs(r["V_outer_mm3"] - r["V_outer_analytic_mm3"]) / max(r["V_outer_analytic_mm3"], 1e-9)
    lines = [
        "=========== Myring 回转体机身 ===========",
        f"  参数  a={p.a:g}  b={p.b:g}  c={p.c:g}  d={p.d:g}  n={p.n:g}  "
        f"theta={p.theta_deg:g}°  t={p.t:g}",
        f"  总长 L={r['L']:.3f} mm   最大直径 D={r['D']:.3f} mm   L/D={p.L / p.d:.2f}",
        "  --- 体积 ---",
        f"  外形实体   {r['V_outer_mm3']:9.2f} mm^3  (解析 {r['V_outer_analytic_mm3']:9.2f}，"
        f"样条偏差 {dev * 100:.3f}%)",
        f"  内腔       {r['V_cavity_mm3']:9.2f} mm^3",
        f"  壳体材料   {r['V_shell_mm3']:9.2f} mm^3 = {r['V_shell_cm3']:.3f} cm^3  "
        f"(占外形 {r['V_shell_mm3'] / r['V_outer_mm3'] * 100:.1f}%)",
        f"  质量       {r['mass_g']:.3f} g   (rho = {p.rho * 1e6:.2f} g/cm^3)",
        "  --- 壁厚校验（外形母线上各点到内腔的最短法向距离）---",
        f"  min / max = {r['wall_min_mm']:.3f} / {r['wall_max_mm']:.3f} mm   (目标 {p.t:g})",
        f"  包围盒     {r['bbox_xlen']:.2f} × {r['bbox_ylen']:.2f} × {r['bbox_zlen']:.2f} mm",
        "=========================================",
    ]
    text = "\n".join(lines)
    print(text)
    return text


def export(obj: cq.Workplane, stem: str, formats: Sequence[str] = ("step", "stl"),
           stl_tol: float = 0.02) -> List[str]:
    """导出模型，返回写出的文件路径列表。stem 可带目录。"""
    os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)
    out: List[str] = []
    for f in formats:
        path = f"{stem}.{f}"
        if f == "stl":
            cq.exporters.export(obj, path, tolerance=stl_tol, angularTolerance=0.1)
        else:
            cq.exporters.export(obj, path)
        out.append(path)
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Myring 回转体机身（2mm 壳体）参数化建模 / 导出",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--a", type=float, default=15.0, help="艏部长度 mm")
    ap.add_argument("--b", type=float, default=30.0, help="平行段长度 mm")
    ap.add_argument("--c", type=float, default=15.0, help="艉部长度 mm")
    ap.add_argument("--d", type=float, default=12.0, help="主体直径 mm")
    ap.add_argument("--n", type=float, default=1.6, help="艏部饱和度参数")
    ap.add_argument("--theta", type=float, default=24.0, help="艉半角 °")
    ap.add_argument("--t", type=float, default=2.0, help="壳体壁厚 mm")
    ap.add_argument("--rho", type=float, default=1.24e-6, help="密度 kg/mm^3")
    ap.add_argument("--out", default="out/myring", help="输出文件前缀（不含扩展名）")
    ap.add_argument("--formats", default="step,stl", help="导出格式，逗号分隔")
    ap.add_argument("--mode", default="shell", choices=["shell", "solid", "cavity"],
                    help="shell=等壁厚壳体, solid=实心外形, cavity=仅内腔")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    p = MyringParams(a=args.a, b=args.b, c=args.c, d=args.d, n=args.n,
                     theta_deg=args.theta, t=args.t, rho=args.rho)

    if args.mode == "shell":
        shape = hull_shell(p)
        report(p, shape)
    elif args.mode == "solid":
        shape = outer_solid(p)
        print(f"实心外形体积 {shape.val().Volume():.2f} mm^3")
    else:
        shape = cavity_solid(p)
        print(f"内腔体积 {shape.val().Volume():.2f} mm^3")

    for f in export(shape, args.out, [s.strip() for s in args.formats.split(",") if s.strip()]):
        print(f"  -> {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
