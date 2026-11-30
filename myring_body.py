# -*- coding: utf-8 -*-
"""
myring_body.py —— Myring 回转体机身（1.5mm 等壁厚壳体）
=========================================================
毕设第一步表一参数，独立成文件，只负责"机身"这一段。

坐标：回转轴 = 全局 X 轴，艏尖在 x=0，艉尖在 x=L=a+b+c；Y/Z 为径向。
      飞行时取"艏部朝上"，即机身 -X 方向为上方（机架/机翼按此方向装配）。

对外接口：
    BODY                # 参数字典（其它模块可直接引用，保证同一套参数）
    build_body()        # -> cq.Workplane，1.5mm 壳体
    build_outer()       # -> cq.Workplane，实心外形（做对比/流场用）
"""

import math

import cadquery as cq

# ================= 参数（mm / °） =================
BODY = {
    "a": 15.0,          # 艏部长度
    "b": 30.0,          # 平行段长度
    "c": 15.0,          # 艉部长度
    "d": 12.0,          # 主体直径
    "n": 1.6,           # 艏部饱和度
    "theta_deg": 24.0,  # 艉半角
    "t": 1.5,           # 壳体壁厚
}
# =================================================


def _radius(x: float) -> float:
    """母线半径 y(x)，x 自艏尖起。"""
    a, b, c, d, n = BODY["a"], BODY["b"], BODY["c"], BODY["d"], BODY["n"]
    R, L = d / 2.0, a + b + c
    if x <= 0.0:
        return 0.0
    if x <= a:                                   # (1) 艏部
        q = 1.0 - ((x - a) / a) ** 2
        return R * q ** (1.0 / n) if q > 0.0 else 0.0
    if x <= a + b:                               # (2) 平行段
        return R
    if x <= L:                                   # (3) 艉部
        w = x - a - b
        k = math.tan(math.radians(BODY["theta_deg"]))
        r = R - (3.0 * d / (2.0 * c ** 2) - k / c) * w ** 2 \
              + (d / c ** 3 - k / c ** 2) * w ** 3
        return max(r, 0.0)
    return 0.0


def _slope(x: float) -> float:
    """dy/dx（解析求导）。"""
    a, b, c, d, n = BODY["a"], BODY["b"], BODY["c"], BODY["d"], BODY["n"]
    R = d / 2.0
    if x <= 0.0:
        return 1e9
    if x <= a:
        q = 1.0 - ((x - a) / a) ** 2
        if q <= 0.0:
            return 1e9
        e = 1.0 / n
        return R * e * q ** (e - 1.0) * (-2.0 * (x - a) / a ** 2)
    if x <= a + b:
        return 0.0
    w = x - a - b
    k = math.tan(math.radians(BODY["theta_deg"]))
    return -2.0 * (3.0 * d / (2.0 * c ** 2) - k / c) * w \
           + 3.0 * (d / c ** 3 - k / c ** 2) * w ** 2


def _inner(x: float):
    """母线上 (x, r) 沿内法向退 t 后的点。"""
    t = BODY["t"]
    r, k = _radius(x), _slope(x)
    s = math.hypot(1.0, k)
    return x + t * k / s, r - t / s


def _crossing(x0: float, x1: float, rising: bool, n_scan: int = 2000) -> float:
    """内轮廓与轴线的交点（偏置在尖部自相交，用交点把多余段截掉）。"""
    def hit(y):
        return y >= 0.0 if rising else y <= 0.0

    px, py = x0, _inner(x0)[1]
    for i in range(1, n_scan + 1):
        x = x0 + (x1 - x0) * i / n_scan
        y = _inner(x)[1]
        if hit(y) and not hit(py):
            lo, hi = px, x
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if hit(_inner(mid)[1]) == hit(py):
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)
        px, py = x, y
    return x0 if rising else x1


def _sample(x0: float, x1: float, k: int = 200):
    return [(x, _radius(x)) for x in (x0 + (x1 - x0) * i / k for i in range(k + 1))]


def _revolve(pts):
    return (cq.Workplane("XY").moveTo(*pts[0])
            .spline(pts[1:], includeCurrent=True)
            .close()
            .revolve(360.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))


def build_outer() -> cq.Workplane:
    """实心外形回转体。"""
    a, b, c, d = BODY["a"], BODY["b"], BODY["c"], BODY["d"]
    R, L = d / 2.0, a + b + c
    nose, tail = _sample(0.0, a), _sample(a + b, L)
    tail[-1] = (L, 0.0)
    return (
        cq.Workplane("XY")
        .moveTo(0.0, 0.0)
        .spline(nose[1:], includeCurrent=True)     # 艏部 (1)
        .lineTo(a + b, R)                          # 平行段 (2)
        .spline(tail[1:], includeCurrent=True)     # 艉部 (3)
        .close()
        .revolve(360.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    )


def build_body() -> cq.Workplane:
    """1.5mm 等壁厚壳体（外形 − 内腔）。"""
    outer = build_outer()
    a, b, c = BODY["a"], BODY["b"], BODY["c"]
    x_front = _crossing(0.0, a, rising=True)
    x_rear = _crossing(a + b, a + b + c, rising=False)

    pts = [_inner(x_front + (x_rear - x_front) * i / 300) for i in range(301)]
    pts[0] = (pts[0][0], 0.0)
    pts[-1] = (pts[-1][0], 0.0)
    return outer.cut(_revolve(pts)).clean()


if __name__ == "__main__":
    body = build_body()
    s = body.val()
    print(f"机身: L={BODY['a'] + BODY['b'] + BODY['c']:.1f} mm, D={BODY['d']:.1f} mm, "
          f"t={BODY['t']} mm")
    print(f"材料体积 {s.Volume():.1f} mm^3 ({s.Volume() / 1000:.3f} cm^3), "
          f"实体数 {len(s.Solids())}, isValid={s.isValid()}")
    cq.exporters.export(body, "myring_body.step")
