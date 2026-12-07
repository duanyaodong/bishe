# -*- coding: utf-8 -*-
"""
myring_body_p.py —— 参数化机身（Myring 艏部 + 直锥艉部）
================================================================================
与原 myring_body.py 的区别：原来 a/b/c/d/t 是写死的常数，这里全部由两个输入派生：

    L   机身最大长度 mm        （输入）
    d   机身最大直径 mm        （输入）

参数按文档《毕设-第一步》取值，长度用无量纲系数 Ka、Kc：

    Ka = a/L ∈ [0.15, 0.30]   （艏部长度系数）
    Kc = c/L ∈ [0.15, 0.30]   （艉部长度系数）
    b  = L(1 - Ka - Kc)                        （等式约束，显式算出）
    n  ∈ [1.5, 3.0]           （艏部饱和度：n 越大越钝、越小越尖）
    t  = 2.0 mm 定值                         （壁厚固定，不随 L、d 变化）

【2026-12-01 变更】上下限不再算在本文件：唯一来源是采样阶段知识库
doe.BOUNDS（= 第一知识库宽边界）。本文件只校验「值落在边界内」；
设计变量必须显式给出，不提供默认值（缺的参数交给采样补齐）。

【2026-11-22 变更】艉部改为**直锥**，并取消"艉部饱和度 θ"这个设计变量：
    艉部母线  r(w) = R·(1 - w/c)（直线，斜率恒定）
    艉锥角    θ_cone = arctan(R/c) = arctan(d/(2c)) —— 由 d、c 唯一决定，是派生量
    与等直段之间是一个折角（不再做相切过渡）。
    好处：斜率恒定、天然单调；坏处：θ 不再是自由参数（设计变量 6 → 5 维）。

坐标：轴 = X，艏尖 x=0，艉尖 x=L；-X 为"上"（飞行姿态艏部朝上）。
"""

import math

import cadquery as cq

# ================= 输入与上下限 =================
INPUTS = ("L", "d")                 # 两个主输入
# 设计变量上下限**不在这里维护**：唯一来源是采样阶段知识库
#   doe.BOUNDS（第一知识库 / 宽边界）  ←→  sampling/geom_guard.BOUNDS_DOC
# 建模层只做「取值是否落在采样边界内」的校验，不再自带一套推荐区间。
def bound(name: str):
    """设计变量上下限：唯一来源是采样阶段的 doe.BOUNDS。"""
    import doe                      # 延迟导入，避免模块级循环依赖
    return doe.ACTIVE_BOUND[name]


def make_params(L: float, d: float, a_ratio: float, c_ratio: float, n: float,
                t: float = None, **overrides) -> dict:
    """L、d + 3 个设计变量 → 完整机身参数字典。

    设计变量（a_ratio / c_ratio / n）**必须显式给出**：建模层不提供默认值，
    未指定的参数应当由采样阶段在上下限内补齐（见 doe.BOUNDS）。
    艉部为直锥：θ_cone = arctan(d/(2c)) 由几何决定，作为派生量写入
    p["theta_cone_deg"]，不是设计变量。
    """
    if L is None or d is None:
        raise ValueError("L、d 必须显式给出")
    if L <= 0 or d <= 0:
        raise ValueError("L、d 必须为正")
    for k, v in (("a_ratio", a_ratio), ("c_ratio", c_ratio), ("n", n)):
        if v is None:
            raise ValueError(f"{k} 必须显式给出（建模阶段不补默认值）")
        lo, hi = bound(k)
        if not lo <= float(v) <= hi:
            raise ValueError(f"{k}={v} 超出采样知识库边界 [{lo}, {hi}]")

    p = dict(L=float(L), d=float(d), n=float(n),
             a_ratio=float(a_ratio), c_ratio=float(c_ratio))
    p["a"] = p["a_ratio"] * p["L"]
    p["c"] = p["c_ratio"] * p["L"]
    p["b"] = p["L"] - p["a"] - p["c"]
    # 直锥尾：艉锥角由几何唯一决定（派生量）
    p["theta_cone_deg"] = math.degrees(math.atan((p["d"] / 2.0) / p["c"]))
    # 壁厚：固定 2.0 mm（按要求不随 L、d 变化）
    p["t"] = float(t) if t else 2.0
    p.update({k: v for k, v in overrides.items() if v is not None})
    if p["b"] <= 0.1 * p["L"]:
        raise ValueError("平行段 b 太短，请调整 a_ratio / c_ratio")
    if p["t"] * 2 >= p["d"]:
        raise ValueError("壁厚过大（t 必须小于 d/2）")
    return p


# ================= 母线 =================
def radius(p: dict, x: float) -> float:
    """母线半径 y(x)，x ∈ [0, L]。"""
    a, b, c, d, n = p["a"], p["b"], p["c"], p["d"], p["n"]
    R, L = d / 2.0, p["L"]
    x = min(max(x, 0.0), L)
    if x <= a:
        q = 1.0 - ((x - a) / a) ** 2
        return R * q ** (1.0 / n) if q > 0.0 else 0.0
    if x <= a + b:
        return R
    w = x - a - b
    # 直锥尾：母线为直线，斜率恒定 −R/c，
    # 与等直段之间是一个折角（去流角 = arctan(R/c)），不做光滑过渡。
    return max(0.0, R * (1.0 - w / c))


def _slope(p: dict, x: float) -> float:
    a, b, c, d, n = p["a"], p["b"], p["c"], p["d"], p["n"]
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
    return -R / c                      # 直锥：斜率恒为 −R/c


def tail_is_monotonic(p: dict) -> bool:
    """尾部母线斜率是否单调。直锥的斜率恒定，恒为 True（保留接口便于将来换型线）。"""
    return True


def tail_slope_report(p: dict) -> dict:
    """尾部几何诊断（直锥）：斜率恒定、无拐点，去流角 = arctan(d/(2c))。"""
    d, c = p["d"], p["c"]
    theta_cone = math.degrees(math.atan((d / 2.0) / c))
    return {
        "tail": "cone",
        "monotonic": True,
        "theta_cone_deg": round(theta_cone, 2),      # 艉锥角（派生量）
        "max_local_angle_deg": round(theta_cone, 2),  # 直锥处处相同
        "c_mm": round(c, 1),
        "d_over_c": round(d / c, 3),
    }



def _inner(p: dict, x: float):
    r, k = radius(p, x), _slope(p, x)
    s = math.hypot(1.0, k)
    return x + p["t"] * k / s, r - p["t"] / s


def _crossing(p: dict, x0: float, x1: float, rising: bool, n_scan: int = 3000) -> float:
    def hit(y):
        return y >= 0.0 if rising else y <= 0.0

    px, py = x0, _inner(p, x0)[1]
    for i in range(1, n_scan + 1):
        x = x0 + (x1 - x0) * i / n_scan
        y = _inner(p, x)[1]
        if hit(y) and not hit(py):
            lo, hi = px, x
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if hit(_inner(p, mid)[1]) == hit(py):
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)
        px, py = x, y
    return x0 if rising else x1


def _sample(p: dict, x0: float, x1: float, k: int = 240):
    return [(x, radius(p, x)) for x in (x0 + (x1 - x0) * i / k for i in range(k + 1))]


def build_outer(p: dict) -> cq.Workplane:
    """实心外形回转体。"""
    a, b, c, L, R = p["a"], p["b"], p["c"], p["L"], p["d"] / 2.0
    nose, tail = _sample(p, 0.0, a), _sample(p, a + b, L)
    tail[-1] = (L, 0.0)
    return (cq.Workplane("XY")
            .moveTo(0.0, 0.0)
            .spline(nose[1:], includeCurrent=True)
            .lineTo(a + b, R)
            .spline(tail[1:], includeCurrent=True)
            .close()
            .revolve(360.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))


def build_body(p: dict) -> cq.Workplane:
    """等壁厚壳体（外形 − 内腔，内腔 = 外形法向偏置 t）。"""
    outer = build_outer(p)
    a, b, c = p["a"], p["b"], p["c"]
    x_front = _crossing(p, 0.0, a, rising=True)
    x_rear = _crossing(p, a + b, a + b + c, rising=False)

    pts = [_inner(p, x_front + (x_rear - x_front) * i / 360) for i in range(361)]
    pts[0] = (pts[0][0], 0.0)
    pts[-1] = (pts[-1][0], 0.0)
    cavity = (cq.Workplane("XY").moveTo(*pts[0]).spline(pts[1:], includeCurrent=True)
              .close().revolve(360.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))
    return outer.cut(cavity).clean()


def summary(p: dict, body: cq.Workplane = None) -> dict:
    body = body or build_body(p)
    bb = body.val().BoundingBox()
    return {
        "L": round(p["L"], 2), "d": round(p["d"], 2),
        "a": round(p["a"], 2), "b": round(p["b"], 2), "c": round(p["c"], 2),
        "n": p["n"], "theta_cone_deg": round(p["theta_cone_deg"], 2),
        "t": round(p["t"], 3),
        "volume_mm3": round(body.val().Volume(), 1),
        "mass_g": round(body.val().Volume() * 1.24e-6 * 1000, 2),
        "bbox_mm": [round(bb.xlen, 2), round(bb.ylen, 2), round(bb.zlen, 2)],
        "solids": len(body.val().Solids()),
        "valid": bool(body.val().isValid()),
    }


if __name__ == "__main__":
    import json
    # 自测只能用显式值（采样阶段知识库的中位点）
    p = make_params(L=300.0, d=60.0, a_ratio=0.225, c_ratio=0.175, n=2.0)
    b = build_body(p)
    print(json.dumps(summary(p, b), ensure_ascii=False, indent=2))
