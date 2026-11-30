import math
import cadquery as cq
from ocp_vscode import show, set_defaults, Camera

# ===== 参数（mm / °）=====
a, b, c = 15.0, 30.0, 15.0     # 艏部 / 平行段 / 艉部 长度
d = 12.0                       # 主体直径
n = 1.6                        # 艏部饱和度
theta = math.radians(24.0)     # 艉半角
t = 1.5                        # 壳体壁厚

R = d / 2.0
L = a + b + c


def radius(x: float) -> float:
    """母线半径 y(x)，x 自艏尖起。"""
    if x <= 0.0:
        return 0.0
    if x <= a:                                            # (1) 艏部
        q = 1.0 - ((x - a) / a) ** 2
        return R * q ** (1.0 / n) if q > 0.0 else 0.0
    if a<x <= a + b:                                        # (2) 平行段
        return R
    if a + b <x <= L:                                            # (3) 艉部
        w = x - a - b
        k = math.tan(theta)
        r = R - (3.0 * d / (2.0 * c ** 2) - k / c) * w ** 2 \
              + (d / c ** 3 - k / c ** 2) * w ** 3
        return max(r, 0.0)
    return 0.0


def slope(x: float) -> float:
    """dy/dx（解析求导，法向偏置要用）。"""
    if x <= 0.0:
        return 1e9#艏尖 x=0 处，Myring 母线垂直向上，斜率趋近无穷大；没有真正的无穷，用很大浮点数`1e9`模拟无穷大斜率。
    if x <= a:
        q = 1.0 - ((x - a) / a) ** 2
        if q <= 0.0:
            return 1e9
        e = 1.0 / n
        return R * e * q ** (e - 1.0) * (-2.0 * (x - a) / a ** 2)#求导的结果
    if x <= a + b:
        return 0.0
    w = x - a - b
    k = math.tan(theta)
    return -2.0 * (3.0 * d / (2.0 * c ** 2) - k / c) * w \
           + 3.0 * (d / c ** 3 - k / c ** 2) * w ** 2


def inner(x: float):
    """母线上 (x, r) 沿内法向退 t 后的点。"""
    r, k = radius(x), slope(x)
    s = math.hypot(1.0, k)
    return x + t * k / s, r - t / s


def crossing(x0: float, x1: float, rising: bool, n_scan: int = 2000) -> float:
    """内轮廓与轴线的交点（偏置在艏/艉尖自相交，用它截掉多余段）。"""
    def hit(y):
        return y >= 0.0 if rising else y <= 0.0

    px, py = x0, inner(x0)[1]
    for i in range(1, n_scan + 1):
        x = x0 + (x1 - x0) * i / n_scan
        y = inner(x)[1]
        if hit(y) and not hit(py):
            lo, hi = px, x
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if hit(inner(mid)[1]) == hit(py):
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)
        px, py = x, y
    return x0 if rising else x1


def sample(x0: float, x1: float, k: int = 200):
    return [(x, radius(x)) for x in (x0 + (x1 - x0) * i / k for i in range(k + 1))]


def revolve(pts):
    return (cq.Workplane("XY").moveTo(*pts[0])
            .spline(pts[1:], includeCurrent=True)
            .close()
            .revolve(360.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))


# ===== 1. 外形实体 =====
nose, tail = sample(0.0, a), sample(a + b, L)
tail[-1] = (L, 0.0)
outer = (
    cq.Workplane("XY")
    .moveTo(0.0, 0.0)
    .spline(nose[1:], includeCurrent=True)     # (1) 艏部
    .lineTo(a + b, R)                          # (2) 平行段
    .spline(tail[1:], includeCurrent=True)     # (3) 艉部
    .close()
    .revolve(360.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
)

# ===== 2. 内腔（向内法向偏置 1.5mm，两端在轴线上闭合）=====
x_front = crossing(0.0, a, rising=True)
x_rear = crossing(a + b, L, rising=False)

cav_pts = [inner(x_front + (x_rear - x_front) * i / 300) for i in range(301)]
cav_pts[0] = (cav_pts[0][0], 0.0)
cav_pts[-1] = (cav_pts[-1][0], 0.0)
cavity = revolve(cav_pts)

# ===== 3. 壳体 = 外形 − 内腔 =====
shell = outer.cut(cavity).clean()

if __name__ == "__main__":
    s = shell.val()
    print(f"L = {L:.2f} mm, D = {d:.2f} mm, t = {t} mm")
    print(f"材料体积 {s.Volume():.2f} mm^3 = {s.Volume()/1000:.3f} cm^3")
    print(f"质量(PLA 1.24 g/cm^3) {s.Volume()/1000*1.24:.2f} g")
    print(f"实体数 {len(s.Solids())}, isValid = {s.isValid()}")
    cq.exporters.export(shell, "myring_shell.step")
    cq.exporters.export(shell, "myring_shell.stl", tolerance=0.02)
    show(shell)