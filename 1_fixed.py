# -*- coding: utf-8 -*-
"""
1_fixed.py —— 修正后的 Myring 回转体 1.5mm 壳体（保留你原来的写法与 ocp_vscode 预览）

相对你贴的 1.py 改了 4 处，见下面每个【修正N】：
  【修正1】艏部公式 (x-1)/a  ->  (x-a)/a
  【修正2】闭合点重复 -> 不再 append (end_x, 0.0)
  【修正3】offset2D 做壳体 -> 改为解析法向偏置（offset2D 会留一根轴线棒，见说明）
  【修正4】重复创建的 outer_section -> 只用一次，直接 revolve 成实体
"""

import math
import sys

import cadquery as cq

# Windows 控制台默认 GBK，个别符号会让 print 抛 UnicodeEncodeError，这里兜底
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

try:                                  # 有 ocp_vscode 就实时预览，没有就安静跳过
    from ocp_vscode import show, set_defaults, Camera
    set_defaults(reset_camera=Camera.RESET)
except ImportError:
    def show(*objs, **kw):
        for o in objs:
            print(f"[show] {kw.get('title', '')} -> {o.__class__.__name__}")

# ========== Myring 参数（来自文档初始值） ==========
a = 15.0          # 艏部长度 mm
b = 30.0          # 平行段长度 mm
c = 15.0          # 艉部长度 mm
d = 12.0          # 主体最大直径 mm
n = 1.6           # 艏部饱和度
theta_deg = 24.0  # 艉半角 °
theta = math.radians(theta_deg)

wall_thick = 1.5  # 壳体厚度

R = d / 2.0       # 主体半径
L = a + b + c     # 总长


# -------- Myring 外轮廓母线 y(x)，y 为半径 --------
def myring_radius(x: float) -> float:
    """输入轴向坐标 x，返回回转体外轮廓半径 y。"""
    if x <= 0.0:
        return 0.0
    if x <= a:
        # 艏部曲线方程 (1)
        # 【修正1】原 (x-1)/a 应为 (x-a)/a，否则 x=0 处 y=5.98 而不是 0，艏部不收敛
        q = 1.0 - ((x - a) / a) ** 2
        return R * q ** (1.0 / n) if q > 0.0 else 0.0
    if x <= a + b:
        # 平行段方程 (2)
        return R
    if x <= L:
        # 艉部方程 (3)
        xp = x - a - b
        t = math.tan(theta)
        r = R - (3 * d / (2 * c ** 2) - t / c) * xp ** 2 \
              + (d / c ** 3 - t / c ** 2) * xp ** 3
        return max(r, 0.0)          # 防止浮点误差出现负半径
    return 0.0


def myring_slope(x: float) -> float:
    """dy/dx，做内法向偏置要用（不是数值差分，直接解析求导）。"""
    if x <= 0.0:
        return 1e9                  # 艏尖处切线垂直于轴线
    if x <= a:
        q = 1.0 - ((x - a) / a) ** 2
        if q <= 0.0:
            return 1e9
        e = 1.0 / n
        return R * e * q ** (e - 1.0) * (-2.0 * (x - a) / a ** 2)
    if x <= a + b:
        return 0.0
    xp = x - a - b
    t = math.tan(theta)
    return -2.0 * (3 * d / (2 * c ** 2) - t / c) * xp \
           + 3.0 * (d / c ** 3 - t / c ** 2) * xp ** 2


# ========== 1. 采样生成外轮廓点（上半母线） ==========
sample_count = 600
x_max = L
points_outer = []
for i in range(sample_count + 1):
    xi = x_max * i / sample_count
    points_outer.append((xi, myring_radius(xi)))

# 【修正2】polyline 已经把最后一点放在了 (L, 0.0)，再 append 一次就是重复点，
#          两个点重合 -> 零长度边 -> OCP 报 BRep_API: command not done。
#          这里只把末尾点钉准，闭合交给 .close()
points_outer[-1] = (x_max, 0.0)

# 【修正4】.close() 会自动连回起点 (0,0)，所以只在最后调用一次，
#          建出来的就是"上半母线 + 轴线"的封闭截面
outer_section = cq.Workplane("XY").polyline(points_outer).close()

show(outer_section, title="1) Myring 外轮廓截面（上半母线 + 轴线）")

# 截面绕 X 轴回转成实体
outer_solid = outer_section.revolve(360.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
show(outer_solid, title="2) 实心外形（回转体）")


# ========== 2. 内腔：外形向内法向偏置 wall_thick ==========
# 【修正3】不能用 offset2D(-wall_thick)：
#   截面是"上半母线+轴线"的封闭区域，offset2D 会把"轴线那条边"也向内偏 wall_thick，
#   结果内轮廓最低点跑到 y=1.5，回转后内腔变成一根"管子"，挖掉后轴线里会剩一根半径
#   1.5 的实心棒。另外尖部偏置会自相交，offset2D 处理不了。
#   （.shell(-1.5) 也不行：OCP 在尖点要建负半径球，直接报 gp_Sphere::SetRadius 错误）
#   正确做法：对母线上每一点沿内法向退 wall_thick，再截掉自相交段（y<0 的部分）。
def inner_point(x: float):
    """母线上 (x, r) 沿内法向偏移 wall_thick 后的点。"""
    r = myring_radius(x)
    k = myring_slope(x)
    s = math.hypot(1.0, k)
    return x + wall_thick * k / s, r - wall_thick / s


def find_axis_crossing(x_lo: float, x_hi: float, rising: bool, scan: int = 2000) -> float:
    """找内轮廓与轴线（y=0）的交点；rising=True 找艏部由负变正的根。"""
    def hit(y):
        return y >= 0.0 if rising else y <= 0.0

    prev_x, prev_y = x_lo, inner_point(x_lo)[1]
    for i in range(1, scan + 1):
        x = x_lo + (x_hi - x_lo) * i / scan
        y = inner_point(x)[1]
        if hit(y) and not hit(prev_y):
            lo, hi, fy = prev_x, x, prev_y
            for _ in range(80):                  # 二分细化
                mid = 0.5 * (lo + hi)
                if hit(inner_point(mid)[1]) == hit(fy):
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)
        prev_x, prev_y = x, y
    return x_lo if rising else x_hi


x_front = find_axis_crossing(0.0, a, rising=True)        # 内腔前端（尖点）
x_rear = find_axis_crossing(a + b, L, rising=False)     # 内腔后端（尖点）

cavity_count = 400
cavity_points = [
    inner_point(x_front + (x_rear - x_front) * i / cavity_count)
    for i in range(cavity_count + 1)
]
cavity_points[0] = (cavity_points[0][0], 0.0)
cavity_points[-1] = (cavity_points[-1][0], 0.0)

cavity_section = cq.Workplane("XY").polyline(cavity_points).close()
cavity_solid = cavity_section.revolve(360.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
show(cavity_solid, title=f"3) 内腔（法向偏置 {wall_thick}mm）")

# ========== 3. 外形 - 内腔 = 等壁厚壳体 ==========
shell = outer_solid.cut(cavity_solid)
show(shell, title=f"4) Myring 等壁厚壳体 t={wall_thick}mm")

# ========== 4. 自检 ==========
v_out = outer_solid.val().Volume()
v_cav = cavity_solid.val().Volume()
v_sh = shell.val().Volume()
bb = shell.val().BoundingBox()

print("=" * 56)
print(f"总长 L = {L:.3f} mm,  最大直径 D = {d:.3f} mm,  L/D = {L / d:.2f}")
print(f"外形体积   {v_out:9.2f} mm^3")
print(f"内腔体积   {v_cav:9.2f} mm^3")
print(f"壳体材料   {v_sh:9.2f} mm^3 = {v_sh / 1000:.3f} cm^3"
      f"   (占外形 {v_sh / v_out * 100:.1f}%)")
print(f"质量(PLA 1.24 g/cm^3) {v_sh / 1000 * 1.24:.2f} g")
print(f"壁厚 {wall_thick} mm；艏部实心过渡 0~{x_front:.2f} mm，"
      f"艉部实心过渡 {x_rear:.2f}~{L:.2f} mm")
print(f"实体数 {len(shell.val().Solids())},  isValid = {shell.val().isValid()}")
print(f"包围盒 {bb.xlen:.2f} × {bb.ylen:.2f} × {bb.zlen:.2f} mm")
print("=" * 56)

# 需要存文件就取消注释：
# cq.exporters.export(shell, "myring_shell.step")
# cq.exporters.export(shell, "myring_shell.stl", tolerance=0.02)
