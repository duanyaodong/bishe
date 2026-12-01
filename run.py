# -*- coding: utf-8 -*-
"""
run.py —— 改参数 + 一键预览（唯一需要手动编辑的文件）
================================================================================
用法：只改下面标了 ★ 的几行，然后运行本文件：

    d:\\vscodeProject\\crm\\.venv\\Scripts\\python.exe d:\\vscodeProject\\crm\\run.py

VS Code 里直接 Ctrl+F5 运行即可，模型会自动出现在 OCP CAD Viewer 里。
"""

# ============================================================================
#  ★★★ 需要输入的参数：只改这几行 ★★★
# ============================================================================
L = 650.0            # 机身最大长度 mm
D = 100.0            # 机身最大直径 mm
WHEELBASE = 300.0    # 轴距 mm（对角电机中心距）
PROP_D = 127.0       # 桨直径 mm（5 寸 = 5×25.4 = 127）

# ---- 下面这些一般不用动，想扫设计变量时再改 ----
A_RATIO = 0.225      # Ka = 艏部长度 / L，范围 0.15~0.30
C_RATIO = 0.175      # Kc = 艉部长度 / L，范围 0.15~0.30
N = 2.0              # 艏部饱和度（越大越钝），范围 1.5~3.0
# 艉锥角不再是输入量：艉部为直锥，θ_cone = arctan(d/(2c)) 由几何唯一决定（派生量）
ARM_W = 21.0         # 机臂宽度 mm，范围 15~27
ARM_T = 12.0         # 机臂厚度 mm，范围 3~15（必须显式给：建模层不再派生默认值）
# ============================================================================

SHOW = True          # True = 在 OCP CAD Viewer 里预览
SHOW_WHAT = "all"    # "all" 整机 / "body" 只看机身 / "frame" 只看机架
EXPORT = False       # True = 同时导出 STEP+STL 到 out/ 下
EXPORT_STEM = "out/my_aircraft"

# ============================================================================
#  ↓↓↓ 下面是程序，不用改 ↓↓↓
# ============================================================================
import json
import os

import aircraft


def main() -> int:
    try:
        params = aircraft.make_params(
            L=L, d=D, wheelbase=WHEELBASE,
            prop_d=PROP_D,
            a_ratio=A_RATIO, c_ratio=C_RATIO,
            n=N,
            arm_w=ARM_W, arm_t=ARM_T,
        )
    except ValueError as exc:
        print("\n[参数不合法] " + str(exc) + "\n")
        return 1

    parts = aircraft.build_parts(params)
    assy = aircraft.build_assembly(params, parts)
    info = aircraft.summary(params, parts, assy)

    i, b, f, pp = info["input"], info["body"], info["frame"], info["prop"]
    print("=" * 64)
    print(f"输入：机身长 {i['L']:g}   最大直径 {i['d']:g}   轴距 {i['wheelbase']:g}")
    print(f"机身：a={b['a']:g}  b={b['b']:g}  c={b['c']:g}   n={b['n']}   "
          f"艉锥角={b['theta_cone_deg']}°   壁厚 {b['t']} mm")
    print(f"机架：臂宽 {f['arm_w']:g}   臂厚 {f['arm_t']}   中心盘 φ{f['ring_od']:g}   "
          f"电机座 φ{f['pad_d']:g}   位置 x={f['x_top']:g}~{f['x_bottom']:g}")
    print(f"桨叶：φ{pp['prop_d']:g}   相邻间隙 {pp['adjacent_clearance_mm']:g}   "
          f"桨-机身间隙 {pp['body_clearance_mm']:g}   (最小轴距 {pp['min_wheelbase_mm']:g})")
    print("满足结构要求")
    print(f"体积：机身 {info['volume_mm3']['body']:,.0f} + 机架 {info['volume_mm3']['frame']:,.0f}"
          f" + 电机 {info['volume_mm3']['motors']:,.0f} = {info['volume_mm3']['total']:,.0f} mm³")
    md = info.get("mass_detail_g", {})
    print(f"质量 {info['mass_g']:.1f} g  （结构 {md.get('structure', 0):.1f} g PLA + "
          f"电机 {md.get('motors', 0):.1f} g）   包围盒 "
          f"{' × '.join(str(v) for v in info['bbox_mm'])} mm")
    print(f"实体 {info['solids']}   isValid={info['valid']}")
    print("=" * 64)

    if EXPORT:
        files = aircraft.export_assembly(assy, EXPORT_STEM, stl=True)
        print("-> " + "  ".join(files))

    if SHOW:
        aircraft.show_in_viewer(parts, SHOW_WHAT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
