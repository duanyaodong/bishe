# -*- coding: utf-8 -*-
"""量化：机臂厚度 arm_t 对机架质量、机臂根部应力/变形的影响"""
import sys
sys.path.insert(0, r"D:\vscodeProject\crm")

import aircraft
import frame_p as fp

L, d, wb = 500.0, 100.0, 230.0
E = 3500.0          # MPa (PLA)
RHO = 1.24e-3       # g/mm^3
m0 = 0.8            # kg 基准质量
k = 1.5             # 悬停储备系数
g = 9.81
F_m = m0 * g * k / 4.0        # 单电机拉力 N
L_arm = wb / 2.0 - d / 2.0    # 机臂悬臂长度 mm（中心盘边缘 -> 电机轴）

params = aircraft.make_params(L=L, D=d, wheelbase=wb,
                              a_ratio=0.225, c_ratio=0.175, n=2.0,
                              arm_t=12.0, arm_w=21.0)
body, fpk = params["body"], params["frame"]

print(f"单电机拉力 F = {F_m:.3f} N   机臂悬臂 L = {L_arm:.1f} mm")
print(f"{'arm_t':>6} {'arm_w':>6} {'机架体积':>12} {'机架质量':>9} {'I':>10} {'σ根':>9} {'δ端':>9}")
print("-" * 78)

rows = []
for arm_t in (25.0, 12.0, 8.0, 6.0, 5.0):
    for arm_w in (21.0, 15.0):
        p = dict(fpk)
        p["arm_t"] = arm_t
        p["arm_w"] = arm_w
        p["x_top"] = p["x_bottom"] - arm_t
        try:
            f = fp.build_frame(p)
            vol = f.val().Volume()
            mass = vol * RHO
        except Exception as exc:
            print(f"{arm_t:6.1f} {arm_w:6.1f}  构建失败: {exc}")
            continue
        I = arm_w * arm_t ** 3 / 12.0
        c = arm_t / 2.0
        M = F_m * L_arm
        sigma = M * c / I
        delta = F_m * L_arm ** 3 / (3.0 * E * I)
        rows.append((arm_t, arm_w, vol, mass, sigma, delta))
        print(f"{arm_t:6.1f} {arm_w:6.1f} {vol:12.0f} {mass:9.1f} {I:10.0f} {sigma:9.3f} {delta:9.4f}")

print("\n说明：σ根、δ端 为悬臂梁估算（M=F·L，I=w·t³/12，δ=FL³/3EI），仅用于量级判断。")
