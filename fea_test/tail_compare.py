# -*- coding: utf-8 -*-
"""Myring 三次尾 vs 直锥尾：轮廓与指标对比"""
import sys
sys.path.insert(0, r"D:\vscodeProject\crm")

import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

import aircraft
import myring_body_p as mb

L, d = 500.0, 100.0
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=150)

for c_ratio, ls in ((0.175, "-"), (0.30, "--")):
    for mode, color in (("myring", "#1f77b4"), ("cone", "#d62728")):
        p = mb.make_params(L=L, d=d, a_ratio=0.225, c_ratio=c_ratio, n=2.0,
                           theta_deg=15.0, tail_mode=mode)
        xs = np.linspace(p["a"] + p["b"], L, 300)
        rs = np.array([mb.radius(p, x) for x in xs])
        label = f"{'Myring' if mode=='myring' else '直锥'}  Kc={c_ratio:g}（θ={p['theta_deg']:.1f}°）"
        axes[0].plot(xs - (p["a"] + p["b"]), rs, ls, color=color, label=label)
        sl = np.array([abs(mb._slope(p, x)) for x in xs])
        axes[1].plot(xs - (p["a"] + p["b"]), np.degrees(np.arctan(sl)),
                     ls, color=color, label=label)

axes[0].set_xlabel("距尾部起点 w (mm)")
axes[0].set_ylabel("母线半径 r (mm)")
axes[0].set_title("尾部母线：Myring 三次式 vs 直锥")
axes[0].legend(fontsize=7)
axes[0].grid(alpha=0.3)

axes[1].set_xlabel("w (mm)")
axes[1].set_ylabel("局部去流角 (°)")
axes[1].set_title("局部去流角沿尾部的变化")
axes[1].legend(fontsize=7)
axes[1].grid(alpha=0.3)

plt.tight_layout()
out = r"D:\vscodeProject\crm\out\tail_cone_vs_myring.png"
fig.savefig(out, bbox_inches="tight")
print("->", out)

# 指标对比
print(f"\n{'构型':<26}{'机身体积':>12}{'机身质量':>10}{'尾角':>8}{'最最大局部角':>12}")
print("-" * 72)
for c_ratio in (0.175, 0.30):
    for mode in ("myring", "cone"):
        p = mb.make_params(L=L, d=d, a_ratio=0.225, c_ratio=c_ratio, n=2.0,
                           theta_deg=15.0, tail_mode=mode)
        body = mb.build_body(p)
        info = mb.summary(p, body)
        rep = mb.tail_slope_report(p)
        name = f"{'Myring' if mode=='myring' else '直锥'} Kc={c_ratio:g}"
        print(f"{name:<26}{info['volume_mm3']:>12.0f}{info['mass_g']:>10.1f}"
              f"{p['theta_deg']:>7.1f}°{rep['max_local_angle_deg']:>11.1f}°")
