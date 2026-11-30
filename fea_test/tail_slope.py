# -*- coding: utf-8 -*-
"""分析 Myring 尾部母线的斜率单调性与拐点"""
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

L, d = 500.0, 100.0
Ka, Kc = 0.225, 0.175
a, c = Ka * L, Kc * L
b = L - a - c
R = d / 2.0

print(f"L={L} d={d} a={a} b={b} c={c}  R={R}")
print(f"临界角 arctan(0.75·d/c) = {math.degrees(math.atan(0.75*d/c)):.1f}°\n")

print(f"{'θ(°)':>6}{'A':>12}{'B':>14}{'拐点w*':>10}{'|r′|max':>10}{'局部最大角':>12}{'单调?':>8}")
print("-" * 76)
rows = []
for theta in (10, 15, 20, 24, 30, 40.6, 45):
    k = math.tan(math.radians(theta))
    A = 3 * d / (2 * c ** 2) - k / c
    B = d / c ** 3 - k / c ** 2
    wstar = A / (3 * B) if B != 0 else float("inf")
    n_scan = 2000
    w = np.linspace(0, c, n_scan)
    slope = -2 * A * w + 3 * B * w ** 2
    imax = int(np.argmax(np.abs(slope)))
    mono = "是" if wstar >= c else "否"
    rows.append((theta, w, R - A * w ** 2 + B * w ** 3, slope, wstar))
    print(f"{theta:>6.1f}{A:>12.6f}{B:>14.8f}{wstar:>10.1f}"
          f"{abs(slope[imax]):>10.4f}{math.degrees(math.atan(abs(slope[imax]))):>11.1f}°{mono:>8}")

# 图：剖面 + 斜率
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=150)
for theta, w, r, slope, wstar in rows:
    if theta not in (10, 15, 24, 45):
        continue
    label = f"θ={theta:g}°"
    axes[0].plot(w, r, label=label)
    axes[1].plot(w, np.degrees(np.arctan(np.abs(slope))), label=label)

axes[0].set_xlabel("距尾部起点的轴向距离 w (mm)")
axes[0].set_ylabel("母线半径 r (mm)")
axes[0].set_title("Myring 尾部母线（c=87.5 mm）")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].set_xlabel("w (mm)")
axes[1].set_ylabel("母线切线与轴线夹角 (°)")
axes[1].set_title("局部去流角沿尾部的变化（斜率绝对值）")
axes[1].legend()
axes[1].grid(alpha=0.3)

# 标出 θ=15° 的拐点
k = math.tan(math.radians(15))
A = 3 * d / (2 * c ** 2) - k / c
B = d / c ** 3 - k / c ** 2
ws = A / (3 * B)
axes[1].axvline(ws, ls="--", c="k", lw=0.8)
axes[1].annotate(f"θ=15° 反弯点\nw*={ws:.1f} mm", xy=(ws, 1), xytext=(ws + 6, 28),
                 arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=8)

plt.tight_layout()
out = r"D:\vscodeProject\crm\out\tail_slope.png"
fig.savefig(out, bbox_inches="tight")
print("\n->", out)
