# -*- coding: utf-8 -*-
"""一维敏感性扫描：a_ratio / c_ratio / n / theta 对体积、质量的影响"""
import sys
sys.path.insert(0, r"D:\vscodeProject\crm")

import myring_body_p as mb

L, d = 500.0, 100.0
BASE = dict(a_ratio=0.25, c_ratio=0.25, n=1.6, theta_deg=24.0)

SCAN = {
    "a_ratio":   [0.20, 0.25, 0.30],
    "c_ratio":   [0.20, 0.25, 0.30],
    "n":         [1.5, 2.0, 2.5],
    "theta_deg": [15.0, 24.0, 35.0],
}

# 先看基准
p0 = mb.make_params(L=L, d=d, **BASE)
b0 = mb.build_body(p0)
s0 = mb.summary(p0, b0)
print("基准:", {k: s0[k] for k in ("volume_mm3", "mass_g", "bbox_mm") if k in s0})
print()

print(f"{'变量':<10}{'取值':>8}{'a':>8}{'b':>8}{'c':>8}{'体积mm3':>12}{'质量g':>10}{'相对体积':>10}")
print("-" * 78)
base_v = s0["volume_mm3"]

for var, levels in SCAN.items():
    for v in levels:
        kw = dict(BASE)
        kw[var] = v
        try:
            p = mb.make_params(L=L, d=d, **kw)
            b = mb.build_body(p)
            s = mb.summary(p, b)
        except Exception as exc:
            print(f"{var:<10}{v:>8}  构建失败: {exc}")
            continue
        rel = (s["volume_mm3"] - base_v) / base_v * 100.0
        print(f"{var:<10}{v:>8.2f}{p['a']:>8.1f}{p['b']:>8.1f}{p['c']:>8.1f}"
              f"{s['volume_mm3']:>12.0f}{s['mass_g']:>10.1f}{rel:>9.1f}%")
    print("-" * 78)
