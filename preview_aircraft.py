# -*- coding: utf-8 -*-
"""preview_aircraft.py —— 整机预览图（整体 / 机身-机架接缝 / 俯视）"""

import math
import os

os.environ.setdefault("MPLCONFIGDIR",
                      os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mplcache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import aircraft

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def draw(ax, shapes, elev, azim, span=None, center=(0, 0, 0), tol=1.0):
    for shape, color in shapes:
        v, t = shape.tessellate(tol, 0.35)
        P = np.array([[q.x, q.y, q.z] for q in v])
        mesh = P[np.array(t)]
        e, a = math.radians(elev), math.radians(azim)
        view = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        n = np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        ln[ln == 0] = 1
        n = n / ln
        keep = n @ view > 0
        mesh, n = mesh[keep], n[keep]
        light = np.array([0.4, -0.45, 0.8]); light = light / np.linalg.norm(light)
        sh = 0.32 + 0.68 * np.clip(n @ light, 0, 1)
        ax.add_collection3d(Poly3DCollection(
            mesh, facecolor=np.clip(sh[:, None] * np.array(color), 0, 1),
            edgecolor="none", linewidth=0, antialiased=False))
        lo, hi = P.min(axis=0), P.max(axis=0)
        if span is None:
            rng = float((hi - lo).max()); c = (hi + lo) / 2
        else:
            rng = span * 2; c = np.array(center)
        ax.set_xlim(c[0] - rng / 2, c[0] + rng / 2)
        ax.set_ylim(c[1] - rng / 2, c[1] + rng / 2)
        ax.set_zlim(c[2] - rng / 2, c[2] + rng / 2)
        ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def main(L=300.0, d=60.0, wheelbase=250.0,
         a_ratio=0.225, c_ratio=0.175, n=2.0, arm_t=12.0, arm_w=20.0,
         out="out/aircraft_preview.png"):
    # 8 个设计变量必须显式给（建模层不再补默认值）；这里是预览脚本自带的示例点
    params = aircraft.make_params(L=L, D=d, wheelbase=wheelbase,
                                  a_ratio=a_ratio, c_ratio=c_ratio, n=n,
                                  arm_t=arm_t, arm_w=arm_w)
    parts = aircraft.build_parts(params)
    shapes = [(parts["body"].val(), (0.55, 0.72, 0.9)),
              (parts["frame"].val(), (0.9, 0.75, 0.25)),
              (parts["motors"].val(), (0.72, 0.32, 0.32))]

    fig = plt.figure(figsize=(16, 6), dpi=150)
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    draw(ax1, shapes, 20, -60)
    ax1.set_title(f"整机：L={L:g}  d={d:g}  轴距={wheelbase:g}", fontsize=10)

    x_mid = 0.5 * (params["frame"]["x_top"] + params["frame"]["x_bottom"])
    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    draw(ax2, shapes, 16, -70, span=d * 1.6, center=(x_mid, 0, 0), tol=0.1)
    ax2.set_title("机身/机架接缝（环顶替筒壁）", fontsize=10)

    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    draw(ax3, shapes, 0.001, 180)
    ax3.set_title("俯视（沿 -X 看）", fontsize=10)

    fig.savefig(out, bbox_inches="tight")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
