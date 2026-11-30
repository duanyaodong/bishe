# -*- coding: utf-8 -*-
"""preview_assembly.py —— 总装预览图（整体 / 半边俯视 / 俯视）"""

import math
import os

os.environ.setdefault("MPLCONFIGDIR",
                      os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mplcache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import frame_wing as fw
import myring_body as mb

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def draw(ax, shapes, elev, azim, span=None, center=(0, 0, 0)):
    """shapes: [(shape, rgb)]"""
    for shape, color in shapes:
        verts, tris = shape.tessellate(0.4, 0.3)
        P = np.array([[v.x, v.y, v.z] for v in verts])
        mesh = P[np.array(tris)]
        e, a = math.radians(elev), math.radians(azim)
        view = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        n = np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        ln[ln == 0] = 1.0
        n = n / ln
        keep = n @ view > 0
        mesh, n = mesh[keep], n[keep]
        light = np.array([0.4, -0.5, 0.75]); light = light / np.linalg.norm(light)
        sh = 0.3 + 0.7 * np.clip(n @ light, 0, 1)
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


def main():
    p = fw.make_params()
    body = mb.build_body()
    frame = fw.build_frame(p)
    pods = fw.build_pods(p)
    parts = [(body.val(), (0.55, 0.72, 0.88)),
             (frame.val(), (0.72, 0.62, 0.42)),
             (pods.val(), (0.42, 0.68, 0.48))]

    fig = plt.figure(figsize=(16, 6.2), dpi=150)
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    draw(ax1, parts, 24, -58)
    ax1.set_title(f"总装：轴距 {p['wheelbase']:g}，机臂 {p['arm_w']:g}×{p['arm_t']:g}（等截面）",
                  fontsize=10)

    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    draw(ax2, parts, 26, -62, span=26, center=(42, 18, 0))
    ax2.set_title("局部：中心环 / 机臂 / 子弹头", fontsize=10)

    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    draw(ax3, parts, 0.001, 180)
    ax3.set_title("俯视（沿 -X 看）", fontsize=10)

    fig.savefig("out/assy_preview.png", bbox_inches="tight")
    print("-> out/assy_preview.png")


if __name__ == "__main__":
    main()
