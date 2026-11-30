# -*- coding: utf-8 -*-
"""分步诊断混合模型卡在哪一步（每一步都 flush 打印 + 计时）。"""
import math
import os
import time

import numpy as np

os.environ.setdefault("AWP_ROOT252", r"D:\Program Files\ANSYS Inc\v252")
from ansys.mapdl.core import launch_mapdl

CASE = r"D:\vscodeProject\crm\out\fea_cases\case000"
WORK = os.path.join(CASE, "run_diag")
os.makedirs(WORK, exist_ok=True)
XT = os.path.join(CASE, "frame")

T = time.time()


def say(msg):
    print(f"[{time.time()-T:7.1f}s] {msg}", flush=True)


def body_radius(x, L=500.0, d=100.0, a_ratio=0.225, c_ratio=0.175, n=2.0):
    a, c = a_ratio * L, c_ratio * L
    b = L - a - c
    R = d / 2.0
    x = min(max(x, 0.0), L)
    if x <= a:
        q = 1.0 - ((x - a) / a) ** 2
        return R * q ** (1.0 / n) if q > 0 else 0.0
    if x <= a + b:
        return R
    return max(0.0, R * (1.0 - (x - a - b) / c))


def main():
    m = launch_mapdl(run_location=WORK, jobname="dg", nproc=4,
                     override=True, loglevel="ERROR", cleanup_on_exit=True)
    say("launched")
    try:
        m.clear(); m.run("FINISH"); m.prep7()
        m.aux15(); m.parain(XT, "x_t"); m.run("FINISH"); m.prep7()
        say(f"parain ok, vols={int(m.get_value(entity='VOLU', item1='COUNT'))}")

        m.et(1, "SOLID186")
        m.mp("EX", 1, 3500.0); m.mp("PRXY", 1, 0.35); m.mp("DENS", 1, 1.24e-9)
        m.mshape(1, "3D"); m.smrtsize(4)
        m.vsweep("ALL")
        say(f"vsweep ok, nodes={int(m.get_value(entity='NODE', item1='COUNT'))}")

        n_fr = int(m.get_value(entity="NODE", item1="COUNT"))
        m.et(2, "SHELL181"); m.sectype(1, "SHELL"); m.secdata(2.0)

        n_ax, n_circ = 40, 32
        x_top, x_bottom, L = 337.5, 352.5, 500.0
        rows, lines = [], ["NBLOCK,6,SOLID"]
        nid = n_fr + 1
        segs = [(0.0, x_top), (x_bottom, L)]
        ids = []
        for (x0, x1) in segs:
            grid = np.zeros((n_ax + 1, n_circ), dtype=int)
            for i in range(n_ax + 1):
                x = x0 + (x1 - x0) * i / n_ax
                r = max(body_radius(x) - 1.0, 0.0)
                for j in range(n_circ):
                    th = 2 * math.pi * j / n_circ
                    grid[i, j] = nid
                    lines.append(f"{nid},{x:.5f},{-r*math.cos(th):.5f},{r*math.sin(th):.5f},0,0,0")
                    nid += 1
            ids.append(grid)
        lines.append("N,R5.3,LOC,-1")
        for grid in ids:
            for i in range(n_ax):
                for j in range(n_circ):
                    j2 = (j + 1) % n_circ
                    a1, a2 = grid[i, j], grid[i, j2]
                    b1, b2 = grid[i + 1, j2], grid[i + 1, j]
                    if a1 == a2 or b1 == b2:
                        continue
                    lines.append(f"E,{a1},{a2},{b1},{b2}")
        p = os.path.join(WORK, "sh.inp")
        open(p, "w").write("\n".join(lines) + "\n")
        say(f"inp written {len(lines)} lines")
        m.input(p)
        say(f"input ok, nodes={int(m.get_value(entity='NODE', item1='COUNT'))} "
            f"elems={int(m.get_value(entity='ELEM', item1='COUNT'))}")

        m.numcmp("NODE")
        say("numcmp ok")

        # CEINTF
        for xp, grid in ((x_top, ids[0][-1, :]), (x_bottom, ids[1][0, :])):
            m.nsel("S", "NODE", vmin=int(grid.min()), vmax=int(grid.max()))
            m.esel("S", "TYPE", "", 1)
            m.esel("R", "CENT", "X", xp - 3.0, xp + 3.0)
            say(f"before ceintf x={xp}")
            m.ceintf(2.0, "UX", "UY", "UZ")
            say(f"ceintf done x={xp}")
            m.allsel()
        say("all ceintf ok")
    finally:
        try:
            m.exit()
        except Exception:
            pass


if __name__ == "__main__":
    main()
