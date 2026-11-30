# -*- coding: utf-8 -*-
"""测试批量建节点/单元的几种方式：/INPUT 相对路径 vs N 命令循环。"""
import os
import time

os.environ.setdefault("AWP_ROOT252", r"D:\Program Files\ANSYS Inc\v252")
from ansys.mapdl.core import launch_mapdl

WORK = r"D:\vscodeProject\crm\out\fea_cases\case000\run_io"
os.makedirs(WORK, exist_ok=True)

lines = ["NBLOCK,6,SOLID"]
for i in range(1, 201):
    lines.append(f"{i},{i*0.5:.4f},{(i%10)*2:.4f},{(i%7)*3:.4f},0,0,0")
lines.append("N,R5.3,LOC,-1")
inp = os.path.join(WORK, "n1.inp")
open(inp, "w").write("\n".join(lines) + "\n")

m = launch_mapdl(run_location=WORK, jobname="io", nproc=2, override=True,
                 loglevel="ERROR", cleanup_on_exit=True)
try:
    m.clear(); m.prep7()

    t0 = time.time()
    m.input("n1.inp")                       # 相对路径
    n1 = int(m.get_value(entity="NODE", item1="COUNT"))
    print(f"[A] input(rel) nodes={n1} {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    m.input(inp)                            # 绝对路径
    n2 = int(m.get_value(entity="NODE", item1="COUNT"))
    print(f"[B] input(abs) nodes={n2} {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    for i in range(1000, 1300):
        m.n(i, 1.0, 2.0, 3.0)
    n3 = int(m.get_value(entity="NODE", item1="COUNT"))
    print(f"[C] N loop 300 nodes={n3} {time.time()-t0:.1f}s", flush=True)

    # 单元
    t0 = time.time()
    m.et(1, "SHELL181"); m.sectype(1, "SHELL"); m.secdata(2.0)
    for i in range(1, 20):
        q = [i, i+1, i+21, i+20]
        if max(q) <= n1:
            m.e(*q)
    ne = int(m.get_value(entity="ELEM", item1="COUNT"))
    print(f"[D] E loop nodes -> elems={ne} {time.time()-t0:.1f}s", flush=True)
finally:
    try:
        m.exit()
    except Exception:
        pass
