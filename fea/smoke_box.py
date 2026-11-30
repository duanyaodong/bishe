# -*- coding: utf-8 -*-
"""最小诊断：同样的「实体 + 固定面 + 集中力 + ACEL」流程，换成规则方块，看能否求解。
   能解 → 框架与 MAPDL 环境没问题，问题在机架几何/网格；
   不能解 → 问题在调用方式或环境。"""
import os
import time

os.environ.setdefault("AWP_ROOT252", r"D:\Program Files\ANSYS Inc\v252")
import numpy as np
from ansys.mapdl.core import launch_mapdl

WORK = r"D:\vscodeProject\crm\out\smoke_box"
os.makedirs(WORK, exist_ok=True)
for f in os.listdir(WORK):
    try:
        os.remove(os.path.join(WORK, f))
    except Exception:
        pass

m = launch_mapdl(run_location=WORK, jobname="smk", nproc=2,
                 override=True, loglevel="ERROR", cleanup_on_exit=True)
try:
    m.clear(); m.prep7()
    m.et(1, "SOLID185")
    m.mp("EX", 1, 3500.0); m.mp("PRXY", 1, 0.35); m.mp("DENS", 1, 1.24e-9)
    m.block(0, 100, -50, 50, -7.5, 7.5)
    m.mshape(1, "3D"); m.smrtsize(4)
    m.vmesh("ALL")
    nn = int(m.get_value(entity="NODE", item1="COUNT"))
    ne = int(m.get_value(entity="ELEM", item1="COUNT"))
    print(f"mesh: nodes={nn} elems={ne}", flush=True)

    # 固定 x=0 面
    m.nsel("S", "LOC", "X", -0.01, 0.01)
    nf = int(m.get_value(entity="NODE", item1="COUNT"))
    m.d("ALL", "ALL", 0.0)
    print(f"fixed nodes={nf}", flush=True)
    m.allsel()

    # 自由端四个角加 -X 力（总 4 N）
    m.nsel("S", "LOC", "X", 99.99, 100.01)
    m.nsel("R", "LOC", "Y", 40, 50)
    nl = int(m.get_value(entity="NODE", item1="COUNT"))
    m.f("ALL", "FX", -4.0 / max(nl, 1))
    print(f"load nodes={nl} each={-4.0/max(nl,1):.4f}", flush=True)
    m.allsel()

    m.acel(-9810.0, 0.0, 0.0)
    m.finish(); m.slashsolu(); m.antype("STATIC")
    t0 = time.time()
    m.solve()
    print(f"solve ok {time.time()-t0:.1f}s", flush=True)
    m.finish()

    m.post1(); m.set("LAST")
    disp = np.asarray(m.post_processing.nodal_displacement("NORM"))
    eqv = np.asarray(m.post_processing.nodal_eqv_stress())
    print(f"u_max = {disp.max():.6f} mm    sigma_max = {eqv.max():.4f} MPa", flush=True)
except Exception as e:
    print("[FAIL]", str(e)[:800], flush=True)
finally:
    try:
        m.exit()
    except Exception:
        pass
