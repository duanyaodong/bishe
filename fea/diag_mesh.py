# -*- coding: utf-8 -*-
"""诊断：Parasolid 导入后到底有几个体、各自体积、VLSCALE 是否全部生效、网格是否连通。"""
import os

os.environ.setdefault("AWP_ROOT252", r"D:\Program Files\ANSYS Inc\v252")
from ansys.mapdl.core import launch_mapdl

XT = r"D:\vscodeProject\crm\out\batch\case0000\frame"
WORK = r"D:\vscodeProject\crm\out\diag_mesh"
os.makedirs(WORK, exist_ok=True)
for f in os.listdir(WORK):
    try:
        os.remove(os.path.join(WORK, f))
    except Exception:
        pass

m = launch_mapdl(run_location=WORK, jobname="dg", nproc=2,
                 override=True, loglevel="ERROR", cleanup_on_exit=True)
try:
    m.clear()
    m.prep7()
    m.aux15()
    m.parain(XT, "x_t")
    m.run("FINISH")
    m.prep7()

    nv = int(m.get_value(entity="VOLU", item1="COUNT"))
    print(f"volumes after PARAIN = {nv}", flush=True)
    for i in range(1, nv + 1):
        try:
            print(f"  vol{i} volume = {m.get_value('VOLU', i, 'VOLU'):.12f}", flush=True)
        except Exception as e:
            print(f"  vol{i} ERR {str(e)[:80]}", flush=True)

    m.run("VLSCALE,ALL,,,1000,1000,1000")
    m.run("FINISH")
    m.prep7()
    print("after VLSCALE:", flush=True)
    for i in range(1, nv + 1):
        try:
            print(f"  vol{i} volume = {m.get_value('VOLU', i, 'VOLU'):.3f}", flush=True)
        except Exception as e:
            print(f"  vol{i} ERR {str(e)[:80]}", flush=True)

    m.et(1, "SOLID187")
    m.mshape(1, "3D")
    m.smrtsize(4)
    m.vmesh("ALL")
    m.run("NUMMRG,NODE,1e-4")
    m.run("NUMCMP,NODE")
    ne = int(m.get_value(entity="ELEM", item1="COUNT"))
    nn = int(m.get_value(entity="NODE", item1="COUNT"))
    print(f"mesh: nodes={nn} elems={ne}", flush=True)

    m.allsel()
    m.esel("S", "ELEM", vmin=1, vmax=1)
    prev = 1
    cur = 1
    for _ in range(50):
        m.run("ESLN,S,1,ALL")
        cur = int(m.get_value(entity="ELEM", item1="COUNT"))
        if cur == prev:
            break
        prev = cur
    print(f"connectivity: {cur}/{ne} = {100.0*cur/max(ne,1):.1f}%", flush=True)

    coords = m.mesh.nodes
    print("bbox x:", round(coords[:, 0].min(), 2), "~", round(coords[:, 0].max(), 2))
    print("bbox y:", round(coords[:, 1].min(), 2), "~", round(coords[:, 1].max(), 2))
    print("bbox z:", round(coords[:, 2].min(), 2), "~", round(coords[:, 2].max(), 2))
except Exception as e:
    print("[FAIL]", str(e)[:800], flush=True)
finally:
    try:
        m.exit()
    except Exception:
        pass
