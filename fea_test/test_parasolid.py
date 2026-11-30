"""验证完整链路：Parasolid 导入 -> 网格 -> 静力求解 -> 结果回收"""
import os, time, traceback

os.environ.setdefault("AWP_ROOT252", r"D:\Program Files\ANSYS Inc\v252")
import numpy as np
from ansys.mapdl.core import launch_mapdl

WORK = r"D:\vscodeProject\crm\fea_test\parasolid_run"
os.makedirs(WORK, exist_ok=True)

t0 = time.time()
mapdl = launch_mapdl(run_location=WORK, jobname="ps", nproc=4,
                     override=True, loglevel="ERROR", cleanup_on_exit=True)
print(f"[1] 连接 {time.time()-t0:.1f}s", flush=True)

try:
    mapdl.clear()
    mapdl.run("FINISH")
    mapdl.aux15()
    t1 = time.time()
    mapdl.parain(r"D:\vscodeProject\crm\fea_test\m1\aircraft", "x_t")
    print(f"[2] ~PARAIN {time.time()-t1:.1f}s", flush=True)

    mapdl.run("FINISH")
    mapdl.prep7()
    nv = int(mapdl.get_value(entity="VOLU", item1="COUNT"))
    print(f"[3] 实体数 = {nv}", flush=True)

    # 材料：PLA，E=3.5 GPa=3500 MPa，ν=0.35
    mapdl.et(1, "SOLID186")
    mapdl.mp("EX", 1, 3500.0)
    mapdl.mp("PRXY", 1, 0.35)
    mapdl.smrtsize(5)
    mapdl.mshape(1, "3D")
    t2 = time.time()
    mapdl.vmesh("ALL")
    nn = int(mapdl.get_value(entity="NODE", item1="COUNT"))
    ne = int(mapdl.get_value(entity="ELEM", item1="COUNT"))
    print(f"[4] 网格 {time.time()-t2:.1f}s  节点 {nn} 单元 {ne}", flush=True)

    nodes = mapdl.mesh.nodes
    xmin, xmax = nodes[:, 0].min(), nodes[:, 0].max()
    print(f"[5] 轴向包围 {xmin:.1f} ~ {xmax:.1f} mm", flush=True)

    # 固定尾部，头部端面加 500 N 竖向载荷（只验证流程能跑通）
    mapdl.nsel("S", "LOC", "X", xmin)
    mapdl.d("ALL", "ALL")
    mapdl.nsel("S", "LOC", "X", xmax)
    ncnt = int(mapdl.get_value(entity="NODE", item1="COUNT"))
    mapdl.f("ALL", "FZ", -500.0 / max(ncnt, 1))
    mapdl.nsel("ALL")
    print(f"[6] 固定端 x={xmin:.1f}，加载端 x={xmax:.1f} 节点 {ncnt}", flush=True)

    mapdl.finish()
    mapdl.slashsolu()
    mapdl.antype("STATIC")
    t3 = time.time()
    mapdl.solve()
    print(f"[7] 求解 {time.time()-t3:.1f}s", flush=True)
    mapdl.finish()

    mapdl.post1()
    mapdl.set("LAST")
    disp = mapdl.post_processing.nodal_displacement("NORM")
    eqv = mapdl.post_processing.nodal_eqv_stress()
    print(f"[8] 最大位移 {disp.max():.3f} mm  最大等效应力 {eqv.max():.2f} MPa", flush=True)
    print("[9] 全链路 OK", flush=True)
except Exception:
    traceback.print_exc()
finally:
    try:
        mapdl.exit()
    except Exception:
        pass
print(f"总耗时 {time.time()-t0:.1f}s", flush=True)
