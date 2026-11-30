"""验证 MAPDL 能否导入 CadQuery 导出的 IGES 薄壳几何并直接划分网格"""
import os, time, traceback

os.environ.setdefault("AWP_ROOT252", r"D:\Program Files\ANSYS Inc\v252")
from ansys.mapdl.core import launch_mapdl

WORK = r"D:\vscodeProject\crm\fea_test\iges_run"
os.makedirs(WORK, exist_ok=True)

t0 = time.time()
mapdl = launch_mapdl(run_location=WORK, jobname="imp", nproc=2,
                     override=True, loglevel="ERROR", cleanup_on_exit=True)
print(f"[1] 连接 {time.time()-t0:.1f}s  version={mapdl.version}", flush=True)

try:
    mapdl.clear()
    mapdl.run("FINISH")
    # IGES 导入在 /AUX15
    mapdl.aux15()
    mapdl.run("IOPTN,IGES,DEFAULT")
    r = mapdl.igesin(r"D:\vscodeProject\crm\fea_test\myring_shell", "igs")
    print("[2] IGESIN 返回:", (r or "").strip()[:300], flush=True)

    mapdl.run("FINISH")
    mapdl.prep7()
    nv = mapdl.get_value(entity="VOLU", item1="COUNT")
    print(f"[3] 导入后实体数(体) = {int(nv)}", flush=True)

    if int(nv) > 0:
        # 体体积校核：CadQuery 那边是 2473.3 mm^3
        vsum = mapdl.run("VSUM")
        print("[4] VSUM 输出片段:", " | ".join(str(vsum).splitlines()[-6:]), flush=True)

        # 试划分网格
        mapdl.smrtsize(4)
        mapdl.mshape(1, "3D")   # 四面体
        t1 = time.time()
        mapdl.vmesh("ALL")
        print(f"[5] VMESH 完成 {time.time()-t1:.1f}s", flush=True)
        nn = int(mapdl.get_value(entity="NODE", item1="COUNT"))
        ne = int(mapdl.get_value(entity="ELEM", item1="COUNT"))
        print(f"[6] 节点数={nn}  单元数={ne}", flush=True)
    else:
        print("[!] IGES 导入没有生成任何体", flush=True)
except Exception:
    print("[!] 出错:", flush=True)
    traceback.print_exc()
finally:
    try:
        mapdl.exit()
    except Exception:
        pass
print(f"总耗时 {time.time()-t0:.1f}s", flush=True)
