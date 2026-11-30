"""在同一个 MAPDL 会话里试几种网格策略，看能否绕过拓扑问题"""
import os, time, traceback

os.environ.setdefault("AWP_ROOT252", r"D:\Program Files\ANSYS Inc\v252")
from ansys.mapdl.core import launch_mapdl

WORK = r"D:\vscodeProject\crm\fea_test\meshvar_run"
os.makedirs(WORK, exist_ok=True)
XT = r"D:\vscodeProject\crm\fea_test\m1\aircraft"

mapdl = launch_mapdl(run_location=WORK, jobname="mv", nproc=2,
                     override=True, loglevel="ERROR", cleanup_on_exit=True)

STRATS = [
    ("A smrt6 带中节点", ["mapdl.smrtsize(6)", "mapdl.mshape(1,'3D')"]),
    ("B smrt6 无中节点", ["mapdl.smrtsize(6)", "mapdl.mshape(1,'3D')", "mapdl.run('MSAVE,OFF')"]),
    ("C esize10", ["mapdl.mshape(1,'3D')", "mapdl.esize(10)"]),
    ("D smrt6 SHPP,OFF", ["mapdl.smrtsize(6)", "mapdl.mshape(1,'3D')", "mapdl.run('SHPP,OFF')"]),
    ("E smrt2 很细", ["mapdl.smrtsize(2)", "mapdl.mshape(1,'3D')"]),
]

try:
    for name, setup in STRATS:
        t0 = time.time()
        try:
            mapdl.clear()
            mapdl.run("FINISH")
            mapdl.aux15()
            mapdl.parain(XT, "x_t")
            mapdl.run("FINISH")
            mapdl.prep7()
            mapdl.et(1, "SOLID186")
            mapdl.mp("EX", 1, 3500.0)
            mapdl.mp("PRXY", 1, 0.35)
            for s in setup:
                eval(s)
            nv = int(mapdl.get_value(entity="VOLU", item1="COUNT"))
            mapdl.vmesh("ALL")
            nn = int(mapdl.get_value(entity="NODE", item1="COUNT"))
            ne = int(mapdl.get_value(entity="ELEM", item1="COUNT"))
            print(f"[OK] {name}: 实体{nv} 节点{nn} 单元{ne} 用时{time.time()-t0:.0f}s", flush=True)
        except Exception as e:
            msg = str(e).splitlines()
            brief = " / ".join([m.strip() for m in msg if "ERROR" in m or "cannot" in m or "share" in m or "failure" in m][:3])
            print(f"[FAIL] {name}: {brief[:220]}", flush=True)
finally:
    try:
        mapdl.exit()
    except Exception:
        pass
