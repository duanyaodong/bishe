"""PyMAPDL 连通性 + 静力学最小算例验证"""
import os
import time

os.environ.setdefault("AWP_ROOT252", r"D:\Program Files\ANSYS Inc\v252")

from ansys.mapdl.core import launch_mapdl

t0 = time.time()
print("[1] 启动 MAPDL ...", flush=True)
mapdl = launch_mapdl(
    run_location=r"D:\vscodeProject\crm\fea_test\pymapdl_run",
    jobname="t1",
    nproc=4,
    override=True,
    loglevel="ERROR",
    cleanup_on_exit=False,
)
print(f"[2] 已连接，耗时 {time.time() - t0:.1f}s", flush=True)
print("    MAPDL 版本:", mapdl.version, flush=True)

# 清空、做一个小悬臂梁
mapdl.clear()
mapdl.prep7()
mapdl.et(1, "SOLID186")
mapdl.mp("EX", 1, 2.1e5)      # 钢, MPa
mapdl.mp("PRXY", 1, 0.3)
mapdl.block(0, 100, 0, 10, 0, 10)
mapdl.esize(4)
mapdl.vmesh("ALL")

# 固定 x=0 面
mapdl.nsel("S", "LOC", "X", 0)
mapdl.d("ALL", "ALL")
# 自由端 x=100 面加 1000 N 向下（按节点数均分）
mapdl.nsel("S", "LOC", "X", 100)
ncnt = int(mapdl.get_value(entity="NODE", item1="COUNT"))
mapdl.f("ALL", "FZ", -1000.0 / ncnt)
print(f"    自由端节点 {ncnt} 个，每节点 {1000.0 / ncnt:.2f} N", flush=True)
mapdl.nsel("ALL")

mapdl.finish()
mapdl.slashsolu()
mapdl.antype("STATIC")
mapdl.solve()
mapdl.finish()

# 后处理：最大位移、最大应力
mapdl.post1()
mapdl.set("LAST")
disp = mapdl.post_processing.nodal_displacement("NORM")
print(f"[3] 节点数={disp.size}  最大位移={disp.max():.4f} mm", flush=True)

eqv = mapdl.post_processing.nodal_eqv_stress()
print(f"[4] 最大等效应力={eqv.max():.2f} MPa", flush=True)

# 用 pyansys 的通用结果接口（批量仿真里更常用）
res = mapdl.result
nnum, disp2 = res.nodal_displacement(0)
print(f"[5] Result 接口 OK: 节点 {nnum.size}，ux 最大 {abs(disp2[:, 0]).max():.4f} mm", flush=True)

mapdl.exit()
print(f"[6] 全流程完成，总耗时 {time.time() - t0:.1f}s", flush=True)
