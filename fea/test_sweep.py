# -*- coding: utf-8 -*-
"""验证：机架实体能否用扫掠六面体（VSWEEP）划分 —— 薄壁机身之外唯一可行的实体网格路线。"""
import os
import time

os.environ.setdefault("AWP_ROOT252", r"D:\Program Files\ANSYS Inc\v252")

from ansys.mapdl.core import launch_mapdl

CASE = r"D:\vscodeProject\crm\out\fea_cases\case000"
WORK = os.path.join(CASE, "run_sweep")
os.makedirs(WORK, exist_ok=True)


def try_mesh(mapdl, label, setup):
    t0 = time.time()
    try:
        mapdl.clear()
        mapdl.run("FINISH")
        mapdl.aux15()
        mapdl.parain(os.path.join(CASE, "frame"), "x_t")
        mapdl.run("FINISH")
        mapdl.prep7()
        nv = int(mapdl.get_value(entity="VOLU", item1="COUNT"))
        mapdl.et(1, "SOLID186")
        mapdl.mp("EX", 1, 3500.0)
        mapdl.mp("PRXY", 1, 0.35)
        mapdl.mp("DENS", 1, 1.24e-9)
        setup(mapdl)
        nn = int(mapdl.get_value(entity="NODE", item1="COUNT"))
        ne = int(mapdl.get_value(entity="ELEM", item1="COUNT"))
        print(f"[OK]   {label}: vol={nv} node={nn} elem={ne} {time.time()-t0:.0f}s", flush=True)
        return nn
    except Exception as e:
        brief = str(e).splitlines()
        brief = " / ".join(x.strip() for x in brief if x.strip())[-300:]
        print(f"[FAIL] {label}: {brief}", flush=True)
        return -1


def main():
    mapdl = launch_mapdl(run_location=WORK, jobname="sw", nproc=4,
                         override=True, loglevel="ERROR", cleanup_on_exit=True)
    try:
        # 1) 自动扫掠
        def s1(m):
            m.smrtsize(4)
            m.mshape(1, "3D")
            m.vsweep("ALL")
        try_mesh(mapdl, "vsweep ALL + smrtsize4", s1)

        # 2) 先划分源面为四边形，再扫掠
        def s2(m):
            m.mshape(0, "2D")
            m.mshkey(0)
            m.smrtsize(4)
            m.vsweep("ALL")
        try_mesh(mapdl, "vsweep ALL + 2D quad", s2)

        # 3) 固定尺寸扫掠
        def s3(m):
            m.mshape(0, "2D")
            m.mshkey(0)
            m.esize(3.0)
            m.vsweep("ALL")
        try_mesh(mapdl, "vsweep ALL + esize3", s3)
    finally:
        try:
            mapdl.exit()
        except Exception:
            pass


if __name__ == "__main__":
    main()
