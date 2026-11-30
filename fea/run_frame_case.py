# -*- coding: utf-8 -*-
"""
run_frame_case.py —— 单例：纯机架 + 固定中心盘 + 四电机净力（方案 A）
================================================================================
载荷与边界（2026-11-22 定稿）：
  · 只导入机架实体（机身上下段已移除，用固定约束代替）
  · 中心盘（x∈[x_top,x_bottom], r<50）全固定
  · 四个电机座中心各加**净力** F_net = T_each − G_motor ≈ 2.379 N，方向 −X
       T_total = k · m_total · g   （m_total = 7 子模型合计 742.37 g，不是 FEA 模型质量）
  · 机架自重：全局 ACEL，惯性力 +X
  · 校验：约束反力应 ≈ 4·F_net − G_frame = 6.813 N

单位：mm-N-MPa-t（PLA E=3500, ν=0.35, ρ=1.24e-9）
"""

import argparse
import json
import math
import os
import time
import traceback

import numpy as np

os.environ.setdefault("AWP_ROOT252", r"D:\Program Files\ANSYS Inc\v252")

PLA_E, PLA_NU, PLA_RHO = 3500.0, 0.35, 1.24e-9
G_ACC = 9810.0
K_HOVER = 1.5

# 7 子模型质量（assembly7.py 输出，g）
M_TOTAL_G = 742.37
M_FRAME_G = 275.43
M_MOTOR_EACH_G = 35.90


def run(xt_frame, run_dir, *, L=500.0, d=100.0, a_ratio=0.225, c_ratio=0.175,
        arm_t=15.0, wheelbase=230.0, mass_total_g=M_TOTAL_G,
        mass_frame_g=M_FRAME_G, motor_each_g=M_MOTOR_EACH_G, k=K_HOVER,
        frame_smrtsize=4, nproc=4, jobname="fr", mesh="sweep"):
    from ansys.mapdl.core import launch_mapdl

    os.makedirs(run_dir, exist_ok=True)
    out = {"ok": False, "mesh": mesh}
    t_all = time.time()

    a = a_ratio * L
    c = c_ratio * L
    b = L - a - c
    x_junc = a + b
    x_bottom = x_junc - 0.2 * b
    x_top = x_bottom - arm_t
    x_mid = 0.5 * (x_top + x_bottom)
    rm = wheelbase / 2.0
    r_ring = d / 2.0

    # 载荷预算
    T_total = k * (mass_total_g * 1e-6) * G_ACC     # N
    T_each = T_total / 4.0
    G_motor = motor_each_g * 1e-6 * G_ACC
    F_net = T_each - G_motor
    G_frame = mass_frame_g * 1e-6 * G_ACC
    expect_rf = 4.0 * F_net - G_frame
    out.update(x_top=round(x_top, 2), x_bottom=round(x_bottom, 2),
               mass_total_g=mass_total_g, T_total_N=round(T_total, 4),
               T_each_N=round(T_each, 4), G_motor_each_N=round(G_motor, 4),
               F_net_N=round(F_net, 4), G_frame_N=round(G_frame, 4),
               expect_reaction_N=round(expect_rf, 4))

    mapdl = launch_mapdl(run_location=run_dir, jobname=jobname, nproc=nproc,
                         override=True, loglevel="ERROR", cleanup_on_exit=True)
    try:
        mapdl.clear()
        mapdl.run("FINISH")
        mapdl.prep7()

        # ---------- 1) 几何 + 单位 ----------
        mapdl.aux15()
        mapdl.parain(os.path.splitext(xt_frame)[0], "x_t")
        mapdl.run("FINISH")
        mapdl.prep7()
        out["volumes"] = int(mapdl.get_value(entity="VOLU", item1="COUNT"))
        try:
            out["vol_before"] = round(float(mapdl.get_value("VOLU", 1, "VOLU")), 6)
        except Exception as e:
            out["vol_before"] = "err:%s" % str(e)[:60]
        mapdl.run("VLSCALE,ALL,,,1000,1000,1000")
        mapdl.run("FINISH")
        mapdl.prep7()
        try:
            out["vol_after"] = round(float(mapdl.get_value("VOLU", 1, "VOLU")), 2)
        except Exception as e:
            out["vol_after"] = "err:%s" % str(e)[:60]

        # ---------- 2) 网格 ----------
        mapdl.et(1, "SOLID186")
        mapdl.mp("EX", 1, PLA_E)
        mapdl.mp("PRXY", 1, PLA_NU)
        mapdl.mp("DENS", 1, PLA_RHO)
        mapdl.mshape(1, "3D")
        mapdl.smrtsize(int(frame_smrtsize))
        if mesh == "sweep":
            mapdl.vsweep("ALL")
        else:
            mapdl.vmesh("ALL")
        mapdl.run("NUMMRG,NODE,1e-4")
        mapdl.run("NUMCMP,NODE")
        n_node = int(mapdl.get_value(entity="NODE", item1="COUNT"))
        n_elem = int(mapdl.get_value(entity="ELEM", item1="COUNT"))
        out["nodes"], out["elems"] = n_node, n_elem

        # ---------- 3) 固定中心盘 ----------
        mapdl.allsel()
        mapdl.nsel("S", "LOC", "X", x_top - 0.5, x_bottom + 0.5)
        mapdl.nsel("R", "LOC", "Y", -r_ring - 0.5, r_ring + 0.5)
        mapdl.nsel("R", "LOC", "Z", -r_ring - 0.5, r_ring + 0.5)
        n_fix = int(mapdl.get_value(entity="NODE", item1="COUNT"))
        out["fixed_nodes"] = n_fix
        if n_fix == 0:
            raise RuntimeError("中心盘没有选中任何节点，检查 VLSCALE/坐标")
        mapdl.d("ALL", "ALL", 0.0)

        # ---------- 4) 四个电机座加载点 ----------
        centers = [(s1 * rm * math.cos(math.radians(45.0)),
                    s2 * rm * math.sin(math.radians(45.0)))
                   for s1 in (1, -1) for s2 in (1, -1)]
        hubs = []
        for cy, cz in centers:
            mapdl.allsel()
            mapdl.nsel("S", "LOC", "X", x_mid - 2.0, x_mid + 2.0)
            mapdl.nsel("R", "LOC", "Y", cy - 5.0, cy + 5.0)
            mapdl.nsel("R", "LOC", "Z", cz - 5.0, cz + 5.0)
            hub = int(mapdl.get_value("NODE", 0, "NUM", "MIN"))
            mapdl.allsel()
            hubs.append(hub)
        out["hubs"] = hubs
        if any(h <= 0 for h in hubs):
            raise RuntimeError(f"电机座加载点未找到：{hubs}")

        for hub in hubs:
            mapdl.f(int(hub), "FX", -F_net)

        mapdl.acel(-G_ACC, 0.0, 0.0)
        mapdl.allsel()

        # ---------- 5) 求解 ----------
        mapdl.finish()
        mapdl.slashsolu()
        mapdl.antype("STATIC")
        t0 = time.time()
        mapdl.solve()
        out["solve_s"] = round(time.time() - t0, 1)
        mapdl.finish()

        # ---------- 6) 后处理 ----------
        mapdl.post1()
        mapdl.set("LAST")
        disp = np.asarray(mapdl.post_processing.nodal_displacement("NORM"))
        eqv = np.asarray(mapdl.post_processing.nodal_eqv_stress())
        out["u_max_mm"] = round(float(disp.max()), 6)
        out["sigma_max_mpa"] = round(float(eqv.max()), 4)

        # 约束反力：把固定区选出来做 FSUM
        mapdl.allsel()
        mapdl.nsel("S", "LOC", "X", x_top - 0.5, x_bottom + 0.5)
        mapdl.nsel("R", "LOC", "Y", -r_ring - 0.5, r_ring + 0.5)
        mapdl.nsel("R", "LOC", "Z", -r_ring - 0.5, r_ring + 0.5)
        try:
            txt = mapdl.run("FSUM")
            out["fsum_tail"] = str(txt)[-500:]
        except Exception as e:
            out["fsum_tail"] = "err:%s" % str(e)[:200]
        mapdl.allsel()

        try:
            mapdl.run("*GET,TVOL,VOLU,0,VOLU")
            out["fe_vol"] = round(float(mapdl.parameters["TVOL"]), 2)
        except Exception:
            pass

        out["ok"] = True
        out["elapsed_s"] = round(time.time() - t_all, 1)
        return out
    except Exception:
        out["error"] = traceback.format_exc()[-1800:]
        out["elapsed_s"] = round(time.time() - t_all, 1)
        return out
    finally:
        try:
            mapdl.exit()
        except Exception:
            pass


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--xt-frame", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--L", type=float, default=500.0)
    ap.add_argument("--d", type=float, default=100.0)
    ap.add_argument("--a-ratio", type=float, default=0.225)
    ap.add_argument("--c-ratio", type=float, default=0.175)
    ap.add_argument("--arm-t", type=float, default=15.0)
    ap.add_argument("--wheelbase", type=float, default=230.0)
    ap.add_argument("--mass-total-g", type=float, default=M_TOTAL_G)
    ap.add_argument("--mass-frame-g", type=float, default=M_FRAME_G)
    ap.add_argument("--motor-each-g", type=float, default=M_MOTOR_EACH_G)
    ap.add_argument("--k", type=float, default=K_HOVER)
    ap.add_argument("--frame-smrtsize", type=int, default=4)
    ap.add_argument("--mesh", default="sweep", choices=["sweep", "tet"])
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    res = run(args.xt_frame, args.run_dir, L=args.L, d=args.d,
              a_ratio=args.a_ratio, c_ratio=args.c_ratio, arm_t=args.arm_t,
              wheelbase=args.wheelbase, mass_total_g=args.mass_total_g,
              mass_frame_g=args.mass_frame_g, motor_each_g=args.motor_each_g,
              k=args.k, frame_smrtsize=args.frame_smrtsize, nproc=args.nproc,
              mesh=args.mesh)
    txt = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt)
    print(txt)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
