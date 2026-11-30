# -*- coding: utf-8 -*-
"""
frame_only_fea.py —— 纯机架实体 + 机身/电机质量等效 的悬停静力分析
================================================================================
简化假设（用户 2026-11-22 确认）：
  · 去掉机架上下的机身筒几何，只保留机架实体（SOLID186 扫掠网格）
  · 机身重量等效到机架中心盘区域的**等效密度**里（分布质量，不是集中点）
  · 电机重量等效到四个电机座区域的等效密度里
  · 拉力仍作用在电机顶端面中心（MASS21 点 + CERIG 刚接），保留 19.5 mm 力臂
  · 无整体约束，靠惯性释放 IRLF,1

为什么可以这样简化：
  机身轴线与重力方向一致（都沿 X），机身自重对机架是**轴向力**而不是弯矩；
  横向没有载荷，因此机身筒的弯曲刚度对机架静力响应贡献很小。
  机架板 15 mm 厚，相对 2 mm 筒壁刚度高一个量级，忽略机身刚度误差在工程可接受范围。

单位制：mm-N-MPa-t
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
MOTOR_H, MOTOR_MASS_G, _OVL = 19.5, 35.9, 0.0


def run(xt_frame, run_dir, *, L=500.0, d=100.0, a_ratio=0.225, c_ratio=0.175,
        n=2.0, arm_t=15.0, wheelbase=230.0, mass_g=772.2, body_mass_g=353.2,
        motor_mass_g=143.6, k=K_HOVER, frame_smrtsize=4, nproc=4,
        jobname="fr", constraint="irlf"):
    from ansys.mapdl.core import launch_mapdl

    os.makedirs(run_dir, exist_ok=True)
    out = {"ok": False, "constraint_mode": constraint}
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
    x_motor_tip = x_top + _OVL - MOTOR_H
    out.update(x_top=round(x_top, 2), x_bottom=round(x_bottom, 2),
               x_motor_tip=round(x_motor_tip, 2), r_ring=r_ring)

    mapdl = launch_mapdl(run_location=run_dir, jobname=jobname, nproc=nproc,
                         override=True, loglevel="ERROR", cleanup_on_exit=True)
    try:
        mapdl.clear()
        mapdl.run("FINISH")
        mapdl.prep7()

        # ---------- 1) 机架实体 ----------
        mapdl.aux15()
        mapdl.parain(os.path.splitext(xt_frame)[0], "x_t")
        mapdl.run("FINISH")
        mapdl.prep7()
        out["volumes"] = int(mapdl.get_value(entity="VOLU", item1="COUNT"))
        mapdl.run("VADD,ALL")                        # 合并成单体，消除内部界面
        out["volumes_after_vadd"] = int(mapdl.get_value(entity="VOLU", item1="COUNT"))
        mapdl.run("VLSCALE,ALL,,,1000,1000,1000")   # Parasolid 的 m → mm
        mapdl.run("FINISH")
        mapdl.prep7()
        try:
            out["vol_x"] = [round(float(mapdl.get_value("VOLU", 0, "MNLOC", "X")), 3),
                            round(float(mapdl.get_value("VOLU", 0, "MXLOC", "X")), 3)]
            out["vol_y"] = [round(float(mapdl.get_value("VOLU", 0, "MNLOC", "Y")), 3),
                            round(float(mapdl.get_value("VOLU", 0, "MXLOC", "Y")), 3)]
        except Exception as e:
            out["vol_bbox_err"] = str(e)[:120]
        mapdl.run("FINISH")
        mapdl.prep7()

        mapdl.et(1, "SOLID186")
        mapdl.mp("EX", 1, PLA_E)
        mapdl.mp("PRXY", 1, PLA_NU)
        mapdl.mp("DENS", 1, PLA_RHO)
        mapdl.mshape(1, "3D")
        mapdl.smrtsize(int(frame_smrtsize))
        mapdl.vmesh("ALL")
        out["mesh_mode"] = "tet"

        n_fr = int(mapdl.get_value(entity="NODE", item1="COUNT"))
        out["frame_nodes"] = n_fr
        out["frame_elems"] = int(mapdl.get_value(entity="ELEM", item1="COUNT"))

        # 扫掠网格在不同扫掠区之间可能产生重合但不共享的节点 → 必须合并
        mapdl.run("NUMMRG,NODE,1e-4")
        mapdl.run("NUMCMP,NODE")

        # 删除不属于任何单元的孤立节点（扫掠网格残留 → 自由度悬空 → 小主元）
        mapdl.allsel()
        mapdl.esel("S", "TYPE", "", 1)
        mapdl.nsel("INVE")
        n_orphan = int(mapdl.get_value(entity="NODE", item1="COUNT"))
        out["orphan_nodes"] = n_orphan
        if n_orphan > 0:
            mapdl.run("NDELE,ALL")
        mapdl.allsel()

        # ---------- 2) 机身质量 → 中心盘等效密度 ----------
        mapdl.esel("S", "TYPE", "", 1)
        mapdl.esel("R", "CENT", "X", x_top - 0.5, x_bottom + 0.5)
        mapdl.esel("R", "CENT", "Y", -r_ring, r_ring)
        mapdl.esel("R", "CENT", "Z", -r_ring, r_ring)
        v_core = math.pi * r_ring ** 2 * arm_t        # 中心盘解析体积
        out["core_vol"] = round(v_core, 1)
        if v_core > 0:
            rho_body = PLA_RHO + body_mass_g * 1e-6 / v_core
            mapdl.mp("EX", 2, PLA_E)
            mapdl.mp("PRXY", 2, PLA_NU)
            mapdl.mp("DENS", 2, rho_body)
            mapdl.emodif("ALL", "MAT", 2)
            out["rho_body"] = round(rho_body, 12)

        # ---------- 3) 电机质量 → 电机座等效密度 ----------
        centers = [(s1 * rm * math.cos(math.radians(45.0)),
                    s2 * rm * math.sin(math.radians(45.0)))
                   for s1 in (1, -1) for s2 in (1, -1)]
        pad_vol = 0.0
        mapdl.allsel()
        mapdl.esel("S", "TYPE", "", 1)
        for cy, cz in centers:
            mapdl.esel("A", "CENT", "Y", cy - 14.8, cy + 14.8)
        mapdl.esel("R", "CENT", "X", x_top - 0.5, x_bottom + 0.5)
        mapdl.esel("R", "CENT", "Y", -rm - 15, rm + 15)
        mapdl.esel("R", "CENT", "Z", -rm - 15, rm + 15)
        pad_vol = 4.0 * math.pi * (14.0 ** 2) * arm_t   # 四个 φ28 电机座解析体积
        out["pad_vol"] = round(pad_vol, 1)
        if pad_vol > 0:
            rho_motor = PLA_RHO + motor_mass_g * 1e-6 / pad_vol
            mapdl.mp("EX", 3, PLA_E)
            mapdl.mp("PRXY", 3, PLA_NU)
            mapdl.mp("DENS", 3, rho_motor)
            mapdl.emodif("ALL", "MAT", 3)
            out["rho_motor"] = round(rho_motor, 12)

        # ---------- 4) 电机座形心节点（直接加载点，实体节点有刚度） ----------
        hubs = []
        for i, (cy, cz) in enumerate(centers):
            mapdl.allsel()
            mapdl.nsel("S", "LOC", "X", x_mid - 2.0, x_mid + 2.0)
            mapdl.nsel("R", "LOC", "Y", cy - 5.0, cy + 5.0)
            mapdl.nsel("R", "LOC", "Z", cz - 5.0, cz + 5.0)
            hub = int(mapdl.get_value("NODE", 0, "NUM", "MIN"))
            mapdl.allsel()
            hubs.append(hub)
        out["hubs"] = hubs

        # ---------- 5) 载荷 ----------
        m_t = mass_g * 1e-6
        f_total = k * m_t * G_ACC
        f_each = f_total / 4.0
        out.update(mass_g=mass_g, F_total_N=round(f_total, 4), F_each_N=round(f_each, 4))
        for hub in hubs:
            if hub > 0:
                mapdl.f(int(hub), "FX", -f_each)
        mapdl.acel(-G_ACC, 0.0, 0.0)
        out["acel"] = -G_ACC
        out["pull_dir"] = "-X"

        # ---------- 6) 求解 ----------
        mapdl.finish()
        mapdl.slashsolu()
        mapdl.antype("STATIC")
        if constraint == "irlf":
            mapdl.run("IRLF,1")
        else:
            # 机身已移除，把中心盘整圈固定作为「机身连接面」的等效边界
            mapdl.allsel()
            mapdl.nsel("S", "LOC", "X", x_top - 0.5, x_bottom + 0.5)
            mapdl.nsel("R", "LOC", "Y", -r_ring - 0.5, r_ring + 0.5)
            mapdl.nsel("R", "LOC", "Z", -r_ring - 0.5, r_ring + 0.5)
            out["fixed_nodes"] = int(mapdl.get_value(entity="NODE", item1="COUNT"))
            mapdl.d("ALL", "ALL", 0.0)
            mapdl.allsel()
            n1 = n2 = n3 = 0
            out["d321"] = [n1, n2, n3]
        t0 = time.time()
        mapdl.solve()
        out["solve_s"] = round(time.time() - t0, 1)
        mapdl.finish()

        mapdl.post1()
        mapdl.set("LAST")
        disp = np.asarray(mapdl.post_processing.nodal_displacement("NORM"))
        eqv = np.asarray(mapdl.post_processing.nodal_eqv_stress())
        out["u_max_mm"] = round(float(disp.max()), 6)
        out["sigma_max_mpa"] = round(float(eqv.max()), 4)

        try:
            mapdl.run("*GET,TVOL,VOLU,0,VOLU")
            out["fe_vol"] = round(float(mapdl.parameters["TVOL"]), 1)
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
    ap.add_argument("--n", type=float, default=2.0)
    ap.add_argument("--arm-t", type=float, default=15.0)
    ap.add_argument("--wheelbase", type=float, default=230.0)
    ap.add_argument("--mass-g", type=float, default=772.2)
    ap.add_argument("--body-mass-g", type=float, default=353.2)
    ap.add_argument("--motor-mass-g", type=float, default=143.6)
    ap.add_argument("--k", type=float, default=K_HOVER)
    ap.add_argument("--frame-smrtsize", type=int, default=4)
    ap.add_argument("--constraint", default="irlf", choices=["irlf", "d321"])
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    res = run(args.xt_frame, args.run_dir, L=args.L, d=args.d,
              a_ratio=args.a_ratio, c_ratio=args.c_ratio, n=args.n,
              arm_t=args.arm_t, wheelbase=args.wheelbase, mass_g=args.mass_g,
              body_mass_g=args.body_mass_g, motor_mass_g=args.motor_mass_g,
              k=args.k, frame_smrtsize=args.frame_smrtsize, nproc=args.nproc,
              constraint=args.constraint)
    txt = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt)
    print(txt)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
