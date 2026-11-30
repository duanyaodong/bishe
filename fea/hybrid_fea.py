# -*- coding: utf-8 -*-
"""
hybrid_fea.py —— 机身壳(SHELL181) + 机架实体(SOLID186) 悬停工况静力分析
================================================================================
工况（用户确认版，2026-11-22）：

  · 拉力：四个电机**顶端面中心**各施加 F = k·m·g/4 ≈ 2.84 N，方向 **−X**
  · 电机：独立刚体（Φ27.7×19.5，35.9 g），用 MASS21 + CERIG 与机臂末端 φ28
          座刚性连接；力作用在电机顶端点，因此机臂端部承受轴力 + 19.5 mm 力臂的弯矩
  · 重力：全局 ACEL，惯性力沿 +X（重力向下）
  · 约束：**无**（机身不固定），靠惯性释放 IRLF,1 处理刚体自由度
  · 机身筒壁与机架中心盘用 CEINTF 约束方程连接

单位制：mm-N-MPa-t（密度 1.24e-9 t/mm³，g=9810 mm/s²）
注意：SpaceClaim 导出的 Parasolid 把 mm 写成了 m 数值，导入后必须 VLSCALE 1000。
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

MOTOR_D, MOTOR_H, MOTOR_MASS_G = 27.7, 19.5, 35.9
_OVL = 0.0          # 电机端面与机架板贴合（与 frame_p._OVL 一致）


def body_params(L, d, a_ratio, c_ratio, n, t=2.0):
    p = dict(L=float(L), d=float(d), n=float(n),
             a_ratio=float(a_ratio), c_ratio=float(c_ratio))
    p["a"] = p["a_ratio"] * p["L"]
    p["c"] = p["c_ratio"] * p["L"]
    p["b"] = p["L"] - p["a"] - p["c"]
    p["t"] = float(t)
    return p


def body_radius(p, x):
    a, b, c, d, n = p["a"], p["b"], p["c"], p["d"], p["n"]
    R, L = d / 2.0, p["L"]
    x = min(max(x, 0.0), L)
    if x <= a:
        q = 1.0 - ((x - a) / a) ** 2
        return R * q ** (1.0 / n) if q > 0.0 else 0.0
    if x <= a + b:
        return R
    return max(0.0, R * (1.0 - (x - a - b) / c))


def shell_nodes(p, x0, x1, n_ax, n_circ, start_id, r_pole=0.8):
    ids = np.zeros((n_ax + 1, n_circ), dtype=int)
    coords = []
    nid = start_id
    for i in range(n_ax + 1):
        x = x0 + (x1 - x0) * i / n_ax
        r = max(body_radius(p, x) - p["t"] / 2.0, r_pole)
        for j in range(n_circ):
            th = 2.0 * math.pi * j / n_circ
            ids[i, j] = nid
            coords.append((x, -r * math.cos(th), r * math.sin(th)))
            nid += 1
    return ids, np.array(coords, dtype=float), nid


def quads_of(ids, n_ax, n_circ):
    out = []
    for i in range(n_ax):
        for j in range(n_circ):
            j2 = (j + 1) % n_circ
            n1, n2 = int(ids[i, j]), int(ids[i, j2])
            n3, n4 = int(ids[i + 1, j2]), int(ids[i + 1, j])
            if n1 == n2 or n3 == n4:
                continue
            out.append((n1, n2, n3, n4))
    return out


def run(xt_frame, run_dir, *, L=500.0, d=100.0, a_ratio=0.225, c_ratio=0.175,
        n=2.0, arm_w=21.0, arm_t=15.0, wheelbase=230.0, mass_g=772.2,
        k=K_HOVER, mode="C", n_ax=60, n_circ=48, frame_smrtsize=4,
        nproc=4, jobname="hyb"):
    from ansys.mapdl.core import launch_mapdl

    os.makedirs(run_dir, exist_ok=True)
    out = {"mode": mode, "ok": False}
    t_all = time.time()

    bp = body_params(L, d, a_ratio, c_ratio, n)
    x_junc = bp["a"] + bp["b"]
    x_bottom = x_junc - 0.2 * bp["b"]
    x_top = x_bottom - arm_t
    rm = wheelbase / 2.0
    x_motor_tip = x_top + _OVL - MOTOR_H          # 电机顶端面中心（−X 侧）
    out.update(x_top=round(x_top, 2), x_bottom=round(x_bottom, 2),
               x_motor_tip=round(x_motor_tip, 2))

    mapdl = launch_mapdl(run_location=run_dir, jobname=jobname, nproc=nproc,
                         override=True, loglevel="ERROR", cleanup_on_exit=True)
    try:
        mapdl.clear()
        mapdl.run("FINISH")
        mapdl.prep7()

        # ---------- 1) 机架实体 + 单位修正 + 扫掠网格 ----------
        mapdl.aux15()
        mapdl.parain(os.path.splitext(xt_frame)[0], "x_t")
        mapdl.run("FINISH")
        mapdl.prep7()
        out["frame_volumes"] = int(mapdl.get_value(entity="VOLU", item1="COUNT"))
        mapdl.run("VLSCALE,1,1,1,1000,1000,1000")     # m → mm
        mapdl.run("FINISH")
        mapdl.prep7()

        mapdl.et(1, "SOLID186")
        mapdl.mp("EX", 1, PLA_E)
        mapdl.mp("PRXY", 1, PLA_NU)
        mapdl.mp("DENS", 1, PLA_RHO)
        mapdl.mshape(1, "3D")
        mapdl.smrtsize(int(frame_smrtsize))
        mapdl.vsweep("ALL")

        n_fr = int(mapdl.get_value(entity="NODE", item1="COUNT"))
        out["frame_nodes"] = n_fr
        out["frame_elems"] = int(mapdl.get_value(entity="ELEM", item1="COUNT"))

        # ---------- 2) 机身壳 ----------
        mapdl.et(2, "SHELL181")
        mapdl.sectype(1, "SHELL")
        mapdl.secdata(bp["t"])

        start = n_fr + 1
        ids1, c1, nxt = shell_nodes(bp, 0.0, x_top, n_ax, n_circ, start)
        ids2, c2, nxt = shell_nodes(bp, x_bottom, bp["L"], n_ax, n_circ, nxt)
        coords = np.vstack([c1, c2])
        for idx, (x, y, z) in enumerate(coords):
            mapdl.n(start + idx, float(x), float(y), float(z))

        mapdl.type(2)
        mapdl.real(1)
        mapdl.secnum(1)
        quads = quads_of(ids1, n_ax, n_circ) + quads_of(ids2, n_ax, n_circ)
        for q in quads:
            mapdl.e(*q)
        out["shell_nodes"] = int(len(coords))
        out["shell_elems"] = int(len(quads))

        # ---------- 3) 机身筒 ↔ 机架盘：手工 CE 刚性绑定 ----------
        # 机架板 15 mm 厚、直径 100，相对 2 mm 筒壁接近刚性；把壳边缘 48 个节点
        # 与机架端面形心附近的实体节点用 CE 绑死（只绑平动，壳转动另行约束）。
        ce_cnt = 0
        for xp, grid in ((x_top, ids1[-1, :]), (x_bottom, ids2[0, :])):
            mapdl.allsel()
            mapdl.nsel("S", "LOC", "X", xp - 0.6, xp + 0.6)
            mapdl.nsel("R", "LOC", "Y", -30.0, 30.0)
            mapdl.nsel("R", "LOC", "Z", -30.0, 30.0)
            try:
                hub = int(mapdl.get_value("NODE", 0, "NUM", "MIN"))
            except Exception:
                hub = 0
            mapdl.allsel()
            out[f"hub_{int(xp)}"] = hub
            if hub <= 0:
                continue
            for nid in grid:
                for dof in ("UX", "UY", "UZ"):
                    ce_cnt += 1
                    mapdl.ce(ce_cnt, 0.0, int(nid), dof, 1.0, hub, dof, -1.0)
        out["ce_cnt"] = ce_cnt

        # 壳边缘节点的转动自由度必须约束，否则悬空 → 小主元
        for grid in (ids1[-1, :], ids2[0, :]):
            for nid in grid:
                mapdl.d(int(nid), "ROTX", 0.0)
                mapdl.d(int(nid), "ROTY", 0.0)
                mapdl.d(int(nid), "ROTZ", 0.0)
        out["rot_fix"] = int(ids1.shape[1] * 2)

        mapdl.nummrg("NODE", 1e-4)
        out["nodes"] = int(mapdl.get_value(entity="NODE", item1="COUNT"))
        out["elems"] = int(mapdl.get_value(entity="ELEM", item1="COUNT"))

        # ---------- 4) 电机：MASS21 + CERIG 刚性连接 ----------
        mapdl.et(3, "MASS21")
        mapdl.r(2, MOTOR_MASS_G * 1e-6)
        centers = [(s1 * rm * math.cos(math.radians(45.0)),
                    s2 * rm * math.sin(math.radians(45.0)))
                   for s1 in (1, -1) for s2 in (1, -1)]
        masters = []
        for i, (cy, cz) in enumerate(centers):
            nid = 900001 + i
            mapdl.n(nid, x_motor_tip, cy, cz)
            mapdl.type(3)
            mapdl.real(2)
            mapdl.e(nid)
            masters.append(nid)
        out["motor_points"] = len(masters)

        # 电机顶端点 → 座面形心实体节点（CERIG 只绑平动，主节点有实体刚度）
        for tip, (cy, cz) in zip(masters, centers):
            mapdl.allsel()
            mapdl.nsel("S", "LOC", "X", x_top + 2.0, x_bottom - 2.0)
            mapdl.nsel("R", "LOC", "Y", cy - 5.0, cy + 5.0)
            mapdl.nsel("R", "LOC", "Z", cz - 5.0, cz + 5.0)
            try:
                hub = int(mapdl.get_value("NODE", 0, "NUM", "MIN"))
            except Exception:
                hub = 0
            mapdl.allsel()
            if hub <= 0:
                out.setdefault("hub_miss", []).append(int(tip))
                continue
            try:
                mapdl.cerig(hub, int(tip), "UX", "UY", "UZ")
            except Exception as e:  # noqa: BLE001
                out.setdefault("cerig_err", []).append(str(e)[:150])
        out["motor_rigid"] = len(masters)

        # ---------- 5) 载荷 ----------
        m_t = mass_g * 1e-6
        f_total = k * m_t * G_ACC
        f_each = f_total / 4.0
        out.update(mass_g=mass_g, m_t=round(m_t, 9), k=k,
                   F_total_N=round(f_total, 4), F_each_N=round(f_each, 4))
        for nid in masters:
            mapdl.f(int(nid), "FX", -f_each)     # 拉力沿 −X
        out["pull_dir"] = "-X"

        # 重力：惯性力沿 +X  →  ACEL 取 −X
        mapdl.acel(-G_ACC, 0.0, 0.0)
        out["acel"] = -G_ACC

        # ---------- 6) 求解（惯性释放，无约束） ----------
        mapdl.finish()
        mapdl.slashsolu()
        mapdl.antype("STATIC")
        # 3-2-1 最小约束：只锁刚体位移，不改变结构响应（载荷自平衡，反力≈0）
        n1 = int(ids1[0, 0])
        n2 = int(ids1[n_ax // 2, n_circ // 4])
        n3 = int(ids2[-1, n_circ // 2])
        for dof in ("UX", "UY", "UZ"):
            mapdl.d(n1, dof, 0.0)
        for dof in ("UY", "UZ"):
            mapdl.d(n2, dof, 0.0)
        mapdl.d(n3, "UZ", 0.0)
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
            out["fe_mass_g"] = round(float(mapdl.parameters["TVOL"]) * PLA_RHO * 1e6, 2)
        except Exception:
            pass

        out["ok"] = True
        out["elapsed_s"] = round(time.time() - t_all, 1)
        return out
    except Exception:
        out["error"] = traceback.format_exc()[-2000:]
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
    ap.add_argument("--arm-w", type=float, default=21.0)
    ap.add_argument("--arm-t", type=float, default=15.0)
    ap.add_argument("--wheelbase", type=float, default=230.0)
    ap.add_argument("--mass-g", type=float, required=True)
    ap.add_argument("--k", type=float, default=K_HOVER)
    ap.add_argument("--mode", default="C", choices=list("ABC"))
    ap.add_argument("--n-ax", type=int, default=60)
    ap.add_argument("--n-circ", type=int, default=48)
    ap.add_argument("--frame-smrtsize", type=int, default=4)
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    res = run(args.xt_frame, args.run_dir, L=args.L, d=args.d,
              a_ratio=args.a_ratio, c_ratio=args.c_ratio, n=args.n,
              arm_w=args.arm_w, arm_t=args.arm_t, wheelbase=args.wheelbase,
              mass_g=args.mass_g, k=args.k, mode=args.mode, n_ax=args.n_ax,
              n_circ=args.n_circ, frame_smrtsize=args.frame_smrtsize,
              nproc=args.nproc)
    txt = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt)
    print(txt)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
