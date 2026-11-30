# -*- coding: utf-8 -*-
"""
run_case.py —— 单个构型的 PyMAPDL 静力学仿真（供批量调用）
================================================================================
工况：**悬停拉力平衡工况**（依据《火箭穿越机-有限元仿真.docx》）

  约束：四个电机安装面固定
  载荷：① 四个电机座沿 +X 的拉力 F = k·m·g/4（k=1.5）
        ② 全局惯性载荷 ACEL（体积力，ANSYS 按单元密度自动分配到每个单元）
  坐标系：X 沿机身轴线，+X 为升力方向；重力等效惯性沿 −X

文档中「电机安装面固定」与「拉力作用在电机座」是同一位置，字面实现会让
拉力被约束反力直接吃掉（应力只剩自重分量）。因此本脚本提供三种模式：

  A  文档字面：电机座固定 + 电机座拉力 + 1g 惯性      （拉力被吃掉，仅作对照）
  B  等效悬停：电机座固定 + k·1g 惯性                  （升力由约束反力提供）
  C  文档意图：机身端面固定 + 电机座拉力 + 1g 惯性     （机臂受拉、机身受自重）

单位制：mm – N – MPa – t   （密度 1.24e-9 t/mm³，acel 9810 mm/s²）

输出（JSON）：
  sigma_max_mpa / u_max_mm / mass_t / mass_g / nodes / elems / solve_s / ok
"""

import argparse
import json
import os
import time
import traceback

import numpy as np

os.environ.setdefault("AWP_ROOT252", r"D:\Program Files\ANSYS Inc\v252")

# ---------------- 材料与物理常数（mm-N-MPa-t） ----------------
PLA_E = 3500.0            # MPa
PLA_NU = 0.35
PLA_RHO = 1.24e-9         # t/mm³
G_ACC = 9810.0            # mm/s²（1g）
K_HOVER = 1.5             # 悬停拉力储备系数（航模常用）


def run(xt_path: str, run_dir: str, *, x_top: float, x_bottom: float,
        rm: float, pad_r: float, mass_g: float, k: float = K_HOVER,
        mode: str = "C", esize: float = 2.0, nproc: int = 4,
        jobname: str = "case", keep: bool = False) -> dict:
    from ansys.mapdl.core import launch_mapdl

    os.makedirs(run_dir, exist_ok=True)
    out = {"xt": xt_path, "mode": mode, "esize": esize, "ok": False}
    t_all = time.time()

    mapdl = launch_mapdl(run_location=run_dir, jobname=jobname, nproc=nproc,
                         override=True, loglevel="ERROR", cleanup_on_exit=not keep)
    try:
        mapdl.clear()
        mapdl.run("FINISH")
        # ---------- 几何 ----------
        mapdl.aux15()
        mapdl.parain(os.path.splitext(xt_path)[0], "x_t")
        mapdl.run("FINISH")
        mapdl.prep7()
        nv = int(mapdl.get_value(entity="VOLU", item1="COUNT"))
        out["volumes"] = nv
        if nv == 0:
            raise RuntimeError("PARAIN 未导入任何实体")

        # ---------- 材料 / 单元 ----------
        mapdl.et(1, "SOLID186")
        mapdl.mp("EX", 1, PLA_E)
        mapdl.mp("PRXY", 1, PLA_NU)
        mapdl.mp("DENS", 1, PLA_RHO)

        # ---------- 网格：统一全局尺寸（文档要求：不搞自适应） ----------
        t0 = time.time()
        mapdl.mshape(1, "3D")
        mapdl.esize(esize)
        mapdl.vmesh("ALL")
        out["mesh_s"] = round(time.time() - t0, 1)
        nn = int(mapdl.get_value(entity="NODE", item1="COUNT"))
        ne = int(mapdl.get_value(entity="ELEM", item1="COUNT"))
        out["nodes"], out["elems"] = nn, ne

        # ---------- 选电机座节点 ----------
        nodes = np.asarray(mapdl.mesh.nodes, dtype=float)
        nnum = np.asarray(mapdl.mesh.nnum, dtype=int)
        ang = np.radians(45.0)
        centers = [(rm * np.cos(ang) * s1, rm * np.sin(ang) * s2)
                   for s1 in (1, -1) for s2 in (1, -1)]
        # 电机安装面：x 落在机架板 −X 侧表面附近
        band = (nodes[:, 0] > x_top - 0.8) & (nodes[:, 0] < x_bottom + 0.8)
        pad_ids = []
        for y0, z0 in centers:
            d = np.hypot(nodes[:, 1] - y0, nodes[:, 2] - z0)
            pad_ids.append(nnum[band & (d <= pad_r + 0.6)])
        pad_all = np.unique(np.concatenate(pad_ids))
        out["pad_nodes"] = int(pad_all.size)
        if pad_all.size == 0:
            raise RuntimeError("没有选中电机座节点，检查 x_top/pad_r")

        # ---------- 约束 ----------
        if mode in ("A", "B"):
            mapdl.nsel("S", "NODE", vmin=int(pad_all.min()), vmax=int(pad_all.max()))
            # 按编号范围粗选后再精确：直接对节点列表施加
            mapdl.nsel("ALL")
            for nid in pad_all:
                mapdl.d(int(nid), "ALL", 0.0)
            out["constraint"] = "motor_pads"
        else:  # C：机身艏端面固定
            tip = nnum[nodes[:, 0] < 6.0]
            out["tip_nodes"] = int(tip.size)
            for nid in tip:
                mapdl.d(int(nid), "ALL", 0.0)
            out["constraint"] = "nose_tip"

        # ---------- 载荷 ----------
        m_t = mass_g * 1e-6                      # g → t
        f_total = k * m_t * G_ACC                # N
        f_each = f_total / 4.0
        out["mass_g"] = mass_g
        out["F_total_N"] = round(f_total, 3)
        out["F_each_N"] = round(f_each, 3)

        if mode in ("A", "C"):
            for i, ids in enumerate(pad_ids):
                if ids.size == 0:
                    continue
                per = f_each / ids.size
                for nid in ids:
                    mapdl.f(int(nid), "FX", per)

        acel = k if mode == "B" else 1.0
        mapdl.acel(G_ACC * acel, 0.0, 0.0)       # 惯性 +X ⇒ 等效重力 −X
        out["acel"] = G_ACC * acel
        mapdl.nsel("ALL")

        # ---------- 求解 ----------
        mapdl.finish()
        mapdl.slashsolu()
        mapdl.antype("STATIC")
        t0 = time.time()
        mapdl.solve()
        out["solve_s"] = round(time.time() - t0, 1)
        mapdl.finish()

        # ---------- 后处理 ----------
        mapdl.post1()
        mapdl.set("LAST")
        disp = np.asarray(mapdl.post_processing.nodal_displacement("NORM"))
        eqv = np.asarray(mapdl.post_processing.nodal_eqv_stress())
        out["u_max_mm"] = round(float(disp.max()), 5)
        out["sigma_max_mpa"] = round(float(eqv.max()), 4)

        # 质量（有限元模型体积 × 密度）
        try:
            mapdl.run("*GET,TVOL,VOLU,0,VOLU")
            vol = float(mapdl.parameters["TVOL"])
        except Exception:
            vol = None
        if vol:
            out["fe_mass_g"] = round(vol * PLA_RHO * 1e6, 2)

        out["ok"] = True
        out["elapsed_s"] = round(time.time() - t_all, 1)
        return out
    except Exception:
        out["error"] = traceback.format_exc()[-1500:]
        out["elapsed_s"] = round(time.time() - t_all, 1)
        return out
    finally:
        try:
            mapdl.exit()
        except Exception:
            pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xt", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--x-top", type=float, required=True)
    ap.add_argument("--x-bottom", type=float, required=True)
    ap.add_argument("--rm", type=float, default=115.0)
    ap.add_argument("--pad-r", type=float, default=14.0)
    ap.add_argument("--mass-g", type=float, required=True)
    ap.add_argument("--k", type=float, default=K_HOVER)
    ap.add_argument("--mode", default="C", choices=list("ABC"))
    ap.add_argument("--esize", type=float, default=2.0)
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    res = run(args.xt, args.run_dir, x_top=args.x_top, x_bottom=args.x_bottom,
              rm=args.rm, pad_r=args.pad_r, mass_g=args.mass_g, k=args.k,
              mode=args.mode, esize=args.esize, nproc=args.nproc)
    txt = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt)
    print(txt)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
