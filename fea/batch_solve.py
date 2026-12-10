# -*- coding: utf-8 -*-
"""
batch_solve.py —— 批量有限元阶段（用 .venv_fea 跑，需要 ansys-mapdl-core）
================================================================================
读 batch_geo.py 产出的 mass.csv，分两步：

  阶段 1  转换：把每例 frame.step 批量转成 Parasolid（SpaceClaim 只启动一次，
          一个进程循环处理全部样本，启动开销摊薄）
  阶段 2  求解：**一个 MAPDL 会话内循环**求解全部样本（每例 mapdl.clear() 后重新
          导入，省掉 80 次启动开销）

每例的载荷口径（方案 A，2026-11-22 定稿）：
  · 只导入机架，中心盘（x∈[x_top,x_bottom], r<50）全固定
  · 四个电机座中心各加净力 F_net = T_each − G_motor，方向 −X
  · T_total = k · m_total · g，m_total 取 mass.csv 的**七子模型合计**（不是 FEA 模型质量）
  · 机架自重：ACEL，惯性力 +X
  · 校验：约束反力应 ≈ 4·F_net − G_frame

输出：
  out/batch/case0000/frame.x_t
  out/batch/result.csv        case, masses, forces, u_max, ok, error

用法：
  .venv_fea\\Scripts\\python.exe fea\\batch_solve.py ^
      --batch out/batch --L 500 --d 100 --wheelbase 230 --k 1.5
"""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
import traceback

import numpy as np

os.environ.setdefault("AWP_ROOT252", r"D:\Program Files\ANSYS Inc\v252")

PLA_E, PLA_NU, PLA_RHO = 3500.0, 0.35, 1.24e-9
G_ACC = 9810.0
SCDM_EXE = r"D:\Program Files\ANSYS Inc\v252\scdm\SpaceClaim.exe"
SCDM_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scdm_batch.py")


# ---------------------------------------------------------------- 阶段 1：转换
def convert_batch(cases, batch_dir, timeout_s=1800):
    """一个 SpaceClaim 实例批量 STEP → Parasolid。"""
    todo = [c for c in cases if c.get("ok")
            and os.path.exists(c["frame_step"])
            and not os.path.exists(os.path.join(batch_dir, c["case"], "frame.x_t"))]
    if not todo:
        print("[convert] 无需转换（全部已存在）", flush=True)
        return 0

    items = [dict(src=c["frame_step"],
                  dst=os.path.join(batch_dir, c["case"], "frame.x_t")) for c in todo]
    list_path = os.path.join(batch_dir, "convert_list.json")
    log_path = os.path.join(batch_dir, "scdm_batch.log")
    with open(list_path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    if os.path.exists(log_path):
        os.remove(log_path)

    env = dict(os.environ)
    env["SCDM_LIST"] = list_path
    env["SCDM_LOG"] = log_path
    print(f"[convert] {len(items)} 个文件，启动 SpaceClaim ...", flush=True)
    t0 = time.time()
    cmd = f'"{SCDM_EXE}" /RunScript="{SCDM_SCRIPT}" /Headless=True /Splash=False'
    proc = subprocess.Popen(cmd, env=env, shell=False)

    while time.time() - t0 < timeout_s:
        time.sleep(3)
        if os.path.exists(log_path):
            txt = open(log_path, encoding="ascii", errors="replace").read()
            if "DONE" in txt:
                break
        elif proc.poll() is not None and not os.path.exists(log_path):
            print(f"[convert] SpaceClaim 退出且无日志（returncode={proc.returncode}）",
                  flush=True)
            break
    done = 0
    for c in todo:
        if os.path.exists(os.path.join(batch_dir, c["case"], "frame.x_t")):
            done += 1
    print(f"[convert] 完成 {done}/{len(todo)}，耗时 {time.time()-t0:.0f}s", flush=True)
    return done


# ---------------------------------------------------------------- 阶段 2：求解
def solve_one(mapdl, rec, L=None, d=None, wheelbase=None, k=1.5,
              frame_smrtsize=2, fix_r=50.0, elem_size=None,
              krefine_level=0, krefine_local=False):
    """在已启动的 MAPDL 会话里求解一个样本（会先 clear）。

    几何尺寸优先用 rec 里的 L / D / wheelbase（8 维样本逐行不同）；
    rec 里没有时退回调用方给的默认值（兼容旧的固定 500/100/230 批量）。
    """
    out = dict(case=rec["case"], ok=False)
    L = float(rec.get("L", 500.0 if L is None else L))
    d = float(rec.get("D", 100.0 if d is None else d))
    wheelbase = float(rec.get("wheelbase", 230.0 if wheelbase is None else wheelbase))
    a = float(rec["a_ratio"]) * L
    c = float(rec["c_ratio"]) * L
    b = L - a - c
    x_junc = a + b
    arm_t = float(rec["arm_t"])
    x_bottom = x_junc - 0.2 * b
    x_top = x_bottom - arm_t
    x_mid = 0.5 * (x_top + x_bottom)
    rm = wheelbase / 2.0
    r_ring = d / 2.0

    m_total = float(rec["mass_total_g"])
    m_frame = float(rec["mass_frame_g"])
    m_motor = float(rec["mass_motor_g"]) / 4.0

    T_total = k * (m_total * 1e-6) * G_ACC
    T_each = T_total / 4.0
    G_motor = m_motor * 1e-6 * G_ACC
    F_net = T_each - G_motor
    G_frame = m_frame * 1e-6 * G_ACC
    out.update(T_total_N=round(T_total, 4), T_each_N=round(T_each, 4),
               F_net_N=round(F_net, 4), G_frame_N=round(G_frame, 4),
               expect_reaction_N=round(4.0 * F_net - G_frame, 4))

    xt = os.path.abspath(os.path.join(os.path.dirname(rec["frame_step"]), "frame.x_t"))
    try:
        mapdl.clear()
        mapdl.run("FINISH")
        mapdl.prep7()
        mapdl.aux15()
        # PyMAPDL 的 parain() 包装在本机 25.2 上会丢参数（Part name 为空），
        # 直接用原生 ~PARAIN：name, extension, path 三段都显式给，路径用正斜杠。
        _dir = os.path.dirname(xt).replace("\\", "/")
        _name = os.path.splitext(os.path.basename(xt))[0]
        mapdl.run(f"~PARAIN,'{_name}','x_t','{_dir}'")
        mapdl.run("FINISH")
        mapdl.prep7()
        mapdl.run("FINISH")
        mapdl.prep7()
        # 全程 m-N-Pa-t：Parasolid 本来就是米，不做任何缩放，彻底避开 VLSCALE
        S = 1e-3
        mapdl.et(1, "SOLID187")
        mapdl.mp("EX", 1, PLA_E * 1e6)      # MPa → Pa
        mapdl.mp("PRXY", 1, PLA_NU)
        mapdl.mp("DENS", 1, PLA_RHO * 1e9)   # t/mm³ → t/m³
        mapdl.mshape(1, "3D")
        if elem_size:
            mapdl.allsel()
            mapdl.esize(float(elem_size) * S)   # mm → 模型单位（S=1e-3）
        else:
            mapdl.smrtsize(int(frame_smrtsize))
        mapdl.vmesh("ALL")
        mapdl.run("NUMMRG,NODE,1e-4")
        mapdl.run("NUMCMP,NODE")
        if krefine_level:
            if krefine_local:
                # 四条机臂象限内的关键点：r 从 D/2 到 rm，x 在机架板附近
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        ylo, yhi = sorted((sy * d / 2.0, sy * rm))
                        zlo, zhi = sorted((sz * d / 2.0, sz * rm))
                        mapdl.ksel("S", "LOC", "X", (x_mid - 2.0) * S, (x_mid + 2.0) * S)
                        mapdl.ksel("R", "LOC", "Y", ylo * S, yhi * S)
                        mapdl.ksel("R", "LOC", "Z", zlo * S, zhi * S)
                        nkp = int(mapdl.get_value(entity="KP", item1="COUNT"))
                        if nkp:
                            mapdl.krefine("ALL", level=str(int(krefine_level)),
                                          depth="1", post="CLEAN")
                mapdl.allsel()
            else:
                mapdl.allsel()
                mapdl.krefine("ALL", level=str(int(krefine_level)), depth="1", post="CLEAN")
            mapdl.run("NUMMRG,NODE,1e-4")
            mapdl.run("NUMCMP,NODE")
        out["nodes"] = int(mapdl.get_value(entity="NODE", item1="COUNT"))
        out["elems"] = int(mapdl.get_value(entity="ELEM", item1="COUNT"))

        # 只固定中心盘的内圈（r < fix_r），让机臂根部脱离固定区能自由弯曲，
        # 否则臂根节点被判为固定 → 应力恒为 0，峰值被推到臂中段（不符合悬臂梁理论）
        mapdl.allsel()
        mapdl.nsel("S", "LOC", "X", (x_top - 0.5) * S, (x_bottom + 0.5) * S)
        mapdl.nsel("R", "LOC", "Y", -fix_r * S, fix_r * S)
        mapdl.nsel("R", "LOC", "Z", -fix_r * S, fix_r * S)
        n_fix = int(mapdl.get_value(entity="NODE", item1="COUNT"))
        out["fixed_nodes"] = n_fix
        if n_fix == 0:
            raise RuntimeError("中心盘未选中节点（检查 VLSCALE）")
        mapdl.d("ALL", "ALL", 0.0)

        centers = [(s1 * rm * math.cos(math.radians(45.0)),
                    s2 * rm * math.sin(math.radians(45.0)))
                   for s1 in (1, -1) for s2 in (1, -1)]
        hubs = []
        for cy, cz in centers:
            hub = 0
            for rad in (5.0, 8.0, 12.0, 20.0, 30.0):   # 网格稀疏时逐步放大搜索半径
                mapdl.allsel()
                mapdl.nsel("S", "LOC", "X", (x_mid - 2.0) * S, (x_mid + 2.0) * S)
                mapdl.nsel("R", "LOC", "Y", (cy - rad) * S, (cy + rad) * S)
                mapdl.nsel("R", "LOC", "Z", (cz - rad) * S, (cz + rad) * S)
                hub = int(mapdl.get_value("NODE", 0, "NUM", "MIN"))
                mapdl.allsel()
                if hub > 0:
                    break
            hubs.append(hub)
        out["hubs"] = hubs
        if any(h <= 0 for h in hubs):
            raise RuntimeError(f"电机座加载点未找到 {hubs}")

        for hub in hubs:
            mapdl.f(int(hub), "FX", -F_net)
        mapdl.acel(-G_ACC * S, 0.0, 0.0)   # 9810 mm/s² → 9.81 m/s²
        mapdl.allsel()

        mapdl.finish()
        mapdl.slashsolu()
        mapdl.antype("STATIC")
        mapdl.solve()
        mapdl.finish()

        mapdl.post1()
        mapdl.set("LAST")
        disp = np.asarray(mapdl.post_processing.nodal_displacement("NORM"))
        eqv = np.asarray(mapdl.post_processing.nodal_eqv_stress())
        out["u_max_mm"] = round(float(disp.max()) * 1000.0, 6)     # m → mm
        # 四个电机座中心位移（比全局最大/单座更稳定）
        try:
            coords = np.asarray(mapdl.mesh.nodes, dtype=float)
            vals = []
            for cy, cz in centers:
                target = np.array([x_mid * S, cy * S, cz * S])
                idx = int(np.argmin(((coords - target) ** 2).sum(axis=1)))
                vals.append(float(disp[idx]) * 1000.0)
            out["u_pad_mm"] = [round(v, 6) for v in vals]
            out["u_avg_mm"] = round(float(np.mean(vals)), 6)
            out["u_max_pad_mm"] = round(float(np.max(vals)), 6)
            out["u_tip_mm"] = out["u_avg_mm"]   # 兼容旧字段
        except Exception as exc:  # noqa: BLE001
            out["u_avg_mm"] = None
            out["u_max_pad_mm"] = None
            out["u_tip_mm"] = None
            out["u_tip_err"] = str(exc)[:100]
        out["sigma_max_mpa"] = round(float(eqv.max()) / 1e6, 4)    # Pa → MPa
        # 最大等效弹性应变 EPEL,EQV（无量纲，FEA 直接输出，不用 σ/E 计算）
        try:
            epel = np.asarray(mapdl.post_processing.nodal_elastic_eqv_strain())
            out["eps_max"] = round(float(epel.max()), 8)
        except Exception as exc:  # noqa: BLE001
            out["eps_max"] = None
            out["eps_err"] = str(exc)[:120]

        # 定位全模型最大应力节点（半径、轴向位置、所在区域）
        try:
            imax = int(np.argmax(eqv))
            coords_all = np.asarray(mapdl.mesh.nodes, dtype=float)
            if imax < coords_all.shape[0]:
                r_max = float(np.hypot(coords_all[imax, 1], coords_all[imax, 2])) * 1000.0
                x_max = float(coords_all[imax, 0]) * 1000.0
                out["sigma_max_r"] = round(r_max, 2)
                out["sigma_max_x"] = round(x_max, 2)
                if r_max < 50.0:
                    reg = "fixed_zone"
                elif r_max < 53.0:
                    reg = "fixed_edge"
                elif r_max < 75.0:
                    reg = "arm_root"
                elif r_max < 95.0:
                    reg = "arm_mid"
                else:
                    reg = "pad"
                out["sigma_region"] = reg
        except Exception as e:  # noqa: BLE001
            out["sigma_loc_err"] = str(e)[:120]

        # 臂根截面应力：取 r ∈ [55,95] mm（整个等截面臂段）的节点最大值，避开固定边界圣维南区
        try:
            coords = np.asarray(mapdl.mesh.nodes, dtype=float)
            rr = np.hypot(coords[:, 1], coords[:, 2])
            in_thk = (coords[:, 0] > (x_top - 0.5) * S) & (coords[:, 0] < (x_bottom + 0.5) * S)
            mask = in_thk & (rr >= 55.0 * S) & (rr <= 95.0 * S)
            if mask.any() and eqv.size == mask.size:
                out["sigma_root_mpa"] = round(float(eqv[mask].max()) / 1e6, 4)
                out["sigma_avg_mpa"] = round(float(eqv[mask].mean()) / 1e6, 4)
                out["root_nodes"] = int(mask.sum())
            # 同区域的等效弹性应变（非奇异判据用）
            if mask.any():
                epel = np.asarray(mapdl.post_processing.nodal_elastic_eqv_strain())
                if epel.size == mask.size:
                    out["eps_root"] = round(float(epel[mask].max()), 8)
                    out["eps_avg"] = round(float(epel[mask].mean()), 8)
        except Exception as e:  # noqa: BLE001
            out["sigma_root_err"] = str(e)[:120]
        out["ok"] = True
        return out
    except Exception:
        out["error"] = traceback.format_exc()[-800:]
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--L", type=float, default=500.0)
    ap.add_argument("--d", type=float, default=100.0)
    ap.add_argument("--wheelbase", type=float, default=230.0)
    ap.add_argument("--k", type=float, default=1.5)
    ap.add_argument("--frame-smrtsize", type=int, default=4)
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-convert", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--fix-r", type=float, default=50.0,
                    help="中心盘固定半径 mm（默认整个盘，对应机身筒壁连接）")
    ap.add_argument("--plot-cases", default="",
                    help="要出云图的样本，逗号分隔，或 all")
    args = ap.parse_args(argv)

    mass_csv = os.path.join(args.batch, "mass.csv")
    if not os.path.exists(mass_csv):
        print(f"[错误] 找不到 {mass_csv}，请先运行 batch_geo.py")
        return 2
    with open(mass_csv, newline="", encoding="utf-8-sig") as f:
        cases = [r for r in csv.DictReader(f) if str(r.get("ok", "")).lower() == "true"]
    if args.limit:
        cases = cases[: args.limit]
    plot_arg = (args.plot_cases or "").strip().lower()
    plot_all = plot_arg == "all"
    plot_set = set() if plot_all else {x.strip() for x in plot_arg.split(",") if x.strip()}
    print(f"[输入] {len(cases)} 例"
          + (f"，出云图：{'全部' if plot_all else sorted(plot_set)}" if (plot_all or plot_set) else ""))

    if not args.skip_convert:
        convert_batch(cases, args.batch)

    out_csv = os.path.join(args.batch, "result.csv")
    done = {}
    if args.skip_existing and os.path.exists(out_csv):
        with open(out_csv, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                done[r["case"]] = r
    cols = ["case", "nodes", "elems", "fixed_nodes", "T_total_N", "F_net_N",
            "G_frame_N", "expect_reaction_N", "u_max_mm", "ok", "plot", "error"]

    from ansys.mapdl.core import launch_mapdl
    run_dir = os.path.join(args.batch, "mapdl_run")
    os.makedirs(run_dir, exist_ok=True)
    mapdl = launch_mapdl(run_location=run_dir, jobname="batch", nproc=args.nproc,
                         override=True, loglevel="ERROR", cleanup_on_exit=True)
    rows = []
    t_all = time.time()
    try:
        for i, rec in enumerate(cases):
            if (args.skip_existing and rec["case"] in done
                    and str(done[rec["case"]].get("ok", "")).lower() == "true"):
                rows.append(done[rec["case"]])
                print(f"[{i+1}/{len(cases)}] {rec['case']} skip", flush=True)
                continue
            xt = os.path.abspath(os.path.join(os.path.dirname(rec["frame_step"]), "frame.x_t"))
            if not os.path.exists(xt):
                rows.append(dict(case=rec["case"], ok=False, error="no x_t"))
                print(f"[{i+1}/{len(cases)}] {rec['case']} 缺 x_t", flush=True)
                continue
            t0 = time.time()
            r = solve_one(mapdl, rec, args.L, args.d, args.wheelbase, args.k,
                          args.frame_smrtsize, fix_r=args.fix_r)
            r["solve_s"] = round(time.time() - t0, 1)

            if r["ok"] and (plot_all or rec["case"] in plot_set):
                try:
                    import pyvista as pv
                    pv.OFF_SCREEN = True
                    case_dir = os.path.dirname(rec["frame_step"])
                    grid = mapdl.mesh.grid.copy()
                    eqv = np.asarray(mapdl.post_processing.nodal_eqv_stress())
                    disp = np.asarray(mapdl.post_processing.nodal_displacement("NORM"))
                    grid["u_mm"] = disp * 1000.0

                    def shot(scalars, bar_title, path):
                        pl = pv.Plotter(off_screen=True, window_size=(1600, 1100))
                        pl.add_mesh(grid, scalars=scalars, cmap="jet",
                                    show_edges=False,
                                    scalar_bar_args={"title": bar_title,
                                                     "vertical": True,
                                                     "title_font_size": 14,
                                                     "label_font_size": 12})
                        pl.add_text(f"{rec['case']}", position="upper_left",
                                    font_size=14)
                        pl.camera_position = "iso"
                        pl.show_axes()
                        pl.screenshot(path)
                        pl.close()

                    shot("u_mm", "Displacement (mm)",
                         os.path.join(case_dir, "u_norm.png"))
                    r["plot"] = "ok"
                except Exception as e:  # noqa: BLE001
                    r["plot"] = f"fail: {str(e)[:200]}"

            rows.append(r)
            flag = "OK " if r["ok"] else "ERR"
            print(f"[{i+1}/{len(cases)}] {flag} {rec['case']}  "
                  f"u={r.get('u_max_mm')} mm  "
                  f"({r['solve_s']}s)", flush=True)
    finally:
        try:
            mapdl.exit()
        except Exception:
            pass

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    ok_n = sum(1 for r in rows if str(r.get("ok")).lower() == "true")
    print(f"\n完成 {ok_n}/{len(rows)} 例，总耗时 {time.time()-t_all:.0f}s")
    print(f"结果表：{out_csv}")
    return 0 if ok_n == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
