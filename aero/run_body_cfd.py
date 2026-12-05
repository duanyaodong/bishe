# -*- coding: utf-8 -*-
"""run_body_cfd.py —— 150 个机身的 2D 轴对称 CFD（PyFluent）

流程（每例）：
  1. cadquery 生成 2D 流体域 STEP（机身母线 + 远场矩形）
  2. PyFluent 2D Meshing：Load CAD → 全局尺寸 → 5 层边界层 → 面网格 → 导出 h5
  3. switch_to_solver：轴对称、边界类型（axis/inlet/outlet/symmetry/wall）、30 m/s、SST k-ω
  4. 求解并取机身壁面阻力 F_d → Cd = 2F/(ρV²A)，A=πD²/4

用法：
  .venv_fea\\Scripts\\python.exe aero\\run_body_cfd.py --manifest <批次>\\manifest.json --limit 3
"""
import argparse
import csv
import json
import math
import os
import shutil
import sys
import time

os.environ.pop("NOLICENSECHECK", None)
os.environ.setdefault("AWP_ROOT252", r"D:\Program Files\ANSYS Inc\v252")
from ansys.fluent.core import launch_fluent  # noqa: E402

RHO, MU = 1.225, 1.81e-5
PREFIX = "open_cascade_step_translator_7."


def _zone_suffix(name):
    try:
        return int(name.rsplit(".", 1)[1])
    except Exception:
        return 999


def run_case(work, L, D, ka, kc, n, V):
    os.makedirs(work, exist_ok=True)
    step = os.path.join(work, "domain.step")
    if not os.path.exists(step):
        raise RuntimeError(f"缺少 domain.step（先运行 aero/gen_domains.py）：{step}")

    m = launch_fluent(dimension=3, mode="meshing", processor_count=4,
                      start_transcript=False, cwd=work)
    try:
        t = m.two_dimensional_meshing()
        t.load_cad_geometry_2d.file_name = step
        t.load_cad_geometry_2d.length_unit = "mm"
        t.load_cad_geometry_2d.refaceting.refacet = False
        t.load_cad_geometry_2d()
        t.update_boundaries_2d.selection_type = "zone"
        t.update_boundaries_2d()
        # 机身附近加密：min 1.5 mm；远场 40 mm
        t.define_global_sizing_2d.curvature_normal_angle = 20
        t.define_global_sizing_2d.max_size = 21.0
        t.define_global_sizing_2d.min_size = 0.70
        t.define_global_sizing_2d.size_functions = "Curvature"
        t.define_global_sizing_2d()
        t.add_2d_boundary_layers.add_child = "yes"
        t.add_2d_boundary_layers.bl_control_name = "uniform_1"
        t.add_2d_boundary_layers.first_layer_height = 0.1
        t.add_2d_boundary_layers.number_of_layers = 8
        t.add_2d_boundary_layers.offset_method_type = "uniform"
        t.add_2d_boundary_layers.add_child_and_update(defer_update=False)
        t.generate_initial_surface_mesh.surface_2d_preferences.show_advanced_options = True
        t.generate_initial_surface_mesh.surface_2d_preferences.merge_edge_zones_based_on_labels = "no"
        t.generate_initial_surface_mesh.surface_2d_preferences.merge_face_zones_based_on_labels = "no"
        t.generate_initial_surface_mesh()
        t.write_2d_mesh.file_name = os.path.join(work, "mesh.msh.h5")
        t.write_2d_mesh.execute()
        m.exit()
        s = launch_fluent(dimension=2, mode="solver", processor_count=4,
                          start_transcript=False, cwd=work)
        s.tui.file.read_case(os.path.join(work, "mesh.msh.h5"))
    except Exception:
        try:
            if m.is_active():
                m.exit()
        except Exception:
            pass
        raise

    try:
        s.settings.setup.general.solver.two_dim_space = "axisymmetric"
        bc = s.settings.setup.boundary_conditions
        walls = sorted(bc.get_state().get("wall", {}).keys(), key=_zone_suffix)
        if len(walls) < 6:
            raise RuntimeError(f"wall zones 不足 6 个：{walls}")
        # 按 CAD 边创建顺序：轴前段、机身、轴后段、出口、顶边、入口
        z = {i: walls[i] for i in range(6)}
        bc.set_zone_type(zone_list=[z[0], z[2]], new_type="axis")
        bc.set_zone_type(zone_list=[z[5]], new_type="velocity-inlet")
        bc.set_zone_type(zone_list=[z[3]], new_type="pressure-outlet")
        bc.set_zone_type(zone_list=[z[4]], new_type="symmetry")
        body_wall = z[1]

        bc.velocity_inlet[z[5]].momentum.velocity_magnitude = V
        s.settings.solution.initialization.initialization_type = "hybrid"
        s.settings.solution.initialization.hybrid_initialize()
        s.settings.solution.run_calculation.iterate(iter_count=300)

        rd = s.settings.solution.report_definitions
        rd.force.create(name="drag")
        rd.force["drag"].zones = [body_wall]
        out = rd.compute(report_defs=["drag"])
        force = float(out[0]["drag"][0])

        area = math.pi * (D / 2.0 / 1000.0) ** 2
        cd = 2.0 * force / (RHO * V * V * area)
        return {"F_d_N": round(force, 6), "Cd": round(cd, 5),
                "A_ref_m2": round(area, 8), "body_wall": body_wall}
    finally:
        s.exit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--v", type=float, default=30.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    man = json.load(open(args.manifest, encoding="utf-8-sig"))
    run_dir = man.get("run_dir") or os.path.dirname(os.path.abspath(args.manifest))
    out_dir = os.path.abspath(args.out or os.path.join(run_dir, "cfd"))
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    cases = [c for c in man.get("cases", []) if c.get("ok")]
    if args.limit:
        cases = cases[:args.limit]
    t0 = time.time()
    for i, c in enumerate(cases):
        dg = c["design"]
        L, D = float(dg["L"]), float(dg["D"])
        ka, kc, n = float(dg["a_ratio"]), float(dg["c_ratio"]), float(dg["n"])
        work = os.path.join(out_dir, c["case"])
        try:
            r = run_case(work, L, D, ka, kc, n, args.v)
            row = {"case": c["case"], "L": L, "D": D, "L_over_D": round(L / D, 3),
                   "a_ratio": ka, "c_ratio": kc, "n": n, "V": args.v,
                   "F_d_N": r["F_d_N"], "A_ref_m2": r["A_ref_m2"], "Cd": r["Cd"],
                   "ok": True, "error": ""}
        except Exception as exc:
            row = {"case": c["case"], "L": L, "D": D, "L_over_D": round(L / D, 3),
                   "a_ratio": ka, "c_ratio": kc, "n": n, "V": args.v,
                   "F_d_N": None, "A_ref_m2": None, "Cd": None,
                   "ok": False, "error": str(exc)[:300]}
        rows.append(row)
        el = time.time() - t0
        eta = el / (i + 1) * (len(cases) - i - 1)
        print(f"[{i+1}/{len(cases)}] {c['case']} Cd={row['Cd']} "
              f"F={row['F_d_N']} (已用 {el:.0f}s, 预计还需 {eta:.0f}s)", flush=True)

    csv_path = os.path.join(out_dir, "cfd_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    ok = [r for r in rows if r["ok"]]
    cds = sorted(r["Cd"] for r in ok)
    summary = {"manifest": os.path.abspath(args.manifest), "V": args.v,
               "solver": "ANSYS Fluent 2D axisymmetric, SST k-omega",
               "n_ok": len(ok), "n_fail": len(rows) - len(ok),
               "Cd": ({"min": cds[0], "median": cds[len(cds)//2], "max": cds[-1]}
                      if cds else None),
               "elapsed_s": round(time.time() - t0, 1),
               "results_csv": csv_path, "cases": rows}
    with open(os.path.join(out_dir, "cfd_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[cfd] ok {len(ok)}/{len(rows)}，用时 {summary['elapsed_s']} s -> {csv_path}")


if __name__ == "__main__":
    main()
