# -*- coding: utf-8 -*-
"""mesh_all.py —— 一个 Fluent meshing 会话循环处理全部机身（长会话）

前置：aero/gen_domains.py 已生成每例 domain.step
输出：<run>/cfd/<case>/mesh.msh.h5
用法：
  .venv_fea\\Scripts\\python.exe aero\\mesh_all.py --manifest <批次>\\manifest.json
"""
import argparse
import json
import os
import time

os.environ.pop("NOLICENSECHECK", None)
os.environ.setdefault("AWP_ROOT252", r"D:\Program Files\ANSYS Inc\v252")
from ansys.fluent.core import launch_fluent  # noqa: E402


def mesh_case(m, work, step, out_mesh):
    t = m.two_dimensional_meshing()
    t.load_cad_geometry_2d.file_name = step
    t.load_cad_geometry_2d.length_unit = "mm"
    t.load_cad_geometry_2d.refaceting.refacet = False
    t.load_cad_geometry_2d()
    t.update_boundaries_2d.selection_type = "zone"
    t.update_boundaries_2d()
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
    t.write_2d_mesh.file_name = out_mesh
    t.write_2d_mesh.execute()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    man = json.load(open(args.manifest, encoding="utf-8-sig"))
    run_dir = man.get("run_dir") or os.path.dirname(os.path.abspath(args.manifest))
    out = os.path.abspath(args.out or os.path.join(run_dir, "cfd"))
    os.makedirs(out, exist_ok=True)
    cases = [c for c in man.get("cases", []) if c.get("ok")]
    if args.limit:
        cases = cases[:args.limit]

    m = launch_fluent(dimension=3, mode="meshing", processor_count=4,
                      start_transcript=False, cwd=out)
    t0 = time.time()
    ok = fail = 0
    try:
        for i, c in enumerate(cases):
            name = c["case"]
            work = os.path.join(out, name)
            step = os.path.join(work, "domain.step")
            mesh = os.path.join(work, "mesh.msh.h5")
            if not os.path.exists(step):
                print(f"[{i+1}/{len(cases)}] {name} 缺 domain.step，跳过", flush=True)
                fail += 1
                continue
            try:
                mesh_case(m, work, step, mesh)
                ok += 1
                el = time.time() - t0
                print(f"[{i+1}/{len(cases)}] {name} mesh OK ({el:.0f}s, "
                      f"eta {el/(i+1)*(len(cases)-i-1):.0f}s)", flush=True)
            except Exception as exc:
                fail += 1
                print(f"[{i+1}/{len(cases)}] {name} FAIL {str(exc)[:160]}", flush=True)
    finally:
        m.exit()
    print(f"[mesh_all] ok {ok}, fail {fail}, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
