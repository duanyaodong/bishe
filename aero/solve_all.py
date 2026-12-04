# -*- coding: utf-8 -*-
"""solve_all.py —— 一个 Fluent solver 会话循环求解全部机身（长会话）

前置：aero/mesh_all.py 已生成 mesh.msh.h5
输出：<run>/cfd/cfd_results.csv / cfd_results.json
用法：
  .venv_fea\\Scripts\\python.exe aero\\solve_all.py --manifest <批次>\\manifest.json
"""
import argparse
import csv
import json
import math
import os
import time

os.environ.pop("NOLICENSECHECK", None)
os.environ.setdefault("AWP_ROOT252", r"D:\Program Files\ANSYS Inc\v252")
from ansys.fluent.core import launch_fluent  # noqa: E402

RHO = 1.225

# 分块迭代 + 阻力稳定判据
CHUNK_ITERS = 30      # 每块迭代步数
CHUNK_MAX = 10        # 最多 300 步
DRAG_RTOL = 5e-3      # 阻力相对变化 < 0.5% 认为稳定


def _suffix(name):
    try:
        return int(name.rsplit(".", 1)[1])
    except Exception:
        return 999


def solve_case(s, work, mesh, V, D):
    s.settings.file.read_case(file_name=mesh)
    s.settings.setup.general.solver.two_dim_space = "axisymmetric"
    bc = s.settings.setup.boundary_conditions
    walls = sorted(bc.get_state().get("wall", {}).keys(), key=_suffix)
    if len(walls) < 6:
        raise RuntimeError(f"wall zones < 6: {walls}")
    z = {i: walls[i] for i in range(6)}
    bc.set_zone_type(zone_list=[z[0], z[2]], new_type="axis")
    bc.set_zone_type(zone_list=[z[5]], new_type="velocity-inlet")
    bc.set_zone_type(zone_list=[z[3]], new_type="pressure-outlet")
    bc.set_zone_type(zone_list=[z[4]], new_type="symmetry")
    bc.velocity_inlet[z[5]].momentum.velocity_magnitude = V
    s.settings.solution.initialization.initialization_type = "hybrid"
    s.settings.solution.initialization.hybrid_initialize()

    rd = s.settings.solution.report_definitions
    if "drag" not in rd.force.get_object_names():
        rd.force.create(name="drag")
    rd.force["drag"].zones = [z[1]]

    # 分块迭代：每 30 步取一次机身阻力，连续两块相对变化 < 0.5% 即停
    prev = None
    force = None
    converged = False
    chunks = 0
    for _ in range(CHUNK_MAX):
        s.settings.solution.run_calculation.iterate(iter_count=CHUNK_ITERS)
        chunks += 1
        out = rd.compute(report_defs=["drag"])
        force = float(out[0]["drag"][0])
        if prev is not None and abs(force - prev) / max(abs(force), 1e-12) < DRAG_RTOL:
            converged = True
            break
        prev = force

    area = math.pi * (D / 2.0 / 1000.0) ** 2
    return force, 2.0 * force / (RHO * V * V * area), converged, chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--v", type=float, default=30.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    man = json.load(open(args.manifest, encoding="utf-8-sig"))
    run_dir = man.get("run_dir") or os.path.dirname(os.path.abspath(args.manifest))
    out = os.path.abspath(args.out or os.path.join(run_dir, "cfd"))
    cases = [c for c in man.get("cases", []) if c.get("ok")]
    if args.limit:
        cases = cases[:args.limit]

    s = launch_fluent(dimension=2, mode="solver", processor_count=4,
                      start_transcript=False, cwd=out)
    rows = []
    t0 = time.time()
    try:
        for i, c in enumerate(cases):
            name = c["case"]
            dg = c["design"]
            L, D = float(dg["L"]), float(dg["D"])
            mesh = os.path.join(out, name, "mesh.msh.h5")
            row = {"case": name, "L": L, "D": D, "L_over_D": round(L / D, 3),
                   "a_ratio": float(dg["a_ratio"]), "c_ratio": float(dg["c_ratio"]),
                   "n": float(dg["n"]), "V": args.v,
                   "F_d_N": None, "Cd": None, "converged": False,
                   "status": "error", "chunks": 0, "ok": False, "error": ""}
            if not os.path.exists(mesh):
                row["error"] = "缺 mesh.msh.h5"
            else:
                try:
                    f, cd, conv, chunks = solve_case(s, os.path.join(out, name), mesh, args.v, D)
                    row.update(F_d_N=round(f, 6), Cd=round(cd, 5),
                               converged=conv, chunks=chunks, ok=True,
                               status=("converged" if conv else "not_converged"))
                except Exception as exc:
                    row["error"] = str(exc)[:250]
            rows.append(row)
            el = time.time() - t0
            print(f"[{i+1}/{len(cases)}] {name} Cd={row['Cd']} F={row['F_d_N']} "
                  f"({el:.0f}s, eta {el/(i+1)*(len(cases)-i-1):.0f}s)", flush=True)
    finally:
        s.exit()

    csv_path = os.path.join(out, "cfd_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    ok = [r for r in rows if r["ok"]]
    cds = sorted(r["Cd"] for r in ok)
    summary = {"manifest": os.path.abspath(args.manifest), "V": args.v,
               "solver": "ANSYS Fluent 2D axisymmetric, SST k-omega",
               "n_ok": len(ok), "n_fail": len(rows) - len(ok),
               "n_converged": sum(1 for r in rows if r.get("converged")),
               "n_not_converged": sum(1 for r in rows
                                      if r.get("ok") and not r.get("converged")),
               "Cd": ({"min": cds[0], "median": cds[len(cds)//2], "max": cds[-1]}
                      if cds else None),
               "elapsed_s": round(time.time() - t0, 1), "results_csv": csv_path,
               "cases": rows}
    with open(os.path.join(out, "cfd_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    conv_rows = [r for r in rows if r["ok"] and r["converged"]]
    conv_csv = os.path.join(out, "cfd_results_converged.csv")
    with open(conv_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(conv_rows)
    summary["converged_csv"] = conv_csv
    summary["n_converged_csv"] = len(conv_rows)
    print(f"[solve_all] ok {len(ok)}/{len(rows)}，收敛 {len(conv_rows)}，"
          f"{summary['elapsed_s']} s")
    print(f"[solve_all] 全部: {csv_path}")
    print(f"[solve_all] 仅收敛（代理模型用）: {conv_csv}")


if __name__ == "__main__":
    main()
