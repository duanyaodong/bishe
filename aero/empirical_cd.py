# -*- coding: utf-8 -*-
"""empirical_cd.py —— 经验公式快速计算机身阻力系数（临时低保真通道）。

注意：CFD 部分（aero/mesh_all.py、solve_all.py 等）完整保留；本脚本只是
在代理模型/多目标优化调试阶段替代 CFD 的快速数据源，最终模型应以 CFD 为准。

公式（与 aero/body_drag_batch.py 一致）：
  Re = ρ V L / μ
  Cf = 0.075 / (log10(Re) − 2)²                 ITTC-1957
  k  = 1 + 1.5 (D/L)^1.5 + 7 (D/L)^3            Hoerner 回转体形状因子
  Cd = Cf · (S_wet / A_ref) · k

输出（训练可直接消费）：
  <run>/cd_empirical.csv
  <run>/cd_empirical.json
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from body_drag_batch import estimate  # noqa: E402

RHO, MU = 1.225, 1.81e-5
FIELDS = ["case", "L", "D", "a_ratio", "c_ratio", "n", "V",
          "Re", "Cf", "s_wet_mm2", "a_ref_mm2", "form_factor",
          "Cd", "status", "source"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--v", type=float, default=30.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    man = json.load(open(args.manifest, encoding="utf-8-sig"))
    run_dir = man.get("run_dir") or os.path.dirname(os.path.abspath(args.manifest))
    out = os.path.abspath(args.out or run_dir)
    rows = []
    for c in man.get("cases", []):
        if not c.get("ok"):
            continue
        d = c["design"]
        L, D = float(d["L"]), float(d["D"])
        ka, kc, n = float(d["a_ratio"]), float(d["c_ratio"]), float(d["n"])
        r = estimate(L, D, ka, kc, n, args.v, RHO, MU)
        rows.append({
            "case": c["case"], "L": L, "D": D,
            "a_ratio": ka, "c_ratio": kc, "n": n, "V": args.v,
            "Re": round(r["Re"], 1), "Cf": round(r["Cf"], 8),
            "s_wet_mm2": round(r["s_wet_mm2"], 3),
            "a_ref_mm2": round(r["a_ref_mm2"], 3),
            "form_factor": round(r["k_form"], 6),
            "Cd": round(r["Cd"], 6),
            "status": "empirical", "source": "Hoerner+ITTC",
        })

    os.makedirs(out, exist_ok=True)
    csv_path = os.path.join(out, "cd_empirical.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader(); w.writerows(rows)

    cds = sorted(r["Cd"] for r in rows)
    summary = {"manifest": os.path.abspath(args.manifest), "V": args.v,
               "method": "Hoerner form factor + ITTC-1957 friction",
               "n": len(rows),
               "Cd": {"min": cds[0], "median": cds[len(cds) // 2], "max": cds[-1]},
               "results_csv": csv_path}
    with open(os.path.join(out, "cd_empirical.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[empirical] {len(rows)} 例，V={args.v} m/s")
    print(f"[empirical] Cd: min {cds[0]:.4f} | median {cds[len(cds)//2]:.4f} | max {cds[-1]:.4f}")
    print(f"[empirical] -> {csv_path}")


if __name__ == "__main__":
    main()
