# -*- coding: utf-8 -*-
"""3 场景 pilot：在 Pareto 前沿上按不同约束取最优解。

S1 轻量化：min mass, s.t. u<=0.05, Cd<=0.11
S2 高刚度：min u,    s.t. mass<=350, Cd<=0.11
S3 低阻：  min Cd,   s.t. mass<=350, u<=0.05
"""
import argparse
import csv
import json
import os

ALL8 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
SCEN = [
    ("lightweight", "mass_total_g", {"u_max_mm": 0.05, "Cd": 0.11}),
    ("stiffness", "u_max_mm", {"mass_total_g": 350.0, "Cd": 0.11}),
    ("low_drag", "Cd", {"mass_total_g": 350.0, "u_max_mm": 0.05}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pareto", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out = os.path.abspath(args.out or os.path.join(os.path.dirname(args.pareto), "scenario_pilot.json"))
    rows = list(csv.DictReader(open(args.pareto, encoding="utf-8-sig")))
    result = {"pareto": os.path.abspath(args.pareto), "n_pareto": len(rows), "scenarios": {}}
    picked = []
    for name, obj, cons in SCEN:
        feas = []
        for r in rows:
            if all(float(r[k]) <= v for k, v in cons.items()):
                feas.append(r)
        if not feas:
            result["scenarios"][name] = {"feasible": 0, "objective": obj,
                                         "constraints": cons}
            continue
        best = min(feas, key=lambda r: float(r[obj]))
        entry = {"feasible": len(feas), "objective": obj, "constraints": cons,
                 "best": {k: best[k] for k in ALL8 + [obj]}}
        result["scenarios"][name] = entry
        picked.append({"scenario": name, **{k: best[k] for k in ALL8 + [obj]}})
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    csv_path = os.path.join(os.path.dirname(out), "scenario_best.csv")
    if picked:
        fields = ["scenario"] + ALL8 + ["mass_total_g", "u_max_mm", "Cd"]
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader(); w.writerows(picked)
    print(f"[pilot] {len(rows)} 个 Pareto 点")
    for name, e in result["scenarios"].items():
        if e["feasible"]:
            b = e["best"]
            print(f"  {name}: feasible={e['feasible']} best {e['objective']}={b[e['objective']]}")
        else:
            print(f"  {name}: 无可行点")
    print(f"[pilot] -> {out}")


if __name__ == "__main__":
    main()
