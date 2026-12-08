# -*- coding: utf-8 -*-
"""闭环决策：读 error_map.json，决定 回填 / 局部补点 / 改模型 / 停止。"""
import argparse
import json
import os

RESP = ["u_avg_mm", "mass_total_g", "Cd"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--error-map", required=True)
    ap.add_argument("--n-local", type=int, default=30)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    em = json.load(open(args.error_map, encoding="utf-8"))
    decisions = {"error_map": os.path.abspath(args.error_map), "actions": [],
                 "backfill": [], "local_regions": [], "model_change": []}

    for name in RESP:
        r = em.get("responses", {}).get(name)
        if not r:
            continue
        thr = r.get("threshold", 10.0)
        bad = r.get("bad_regions", [])
        overall = r.get("overall", {}).get("MedAPE", 0.0)
        if bad:
            decisions["local_regions"].append({"response": name, "regions": bad,
                                               "threshold": thr})
            decisions["actions"].append("local_doe")
        elif overall > thr:
            decisions["model_change"].append({"response": name,
                                              "overall_MedAPE": overall,
                                              "threshold": thr})
            decisions["actions"].append("model_change")
        else:
            decisions["actions"].append("stop")

    isolated = em.get("isolated") or []
    for pt in isolated:
        for name in ("u_avg_mm", "mass_total_g"):
            if name in pt and abs(pt[name]["err_pct"]) > 10.0:
                decisions["backfill"].append({"case": pt["case"], "response": name,
                                              "err_pct": pt[name]["err_pct"]})
    if decisions["backfill"]:
        decisions["actions"].append("backfill")

    actions = sorted(set(decisions["actions"]))
    if "local_doe" in actions:
        decision = "local_doe"
    elif "backfill" in actions:
        decision = "backfill"
    elif "model_change" in actions:
        decision = "model_change"
    else:
        decision = "stop"
    decisions["decision"] = decision
    decisions["n_local"] = args.n_local

    out = os.path.abspath(args.out or os.path.join(os.path.dirname(args.error_map),
                                                   "loop_decision.json"))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(decisions, f, ensure_ascii=False, indent=2)
    print(f"[policy] decision={decision} backfill={len(decisions['backfill'])} "
          f"regions={len(decisions['local_regions'])} -> {out}")


if __name__ == "__main__":
    main()
