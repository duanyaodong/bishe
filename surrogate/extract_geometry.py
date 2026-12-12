# -*- coding: utf-8 -*-
"""对已有批次补算 CAD 几何特征（不重跑 FEA）。"""
import argparse, csv, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
import aircraft, frame_p as fp
from frame_geometry import frame_geometry_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    man = json.load(open(args.manifest, encoding="utf-8-sig"))
    rows = []; keys = None
    for c in man.get("cases", []):
        if not c.get("ok"):
            continue
        try:
            d = c["design"]
            p = aircraft.make_params(L=d["L"], D=d["D"], wheelbase=d["wheelbase"],
                                     a_ratio=d["a_ratio"], c_ratio=d["c_ratio"],
                                     n=d["n"], arm_t=d["arm_t"], arm_w=d["arm_w"])
            frame = fp.build_frame(p["frame"])
            g = frame_geometry_features(frame, p["frame"])
            g["case"] = c["case"]
            rows.append(g); keys = keys or list(g.keys())
        except Exception as exc:  # noqa: BLE001
            print("skip", c.get("case"), exc)
    fields = ["case"] + [k for k in (keys or []) if k != "case"]
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    print(f"[geometry] {len(rows)} -> {args.out}")


if __name__ == "__main__":
    main()
