# -*- coding: utf-8 -*-
"""用 .venv（cadquery）为 manifest 里每例生成 2D 流体域 STEP。"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_domain_step import make_domain  # noqa: E402
import cadquery as cq  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    man = json.load(open(args.manifest, encoding="utf-8-sig"))
    run_dir = man.get("run_dir") or os.path.dirname(os.path.abspath(args.manifest))
    out = os.path.abspath(args.out or os.path.join(run_dir, "cfd"))
    cases = [c for c in man.get("cases", []) if c.get("ok")]
    if args.limit:
        cases = cases[:args.limit]
    for c in cases:
        dg = c["design"]
        d = os.path.join(out, c["case"])
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "domain.step")
        cq.exporters.export(make_domain(float(dg["L"]), float(dg["D"]),
                                        float(dg["a_ratio"]), float(dg["c_ratio"]),
                                        float(dg["n"])), p)
        print("domain:", p)
    print(f"[domains] {len(cases)} 个 -> {out}")


if __name__ == "__main__":
    main()
