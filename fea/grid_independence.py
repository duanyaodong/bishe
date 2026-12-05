# -*- coding: utf-8 -*-
"""FEA 网格无关性：逐级加密 smrtsize，直到 u/sigma_root/eps_root 的 GCI < 2%。

非奇异判据：用臂根区域（r ∈ [55,95] mm）的 sigma_root / eps_root，而不是全局最大值。
"""
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("AWP_ROOT252", r"D:\Program Files\ANSYS Inc\v252")
from ansys.mapdl.core import launch_mapdl  # noqa: E402
import batch_solve as bs  # noqa: E402

CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "out", "batch150", "mass.csv")
XT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                  "out", "batch150", "case0000", "frame.step")
LEVELS = [6, 5, 4, 3, 2, 1]
TOL = 0.02


def gci(f_coarse, f_med, f_fine, r):
    """三点 GCI（fine 为最密）。r 为相邻网格细化比（h_coarse/h_med ≈ h_med/h_fine）。"""
    try:
        if abs(f_med - f_fine) < 1e-14:
            return 0.0
        if abs(f_coarse - f_med) < 1e-14:
            return float("inf")
        p = math.log(abs((f_coarse - f_med) / (f_med - f_fine))) / math.log(r)
        denom = r ** p - 1.0
        if denom <= 1e-9:
            return float("inf")
        return 1.25 * abs((f_med - f_fine) / f_fine) / denom
    except Exception:
        return float("inf")


def main():
    row = next(iter(csv.DictReader(open(CSV, encoding="utf-8-sig"))))
    rec = {}
    for k, v in row.items():
        try:
            rec[k] = float(v)
        except ValueError:
            rec[k] = v
    rec["case"] = row["case"]
    rec["frame_step"] = os.path.abspath(XT)

    m = launch_mapdl(run_location=os.path.abspath("out/_fea_grid2"), jobname="grid2",
                     nproc=2, override=True, loglevel="ERROR")
    rows = []
    try:
        for sm in LEVELS:
            out = bs.solve_one(m, rec, 500.0, 100.0, 230.0, 1.5, frame_smrtsize=sm)
            r = {"sm": sm, "nodes": out.get("nodes"), "u": out.get("u_max_mm"),
                 "sig": out.get("sigma_root_mpa"), "eps": out.get("eps_root")}
            rows.append(r)
            print(f"sm={sm}: nodes={r['nodes']} u={r['u']} sig_root={r['sig']} "
                  f"eps_root={r['eps']}", flush=True)
            if len(rows) >= 3:
                # 用节点数估计有效尺寸 h ∝ N^(-1/3)
                h = [x["nodes"] ** (-1.0 / 3.0) for x in rows[-3:]]
                r1 = h[0] / h[1]
                r2 = h[1] / h[2]
                r_eff = (r1 * r2) ** 0.5
                ok = True
                for key, name in (("u", "u"), ("sig", "sigma_root"), ("eps", "eps_root")):
                    seq = [x[key] for x in rows[-3:]]
                    if any(v is None for v in seq):
                        ok = False
                        continue
                    g = gci(seq[0], seq[1], seq[2], r_eff)
                    rel = abs(seq[2] - seq[1]) / abs(seq[2])
                    print(f"   {name}: rel={rel:.3%} GCI={g:.3%} r_eff={r_eff:.3f}")
                    if g > TOL:
                        ok = False
                if ok:
                    print(f"[OK] 网格无关（GCI<2%）于 sm={sm}", flush=True)
                    break
    finally:
        m.exit()


if __name__ == "__main__":
    main()
