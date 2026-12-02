# -*- coding: utf-8 -*-
"""
body_drag_batch.py —— 150 个机身在固定工况下的阻力系数快速估算（Hoerner/ITTC）
================================================================================
方法（工程/半经验，不是 CFD）：
  · 母线 r(x) 与建模完全一致（Myring 艏部 + 等直段 + 直锥艉）
  · 湿面积 S_wet = ∫ 2π r √(1+r'²) dx
  · 参考面积 A_ref = π (D/2)²
  · Re = ρ V L / μ
  · 摩擦系数 Cf = 0.075 / (log10(Re) − 2)²   （ITTC-1957）
  · 回转体形状因子 k = 1 + 1.5 (D/L)^1.5 + 7 (D/L)^3   （Hoerner）
  · Cd = Cf · (S_wet / A_ref) · k

输出：<run_dir>/aero_results.csv / aero_results.json
用法：
  .venv\\Scripts\\python.exe aero\\body_drag_batch.py --manifest out\\chat\\model_batch\\<批次>\\manifest.json
  ... --v 30 --rho 1.225 --mu 1.81e-5
"""
import argparse
import csv
import json
import math
import os

RHO, MU = 1.225, 1.81e-5        # kg/m³, Pa·s（15 °C 空气）
N_SAMPLE = 2000


def radius(L, D, a_ratio, c_ratio, n, x):
    a, c, R = a_ratio * L, c_ratio * L, D / 2.0
    b = L - a - c
    x = min(max(x, 0.0), L)
    if x <= a:
        q = 1.0 - ((x - a) / a) ** 2
        return R * q ** (1.0 / n) if q > 0 else 0.0
    if x <= a + b:
        return R
    w = x - a - b
    return max(0.0, R * (1.0 - w / c))


def estimate(L, D, a_ratio, c_ratio, n, V, rho=RHO, mu=MU):
    xs = [L * i / (N_SAMPLE - 1) for i in range(N_SAMPLE)]
    rs = [radius(L, D, a_ratio, c_ratio, n, x) for x in xs]
    s_wet = 0.0
    for i in range(1, N_SAMPLE):
        dx = xs[i] - xs[i - 1]
        dr = rs[i] - rs[i - 1]
        s_wet += 2.0 * math.pi * 0.5 * (rs[i] + rs[i - 1]) * math.hypot(dx, dr)
    a_ref = math.pi * (D / 2.0) ** 2
    re = rho * V * (L / 1000.0) / mu      # L 是 mm，Re 用 m
    cf = 0.075 / (math.log10(re) - 2.0) ** 2
    k = 1.0 + 1.5 * (D / L) ** 1.5 + 7.0 * (D / L) ** 3
    cd = cf * (s_wet / a_ref) * k
    return {"s_wet_mm2": s_wet, "a_ref_mm2": a_ref, "Re": re,
            "Cf": cf, "k_form": k, "Cd": cd}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="")
    ap.add_argument("--v", type=float, default=30.0, help="来流速度 m/s")
    ap.add_argument("--rho", type=float, default=RHO)
    ap.add_argument("--mu", type=float, default=MU)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    man_path = args.manifest
    if not man_path:
        root = "out/chat/model_batch"
        dirs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
        man_path = os.path.join(root, dirs[-1], "manifest.json")
    man = json.load(open(man_path, encoding="utf-8-sig"))
    run_dir = man.get("run_dir") or os.path.dirname(os.path.abspath(man_path))
    out_dir = os.path.abspath(args.out or run_dir)
    os.makedirs(out_dir, exist_ok=True)

    rows, cases = [], []
    for c in man.get("cases", []):
        if not c.get("ok"):
            continue
        dg = c["design"]
        L, D = float(dg["L"]), float(dg["D"])
        r = estimate(L, D, float(dg["a_ratio"]), float(dg["c_ratio"]), float(dg["n"]),
                     args.v, args.rho, args.mu)
        row = {"case": c["case"], "L": L, "D": D, "L_over_D": L / D,
               "a_ratio": dg["a_ratio"], "c_ratio": dg["c_ratio"], "n": dg["n"],
               "V": args.v, **{k: round(v, 6) for k, v in r.items()}}
        rows.append(row)
        cases.append(row)

    csv_path = os.path.join(out_dir, "aero_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    cds = sorted(r["Cd"] for r in rows)
    summary = {
        "manifest": os.path.abspath(man_path), "run_dir": run_dir,
        "method": "Hoerner form factor + ITTC-1957 friction (engineering estimate, not CFD)",
        "V_m_s": args.v, "rho": args.rho, "mu": args.mu,
        "n_cases": len(rows),
        "Cd": {"min": cds[0], "median": cds[len(cds) // 2], "max": cds[-1]},
        "Re": {"min": min(r["Re"] for r in rows), "max": max(r["Re"] for r in rows)},
        "results_csv": csv_path,
    }
    with open(os.path.join(out_dir, "aero_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[aero] {len(rows)} 个机身，V={args.v} m/s")
    print(f"[aero] Cd: min {cds[0]:.4f} | median {cds[len(cds)//2]:.4f} | max {cds[-1]:.4f}")
    print(f"[aero] -> {csv_path}")


if __name__ == "__main__":
    main()
