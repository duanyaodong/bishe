# -*- coding: utf-8 -*-
"""
check_model_sensitivity.py —— 8 个设计变量是否真的驱动几何（自检 / 回归）
================================================================================
跑两组检查：

A. 单变量扰动：以基准点为中心，把 8 个变量**逐个**改一点，确认
   · 模型体积发生变化（不是同一个模型），
   · 该变量对应的几何量确实跟着走（L↔包围盒长、wheelbase↔包围盒宽、
     D↔中心盘与机身直径、Ka/Kc↔a/c、n↔母线指数、arm_t/arm_w↔板厚/板宽）。

B. 逐行 CSV：写一份 3 行、L/D/wheelbase 各不相同的合法 CSV，
   走 aircraft.build_from_csv 真流程，确认每个 case 的包围盒长度等于**该行**的 L。
   （这是 2026-11-30 之前的老 bug：当时所有行共用一组全局 L/d/wheelbase。）

顺带查一处容易漂移的地方：frame_p / myring_body_p 里的合法区间必须与
doe.BOUNDS 一致（历史上 arm_t 写死 10~20、n 写死 ≤2.5，导致采样域内的
样本建不出来）。

用法：
    .venv\\Scripts\\python.exe check_model_sensitivity.py
    .venv\\Scripts\\python.exe check_model_sensitivity.py --no-csv   # 只跑 A 组
"""

import argparse
import csv
import json
import math
import os
import sys
import time

import doe
import frame_p as fp
import myring_body_p as mb
import aircraft

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-4          # 体积相对变化下限：0.01%

# 基准点：geom_guard 的 BASE，落在 8 维宽边界内部且满足 13 条约束
BASE8 = dict(L=300.0, D=60.0, wheelbase=250.0,
             a_ratio=0.22, c_ratio=0.18, n=2.0, arm_t=12.0, arm_w=16.0)

# 每个变量：扰动后的值 + 一句话说明它应该动到哪里
PERTURB = [
    ("L",         320.0, "包围盒 X 长度 / 机身 a,b,c"),
    ("D",          70.0, "中心盘直径 / 机身最大直径"),
    ("wheelbase", 265.0, "包围盒 Y、Z 长度 / 机臂长度"),
    ("a_ratio",     0.24, "a = Ka·L / 机身体积"),
    ("c_ratio",     0.20, "c = Kc·L / 艉锥角 / 机身体积"),
    ("n",            2.4, "艏部母线指数 / 机身体积"),
    ("arm_t",       14.0, "机架板厚 / 机架体积"),
    ("arm_w",       18.0, "机臂宽度 / 机架体积"),
]


def build(**kw) -> dict:
    params = aircraft.make_params(**kw)
    parts = aircraft.build_parts(params)
    assy = aircraft.build_assembly(params, parts)
    return aircraft.summary(params, parts, assy)


def rel(a, b) -> float:
    return abs(float(a) - float(b)) / max(1e-9, abs(float(b)))


def close(a, b, tol=0.05) -> bool:
    return abs(float(a) - float(b)) <= tol


def check_bounds() -> tuple:
    """建模层不应再自带区间：doe.BOUNDS 的端点必须被接受，越界一点点必须被拒绝。
    这验证「上下限只来自采样阶段知识库」确实生效（曾经 drift 过一次：
    frame_p 写死 10~20、mb 写死 n≤2.5，采样域里的点建不出来）。"""
    body = mb.make_params(L=300.0, d=60.0, a_ratio=0.225, c_ratio=0.175, n=2.0)
    body_base = dict(a_ratio=0.225, c_ratio=0.175, n=2.0)

    def body_call(**kw):
        return mb.make_params(L=300.0, d=60.0, **{**body_base, **kw})

    def frame_call(**kw):
        p = dict(arm_w=20.0, arm_t=12.0)
        p.update(kw)
        return fp.make_frame_params(body, wheelbase=250.0, **p)

    targets = {"a_ratio": body_call, "c_ratio": body_call, "n": body_call,
               "arm_w": frame_call, "arm_t": frame_call}

    rows, ok = [], True
    for name, call in targets.items():
        lo, hi = doe.BOUND[name]
        eps = max(1e-6, (hi - lo) * 0.001)
        good = True
        detail = []
        for v, expect in ((lo, True), (hi, True), (lo - eps, False), (hi + eps, False)):
            try:
                call(**{name: v})
                got = True
            except ValueError:
                got = False
            if got != expect:
                good = False
                detail.append(f"{v:g}→{'接受' if got else '拒绝'}")
        ok = ok and good
        rows.append((name, f"[{lo:g}, {hi:g}]", good,
                     "端点接受 / 越界拒绝" if not detail else "异常：" + "，".join(detail)))
    return rows, ok


def check_perturbations() -> tuple:
    """A 组：逐个扰动 8 个变量。"""
    t0 = time.time()
    base = build(**BASE8)
    v0 = base["volume_mm3"]["total"]
    rows = []

    for name, val, what in PERTURB:
        kw = dict(BASE8)
        kw[name] = val
        try:
            info = build(**kw)
        except Exception as exc:
            rows.append((name, BASE8[name], val, what, f"建模失败：{exc}", False))
            continue

        dv = rel(info["volume_mm3"]["total"], v0)
        dg = info["design"]
        checks = [("体积变化", dv > TOL, f"{dv * 100:.3f}%"),
                  ("design 回读", close(dg[name], val, 1e-6), f"{dg[name]:g}")]

        if name == "L":
            checks.append(("包围盒X=L", close(info["bbox_mm"][0], val), f"{info['bbox_mm'][0]:g}"))
            checks.append(("a=Ka·L", close(info["body"]["a"], BASE8["a_ratio"] * val, 0.02),
                           f"{info['body']['a']:g}"))
        elif name == "D":
            checks.append(("中心盘=D", close(info["frame"]["ring_od"], val), f"{info['frame']['ring_od']:g}"))
        elif name == "wheelbase":
            want = val / math.sqrt(2.0) + info["frame"]["pad_d"]
            checks.append(("包围盒Y=Wb/√2+28", close(info["bbox_mm"][1], want, 0.1),
                           f"{info['bbox_mm'][1]:g} vs {want:.2f}"))
        elif name == "a_ratio":
            checks.append(("a=Ka·L", close(info["body"]["a"], val * BASE8["L"], 0.02),
                           f"{info['body']['a']:g}"))
        elif name == "c_ratio":
            checks.append(("c=Kc·L", close(info["body"]["c"], val * BASE8["L"], 0.02),
                           f"{info['body']['c']:g}"))
        elif name == "n":
            checks.append(("母线指数", close(info["body"]["n"], val, 1e-6), f"{info['body']['n']:g}"))
        elif name == "arm_t":
            checks.append(("板厚", close(info["frame"]["arm_t"], val, 0.01),
                           f"{info['frame']['arm_t']:g}"))
        elif name == "arm_w":
            checks.append(("板宽", close(info["frame"]["arm_w"], val, 0.01),
                           f"{info['frame']['arm_w']:g}"))

        ok = all(c[1] for c in checks)
        detail = "；".join(f"{c[0]} {c[2]}" for c in checks)
        rows.append((name, BASE8[name], val, what, detail, ok))

    return rows, base, time.time() - t0


def check_csv() -> tuple:
    """B 组：3 行不同几何的 CSV，逐行建模。"""
    rows_in = [
        dict(L=280.0, D=60.0, wheelbase=250.0, a_ratio=0.22, c_ratio=0.18,
             n=2.0, arm_t=12.0, arm_w=16.0),
        dict(L=320.0, D=56.0, wheelbase=240.0, a_ratio=0.25, c_ratio=0.17,
             n=2.4, arm_t=9.0, arm_w=18.0),
        dict(L=240.0, D=44.0, wheelbase=215.0, a_ratio=0.28, c_ratio=0.22,
             n=2.8, arm_t=5.0, arm_w=15.0),
    ]
    out = os.path.join(HERE, "out", "sensitivity")
    os.makedirs(out, exist_ok=True)
    csv_path = os.path.join(out, "samples_3rows.csv")
    cols = ["case", "L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for i, r in enumerate(rows_in):
            w.writerow({"case": f"row{i}", **r})

    args = argparse.Namespace(from_csv=csv_path, L=None, D=None, wheelbase=None,
                              prop_d=127.0, gap=0.0, limit=0, resume=False,
                              assembly=False, keep=0, flat=True,
                              out=os.path.join(out, "cases"))
    rc = aircraft.build_from_csv(args)
    manifest_path = os.path.join(args.out, "manifest.json")
    with open(manifest_path, encoding="utf-8") as fh:
        man = json.load(fh)

    rows = []
    for i, case in enumerate(man["cases"]):
        ok = case["ok"] and close(case["bbox_mm"][0], rows_in[i]["L"], 0.1) \
             and close(case["design"]["D"], rows_in[i]["D"], 1e-6) \
             and close(case["design"]["wheelbase"], rows_in[i]["wheelbase"], 1e-6)
        rows.append((f"row{i}", rows_in[i]["L"], rows_in[i]["D"],
                     rows_in[i]["wheelbase"],
                     f"bbox={case['bbox_mm'][0]:g}  L回读={case['design'].get('L', '—')}",
                     ok))
    return rows, rc == 0, man


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="8 变量建模自检")
    ap.add_argument("--no-csv", action="store_true", help="跳过 B 组（逐行 CSV）")
    args = ap.parse_args(argv)

    print("=" * 78)
    print("检查 0：上下限是否只来自采样知识库（端点必须被接受，越界必须被拒绝）")
    print("=" * 78)
    brows, bok = check_bounds()
    print(f"{'变量':<10}{'doe.BOUNDS':<18}{'判定':<6}细节")
    for name, rng, ok, detail in brows:
        print(f"{name:<10}{rng:<18}{'✅' if ok else '❌':<6}{detail}")

    print()
    print("=" * 78)
    print(f"检查 A：单变量扰动（基准点 {BASE8}）")
    print("=" * 78)
    rows, base, dt = check_perturbations()
    print(f"基准：体积 {base['volume_mm3']['total']:,.0f} mm³  "
          f"质量 {base['mass_g']:.2f} g  包围盒 {' × '.join(str(v) for v in base['bbox_mm'])}")
    print()
    print(f"{'变量':<10}{'基准':>9}{'→':^3}{'扰动':>8}  {'判定':<4} 细节")
    for name, a, b, what, detail, ok in rows:
        print(f"{name:<10}{a:>9g} {'→':^3}{b:>8g}  {'✅' if ok else '❌'}   {detail}")
    print(f"\nA 组耗时 {dt:.1f} s")

    ok_all = bok and all(r[5] for r in rows)

    if not args.no_csv:
        print()
        print("=" * 78)
        print("检查 B：逐行 CSV（3 行几何各不相同，验证每行用自己的 L/D/wheelbase）")
        print("=" * 78)
        crows, cok, man = check_csv()
        print(f"{'case':<7}{'L':>7}{'D':>7}{'wheelbase':>11}  判定  细节")
        for name, L, D, W, detail, ok in crows:
            print(f"{name:<7}{L:>7g}{D:>7g}{W:>11g}  {'✅' if ok else '❌'}   {detail}")
        print(f"\n成功 {man['n_ok']} / 共 {man['n_total']}；manifest：{os.path.join(HERE, 'out', 'sensitivity', 'cases', 'manifest.json')}")
        ok_all = ok_all and cok

    print()
    print("=" * 78)
    print("总判定：" + ("全部通过 ✅" if ok_all else "有检查未通过 ❌"))
    print("=" * 78)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
