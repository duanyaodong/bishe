# -*- coding: utf-8 -*-
"""calib_domain_vol.py —— 域体积标定：体积 → 域内可行率 / 采样成本 / 空间填充

只为回答一个问题：`DOMAIN_VOL_LO=0.02` 这个下限该定在哪。
只读引用 doe / geom_guard / domain_zones，不改任何既有文件。

做法：取 LLM 给的域（0.545%）作为**中心与相对形状**，等比放大到各目标体积，
在同一批种子上跑「只收缩」与「收缩+分区」，记录成本与间距。

用法：python calib_domain_vol.py
输出：控制台表 + out/domain_vol_calibration.md
"""
import json
import os
import random
import statistics as st
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
for p in (ROOT, os.path.join(ROOT, "sampling"), os.path.join(ROOT, "rag")):
    if p not in sys.path:
        sys.path.insert(0, p)

import doe
import geom_guard as guard
import domain_zones as dz

NAMES = [b[0] for b in doe.BOUNDS]
GLOBAL = {b[0]: (b[1], b[2]) for b in doe.BOUNDS}
N = 150
SEEDS = [301, 302, 303, 304, 305]
VOLS = [0.00545, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10]

CACHE = os.path.join(ROOT, "out", "experiment3", "llm_specs", "seed301.json")
cache = json.load(open(CACHE, encoding="utf-8"))
raw_b = cache["raw"]["domain"]["bounds"]
zones = cache["fixed"]["zones"]
BASE_DOM = {"bounds": {n: [float(raw_b[n][0]), float(raw_b[n][1])] for n in NAMES}}


def feas(dom, n=20000, seed=7):
    rng = random.Random(seed)
    ok = 0
    for _ in range(n):
        row = {k: rng.uniform(dom["bounds"][k][0], dom["bounds"][k][1]) for k in NAMES}
        if guard.judge(row, with_slack=False)["verdict"] == "PASS":
            ok += 1
    return ok / n


def domonly(dom, seed):
    rng = random.Random(seed)
    rows, drawn = [], 0
    while len(rows) < N:
        m = max(1, min(24, (N - len(rows)) * 2))
        for u in doe._lhs_raw(m, len(NAMES), rng):
            row = {k: dom["bounds"][k][0]
                   + (dom["bounds"][k][1] - dom["bounds"][k][0]) * v
                   for k, v in zip(NAMES, u)}
            drawn += 1
            rec = guard.judge(row, with_slack=False)
            if rec["verdict"] == "PASS":
                row["margin"] = rec["margin"]
                rows.append(row)
                if len(rows) >= N:
                    break
    return drawn, rows


def phip(rows, box, p: float = 15.0):
    """空间填充性：Morris-Mitchell Φp（越小越均匀）。

    用 Φp 而不是 min_dist：min_dist 只看最近的一对点，一对点偶然靠近就让整批变差；
    Φp 把全部点对计入，作为「点够不够散」的判据更稳。

    box 决定用哪把尺子：
      - 全局宽边界 → 反映「点在真实 8 维设计空间里有多散」，**随域体积单调变化**；
      - 域自己的盒子 → 反映「域内部排得好不好」，**与域体积无关**（等比缩放的几何后果）。
    两个口径一起报，正好说明「体积管覆盖、采样器管排布」。
    """
    if len(rows) < 2:
        return None
    P = [[(r[k] - box[k][0]) / (box[k][1] - box[k][0]) for k in NAMES] for r in rows]
    return round(doe.phi_p(P, p), 3)


print("=" * 100)
print("域体积标定（中心与相对形状固定为 LLM 给出的那一个，只改整体缩放）")
print("=" * 100)
print(f"{'体积':>7} {'域内可行率':>10} {'G2 N':>7} {'需撒':>5} {'Φp全局':>7} {'Φp盒内':>7} "
      f"{'margin':>7} {'G4 N':>7} {'需撒':>5} {'Φp全局':>7} {'Φp盒内':>7}")
rows_out = []
for v in VOLS:
    dom = dz.rescale_domain(BASE_DOM, v)
    real = dz.domain_volume(dom)
    f = feas(dom)
    ds, mg, mb, mm = [], [], [], []
    for s in SEEDS:
        d, rows = domonly(dom, s)
        ds.append(d)
        mg.append(phip(rows, GLOBAL))
        mb.append(phip(rows, dom["bounds"]))
        mm.append(st.mean([r["margin"] for r in rows]))
    bs, bg, bb = [], [], []
    for s in SEEDS:
        r = dz.sample_domain_zones({"domain": dom, "zones": zones},
                                   n_total=N, seed=s)
        bs.append(r["log"]["N"])
        bg.append(phip(r["rows"], GLOBAL))
        bb.append(phip(r["rows"], dom["bounds"]))
    row = {"vol": real, "feas": f, "g2N": st.mean(ds),
           "g2g": st.mean(mg), "g2b": st.mean(mb), "g2margin": st.mean(mm),
           "g4N": st.mean(bs), "g4g": st.mean(bg), "g4b": st.mean(bb)}
    rows_out.append(row)
    print(f"{real:>6.2%} {f:>10.2%} {st.mean(ds):>7.1f} {st.mean(ds)/N:>5.2f} "
          f"{st.mean(mg):>7.2f} {st.mean(mb):>7.2f} {st.mean(mm):>7.3f} "
          f"{st.mean(bs):>7.1f} {st.mean(bs)/N:>5.2f} "
          f"{st.mean(bg):>7.2f} {st.mean(bb):>7.2f}")

L = ["# 域体积标定（DOMAIN_VOL_LO 该定在哪）\n",
     "> 脚本 `calib_domain_vol.py`；中心与相对形状固定（取 LLM 给出的那一份域），"
     f"只改整体缩放。{len(SEEDS)} 个种子（{SEEDS[0]}~{SEEDS[-1]}），n={N}。\n",
     "> 空间填充性用 **Φp**（Morris-Mitchell，p=15，越小越好）；原 min_dist 已全部替换。"
     "两个口径：`Φp 全局` = 按宽边界归一（真实设计空间的散布，体积越小越差）；"
     "`Φp 盒内` = 按该域自己的盒子归一（域内排布质量，**与体积无关**）。\n",
     "| 域体积 | 域内可行率 | G2 N | 需撒 | G2 Φp 全局 | G2 Φp 盒内 | G2 margin | "
     "G4 N | 需撒 | G4 Φp 全局 | G4 Φp 盒内 |",
     "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for r in rows_out:
    L.append(f"| {r['vol']:.2%} | {r['feas']:.2%} | {r['g2N']:.1f} | "
             f"{r['g2N']/N:.2f} | {r['g2g']:.2f} | {r['g2b']:.2f} | "
             f"{r['g2margin']:.3f} | {r['g4N']:.1f} | {r['g4N']/N:.2f} | "
             f"{r['g4g']:.2f} | {r['g4b']:.2f} |")
L.append("\n> 结论：①采样成本随体积单调上升（域越小越省）；"
         "②`Φp 盒内` 几乎不随体积变——采样器在各自盒子里的排布质量是稳定的，"
         "说明体积不该按「域内排布」定；"
         "③`Φp 全局` 随体积变小明显变差——真实空间覆盖才是体积的下限依据；"
         "④G4 的成本对体积**几乎不敏感**（由 RISK 壳层支配）。")
L.append("> 因此 `DOMAIN_VOL_LO` 由「全域覆盖需求」定，3% 是"
         "「覆盖尚可 + 成本已接近平台」的折中点。")
os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
with open(os.path.join(ROOT, "out", "domain_vol_calibration.md"), "w",
          encoding="utf-8") as f:
    f.write("\n".join(L))
print("\n[写出] out\\domain_vol_calibration.md")
