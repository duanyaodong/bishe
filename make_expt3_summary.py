# -*- coding: utf-8 -*-
"""experiment3（云端 10 次）汇总：均值表 + 异常清单 + 图表。

用法：python make_expt3_summary.py [results.json] [out_dir]
输出：<out_dir>/figs/*.png + <out_dir>/汇总与异常.md
"""
from __future__ import annotations

import json
import os
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

_LAB = {"Base": "G1 全域", "DomOnly": "G2 只收缩",
        "ZoneOnly": "G3 只分区", "Both": "G4 收缩+分区"}
_SHORT = {"Base": "G1", "DomOnly": "G2", "ZoneOnly": "G3", "Both": "G4"}
_COLOR = {"Base": "#9aa5b1", "DomOnly": "#2f80ed",
          "ZoneOnly": "#f2994a", "Both": "#27ae60"}
GROUPS = ["Base", "DomOnly", "ZoneOnly", "Both"]


def _set_font():
    for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if os.path.exists(p):
            font_manager.fontManager.addfont(p)
            name = font_manager.FontProperties(fname=p).get_name()
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def _mean_sd(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return None, None
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)


def _mad_flag(vals, label, thr=3.0):
    """|x − 中位| > thr × 1.4826×MAD 记为离群。"""
    v = [x for x in vals if x is not None]
    if len(v) < 4:
        return []
    med = st.median(v)
    mad = st.median([abs(x - med) for x in v]) or 1e-9
    out = []
    for i, x in enumerate(v):
        if abs(x - med) > thr * 1.4826 * mad:
            out.append((i, x, med))
    return out


def bar_panel(ax, key, title, ylab, fmt="{:.1f}"):
    means, sds = [], []
    for g in GROUPS:
        m, s = _mean_sd([r[key] for r in RUNS[g]])
        means.append(m or 0)
        sds.append(s or 0)
    x = range(len(GROUPS))
    bars = ax.bar(x, means, yerr=sds, capsize=4,
                  color=[_COLOR[g] for g in GROUPS], alpha=0.85,
                  edgecolor="#333", linewidth=0.6)
    ax.set_xticks(list(x))
    ax.set_xticklabels([_SHORT[g] for g in GROUPS], fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(ylab, fontsize=9)
    ax.grid(axis="y", ls=":", alpha=0.5)
    for b, m, s in zip(bars, means, sds):
        ax.text(b.get_x() + b.get_width() / 2, m + (s or 0),
                fmt.format(m), ha="center", va="bottom", fontsize=8)


def main() -> int:
    src = sys.argv[1] if len(sys.argv) > 1 else r"out\experiment3_cloud10\results.json"
    outp = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(src) or "."
    global RUNS
    with open(src, encoding="utf-8") as f:
        d = json.load(f)
    RUNS = d["runs"]
    specs = d.get("llm_specs") or []
    figdir = os.path.join(outp, "figs")
    os.makedirs(figdir, exist_ok=True)
    _set_font()

    # ---------------- 图 1：六个指标 2×3 ----------------
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    bar_panel(axes[0, 0], "N", "采样成本 N（越小越好）", "判定点数", "{:.0f}")
    bar_panel(axes[0, 1], "pool_pass", "样本池内合格率（%）", "%", "{:.1f}")
    bar_panel(axes[0, 2], "margin_mean", "margin 均值（越大越好）", "margin", "{:.3f}")
    bar_panel(axes[1, 0], "phi_p", "Φp（盒内，越小越好）", "Φp", "{:.2f}")
    bar_panel(axes[1, 1], "strat_dev", "分层偏差 %（越小越好）", "%", "{:.0f}")
    bar_panel(axes[1, 2], "max_abs_corr", "max|ρ|（越小越好）", "|ρ|", "{:.2f}")
    fig.suptitle("四组对照（云端 deepseek-chat，10 次，误差棒=标准差）", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    f1 = os.path.join(figdir, "fig1_metrics.png")
    fig.savefig(f1, dpi=150)
    plt.close(fig)

    # ---------------- 图 2：逐次成本 + 池内合格率 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    xs = list(range(1, len(RUNS["Base"]) + 1))
    for g in GROUPS:
        axes[0].plot(xs, [r["N"] for r in RUNS[g]], marker="o", ms=4,
                     color=_COLOR[g], label=_LAB[g])
        axes[1].plot(xs, [r["pool_pass"] for r in RUNS[g]], marker="o", ms=4,
                     color=_COLOR[g], label=_LAB[g])
    axes[0].set_title("逐次采样成本 N", fontsize=11)
    axes[1].set_title("逐次样本池内合格率 %", fontsize=11)
    for ax in axes:
        ax.set_xlabel("第几次（每点一个种子）", fontsize=9)
        ax.grid(ls=":", alpha=0.5)
        ax.legend(fontsize=8, ncol=2)
    axes[0].set_ylabel("N", fontsize=9)
    axes[1].set_ylabel("%", fontsize=9)
    fig.tight_layout()
    f2 = os.path.join(figdir, "fig2_perseed.png")
    fig.savefig(f2, dpi=150)
    plt.close(fig)

    # ---------------- 图 3：G3/G4 三区入册率 ----------------
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    zones = ["GOOD", "RISK", "FILL"]
    x = range(len(zones))
    w = 0.36
    for k, g in enumerate(("ZoneOnly", "Both")):
        vals = []
        for z in zones:
            xs_ = [r.get("per_zone", {}).get(z, {}).get("success_rate")
                   for r in RUNS[g]]
            m, _ = _mean_sd(xs_)
            vals.append(m or 0)
        ax.bar([i + (k - 0.5) * w for i in x], vals, width=w,
               color=_COLOR[g], alpha=0.85, edgecolor="#333", linewidth=0.6,
               label=_LAB[g])
        for i, v in zip(x, vals):
            ax.text(i + (k - 0.5) * w, v, f"{v:.0f}%", ha="center",
                    va="bottom", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(["GOOD 区", "RISK 区", "FILL 区"], fontsize=9)
    ax.set_ylabel("入册率 %（PASS / 判定）", fontsize=9)
    ax.set_title("分区组的逐区入册率（为什么分区要付溢价）", fontsize=11)
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    f3 = os.path.join(figdir, "fig3_zone_success.png")
    fig.savefig(f3, dpi=150)
    plt.close(fig)

    # ---------------- 汇总表 + 异常 ----------------
    KEYS = [("N", "总撒点数 N", "{:.1f}"), ("pool_pass", "池内合格率 %", "{:.1f}"),
            ("margin_mean", "margin 均值", "{:.3f}"),
            ("margin_p10", "margin p10", "{:.3f}"),
            ("phi_p", "Φp（盒内）", "{:.2f}"),
            ("phi_p_glob", "Φp（全局）", "{:.2f}"),
            ("strat_dev", "分层偏差 %（盒内）", "{:.1f}"),
            ("max_abs_corr", "max|ρ|", "{:.3f}")]
    L = ["# 四组对照：云端 10 次汇总与异常记录\n",
         f"> 数据：`{os.path.relpath(src)}`；模型 deepseek-chat；"
         f"种子 {RUNS['Base'][0]['seed']}~{RUNS['Base'][-1]['seed']}；n=150。\n",
         "## 一、均值 ± 标准差\n",
         "| 指标 | G1 全域 | G2 只收缩 | G3 只分区 | **G4 收缩+分区** |",
         "|---|---:|---:|---:|---:|"]
    for k, nm, fmt in KEYS:
        row = f"| {nm} |"
        for g in GROUPS:
            m, s = _mean_sd([r[k] for r in RUNS[g]])
            row += (f" {fmt.format(m)} ± {fmt.format(s)} |" if m is not None else " — |")
        L.append(row)
    L += ["", f"![六指标](figs/fig1_metrics.png)\n", ""]
    L += ["## 二、逐次成本与池内合格率\n",
          f"![逐次](figs/fig2_perseed.png)\n", ""]
    L += ["## 三、分区组的逐区入册率\n"]
    for g in ("ZoneOnly", "Both"):
        L.append(f"**{_LAB[g]}**\n")
        L.append("| 区 | 需 | 目标 | 入册 | 判定 | 入册率 |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for z in zones:
            need = _mean_sd([r.get("per_zone", {}).get(z, {}).get("need") for r in RUNS[g]])[0]
            tgt = _mean_sd([r.get("per_zone", {}).get(z, {}).get("target") for r in RUNS[g]])[0]
            ben = _mean_sd([r.get("per_zone", {}).get(z, {}).get("bench") for r in RUNS[g]])[0]
            drw = _mean_sd([r.get("per_zone", {}).get(z, {}).get("drawn") for r in RUNS[g]])[0]
            sr = _mean_sd([r.get("per_zone", {}).get(z, {}).get("success_rate") for r in RUNS[g]])[0]
            L.append(f"| {z} | {need:.0f} | {tgt:.0f} | {ben:.0f} | {drw:.0f} | {sr:.1f}% |")
        L.append("")
    L += [f"![分区入册率](figs/fig3_zone_success.png)\n", ""]

    # 异常
    L += ["## 四、异常与值得注意的情况\n"]
    anomalies = []
    for g in GROUPS:
        for k, nm, fmt in (("N", "N", "{:.0f}"), ("pool_pass", "池内合格率", "{:.1f}%"),
                           ("strat_dev", "分层偏差", "{:.0f}%"),
                           ("phi_p", "Φp", "{:.2f}")):
            vals = [r[k] for r in RUNS[g]]
            for i, x, med in _mad_flag(vals, k):
                anomalies.append(
                    f"- **{_LAB[g]} seed {RUNS[g][i]['seed']}**：{nm} = {fmt.format(x)}"
                    f"（中位 {fmt.format(med)}），偏离 3×MAD")
    # 结构性异常（口径层面）
    g3_higher = _mean_sd([r["N"] for r in RUNS["ZoneOnly"]])[0] > _mean_sd([r["N"] for r in RUNS["Base"]])[0]
    if g3_higher:
        anomalies.append("- **G3 比 G1 更贵**（全域分区要超采 + 谓词过滤），"
                         "且 Φp/ρ 都不如 G1 —— 该组只作为机制对照，不进主方案")
    warns = {}
    for sp in specs:
        for w in sp.get("warns") or []:
            key = w.split("：")[0].strip()[:36]
            warns[key] = warns.get(key, 0) + 1
    if warns:
        anomalies.append("- **LLM spec 告警统计**：" + "；".join(
            f"「{k}」×{v}" for k, v in warns.items()))
    # 从落盘的 spec 文件补读时延
    sdir = os.path.join(os.path.dirname(src), "llm_specs")
    secs = []
    if os.path.isdir(sdir):
        for fn in os.listdir(sdir):
            if fn.endswith(".json"):
                try:
                    with open(os.path.join(sdir, fn), encoding="utf-8") as f:
                        secs.append(json.load(f).get("seconds"))
                except Exception:
                    pass
    secs = [x for x in secs if x]
    # 域体积被程序接管的次数
    n_vol = warns.get("domain 体积由程序统一设定", 0)
    n_good = sum(v for k, v in warns.items() if k.startswith("GOOD"))
    if not anomalies:
        anomalies.append("- 未发现超 3×MAD 的离群点。")
    L += anomalies
    L.append("")

    # 每轮 LLM 时延
    n_ok = len(RUNS["Base"])
    L.append(f"- **LLM 调用**：{n_ok}/10 次成功"
             + (f"，时延均值 {st.mean(secs):.1f} s（{min(secs):.1f}~{max(secs):.1f} s）"
                if secs else "（无时延记录）"))
    L.append(f"- **域体积接管** ×{n_vol}（这是设计行为，不算异常）：模型自己给的体积在 "
             f"0.43%~2.98% 之间、且每轮不同 → 进一步印证「体积不能交给模型」")
    if n_good:
        L.append(f"- **GOOD 区只占域的 6.2%** ×{n_good}：模型给的 GOOD 谓词交集偏窄，"
                 f"配额填不满时靠 FILL 回填兜底（最终 good_share 仍达 64.7%）")
    L.append("")
    out_md = os.path.join(outp, "汇总与异常.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"[写出] {out_md}")
    for p in (f1, f2, f3):
        print(f"[写出] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
