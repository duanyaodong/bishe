# -*- coding: utf-8 -*-
"""
experiment1.py —— 采样阶段对照试验（10 次重复，消除 LHS 随机性）
================================================================================
本文件是**独立实验脚本**：不修改任何已有模块，只做只读调用。

两组定义
--------------------------------------------------------------------------------
  A 组（实验组）「LLM 分区闭环」
      复用 rag/sample_loop.py 的既有逻辑：每轮由 LLM 读工程知识与上一轮结果，
      调整 GOOD / RISK / FILL 三区的谓词与权重；采样 → 硬校验 → 打标 → 统计
      → 回喂，迭代直到收敛（连续 2 轮需撒倍数改善 < 3%）。
      **指标取最后一轮**（即收敛后实际投放的那一轮）。

  B 组（对照组）「宽边界 LHS + 重采」
      完全不分区、不调 LLM：在 8 维宽边界内撒分层 LHS，逐条送
      sampling/geom_guard.py 硬校验；不合格的直接丢弃，继续撒，
      直到攒够 150 个合格样本。

  两组的硬校验脚本、目标合格数、设计变量、拓扑完全一致；唯一差别是
  「有没有 LLM 参与决定往哪儿撒」。

指标（对应《采样阶段的实验方案》P016-P026）
--------------------------------------------------------------------------------
  1 N            总投放样本数（A 取最后一轮；B 为累计撒点数）
  2 有效率        = 150 / N
  3 域内可行占比  池里合格样本占的比例（两组同一套 13 条约束）
  4 失败样本数    被硬校验毙掉的样本数
  5 轮次          用了多少批
  附加（供论文用）交付 150 个样本的 margin 均值/中位；A 组另有区构成与累计成本

重复实验
--------------------------------------------------------------------------------
  10 个互不相同的固定种子；输出逐次明细 + 均值±标准差 + Welch t 检验。

用法
--------------------------------------------------------------------------------
  python experiment1.py                      # 默认 10 次，n=150
  python experiment1.py --repeats 10 --n 150 --max-rounds 4
  python experiment1.py --skip-a             # 只跑 B 组（快速自检）
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics as st
import sys
import time
from typing import Dict, List, Optional

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "rag"))
sys.path.insert(0, os.path.join(_ROOT, "sampling"))

import doe                       # 只读：_lhs_raw / BOUNDS
import geom_guard as guard       # 只读：13 条约束判定
import sample_loop as sl         # 只读：A 组的既有闭环逻辑

OUT_DIR = os.path.join(_ROOT, "out", "experiment1")
DEFAULT_SEEDS = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]


# =============================================================================
# 一、B 组：宽边界 LHS + 坏样本重采
# =============================================================================

def run_group_b(seed: int, n_target: int = 150, batch: int = 20) -> Dict:
    """在宽边界内 LHS，逐条硬校验，攒够 n_target 个合格样本即停。

    与 A 组使用同一个 geom_guard、同一个 8 维宽边界，唯一区别是没有 LLM 分区。
    """
    rng = random.Random(seed)
    drawn = 0
    valid_rows: List[Dict] = []
    rounds = 0
    t0 = time.time()

    while len(valid_rows) < n_target and rounds < 10000:
        rounds += 1
        remaining = n_target - len(valid_rows)
        need = max(1, min(batch, remaining * 2))
        X = doe._lhs_raw(need, len(doe.BOUNDS), rng)
        for u in X:
            row = {}
            for (name, lo, hi), v in zip(doe.BOUNDS, u):
                row[name] = lo + (hi - lo) * v
            drawn += 1
            rec = guard.judge(row, with_slack=False)
            if rec["verdict"] == "PASS" and len(valid_rows) < n_target:
                row["margin"] = rec["margin"]
                valid_rows.append(row)

    margins = [r["margin"] for r in valid_rows]
    fail = drawn - len(valid_rows)
    return {
        "group": "B", "seed": seed,
        "N": drawn, "valid": len(valid_rows), "fail": fail,
        "efficiency": round(100.0 * len(valid_rows) / max(1, drawn), 3),
        "rounds": rounds,
        "margin_mean": round(st.mean(margins), 4) if margins else None,
        "margin_median": round(st.median(margins), 4) if margins else None,
        "margin_p10": round(sorted(margins)[int(0.1 * len(margins))], 4) if margins else None,
        "zones": {"ALL": len(valid_rows)},
        "zone_coverage": {"ALL": 100.0},
        "elapsed_s": round(time.time() - t0, 2),
    }


# =============================================================================
# 二、A 组：LLM 分区闭环，迭代到收敛
# =============================================================================

def _reset_loop_state() -> None:
    """重置 sample_loop 的模块级最优记忆，避免跨次运行串味（只改内存，不写文件）。"""
    try:
        sl._BEST.update({"spec": None, "need": float("inf"), "round": None})
    except Exception:
        pass


def run_group_a(seed: int, n_target: int = 150, model: str = "qwen2.5:7b",
                max_rounds: int = 4, stop_threshold: float = 0.03,
                patience: int = 2, verbose: bool = False) -> Dict:
    """跑 A 组闭环，返回**最后一轮**的指标（附累计成本）。

    收敛判据与 sample_loop.main 一致：需撒倍数相对改善 < stop_threshold
    连续 patience 轮即停止；至少跑 min_rounds=2 轮。
    """
    _reset_loop_state()
    run_dir = os.path.join(OUT_DIR, f"A_seed{seed}")
    os.makedirs(run_dir, exist_ok=True)

    prev_spec, last = None, None
    prev_eff: Optional[float] = None
    stall = 0
    history: List[Dict] = []
    cum_drawn = 0
    t0 = time.time()

    for rnd in range(1, max_rounds + 1):
        rdir = os.path.join(run_dir, f"r{rnd}")
        out = sl.run_round(rnd, n_target, model, rdir, prev_spec, last,
                          seed, verbose=verbose)
        spec, res = out["spec"], out["result"]
        lg = res["log"]
        eff = round(lg["pool_size"] / max(1, lg["n_final"]), 3)
        cum_drawn += lg["pool_size"]

        gain = None
        if prev_eff:
            gain = (prev_eff - eff) / prev_eff
            stall = stall + 1 if gain < stop_threshold else 0
        prev_eff = eff

        history.append({
            "round": rnd, "spec_source": spec.get("source"),
            "N": lg["pool_size"], "n_final": lg["n_final"],
            "pass_rate": lg["pool_pass_rate"], "eff": eff,
            "eff_gain": (round(gain, 4) if gain is not None else None),
            "rounds_batch": lg["batches"],
            "fail": (lg.get("guard_summary") or {}).get("fail"),
            "zones": lg.get("achieved"),
            "zone_coverage": lg.get("zone_coverage"),
            "volume": (spec.get("volume") or {}).get("GOOD", {}).get("after"),
        })
        prev_spec, last = spec, out["last"]
        if rnd >= 2 and stall >= patience:
            if verbose:
                print(f"    [A] seed={seed} 第 {rnd} 轮收敛")
            break

    # 最后一轮的样本质量
    rows = res["rows"]
    margins = [r.get("margin") for r in rows if r.get("margin") is not None]
    last_lg = res["log"]
    fail = (last_lg.get("guard_summary") or {}).get("fail")

    return {
        "group": "A", "seed": seed,
        "N": last_lg["pool_size"], "valid": last_lg["n_final"],
        "fail": fail,
        "efficiency": round(100.0 * last_lg["n_final"]
                            / max(1, last_lg["pool_size"]), 3),
        "rounds": len(history),
        "rounds_total_batches": sum(h["rounds_batch"] or 0 for h in history),
        "margin_mean": round(st.mean(margins), 4) if margins else None,
        "margin_median": round(st.median(margins), 4) if margins else None,
        "margin_p10": round(sorted(margins)[int(0.1 * len(margins))], 4) if margins else None,
        "zones": last_lg.get("achieved"),
        "zone_coverage": last_lg.get("zone_coverage"),
        "cum_drawn": cum_drawn,          # 含前几轮的成本（辅助指标）
        "history": history,
        "elapsed_s": round(time.time() - t0, 2),
    }


# =============================================================================
# 三、统计
# =============================================================================

def _welch(a: List[float], b: List[float]) -> Dict:
    if len(a) < 2 or len(b) < 2 or st.stdev(a) == 0 or st.stdev(b) == 0:
        return {"t": None, "p": None}
    try:
        from scipy import stats
        t, p = stats.ttest_ind(a, b, equal_var=False)
        return {"t": round(float(t), 3), "p": round(float(p), 6)}
    except Exception:
        return {"t": None, "p": None}


def summarize(runs: Dict[str, List[Dict]], key: str) -> Dict:
    """对某指标做 A/B 两组统计；某组没有该字段（如 cum_drawn 只有 A 组）时置 None。"""
    out: Dict = {}
    vals = {}
    for g in ("A", "B"):
        v = [r[key] for r in runs[g] if r.get(key) is not None]
        vals[g] = v
        out[g] = {"mean": round(st.mean(v), 3) if v else None,
                  "std": round(st.stdev(v), 3) if len(v) > 1 else 0.0,
                  "n": len(v)}
    a, b = vals["A"], vals["B"]
    if a and b and st.mean(b):
        out["A"]["delta_pct"] = round(100.0 * (st.mean(a) - st.mean(b)) / st.mean(b), 2)
        out.update(_welch(a, b))
    return out


# =============================================================================
# 四、主流程
# =============================================================================

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="采样阶段对照试验（A: LLM分区 / B: 宽边界LHS）")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--n", type=int, default=150, help="目标合格样本数")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--max-rounds", type=int, default=4, help="A 组最多迭代几轮")
    ap.add_argument("--batch", type=int, default=20, help="B 组每批点数")
    ap.add_argument("--seeds", default="", help="逗号分隔；缺省用内置 10 个种子")
    ap.add_argument("--skip-a", action="store_true", help="只跑 B 组（自检用）")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    seeds = ([int(x) for x in args.seeds.split(",") if x.strip()]
             if args.seeds else DEFAULT_SEEDS[:args.repeats])
    os.makedirs(OUT_DIR, exist_ok=True)
    verbose = not args.quiet
    t0 = time.time()

    runs: Dict[str, List[Dict]] = {"A": [], "B": []}
    for i, s in enumerate(seeds, 1):
        if verbose:
            print(f"[{i}/{len(seeds)}] seed={s}")
        if not args.skip_a:
            ra = run_group_a(s, n_target=args.n, model=args.model,
                             max_rounds=args.max_rounds, verbose=verbose)
            runs["A"].append(ra)
            if verbose:
                print(f"    A: N={ra['N']:>5}  有效率={ra['efficiency']:>5.2f}%  "
                      f"轮次={ra['rounds']}  失败={ra['fail']}  "
                      f"margin中位={ra['margin_median']}")
        rb = run_group_b(s, n_target=args.n, batch=args.batch)
        runs["B"].append(rb)
        if verbose:
            print(f"    B: N={rb['N']:>5}  有效率={rb['efficiency']:>5.2f}%  "
                  f"轮次={rb['rounds']}  失败={rb['fail']}  "
                  f"margin中位={rb['margin_median']}")

    # ---- 汇总 ----
    keys = ["N", "efficiency", "rounds", "fail", "margin_mean", "margin_median"]
    summary = {k: summarize(runs, k) for k in keys}
    if runs["A"]:
        summary["cum_drawn"] = summarize(runs, "cum_drawn")

    payload = {
        "config": {"repeats": len(seeds), "seeds": seeds, "n_target": args.n,
                   "model": args.model, "max_rounds": args.max_rounds,
                   "batch_B": args.batch,
                   "note": "A=LLM分区闭环(取最后一轮)  B=宽边界LHS+重采"},
        "summary": summary,
        "runs": runs,
        "elapsed_s": round(time.time() - t0, 1),
    }
    path = os.path.join(OUT_DIR, "results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # ---- 打印 ----
    print("\n" + "=" * 78)
    print(f"实验1 对照结果（{len(seeds)} 次重复，目标 {args.n} 个合格样本）")
    print("=" * 78)
    hdr = f"{'次数':>4}  {'A组 N':>8}{'A有效率':>9}{'A轮次':>7}{'A失败':>7}" \
          f"  |  {'B组 N':>8}{'B有效率':>9}{'B轮次':>7}{'B失败':>7}"
    print(hdr)
    print("-" * len(hdr))
    for i in range(len(seeds)):
        a = runs["A"][i] if runs["A"] else None
        b = runs["B"][i]
        la = (f"{a['N']:>8}{a['efficiency']:>9.2f}{a['rounds']:>7}{str(a['fail']):>7}"
              if a else f"{'—':>8}{'—':>9}{'—':>7}{'—':>7}")
        print(f"{i + 1:>4}  {la}  |  {b['N']:>8}{b['efficiency']:>9.2f}"
              f"{b['rounds']:>7}{str(b['fail']):>7}")

    print("\n" + "-" * 78)
    print(f"{'指标':<22}{'A组(LLM分区)':>20}{'B组(宽边界)':>20}{'差异':>12}")
    print("-" * 78)
    label = {"N": "总投放样本数 N", "efficiency": "采样有效率(%)",
             "rounds": "轮次", "fail": "失败样本数",
             "margin_mean": "交付样本 margin 均值",
             "margin_median": "交付样本 margin 中位",
             "cum_drawn": "A组累计撒点(含历史轮)"}
    for k in keys + (["cum_drawn"] if "cum_drawn" in summary else []):
        s = summary[k]

        def _fmt(g):
            m = s[g]["mean"]
            return f"{m:.2f}±{s[g]['std']:.2f}" if m is not None else "—"

        d = s.get("A", {}).get("delta_pct")
        d_txt = f"{d:+.1f}%" if d is not None else "—"
        print(f"{label[k]:<22}{_fmt('A'):>20}{_fmt('B'):>20}{d_txt:>12}")
    pv = summary["N"].get("p")
    if pv is not None:
        print(f"\n核心指标 N 的 Welch t 检验：t={summary['N']['t']}, p={pv:.3e}"
              f"（{'显著' if pv < 0.05 else '不显著'}）")
    print(f"\n[写出] {path}")
    print(f"[总耗时] {payload['elapsed_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
