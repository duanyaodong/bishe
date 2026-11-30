# -*- coding: utf-8 -*-
"""analyze_llm_rounds.py —— 采样阶段 LLM 行为观测：它到底有没有在干活？

不修改任何既有文件，只调用 sample_loop.run_round，并把每一轮的
LLM 原始输出 / 决策 / 程序守卫动作 / 采样结果全部记下来。

回答四个问题
--------------------------------------------------------------------------------
  Q1 它每轮改了什么？        （域位置 / 域形状 / GOOD 谓词 / RISK 谓词 / 权重）
  Q2 改动方向对不对？        （需撒上升时是否放宽 GOOD；是否动了 RISK 这个成本主因）
  Q3 多轮迭代有净收益吗？    （r_best vs r1，并对照「冻结规格重复采样」的噪声）
  Q4 程序守卫拦下了多少？    （选候选 / 死区 / 回退 / 停滞 / fallback）

对照设计
--------------------------------------------------------------------------------
  A 组：LLM 闭环 ROUNDS 轮 × RUNS 次，逐轮记录。
  B 组：取每次第 1 轮的规格**冻结不动**，换 4 个采样种子重复采样，
        得到「同一规格的采样噪声 σ」——判断多轮改善是否真实的尺子。

用法
--------------------------------------------------------------------------------
  python analyze_llm_rounds.py                 # 5 次 × 4 轮
  python analyze_llm_rounds.py --runs 3 --rounds 3
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
from typing import Dict, List, Optional

ROOT = os.path.dirname(os.path.abspath(__file__))
for p in (ROOT, os.path.join(ROOT, "sampling"), os.path.join(ROOT, "rag")):
    if p not in sys.path:
        sys.path.insert(0, p)

import doe
import sample_loop as sl
import llm_client as lc

# 行缓冲：云端模型一轮 60~80s，输出若被块缓冲，跑起来会像「卡死」
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass

OUT = os.path.join(ROOT, "out", "llm_analysis")
N = 150
NAMES = [b[0] for b in doe.BOUNDS]
GLOBAL = {b[0]: (b[1], b[2]) for b in doe.BOUNDS}

# ---- 只包一层，抓 LLM 原始输出与 validate 的告警（不改 sample_loop）----
_REC: List[Dict] = []
_WARN: List[str] = []
_ORIG_CALL = lc.call_ollama
_ORIG_VS = doe.validate_spec


def _patched_call(prompt, *a, **kw):
    r = _ORIG_CALL(prompt, *a, **kw)
    meta = r[3] if len(r) > 3 else {}
    _REC.append({"prompt": prompt, "content": r[0], "seconds": r[1],
                 "prompt_tokens": (meta or {}).get("prompt_tokens")})
    return r


def _patched_vs(spec, round_no=0):
    fixed, errs, warns = _ORIG_VS(spec, round_no=round_no)
    _WARN.clear()
    _WARN.extend(list(warns) + [f"ERROR: {e}" for e in errs])
    return fixed, errs, warns


sl.lc.call_ollama = _patched_call
doe.validate_spec = _patched_vs


# =============================================================================
def dom_center(dom) -> List[float]:
    return [((dom["bounds"][n][0] + dom["bounds"][n][1]) / 2.0 - GLOBAL[n][0])
            / (GLOBAL[n][1] - GLOBAL[n][0]) for n in NAMES]


def dom_width(dom) -> List[float]:
    return [(dom["bounds"][n][1] - dom["bounds"][n][0]) / (GLOBAL[n][1] - GLOBAL[n][0])
            for n in NAMES]


def shift(a, b) -> float:
    return round(sum(abs(x - y) for x, y in zip(a, b)) / max(1, len(a)), 4)


def zone_of(spec, name) -> Dict:
    return next((z for z in spec["zones"] if z["name"] == name), {})


def good_frac(spec) -> Optional[float]:
    return ((spec.get("volume") or {}).get("GOOD") or {}).get("fraction_of_domain")


def knob_changes(prev, cur) -> Dict:
    out = {"domain_pos": 0.0, "domain_shape": 0.0, "GOOD": False,
           "RISK": False, "FILL": False, "weights": False}
    pa, ca = prev.get("domain"), cur.get("domain")
    if pa and ca:
        out["domain_pos"] = shift(dom_center(pa), dom_center(ca))
        out["domain_shape"] = shift(dom_width(pa), dom_width(ca))
    for name in ("GOOD", "RISK", "FILL"):
        a = json.dumps(zone_of(prev, name).get("ranges") or {}, sort_keys=True)
        b = json.dumps(zone_of(cur, name).get("ranges") or {}, sort_keys=True)
        out[name] = (a != b)
    aw = [round(zone_of(prev, z).get("weight") or 0, 3) for z in ("GOOD", "RISK", "FILL")]
    bw = [round(zone_of(cur, z).get("weight") or 0, 3) for z in ("GOOD", "RISK", "FILL")]
    out["weights"] = (aw != bw)
    return out


def risk_margin(spec):
    return (zone_of(spec, "RISK").get("ranges") or {}).get("margin")


# =============================================================================
def main(argv=None) -> int:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--model", default=None,
                    help="模型名；不给则用后端默认（ollama=qwen2.5:7b，云=厂商默认）")
    ap.add_argument("--seed-base", type=int, default=701)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)

    OUT = os.path.abspath(args.out)

    os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
    runs_log: List[Dict] = []
    frozen_eff: List[float] = []

    print(f"{'='*78}\nLLM 行为观测：{args.runs} 次 × {args.rounds} 轮  n={args.n}\n{'='*78}")

    for k in range(args.runs):
        run_seed = args.seed_base + k
        sl._BEST.update({"spec": None, "need": float("inf"), "round": None})
        prev_spec, last = None, None
        rdir = os.path.join(OUT, f"run{k+1}")
        rounds: List[Dict] = []
        print(f"\n--- run {k+1}/{args.runs}  (seed {run_seed}) ---")
        for rnd in range(1, args.rounds + 1):
            _REC.clear()
            _WARN.clear()
            out = sl.run_round(rnd, args.n, args.model,
                               os.path.join(rdir, f"r{rnd}"),
                               prev_spec, last, run_seed * 10 + rnd, verbose=False)
            spec, res, lg = out["spec"], out["result"], out["result"]["log"]
            raw = (_REC[-1] if _REC else {})
            cands = out["last"].get("candidates") or []
            src = str(spec.get("source"))
            picked_gain = None
            picked_is_best = None
            if src.startswith("pick:") and cands:
                letter = src.split(":")[1][:1]
                idx = ord(letter) - 65
                if 0 <= idx < len(cands):
                    cur = next((c for c in cands if c.get("key") is None), None)
                    picked_is_best = (idx == 0)
                    if cur and cur["need"] > 0:
                        picked_gain = round(1.0 - cands[idx]["need"] / cur["need"], 4)
            with open(os.path.join(OUT, "raw", f"run{k+1}_r{rnd}.json"), "w",
                      encoding="utf-8") as f:
                json.dump({"round": rnd, "source": spec.get("source"),
                           "spec": spec, "llm_raw": raw.get("content"),
                           "seconds": raw.get("seconds"),
                           "prompt_tokens": raw.get("prompt_tokens"),
                           "prompt": raw.get("prompt"),
                           "warns": list(_WARN)}, f, ensure_ascii=False, indent=2)
            eff = round(lg["pool_size"] / max(1, lg["n_final"]), 3)
            gs = lg.get("guard_summary") or {}
            rec = {
                "round": rnd, "source": src,
                "N": lg["pool_size"], "eff": eff, "n_final": lg["n_final"],
                "fail": gs.get("fail"),
                "good_frac": good_frac(spec),
                "domain_vol": (spec.get("domain") or {}).get("volume"),
                "domain_raw_vol": (spec.get("domain") or {}).get("volume_raw"),
                "risk_margin": risk_margin(spec),
                "weights": [zone_of(spec, z).get("weight") for z in ("GOOD", "RISK", "FILL")],
                "ranges": {z["name"]: z.get("ranges") for z in spec["zones"]},
                "per_zone": lg.get("per_zone") or {},
                "llm_seconds": raw.get("seconds"),
                "llm_chars": len(raw.get("content") or ""),
                "llm_ok": bool(raw.get("content")),
                "picked_is_best": picked_is_best,
                "picked_gain": picked_gain,
                "n_cands": len(cands),
                "stagnant": out["last"].get("stagnant"),
                "reverted": out["last"].get("reverted"),
                "warns": list(_WARN),
                "knobs": knob_changes(prev_spec, spec) if prev_spec else None,
            }
            rounds.append(rec)
            print(f"  r{rnd}  {src[:20]:<20} N={rec['N']:>4} 需撒={eff:<5} "
                  f"GOOD占域={(rec['good_frac'] or 0):.1%} RISK={rec['risk_margin']} "
                  f"域原给={(rec['domain_raw_vol'] or 0):.1%} {rec['llm_seconds']}s")
            for w in _WARN:
                print(f"        · {w}")
            prev_spec, last = spec, out["last"]
        runs_log.append({"run": k + 1, "seed": run_seed, "rounds": rounds})

        spec_r1 = json.load(open(os.path.join(OUT, "raw", f"run{k+1}_r1.json"),
                                 encoding="utf-8"))["spec"]
        for j in range(4):
            rr = doe.sample_by_spec(spec_r1, n_total=args.n,
                                    seed=9000 + k * 10 + j, verbose=False)
            frozen_eff.append(round(rr["log"]["pool_size"]
                                    / max(1, rr["log"]["n_final"]), 3))
        print(f"  冻结对照（r1 规格不动 × 4 种子）：{frozen_eff[-4:]}")

    # ---- 统计 ----
    if not runs_log:
        print("没有任何有效运行（LLM 全挂或全部跳过）")
        return 1
    def col(field, ri=None):
        v = []
        for r in runs_log:
            for q in r["rounds"]:
                if ri is None or q["round"] == ri:
                    if q.get(field) is not None:
                        v.append(q[field])
        return v

    eff_r1 = col("eff", 1)
    eff_best = [min(q["eff"] for q in r["rounds"]) for r in runs_log]
    eff_last = [r["rounds"][-1]["eff"] for r in runs_log]

    guard = {"llm": 0, "pick": 0, "revert": 0, "fallback": 0}
    for r in runs_log:
        for q in r["rounds"]:
            s = str(q["source"])
            if s.startswith("pick:"):
                guard["pick"] += 1
            elif s.startswith("revert"):
                guard["revert"] += 1
            elif s.startswith("fallback"):
                guard["fallback"] += 1
            else:
                guard["llm"] += 1
    n_stag = sum(1 for r in runs_log for q in r["rounds"] if q.get("stagnant"))
    n_rev = sum(1 for r in runs_log for q in r["rounds"] if q.get("reverted"))

    kg = {"GOOD": 0, "RISK": 0, "FILL": 0, "domain_pos": 0, "domain_shape": 0,
          "weights": 0}
    pairs = 0
    for r in runs_log:
        for q in r["rounds"]:
            if not q["knobs"]:
                continue
            pairs += 1
            kk = q["knobs"]
            kg["GOOD"] += bool(kk["GOOD"])
            kg["RISK"] += bool(kk["RISK"])
            kg["FILL"] += bool(kk["FILL"])
            kg["domain_pos"] += (kk["domain_pos"] or 0) > 1e-6
            kg["domain_shape"] += (kk["domain_shape"] or 0) > 1e-6
            kg["weights"] += bool(kk["weights"])

    # 方向性：本轮需撒变差 → 下一轮 GOOD 占域是否变大（= 放宽）
    resp = []
    for r in runs_log:
        rs = r["rounds"]
        for i in range(1, len(rs) - 1):
            de = rs[i]["eff"] - rs[i - 1]["eff"]
            if abs(de) < 0.03 or not rs[i]["good_frac"] or not rs[i + 1]["good_frac"]:
                continue
            dg = rs[i + 1]["good_frac"] - rs[i]["good_frac"]
            ok = (de > 0 and dg > 0) or (de < 0 and abs(dg) < 0.02)
            resp.append({"d_eff": round(de, 3), "d_good": round(dg, 4), "correct": ok})

    summary = {
        "runs": args.runs, "rounds": args.rounds, "n": args.n,
        "eff_r1_mean": round(st.mean(eff_r1), 3),
        "eff_best_mean": round(st.mean(eff_best), 3),
        "eff_last_mean": round(st.mean(eff_last), 3),
        "eff_frozen_mean": round(st.mean(frozen_eff), 3),
        "eff_frozen_std": round(st.stdev(frozen_eff), 3) if len(frozen_eff) > 1 else 0.0,
        "frozen_all": frozen_eff,
        "source_counts": guard, "n_stagnant": n_stag, "n_reverted": n_rev,
        "knob_counts": kg, "knob_pairs": pairs,
        "response": resp,
        "response_acc": (round(100.0 * sum(1 for x in resp if x["correct"]) / len(resp), 1)
                         if resp else None),
        "risk_margins": sorted({str(q["risk_margin"]) for r in runs_log
                                for q in r["rounds"]}),
        "raw_vols": [q["domain_raw_vol"] for r in runs_log for q in r["rounds"]],
        "llm_seconds": col("llm_seconds"),
        "picked_gains": [q["picked_gain"] for r in runs_log for q in r["rounds"]
                         if q.get("picked_gain") is not None],
        "picked_best": [q["picked_is_best"] for r in runs_log for q in r["rounds"]
                        if q.get("picked_is_best") is not None],
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "runs": runs_log}, f,
                  ensure_ascii=False, indent=2)

    print(f"\n{'='*78}\n汇总\n{'='*78}")
    print(f"  需撒：r1 {summary['eff_r1_mean']} → r_best {summary['eff_best_mean']}"
          f" → 末轮 {summary['eff_last_mean']}")
    print(f"  冻结对照（同规格重复采样）：{summary['eff_frozen_mean']} ± "
          f"{summary['eff_frozen_std']}  ← 噪声尺子")
    print(f"  来源：LLM直出 {guard['llm']} / 选候选 {guard['pick']} / "
          f"回退 {guard['revert']} / fallback {guard['fallback']}"
          f"  停滞 {n_stag}  触发回退保护 {n_rev}")
    print(f"  旋钮（{pairs} 对相邻轮）：域位置 {kg['domain_pos']}  域形状 {kg['domain_shape']}  "
          f"GOOD {kg['GOOD']}  RISK {kg['RISK']}  FILL {kg['FILL']}  权重 {kg['weights']}")
    print(f"  RISK.margin 取值集合：{summary['risk_margins']}")
    print(f"  方向正确率 {summary['response_acc']}%（n={len(resp)}）")
    print(f"  LLM 耗时 "
          f"{st.mean(summary['llm_seconds']):.1f}s/轮"
          if summary["llm_seconds"] else "  LLM 耗时 —（本轮全部失败）")
    print(f"[写出] {os.path.join(OUT, 'results.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
