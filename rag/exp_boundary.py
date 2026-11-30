# -*- coding: utf-8 -*-
"""
exp_boundary.py —— 采样阶段对照试验：人工宽边界 vs LLM 推理边界
================================================================================
按《采样阶段的实验方案.docx》实现，比较的是**搜索边界**（不是分区）。

两组唯一差异
--------------------------------------------------------------------------------
  Baseline（对照组）：初始宽边界（8 维全范围，人工给定）
  LLM 边界组（实验组）：LLM 读 RAG 知识后输出的一份**收缩后的参数域**
                       （盒式 + 可选耦合约束），提前一次性生成并归档为
                       llm_boundary.json，实验期间不再调用 LLM。

  两组的采样循环、校验脚本、随机种子集合、目标合格数完全相同；
  唯一差别就是「传给 LHS 的域」。

固定控制量（方案 P007）
--------------------------------------------------------------------------------
  target_valid = 150   hit_rate = 0.15   冗余系数 = 1.2
  LHS 采样器、Python 硬校验（sampling/geom_guard.py）两组完全一致。

两种采样循环（方案里没写清，两种都跑，见报告说明）
--------------------------------------------------------------------------------
  step     ：每批固定 batch 点，攒够 150 个合格就停 —— N 能反映域的真实有效率
  formula  ：每批 = ceil(剩余/0.15×1.2)，照方案 P007 字面实现
             ⚠ 这个模式下 N 主要由公式决定，两组的 N 会几乎相同，
                因此**不能**用它评价边界优劣。仍保留作对照说明。

五个指标（方案 P016-P026）
--------------------------------------------------------------------------------
  1 总投放样本数 N          —— 收集齐 150 个合格样本一共生成了多少 LHS 点（核心）
  2 采样有效率 = 150 / N
  3 边界内天然可行占比      —— 在各自域内均匀撒点，落在可行域的比例（蒙特卡洛）
  4 边界保守度              —— 宽域内但被 LLM 域排除的点中，有多少其实合格
                              （衡量"误剔除可行区"，越低越安全）
  5 轮次                    —— 攒够 150 个合格样本用了多少批

用法
--------------------------------------------------------------------------------
  # ① 一次性生成 LLM 边界并归档（之后实验不再调 LLM）
  python rag/exp_boundary.py gen --model qwen2.5:7b

  # ② 跑对照试验（每组 5 个不同种子）
  python rag/exp_boundary.py run --repeats 5

  # ③ 只跑某一种循环模式
  python rag/exp_boundary.py run --mode step
  python rag/exp_boundary.py run --mode formula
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
from typing import Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_ROOT, "sampling"))

import doe
import geom_guard as guard

OUT_DIR = os.path.join(_ROOT, "out", "exp_boundary")
BOUNDARY_FILE = os.path.join(OUT_DIR, "llm_boundary.json")

TARGET_VALID = 150
HIT_RATE = 0.15          # 方案 P007
REDUNDANCY = 1.2         # 方案 P007
SEEDS = [11, 22, 33, 44, 55]

VAR_NAMES = [b[0] for b in doe.BOUNDS]           # doe 内部名
GLOBAL = {b[0]: (b[1], b[2]) for b in doe.BOUNDS}

# doe 名 → 规范名（zone_hit / 比值计算用）
CANON = {"L": "L", "D": "D", "wheelbase": "W", "a_ratio": "Ka",
         "c_ratio": "Kc", "n": "n", "arm_t": "arm_t", "arm_w": "arm_w"}
RATIO_KEYS = ("Ka_plus_Kc", "L_over_D", "arm_w_over_arm_t", "b_over_L", "margin")


# =============================================================================
# 一、域的定义与采样
# =============================================================================

def full_domain() -> Dict:
    """Baseline：初始宽边界。"""
    return {"bounds": {k: list(GLOBAL[k]) for k in VAR_NAMES},
            "coupling": {}, "source": "baseline"}


def canon_x(row: Dict[str, float]) -> Dict[str, float]:
    return {CANON[k]: row[k] for k in VAR_NAMES if k in row}


def in_domain(row: Dict[str, float], domain: Dict) -> bool:
    """判断一个物理点是否落在该域内（盒式 + 耦合约束）。"""
    for k, (lo, hi) in (domain.get("bounds") or {}).items():
        if k not in row:
            return False
        if not (lo - 1e-9 <= row[k] <= hi + 1e-9):
            return False
    coup = domain.get("coupling") or {}
    if coup:
        x = canon_x(row)
        for key, (lo, hi) in coup.items():
            if key in doe.RATIO_FN:
                try:
                    v = doe.RATIO_FN[key](x)
                except (KeyError, ZeroDivisionError, TypeError):
                    return False
            else:
                return False
            if not (lo - 1e-9 <= v <= hi + 1e-9):
                return False
    return True


def lhs_in_domain(n: int, domain: Dict, rng: random.Random) -> List[Dict[str, float]]:
    """在域的盒式范围内做分层 LHS（满足耦合约束的点才收集）。

    返回**恰好 n 个**满足耦合约束的点；所有生成的尝试都会被计数（见
    lhs_in_domain_counted）。若耦合约束过紧采不到，返回已采到的部分。
    """
    rows, _ = lhs_in_domain_counted(n, domain, rng)
    return rows


def lhs_in_domain_counted(n: int, domain: Dict, rng: random.Random,
                          max_attempt_factor: int = 200) -> Tuple[List[Dict], int]:
    """在域内 LHS，返回 (满足耦合的点, 实际生成的尝试次数)。"""
    bounds = domain.get("bounds") or {k: GLOBAL[k] for k in VAR_NAMES}
    coup = domain.get("coupling") or {}
    out: List[Dict] = []
    attempts = 0
    cap = max_attempt_factor * max(1, n)
    while len(out) < n and attempts < cap:
        m = max(1, n - len(out))
        X = doe._lhs_raw(m, 8, rng)
        for u in X:
            row = {}
            for (name, _, _), v in zip(doe.BOUNDS, u):
                lo, hi = bounds.get(name, GLOBAL[name])
                row[name] = lo + (hi - lo) * v
            attempts += 1
            if in_domain(row, domain):
                out.append(row)
    return out, attempts


# =============================================================================
# 二、单次运行的采样循环
# =============================================================================

def run_once(domain: Dict, seed: int, mode: str = "step",
             batch: int = 20, target: int = TARGET_VALID) -> Dict:
    """从 domain 里反复撒点，直到攒够 target 个合格样本。

    两个计数口径（很重要，见报告说明）：
      N_submitted  送进硬校验的点数 —— 反映「该域的可行密度」，是边界质量的公平指标
      N_generated  实际生成的 LHS 点数 —— 包含被耦合约束拒掉的重采样浪费
                   若域带耦合约束而用拒绝采样，这个数会暴涨，属于实现代价而非域质量
    """
    rng = random.Random(seed)
    total_generated = 0
    total_submitted = 0
    total_valid = 0
    rounds = 0
    batches: List[Dict] = []
    t0 = time.time()

    while total_valid < target and rounds < 500:
        rounds += 1
        remaining = target - total_valid
        if mode == "formula":
            need = int(math.ceil(remaining / HIT_RATE * REDUNDANCY))
        else:
            need = max(1, min(batch, remaining * 2))
        need = max(1, need)

        rows, attempts = lhs_in_domain_counted(need, domain, rng)
        total_generated += attempts
        total_submitted += len(rows)
        ok = 0
        for r in rows:
            rec = guard.judge(r)
            if rec["verdict"] == "PASS":
                ok += 1
        total_valid += ok
        batches.append({"round": rounds, "generated": attempts,
                        "submitted": len(rows), "valid": ok,
                        "cum_valid": total_valid,
                        "cum_generated": total_generated,
                        "cum_submitted": total_submitted})
        if not rows:
            break

    return {"N_submitted": total_submitted, "N_generated": total_generated,
            "valid": total_valid, "rounds": rounds,
            "efficiency": round(100.0 * target / max(1, total_submitted), 3),
            "efficiency_net": round(100.0 * target / max(1, total_generated), 3),
            "regen_ratio": (round(total_generated / total_submitted, 2)
                            if total_submitted else None),
            "batches": batches, "elapsed_s": round(time.time() - t0, 2),
            "seed": seed, "mode": mode}


# =============================================================================
# 三、指标 3/4：域内可行占比 与 边界保守度
# =============================================================================

def domain_validity_rate(domain: Dict, n: int = 20000, seed: int = 20261127) -> float:
    """指标 3：在该域内均匀撒 n 点，落在可行域（13 条约束全过）的比例。"""
    rng = random.Random(seed)
    rows, attempts = lhs_in_domain_counted(n, domain, rng)
    if not rows:
        return 0.0
    ok = sum(1 for r in rows if guard.judge(r)["verdict"] == "PASS")
    return round(ok / len(rows), 4)


def conservativeness(llm_domain: Dict, n: int = 20000,
                     seed: int = 20261127) -> Dict:
    """指标 4：宽域内但被 LLM 域排除的点中，有多少其实合格。

    excluded_valid_ratio 越高 → LLM 边界切掉了越多本来可行的区域（越激进）。
    """
    rng = random.Random(seed)
    base = full_domain()
    rows, _ = lhs_in_domain_counted(n, base, rng)
    excluded = [r for r in rows if not in_domain(r, llm_domain)]
    if not excluded:
        return {"n_base": len(rows), "n_excluded": 0,
                "excluded_valid": 0, "excluded_valid_ratio": 0.0,
                "kept_valid_ratio": None}
    ev = sum(1 for r in rows if (not in_domain(r, llm_domain))
             and guard.judge(r)["verdict"] == "PASS")
    kept = [r for r in rows if in_domain(r, llm_domain)]
    kv = sum(1 for r in kept if guard.judge(r)["verdict"] == "PASS")
    return {"n_base": len(rows), "n_excluded": len(excluded),
            "excluded_valid": ev,
            "excluded_valid_ratio": round(ev / len(excluded), 4),
            "kept_valid_ratio": round(kv / len(kept), 4) if kept else None}


# =============================================================================
# 四、LLM 生成边界（一次性，之后归档）
# =============================================================================

PROMPT = """本次任务：给出**改进后的参数边界**（不是分区，不是三区权重）。

你要把下面 8 个变量的宽边界，收缩成一个「大概率可行、且性能较好」的子域。
system 里的 RAG 知识（Myring 型线、电机/桨避让、FDM 工艺、13 条几何约束、力学机理）就是你的依据。

【宽边界（必须完全落在其中）】
{bounds}

【输出 JSON 格式】
{{
  "bounds": {{
    "L": [下界, 上界], "D": [下界, 上界], "wheelbase": [下界, 上界],
    "a_ratio": [下界, 上界], "c_ratio": [下界, 上界], "n": [下界, 上界],
    "arm_t": [下界, 上界], "arm_w": [下界, 上界]
  }},
  "coupling": {{
    "Ka_plus_Kc": [下界, 上界],
    "L_over_D": [下界, 上界],
    "arm_w_over_arm_t": [下界, 上界]
  }},
  "rationale": "一句话说明依据"
}}

【约束与要求】
1. 8 个变量都必须给区间，且落在宽边界内，下界严格小于上界。
2. 目标：让「落在你子域内的点通过 13 条几何约束」的比例尽量高（越接近 100% 越好）。
3. 同时不要切掉太多可行区：宽域里本来合格的点，尽量仍落在你的子域内。
4. coupling 最多 3 条，键只能用 Ka_plus_Kc / L_over_D / arm_w_over_arm_t；
   不需要就留空对象 {{}}。
5. 子域体积不要小到采不出点：至少保留宽边界体积的 3% 以上。
6. 只输出 JSON，不要解释文字。"""


def sanitize_boundary(obj: Dict) -> Tuple[Optional[Dict], List[str]]:
    """校验并修正 LLM 给的边界。返回 (domain, warnings)。"""
    warns: List[str] = []
    if not isinstance(obj, dict):
        return None, ["不是 JSON 对象"]
    b = obj.get("bounds")
    if not isinstance(b, dict):
        return None, ["缺少 bounds"]

    out_b: Dict[str, List[float]] = {}
    for k in VAR_NAMES:
        g_lo, g_hi = GLOBAL[k]
        v = b.get(k)
        if not (isinstance(v, (list, tuple)) and len(v) == 2):
            warns.append(f"{k} 缺失或格式错误，退回宽边界")
            out_b[k] = [g_lo, g_hi]
            continue
        try:
            lo, hi = float(v[0]), float(v[1])
        except (TypeError, ValueError):
            warns.append(f"{k} 非数值，退回宽边界")
            out_b[k] = [g_lo, g_hi]
            continue
        if lo > hi:
            lo, hi = hi, lo
            warns.append(f"{k} 上下界颠倒，已交换")
        nlo, nhi = max(g_lo, lo), min(g_hi, hi)
        if nhi <= nlo:
            warns.append(f"{k} 与宽边界无交集，退回宽边界")
            out_b[k] = [g_lo, g_hi]
            continue
        if (nlo, nhi) != (lo, hi):
            warns.append(f"{k} [{lo:g},{hi:g}] 越出宽边界，夹为 [{nlo:g},{nhi:g}]")
        if nhi - nlo < 1e-6:
            warns.append(f"{k} 区间过窄，退回宽边界")
            out_b[k] = [g_lo, g_hi]
            continue
        out_b[k] = [nlo, nhi]

    coup_in = obj.get("coupling") or {}
    coup: Dict[str, List[float]] = {}
    if isinstance(coup_in, dict):
        for k, v in coup_in.items():
            if k not in RATIO_KEYS or k == "margin":
                warns.append(f"coupling 键 {k!r} 不支持，已丢弃")
                continue
            if not (isinstance(v, (list, tuple)) and len(v) == 2):
                warns.append(f"coupling.{k} 格式错误，已丢弃")
                continue
            try:
                lo, hi = float(v[0]), float(v[1])
            except (TypeError, ValueError):
                warns.append(f"coupling.{k} 非数值，已丢弃")
                continue
            if lo > hi:
                lo, hi = hi, lo
            coup[k] = [lo, hi]
            if len(coup) >= 3:
                break

    dom = {"bounds": out_b, "coupling": coup,
           "rationale": str(obj.get("rationale", ""))[:300],
           "source": "llm"}
    return dom, warns


def gen_boundary(model: str = "qwen2.5:7b", verbose: bool = True) -> Dict:
    import llm_client as lc

    bounds_txt = "  ".join(f"{k} ∈ [{GLOBAL[k][0]:g}, {GLOBAL[k][1]:g}]"
                           for k in VAR_NAMES)
    prompt = PROMPT.format(bounds=bounds_txt)
    os.makedirs(OUT_DIR, exist_ok=True)
    raw_path = os.path.join(OUT_DIR, "llm_boundary_raw.txt")

    content, sec, _ev, meta = lc.call_ollama(prompt, model=model,
                                             temperature=0.2, return_meta=True)
    with open(raw_path, "w", encoding="utf-8") as f:
        f.write(content)
    if verbose:
        print(f"[LLM] {sec}s  prompt_tokens={meta.get('prompt_tokens')}  "
              f"原始响应 → {raw_path}")

    obj = lc.extract_json(content)
    dom, warns = sanitize_boundary(obj)
    if dom is None:
        raise SystemExit(f"LLM 边界不可用：{warns}")
    for w in warns:
        if verbose:
            print(f"  [边界告警] {w}")

    # 快速体检：域体积 + 域内可行占比
    vol = 1.0
    for k in VAR_NAMES:
        g_lo, g_hi = GLOBAL[k]
        lo, hi = dom["bounds"][k]
        vol *= (hi - lo) / (g_hi - g_lo)
    dom["box_volume_ratio"] = round(vol, 4)
    dom["domain_valid_rate"] = domain_validity_rate(dom)
    dom["llm_seconds"] = sec

    with open(BOUNDARY_FILE, "w", encoding="utf-8") as f:
        json.dump(dom, f, ensure_ascii=False, indent=2)
    if verbose:
        print(f"[边界] 体积占比 {vol:.2%}  域内可行占比 {dom['domain_valid_rate']:.1%}")
        for k in VAR_NAMES:
            print(f"   {k:10s} [{dom['bounds'][k][0]:g}, {dom['bounds'][k][1]:g}]")
        if dom["coupling"]:
            print(f"   coupling: {dom['coupling']}")
        print(f"[写出] {BOUNDARY_FILE}")
    return dom


# =============================================================================
# 五、跑对照试验
# =============================================================================

def _welch_t(a: List[float], b: List[float]) -> Dict:
    # 方差为 0（样本完全一致）时 t 检验无意义，直接标 n/a，避免 scipy 告警
    if len(a) < 2 or len(b) < 2 or st.stdev(a) == 0 or st.stdev(b) == 0:
        return {"t": None, "p": None}
    try:
        from scipy import stats
        t, p = stats.ttest_ind(a, b, equal_var=False)
        return {"t": round(float(t), 3), "p": round(float(p), 6)}
    except Exception:
        return {"t": None, "p": None}


def run_experiment(repeats: int = 5, mode: str = "step", batch: int = 20,
                   model: str = "qwen2.5:7b", verbose: bool = True) -> Dict:
    os.makedirs(OUT_DIR, exist_ok=True)
    if os.path.exists(BOUNDARY_FILE):
        with open(BOUNDARY_FILE, encoding="utf-8") as f:
            llm_dom = json.load(f)
        if verbose:
            print(f"[边界] 复用已归档的 {BOUNDARY_FILE}")
    else:
        if verbose:
            print("[边界] 未找到归档文件，现场生成（仅此一次）")
        llm_dom = gen_boundary(model=model, verbose=verbose)

    # 三组：基线宽边界 / LLM 盒式边界（无耦合）/ LLM 盒式+耦合边界
    llm_box_dom = {"bounds": llm_dom["bounds"], "coupling": {},
                   "source": "llm_box"}
    groups = {"baseline": full_domain(),
              "llm_box": llm_box_dom,
              "llm_box_coupling": llm_dom}

    seeds = SEEDS[:repeats]
    res: Dict[str, List[Dict]] = {g: [] for g in groups}
    for s in seeds:
        for g, dom in groups.items():
            res[g].append(run_once(dom, s, mode=mode, batch=batch))
        if verbose:
            line = f"  seed={s:3d}  "
            for g in groups:
                r = res[g][-1]
                line += (f"{g:16s} N送检={r['N_submitted']:>5} "
                         f"N生成={r['N_generated']:>6} 轮={r['rounds']:>3}   ")
            print(line)

    def col(g: str, key: str) -> List[float]:
        return [r[key] for r in res[g]]

    def stats(key: str) -> Dict:
        out = {}
        for g in groups:
            a = col(g, key)
            out[g] = {"mean": round(st.mean(a), 3),
                      "std": round(st.stdev(a), 3) if len(a) > 1 else 0.0}
        base = col("baseline", key)
        for g in ("llm_box", "llm_box_coupling"):
            m_a, m_b = st.mean(base), st.mean(col(g, key))
            out[g]["delta_pct"] = round(100.0 * (m_b - m_a) / m_a, 2) if m_a else None
            out[g].update(_welch_t(base, col(g, key)))
        out["baseline"].update({"delta_pct": 0.0, "t": None, "p": None})
        return out

    m3 = {g: domain_validity_rate(dom) for g, dom in groups.items()}
    m4_box = conservativeness(llm_box_dom)
    m4_coup = conservativeness(llm_dom)

    out = {
        "config": {"target_valid": TARGET_VALID, "hit_rate": HIT_RATE,
                   "redundancy": REDUNDANCY, "mode": mode, "batch": batch,
                   "seeds": seeds, "n_per_group": len(seeds)},
        "llm_boundary": llm_dom,
        "metric1_N_submitted": stats("N_submitted"),
        "metric1b_N_generated": stats("N_generated"),
        "metric2_efficiency": stats("efficiency"),
        "metric5_rounds": stats("rounds"),
        "metric3_domain_valid_rate": m3,
        "metric4_conservativeness": {"llm_box": m4_box,
                                     "llm_box_coupling": m4_coup},
        "runs": res,
    }
    path = os.path.join(OUT_DIR, f"results_{mode}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    if verbose:
        _print_report(out, path)
    return out


def _print_report(out: Dict, path: str) -> None:
    gs = ["baseline", "llm_box", "llm_box_coupling"]
    name = {"baseline": "Baseline(宽边界)", "llm_box": "LLM盒式",
            "llm_box_coupling": "LLM盒式+耦合"}
    print("\n" + "=" * 84)
    print(f"对照试验结果（mode={out['config']['mode']}，"
          f"每组 {out['config']['n_per_group']} 次，目标 150 合格样本）")
    print("=" * 84)

    m1 = out["metric1_N_submitted"]
    print("\n【指标1·核心】总投放样本数 N = 送进硬校验的点数（越小越好）")
    for g in gs:
        d = m1[g]
        extra = (f"   ({d['delta_pct']:+.1f}%)  t={d['t']}  p={d['p']}"
                 if d.get("t") is not None else "")
        print(f"  {name[g]:18s} {d['mean']:>8.1f} ± {d['std']:<6.1f}{extra}")

    m1b = out["metric1b_N_generated"]
    print("\n【指标1b·辅助】实际生成的 LHS 点数（含被耦合约束拒掉的重采样）")
    for g in gs:
        d = m1b[g]
        print(f"  {name[g]:18s} {d['mean']:>8.1f} ± {d['std']:<6.1f}")

    m2 = out["metric2_efficiency"]
    print("\n【指标2】采样有效率 = 150 / N送检（%，越大越好）")
    for g in gs:
        d = m2[g]
        print(f"  {name[g]:18s} {d['mean']:>8.2f} ± {d['std']:<6.2f}"
              + (f"   ({d['delta_pct']:+.1f}%)" if d.get("delta_pct") else ""))

    print("\n【指标3】边界内天然可行占比（域内随机点的合格比例）")
    for g in gs:
        print(f"  {name[g]:18s} {out['metric3_domain_valid_rate'][g]:>8.1%}")

    print("\n【指标4】边界保守度（被 LLM 排除的点里有多少其实合格）")
    for key, lab in (("llm_box", "LLM盒式"), ("llm_box_coupling", "LLM盒式+耦合")):
        m4 = out["metric4_conservativeness"][key]
        print(f"  {lab:14s} 排除 {m4['n_excluded']:>6}/{m4['n_base']} 点，"
              f"其中合格 {m4['excluded_valid']:>5} 个"
              f"（{m4['excluded_valid_ratio']:.1%}）"
              f"   保留区可行占比 {m4['kept_valid_ratio']}")

    m5 = out["metric5_rounds"]
    print("\n【指标5】轮次（攒够 150 个合格样本用了几批）")
    for g in gs:
        d = m5[g]
        print(f"  {name[g]:18s} {d['mean']:>8.1f} ± {d['std']:<6.1f}")

    print(f"\n[写出] {path}")


# =============================================================================
# 六、命令行
# =============================================================================

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="采样阶段对照试验：宽边界 vs LLM 边界")
    ap.add_argument("cmd", choices=["gen", "run", "all"])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--mode", default="step", choices=["step", "formula"])
    ap.add_argument("--batch", type=int, default=20, help="step 模式每批点数")
    ap.add_argument("--model", default="qwen2.5:7b")
    args = ap.parse_args(argv)

    if args.cmd == "gen":
        gen_boundary(model=args.model)
        return 0
    if args.cmd == "run":
        run_experiment(repeats=args.repeats, mode=args.mode,
                       batch=args.batch, model=args.model)
        return 0
    # all：两种模式都跑
    gen_boundary(model=args.model)
    for m in ("step", "formula"):
        print(f"\n########## mode = {m} ##########")
        run_experiment(repeats=args.repeats, mode=m, batch=args.batch,
                       model=args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
