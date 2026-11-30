# -*- coding: utf-8 -*-
"""
sample_loop.py —— 让 LLM 分区 → 采样 → 判定 → 反馈 → 再分区的闭环
================================================================================
回答三个问题：
  ① 代码能不能让 LLM 分区？       能。LLM 输出 zone 规格 JSON，doe.py 消费它。
  ② LLM 怎么分区？                看 system（rule.md）+ user（本轮/上轮结果），
                                  一次性输出三区的 ranges 谓词与 weight。
  ③ 能不能根据失败标签接着优化？  能。每轮把「失败标签计数 + 失败样本的参数重心
                                  + 各区达成率 + slack 分位数」回喂，让它调。

一轮的数据流
--------------------------------------------------------------------------------
   prompt ──(llm_client，自动带 rule.md 作 system)──> LLM
     │                                                 │
     │                                          zone 规格 JSON
     │                                                 │
     │                                     doe.validate_spec（夹回/丢弃/归一）
     │                                                 │
     └────────────── doe.sample_by_spec ◄───────────────┘
                          │
              撒点 → geom_guard.judge → 按谓词归区 → maximin
                          │
                 samples.csv + meta.json
                          │
        汇总：tag_counts / 失败参数重心 / zone_coverage / slack 分位
                          │
                    └───> 下一轮 prompt

用法
--------------------------------------------------------------------------------
  python rag/sample_loop.py --rounds 5 --n 150 --model qwen2.5:7b --out out/loop
  python rag/sample_loop.py --rounds 3 --n 80 --out out/loop_smoke   # 冒烟
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional

# 控制台可能是 GBK（Windows 默认），日志里的 ⚠ / ★ 会抛 UnicodeEncodeError，
# 直接把一次几十分钟的实验崩掉。统一切到 UTF-8 并容错。
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_ROOT, "sampling"))

import doe                                   # 采样器（消费 zone 规格）
import geom_guard as guard                  # 判定 + 标签
import llm_client as lc                     # 调用 ollama（自带 rule.md 作 system）

PARAM_KEYS = ["L", "D", "W", "Ka", "Kc", "n", "arm_t", "arm_w"]

# 诊断点：判定一次后缓存，用于「整份规格的成本估计」（守卫 + 回退判断）
_DIAG = {"pts": None}
_DIAGD: Dict[tuple, list] = {}
DIAG_N = 20000
REVERT_TOL = 1.05       # 实际需撒倍数比历史最优差 5% 以上 → 回退到最优
_BEST = {"spec": None, "need": float("inf")}


def _diag_points(n: int = DIAG_N, seed: int = 7):
    """宽边界内均匀撒点并判定，作为「同体积、不同位置」比较的公共样本。"""
    if _DIAG["pts"] is None:
        rng = random.Random(seed)
        pts = []
        for _ in range(n):
            row = {name: rng.uniform(lo, hi) for name, lo, hi in doe.BOUNDS}
            rec = guard.judge(row, with_slack=False)
            pts.append((rec.get("x") or {}, rec))
        _DIAG["pts"] = pts
    return _DIAG["pts"]


def _domain_canon(dom) -> Dict[str, tuple]:
    """把 domain（doe 内部名）换成 doe 的规范名（L/D/W/Ka/Kc/...）。"""
    if not dom:
        return {k: tuple(v) for k, v in doe.GLOBAL_BOUNDS.items()}
    rev = {"L": "L", "D": "D", "wheelbase": "W", "a_ratio": "Ka",
           "c_ratio": "Kc", "n": "n", "arm_t": "arm_t", "arm_w": "arm_w"}
    out = {}
    for dn, cn in rev.items():
        lo, hi = dom["bounds"][dn]
        out[cn] = (lo, hi)
    return out


def _diag_points_in_domain(dom, n: int = DIAG_N, seed: int = 11):
    """在**域内**均匀撒点并判定（缓存）。

    为什么不能拿全域点去估域内成本：域只占全域 3%，20000 个全域点里只有约 600 个
    落在域内，RISK 区命中约 45 个 → 相对误差 ~15%，而守卫用的是 5% 阈值，
    等于在一个噪声比阈值还大的估计器上做判断（实测导致 25 轮里 10 次误回退）。
    直接在域内撒 20000 点后，RISK 命中约 7000 个 → 误差 ~1%。
    """
    key = tuple(sorted((k, round(v[0], 3), round(v[1], 3))
                       for k, v in dom["bounds"].items()))
    if key in _DIAGD:
        return _DIAGD[key]
    rng = random.Random(seed)
    pts = []
    for _ in range(n):
        row = {k: rng.uniform(dom["bounds"][k][0], dom["bounds"][k][1])
               for k in dom["bounds"]}
        rec = guard.judge(row, with_slack=False)
        pts.append((rec.get("x") or {}, rec))
    _DIAGD[key] = pts
    return pts


def _spec_cost(spec: Dict, pts=None) -> float:
    """估计整份规格的**平均每样本成本** = Σ_k w_k × (盒内点数 / 盒内合格且命中数)。

    为什么必须扩到三区：早期只算 GOOD 的「体积 × 区内合格率」，
    对 RISK 的 `margin` 收窄完全无感——实测模型把 RISK.margin 上界从 0.2 收到 0.1 时，
    总需撒从 2.03 涨到 3.31，而守卫一直放行。
    返回 inf 表示该规格有区无法命中（必然填不满）。
    """
    pts = pts if pts is not None else (_diag_points_in_domain(spec["domain"])
                                       if spec.get("domain") else _diag_points())
    base = _domain_canon(spec.get("domain"))
    total = 0.0
    for z in spec["zones"]:
        box = {k: list(v) for k, v in base.items()}
        for key, rng in (z.get("ranges") or {}).items():
            if key in box:                       # 只有基本量能进矩形盒
                lo = max(box[key][0], float(rng[0]))
                hi = min(box[key][1], float(rng[1]))
                if hi - lo < 1e-9:
                    return float("inf")
                box[key] = [lo, hi]
        inbox = [(x, r) for x, r in pts
                 if all(box[k][0] - 1e-9 <= x.get(k, -1e18) <= box[k][1] + 1e-9
                        for k in box)]
        if not inbox:
            return float("inf")
        hit = [r for x, r in inbox
               if r.get("verdict") == "PASS" and doe.zone_hit(x, r, z)]
        if not hit:
            return float("inf")
        total += float(z["weight"]) * len(inbox) / len(hit)
    return total


# =============================================================================
# 一、提示词（知识全在 rule.md，这里只给本轮上下文）
# =============================================================================

P_ROUND1 = """这是第 1 轮。目标：采 {n} 个合格样本。

请同时给出两样东西：
1. `domain`：把 8 个变量的宽边界**收缩**成一个「大概率可行」的子域（这是撒点范围）
2. `zones` ：在这个子域内部，按 GOOD / RISK / FILL 三区分配样本配额

【硬约束（越出会被程序夹回，等于这部分决策作废）】
  · 三区权重必须同时满足：GOOD ∈ [0.60,0.70]、RISK ∈ [0.20,0.30]、FILL ∈ [0.05,0.10]，
    且三者之和 = 1。FILL 给 0.11~0.15 会被夹成 0.10，等于没表达意见。
  · RISK 的 `margin` 上界只能取 0.20~0.30；给 0.35 / 0.40 会被夹成 0.30。

只输出 JSON：
{{
  "domain": {{"bounds": {{"L":[lo,hi], "D":[lo,hi], "wheelbase":[lo,hi],
                        "a_ratio":[lo,hi], "c_ratio":[lo,hi], "n":[lo,hi],
                        "arm_t":[lo,hi], "arm_w":[lo,hi]}}}},
  "zones": [
    {{"name":"GOOD","weight":0.65,"rationale":"依据","ranges":{{"L_over_D":[4.5,5.5]}}}},
    {{"name":"RISK","weight":0.30,"rationale":"依据","ranges":{{"margin":[0.0,0.2]}}}},
    {{"name":"FILL","weight":0.05,"rationale":"域内剩余","ranges":{{}}}}
  ],
  "confidence": "high|medium|low",
  "summary": "一句话"
}}"""

P_ROUNDN = """这是第 {rnd} 轮迭代。上一轮（第 {prev} 轮）的执行结果如下，请据此调整三区。

【上一轮规格】
{prev_spec}

【上一轮执行的效率】← 这是判断分区好坏的核心指标
  撒点数 {pool}，目标样本 {n_final} 个 → **需撒倍数 = {eff}**
  （需撒倍数 = 填满预算需要撒多少个点才够一个样本；越小越好。
    分区分得越窄、谓词越多，这个数就越大，采样越贵。）
  参考：宽边界全域随机的理论下界约 {eff_floor}（= 1 / 合格率）。
  上一轮与本轮对比：{eff_delta}

【上一轮各区情况】
  请求 {need}
  实际 {achieved}
  达成率 {coverage}（<80% 说明该区谓词太严或与约束不相容）
  区命中次数 {hits}

【分区成本】总撒点 {pool}，按区拆开（实撒点 = 为凑够该区配额一共判定了多少个候选点）
{zone_cost}
  怎么读这张表：
  - GOOD 的比值谓词（`L_over_D`、`arm_w_over_arm_t`）经程序重参数化后**几乎不花钱**，
    所以靠放宽 GOOD 换效率，收益极小；
  - 真正贵的是「贴约束边界」的区：`margin` 上界越小，每样本成本越高（0.25→2.6 点，0.20→3.4，0.15→4.5，0.10→6.5）；
  - **要降需撒倍数，优先放宽成本最高的那个区**，而不是继续调 GOOD。
  **GOOD 区体积 = {good_vol}**（占宽边界体积比）。

【体积怎么算】`domain.bounds` 只表达**位置与相对形状**；程序会把整份 bounds
等比缩放，使体积**统一变为 3%**（位置与相对形状完整保留）。
所以你给多大的体积数都会被改成 3%，**不必在体积上做任何权衡**：
  - 要动域，就动**位置**（某一维往哪边挪）或**相对宽窄**（哪一维收紧/放松）；
  - 需撒倍数偏大时，整体放宽一档（中心不动、各维 ×1.3）比单独改某一维更安全。

【失败标签 TOP5】每个标签后附「带该标签样本的参数均值」——告诉你失效集中在哪片空间
{tag_block}

【候选池各约束余量分位】（margin 的原始值，带单位；p05 已经接近 0 说明该约束很紧）
{slack_block}

【采样质量】Φp={phi_p}  最小间距={min_dist}  最大|r|={max_corr}

【本轮输出格式（必须遵守）】
输出**完整规格 JSON**（`domain` + `zones`，格式与第 1 轮相同），不要其他文字。
调整优先级：
1. 先看上面的「需撒倍数」：偏大就把 `domain` 整体放宽一档（各维同比 ×1.3，位置不动）；
   偏小可整体收紧（×0.8）——不要单独改某一维来凑体积；
2. 再看各区达成率：<80% 就放宽该区谓词（或让它占域的比例更大）；
3. 权重单轮变化不超过 0.05，且必须落在 GOOD 0.60~0.70 / RISK 0.20~0.30 / FILL 0.05~0.10
   并保持和为 1；RISK 的 `margin` 上界只能 0.20~0.30——**越界会被夹回，等于这轮白改**；
4. 若你只想沿用上一轮，也要把完整 JSON 原样输出。

【调整准则】
1. 若需撒倍数明显高于理论下界（例如 > 3 倍下界），说明 GOOD 区谓词太多或太窄：
   优先**删掉一个谓词**（通常是 margin 或某个比值），而不是只微调数字。
2. 若某区达成率 < 80%，必须放宽该区（区间外扩或删谓词），否则预算填不满。
3. 若上一轮与上上轮规格完全相同，说明你陷入了不动点，必须做出实质改动。
4. 权重单轮变化不超过 0.05。

请判断：该放宽还是收紧哪个区？权重要不要挪？只输出调整后的完整 zone 规格 JSON。"""

# 检测到规格没变时追加的强提示
P_STAGNANT = """

【⚠ 停滞告警】你上一轮给出的规格与再上一轮**完全相同**，而需撒倍数仍然偏高（{eff}，
是理论下界的 {eff_ratio} 倍）。这说明当前分区效率不高但你没有调整。

请务必做出下面至少一项实质改动：
  - 从 GOOD 的 ranges 里**删除一个谓词**（建议删 margin 或 arm_w_over_arm_t 之一）；
  - 把 GOOD 的某个比值区间向外扩宽至少 15%；
  - 把权重按 +0.05 / −0.05 挪动一次。
不要重复上一轮的规格。"""


# =============================================================================
# 二、结果 → prompt 片段
# =============================================================================

def _tag_block(rows: List[Dict], recs: List[Dict], top: int = 5) -> str:
    """对每个失败标签，统计「带该标签的样本」在各维度上的均值。

    这是「根据失败标签优化分区」的关键信息：计数只说明有多严重，
    均值才说明失效落在参数空间的哪一片。
    """
    from collections import defaultdict

    acc: Dict[str, List[Dict]] = defaultdict(list)
    for r, rec in zip(rows, recs):
        for tag in rec.get("fail_tags") or []:
            acc[tag].append(r)
    if not acc:
        return "  （本轮候选池没有失败样本）"

    lines = []
    for tag, rs in sorted(acc.items(), key=lambda kv: -len(kv[1]))[:top]:
        means = {}
        for k in PARAM_KEYS:
            vals = [x[k] for x in rs if k in x]
            if vals:
                means[k] = round(sum(vals) / len(vals), 3)
        mean_txt = " ".join(f"{k}={v:g}" for k, v in means.items())
        lines.append(f"  {tag:20s} n={len(rs):5d}   均值: {mean_txt}")
    return "\n".join(lines)


def _slack_block(recs: List[Dict], top: int = 6) -> str:
    """各约束 slack 的 p05/p50/p95（只在合格样本上统计，看还剩多少余量）。"""
    vals: Dict[str, List[float]] = {}
    for rec in recs:
        if rec["verdict"] != "PASS":
            continue
        for cid, s in (rec.get("slack") or {}).items():
            vals.setdefault(cid, []).append(s)

    def q(a: List[float], p: float) -> float:
        b = sorted(a)
        return round(b[min(len(b) - 1, max(0, int(p * (len(b) - 1))))], 3)

    lines = []
    for cid, a in vals.items():
        lines.append(f"  {cid:6s} p05={q(a,0.05):>9}  p50={q(a,0.5):>9}  "
                     f"p95={q(a,0.95):>9}")
    return "\n".join(lines[:top]) or "  （无）"


def _zone_cost_block(per_zone: Dict, pool: int) -> str:
    """把「每区撒了多少点」摊给模型看——这是它此前完全看不到的信息。

    为什么必须有：实测分区溢价 87% 集中在 RISK（45 个样本吃掉 151 点，3.41/样本），
    而 prompt 只给了总需撒倍数和达成率，模型无从知道该动哪一区，
    于是把 13/15 次调整都花在几乎免费的 GOOD 比值谓词上。
    """
    if not per_zone:
        return "  （本轮无分区成本数据：未走域内分块采样）"
    rows = []
    tot = sum((v.get("drawn") or 0) for v in per_zone.values()) or 1
    for name in ("GOOD", "RISK", "FILL"):
        v = per_zone.get(name) or {}
        d = v.get("drawn") or 0
        n = v.get("need") or 0
        rows.append((name, n, d, 100.0 * d / tot, (d / n) if n else 0.0))
    worst = max(rows, key=lambda r: r[4])
    lines = [f"    区     配额  实撒点  占撒点  每样本成本"]
    for name, n, d, share, per in rows:
        lines.append(f"    {name:<5}{n:>6}{d:>8}{share:>8.1f}%{per:>10.2f} 点")
    lines.append(f"    → 最贵的是 **{worst[0]}**：每样本 {worst[4]:.2f} 点，"
                 f"吃掉全部 {pool} 个撒点里的 {worst[3]:.0f}%。")
    return "\n".join(lines)


def build_prompt(rnd: int, n: int, prev_spec: Optional[Dict],
                 last: Optional[Dict]) -> str:
    if rnd <= 1 or not last:
        return P_ROUND1.format(n=n)

    dlog = last["doe_log"]
    eff = last.get("eff")
    eff_prev = last.get("eff_prev")
    pr = (dlog.get("pool_pass_rate") or 0) / 100.0
    eff_floor = round(1.0 / pr, 2) if pr > 0 else "?"

    if eff is not None and eff_prev:
        eff_delta = (f"第 {rnd - 2} 轮 {eff_prev} → 第 {rnd - 1} 轮 {eff}（"
                     + ("变好" if eff < eff_prev else "变差")
                     + f" {abs(eff - eff_prev):.1f}）")
    else:
        eff_delta = "（首轮无对比）"

    vol = last.get("volume") or {}
    gv = vol.get("GOOD") or {}
    if gv.get("fraction_of_domain") is not None:
        # 域模式下体积是「占收缩域」，没有 after 字段；取错会渲染成 0.00%
        good_vol = f"{gv['fraction_of_domain']:.1%}（占收缩域）"
    else:
        good_vol = (f"{gv.get('after', 0):.2%}"
                    + (f"（原 {gv.get('before', 0):.2%}，"
                       f"曾被收窄 f={gv.get('shrink_f')}）"
                       if gv.get("shrink_f") else ""))
    vol_cap = (vol.get("caps") or {}).get("GOOD")
    vol_cap = f"{vol_cap:.0%}" if isinstance(vol_cap, (int, float)) else "—"
    vol_floor = (vol.get("floors") or {}).get("GOOD")
    vol_floor = f"{vol_floor:.0%}" if isinstance(vol_floor, (int, float)) else "—"

    txt = P_ROUNDN.format(
        rnd=rnd, prev=rnd - 1, n=n,
        prev_spec=doe.spec_table(prev_spec) if prev_spec else "（无）",
        pool=dlog.get("pool_size"),
        n_final=dlog.get("n_final"),
        eff=eff, eff_floor=eff_floor, eff_delta=eff_delta,
        good_vol=good_vol, vol_cap=vol_cap, vol_floor=vol_floor,
        pass_rate=dlog.get("pool_pass_rate"),
        need=dlog.get("need"), achieved=dlog.get("achieved"),
        coverage=dlog.get("zone_coverage"), hits=dlog.get("zone_hits"),
        zone_cost=(last.get("zone_cost") or "  （无分区成本数据）"),
        tag_block=last["tag_block"],
        slack_block=last["slack_block"],
        phi_p=(dlog.get("metrics") or {}).get("phi_p"),
        min_dist=(dlog.get("metrics") or {}).get("min_dist"),
        max_corr=(dlog.get("metrics") or {}).get("max_abs_corr"),
    )
    cl = (last or {}).get("clamps") or []
    if cl:
        txt += ("\n【上一轮被程序夹回的项（等于这部分决策作废）】\n"
                + "\n".join(f"  - {c}" for c in cl[:4])
                + "\n  请严格按允许范围给值：权重 GOOD 0.60~0.70 / RISK 0.20~0.30 / "
                  "FILL 0.05~0.10 且和为 1；RISK 的 margin 上界 0.20~0.30。\n")
    rej = (last or {}).get("reject")
    if rej:
        txt += (f"\n【⚠ 上一轮的修改被程序拒绝】你提出的规格估计成本 {rej['new']}，"
                f"高于当前 {rej['cur']}（{rej['pct']:+.0f}%），程序已自动回退。\n"
                f"本轮请**换一个方向**：要么调整域的位置/形状，要么动另一个区，"
                f"不要重复同一个修改。\n")
    if last.get("stagnant"):
        ratio = round(eff / eff_floor, 2) if isinstance(eff_floor, float) else "?"
        txt += P_STAGNANT.format(eff=eff, eff_ratio=ratio)
    return txt


# =============================================================================
# 三、单轮：调 LLM → 校验 → 采样 → 汇总
# =============================================================================

def run_round(rnd: int, n: int, model: str, out_dir: str,
              prev_spec: Optional[Dict], last: Optional[Dict],
              seed: Optional[int], verbose: bool = True) -> Dict:
    prompt = build_prompt(rnd, n, prev_spec, last)
    if verbose:
        print(f"\n{'='*74}\n第 {rnd} 轮  prompt {len(prompt)} 字符"
              f"（system 另计 rule.md）\n{'='*74}")

    spec = None
    err = ""
    reject_info = None
    warns: List[str] = []
    clamps: List[str] = []
    try:
        content, sec, _ev, meta = lc.call_ollama(
            prompt, model=model, temperature=0.2, return_meta=True)
        if verbose:
            print(f"  LLM {sec}s  prompt_tokens={meta.get('prompt_tokens')}")
        obj = lc.extract_json(content)

        # 模型名从 meta 取：--model 省略时由后端配置决定，不能记成 None
        obj.setdefault("source", f"llm/{meta.get('model') or model or '?'}")
        obj["round"] = rnd
        # ---- 域继承（必须在 validate 之前注入）----
        # 否则 validate 会按「全局框」口径去夹 GOOD 体积，把谓词撑得比域还大；
        # 7B 多轮时常漏 domain 字段，不兜底就会突然退回全框撒点、成本涨 5 倍。
        if prev_spec and "domain" not in obj and "domain" in prev_spec:
            obj["domain"] = json.loads(json.dumps(prev_spec["domain"]))
            if verbose:
                print("  ⚠ 本轮未给 domain，沿用上一轮收缩域")
        fixed, errs, warns = doe.validate_spec(obj, round_no=rnd)
        if errs:
            err = f"规格校验失败：{errs}"
        else:
            # ---- 变更守卫：新规格的「整份规格平均每样本成本」明显变差就回退 ----
            # 闸门用三区合计，不再只看 GOOD——只看 GOOD 时，模型把 RISK.margin
            # 收紧导致成本翻倍也拦不住（实测 2.03→3.31）。
            if prev_spec:
                try:
                    mn = _spec_cost(fixed)
                    mc = _spec_cost(prev_spec)
                    if mc > 0 and mn > mc * (1.0 + 0.05):
                        if verbose:
                            print(f"  ⚠ 新规格估计成本 {mn:.2f} 差于当前 "
                                  f"{mc:.2f}（{100*(mn/mc-1):+.0f}%），已回退到上一轮规格")
                        reject_info = {"new": round(mn, 3), "cur": round(mc, 3),
                                       "pct": round(100 * (mn / mc - 1), 1)}
                        fixed = json.loads(json.dumps(prev_spec))
                        fixed["source"] = "revert(worse)"
                        fixed["round"] = rnd
                except Exception:
                    pass
            spec = fixed
            # 只挑「模型给的值被程序改写」的告警：权重越界、RISK 上界越界。
            # domain 体积是程序每轮都设定，不算模型的决策失误，不喂回去免得刷屏。
            clamps = [w for w in warns
                      if ("越出" in w or "夹回" in w) and "domain 体积" not in w]
            for w in warns:
                if verbose:
                    print(f"  [校验告警] {w}")
    except Exception as e:
        err = f"{type(e).__name__}: {e}"

    if spec is None:
        # 兜底：沿用上一轮；第 1 轮失败则用文档示例 + 中性域（仅保证循环能跑，不算 LLM 成果）
        # 必须带 domain：否则 sample_by_spec 会退回「全框撒点」老路径，
        # 需撒会从 ~1.9 跳到 ~18（实测 LLM 一挂就出现这个假象，掩盖真实原因）。
        fallback = prev_spec or doe.validate_spec({
            "round": rnd, "source": "fallback",
            "summary": "LLM 不可用，沿用文档示例分区（域由程序居中设定）",
            "domain": {"bounds": {n: list(doe.BOUND[n]) for n in doe.NAMES}},
            "zones": [
                {"name": "GOOD", "weight": 0.65,
                 "ranges": {"L_over_D": [4.5, 5.5],
                            "arm_w_over_arm_t": [1.5, 2.0]}},
                {"name": "RISK", "weight": 0.25,
                 "ranges": {"margin": [0.0, 0.20]}},
                {"name": "FILL", "weight": 0.10, "ranges": {}},
            ]}, round_no=rnd)[0]
        spec = json.loads(json.dumps(fallback))
        spec["source"] = f"fallback（{err}）"
        if verbose:
            print(f"  ⚠ {err} → 沿用上一轮规格")

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "zone_spec.json"), "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=2)
    if verbose:
        print(doe.spec_table(spec))

    # ---- 采样 ----
    rdir = out_dir                      # out_dir 已经是本轮目录（out/loop/r<k>）
    os.makedirs(rdir, exist_ok=True)
    res = doe.sample_by_spec(spec, n_total=n, seed=seed,
                             guard_prefix=os.path.join(rdir, "guard/pool"),
                             log_path=os.path.join(out_dir, "guard_log.jsonl"),
                             verbose=verbose)
    doe.write_csv(res["rows"], os.path.join(rdir, "samples.csv"))
    with open(os.path.join(rdir, "samples_meta.json"), "w", encoding="utf-8") as f:
        json.dump(res["log"], f, ensure_ascii=False, indent=2)

    # ---- 为下一轮汇总：对候选池整批判定（带 slack），算标签重心与余量分位 ----
    # 复用池子里的样本：这里重新采样一次与 sample_by_spec 相同的分布是浪费，
    # 因此直接把本轮「合格样本 + 其判定」当作统计来源（足以反映失效之外的信息），
    # 失效统计用 guard 写出的 pool_summary.json。
    gsum_path = os.path.join(rdir, "guard", "pool_summary.json")
    tag_counts: Dict[str, int] = {}
    if os.path.exists(gsum_path):
        with open(gsum_path, encoding="utf-8") as f:
            tag_counts = (json.load(f) or {}).get("tag_counts", {})

    # 失败样本的参数重心：从 guard 的 fail CSV 里读
    fail_csv = os.path.join(rdir, "guard", "pool_fail.csv")
    tag_block = "  （无失败样本）"
    if os.path.exists(fail_csv):
        import csv as _csv
        with open(fail_csv, newline="", encoding="utf-8-sig") as f:
            fails = list(_csv.DictReader(f))
        if fails:
            from collections import defaultdict
            acc: Dict[str, List[Dict]] = defaultdict(list)
            for row in fails:
                for tag in (row.get("fail_tags") or "").split(";"):
                    tag = tag.strip()
                    if not tag:
                        continue
                    p = {"L": row.get("L"), "D": row.get("D"),
                         "W": row.get("wheelbase"), "Ka": row.get("a_ratio"),
                         "Kc": row.get("c_ratio"), "n": row.get("n"),
                         "arm_t": row.get("arm_t"), "arm_w": row.get("arm_w")}
                    p = {k: float(v) for k, v in p.items() if v not in (None, "")}
                    if len(p) == 8:
                        acc[tag].append(p)
            lines = []
            for tag, rs in sorted(acc.items(), key=lambda kv: -len(kv[1]))[:5]:
                mean_txt = " ".join(
                    f"{k}={sum(x[k] for x in rs)/len(rs):.3g}" for k in PARAM_KEYS)
                lines.append(f"  {tag:20s} n={len(rs):5d}   均值: {mean_txt}")
            tag_block = "\n".join(lines) or tag_block

    # 合格样本的逐约束余量分位：从 pool_pass.csv 重判一遍（都已知合格，代价小）
    slack_block = "  （跳过）"
    pass_csv = os.path.join(rdir, "guard", "pool_pass.csv")
    if os.path.exists(pass_csv):
        import csv as _csv
        with open(pass_csv, newline="", encoding="utf-8-sig") as f:
            prows = list(_csv.DictReader(f))
        if prows:
            precs = [guard.judge(r, with_slack=True) for r in prows[:4000]]
            slack_block = _slack_block(precs, top=6)

    # 效率指标：填满预算要撒多少个点才够一个样本（越小越好）
    eff = round(res["log"]["pool_size"] / max(1, res["log"]["n_final"]), 2)
    eff_prev = (last or {}).get("eff")

    # 最优记忆 + 回退：只靠"每轮挑个稍好的候选"会让误差单向累积，
    # 因此记住历史最优；若本轮实际比最优差 5% 以上，下一轮的候选以最优为基准。
    reverted = False
    if eff < _BEST["need"]:
        _BEST["need"] = eff
        _BEST["spec"] = json.loads(json.dumps(spec))
        _BEST["round"] = rnd
    elif _BEST["spec"] is not None and eff > _BEST["need"] * REVERT_TOL:
        reverted = True
        if verbose:
            print(f"  ⚠ 本轮需撒 {eff} 比历史最优 {_BEST['need']} 差 "
                  f"{100*(eff/_BEST['need']-1):.0f}%，下轮候选改以最优规格为基准")
    # 停滞检测：本轮规格与上一轮完全相同
    stagnant = False
    if prev_spec:
        a = json.dumps(prev_spec.get("zones"), sort_keys=True, ensure_ascii=False)
        b = json.dumps(spec.get("zones"), sort_keys=True, ensure_ascii=False)
        stagnant = (a == b)
        if stagnant and verbose:
            print("  ⚠ 本轮规格与上一轮**完全相同**（停滞）")

    last_out = {
        "round": rnd,
        "doe_log": res["log"],
        "tag_counts": tag_counts,
        "tag_block": tag_block,
        "slack_block": slack_block,
        "eff": eff,
        "eff_prev": eff_prev,
        "stagnant": stagnant,
        "volume": spec.get("volume"),
        "zone_cost": _zone_cost_block(res["log"].get("per_zone") or {},
                                      res["log"].get("pool_size") or 0),
        "reject": reject_info,
        "clamps": clamps,
        "reverted": reverted,
    }
    return {"spec": spec, "result": res, "last": last_out}


# =============================================================================
# 四、主流程
# =============================================================================

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="LLM 分区闭环采样")
    ap.add_argument("--rounds", type=int, default=3,
                    help="最多跑几轮（默认 3：实测第 4~5 轮常回弹，性价比为负）")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--model", default=None,
                    help="模型名；不给则用后端默认（ollama=qwen2.5:7b，云=厂商默认）")
    ap.add_argument("--out", default="out/loop")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--min-rounds", type=int, default=2,
                    help="早停前至少跑几轮（默认 2）")
    ap.add_argument("--stop-threshold", type=float, default=0.03,
                    help="需撒倍数相对上一轮的改善低于此值算‘无改善’（默认 0.03）")
    ap.add_argument("--stop-patience", type=int, default=2,
                    help="连续多少轮无改善就停（默认 2）")
    ap.add_argument("--no-early-stop", action="store_true",
                    help="关闭早停，强制跑满 --rounds")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--domain-vol", type=float, default=None,
                    help="程序统一设定的域体积（默认 3%%，即 doe.DOMAIN_VOL_TARGET）；"
                         "传 0 退回「只夹越界」模式")
    args = ap.parse_args(argv)

    # 域体积归程序：模型只提供位置与相对形状，体积统一缩放。
    if args.domain_vol is not None:
        doe.DOMAIN_VOL_TARGET = (args.domain_vol
                                 if args.domain_vol > 0 else None)

    os.makedirs(args.out, exist_ok=True)
    verbose = not args.quiet
    prev_spec, last = None, None
    history: List[Dict] = []
    t0 = time.time()
    prev_eff: Optional[float] = None
    stall = 0
    stopped_early = False
    stop_reason = ""

    for rnd in range(1, args.rounds + 1):
        rdir = os.path.join(args.out, f"r{rnd}")
        out = run_round(rnd, args.n, args.model, rdir, prev_spec, last,
                        args.seed, verbose=verbose)
        spec, res = out["spec"], out["result"]
        eff = round(res["log"]["pool_size"] / max(1, res["log"]["n_final"]), 3)
        gs = res["log"].get("guard_summary") or {}

        # ---- 早停判据：需撒倍数的相对改善 ----
        gain = None
        if prev_eff and prev_eff > 0:
            gain = (prev_eff - eff) / prev_eff
            if gain < args.stop_threshold:
                stall += 1
            else:
                stall = 0
            if verbose:
                print(f"  [早停判据] 需撒 {prev_eff} → {eff}"
                      f"（改善 {gain:+.1%}）  连续无改善 {stall}/"
                      f"{args.stop_patience}")
        prev_eff = eff

        history.append({
            "round": rnd,
            "source": spec.get("source"),
            "weights": {z["name"]: z["weight"] for z in spec["zones"]},
            "ranges": {z["name"]: z["ranges"] for z in spec["zones"]},
            "summary": spec.get("summary", ""),
            "confidence": spec.get("confidence"),
            "pass_rate": res["log"].get("pool_pass_rate"),
            "coverage": res["log"].get("zone_coverage"),
            "achieved": res["log"].get("achieved"),
            "tag_counts": out["last"]["tag_counts"],
            "metrics": res["log"].get("metrics"),
            "volume": spec.get("volume"),
            "domain_volume": (spec.get("domain") or {}).get("volume"),
            "sampling_mode": res["log"].get("sampling_mode", "zones_only"),
            "eff": eff,
            "eff_gain": (round(gain, 4) if gain is not None else None),
            # ---- 失败样本统计（注意：tag 计数是「标签次数」，一条样本可计多次）----
            "pool_total": gs.get("total"),
            "fail_samples": gs.get("fail"),
            "pass_samples": gs.get("pass"),
            "error_samples": gs.get("error"),
            "multi_fail_samples": gs.get("multi_fail"),
            "fail_rate": (round(100.0 * gs.get("fail", 0) / max(1, gs.get("total", 1)), 2)
                          if gs else None),
            "fail_tags_total": sum((out["last"]["tag_counts"] or {}).values()),
            "_meta": {"pool_size": res["log"].get("pool_size"),
                      "batches": res["log"].get("batches"),
                      "n_final": res["log"].get("n_final")},
        })
        prev_spec, last = spec, out["last"]

        if (not args.no_early_stop and rnd >= args.min_rounds
                and stall >= args.stop_patience):
            stopped_early = True
            stop_reason = (f"需撒倍数连续 {stall} 轮改善 < "
                           f"{args.stop_threshold:.0%}（{prev_eff}）")
            if verbose:
                print(f"\n[早停] 第 {rnd} 轮后停止：{stop_reason}")
            break

    # ---- 汇总 ----
    elapsed = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "rounds_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump({"elapsed_s": elapsed,
                   "model": args.model, "n": args.n,
                   "planned_rounds": args.rounds,
                   "rounds_run": len(history),
                   "stopped_early": stopped_early,
                   "stop_reason": stop_reason,
                   "stop_threshold": args.stop_threshold,
                   "stop_patience": args.stop_patience,
                   "rounds": history}, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*74}\n{len(history)} 轮汇总（{elapsed} s）\n{'='*74}")
    if stopped_early:
        print(f"⚡ 早停：{stop_reason}")
        print(f"   计划 {args.rounds} 轮，实跑 {len(history)} 轮，"
              f"省下约 {args.rounds - len(history)} 轮")
    else:
        print(f"跑满 {len(history)} 轮（未触发早停）")
    print()
    print("注：分区**不改变合格率**（合格率由宽边界+约束决定）；")
    print("    「需撒倍数」= 撒点数 / 目标样本数，才是分区效率的指标，越小越好。\n")
    print(f"{'轮':>2}  {'G/R/F 权重':>16}  {'池':>6}{'批':>4}{'需撒倍数':>9}"
          f"{'改善':>8}  {'体积':>7}  {'✓合格':>6}{'✗失败':>6}"
          f"{'多标签':>6}{'失败率':>7}")
    for h in history:
        w = h["weights"]
        m = h.get("_meta") or {}
        pool = m.get("pool_size") or 0
        batch = m.get("batches") or 0
        nf = m.get("n_final") or args.n
        ratio = round(pool / max(1, nf), 2)
        gv = ((h.get("volume") or {}).get("GOOD") or {}).get("after")
        if gv is None and h.get("domain_volume") is not None:
            gv_txt = f"域{h['domain_volume']:.2%}"
        elif isinstance(gv, (int, float)):
            gv_txt = f"{gv:.2%}"
        else:
            gv_txt = "—"
        gain = h.get("eff_gain")
        gain_txt = f"{gain:+.1%}" if isinstance(gain, (int, float)) else "—"
        wt = f"{w.get('GOOD',0):.2f}/{w.get('RISK',0):.2f}/{w.get('FILL',0):.2f}"
        print(f"{h['round']:>2}  {wt:>16}  {pool:>6}{batch:>4}{ratio:>9}"
              f"{gain_txt:>8}  {gv_txt:>7}  "
              f"{h.get('pass_samples') or 0:>6}{h.get('fail_samples') or 0:>6}"
              f"{h.get('multi_fail_samples') or 0:>6}"
              f"{(h.get('fail_rate') or 0):>6.1f}%")
    if len(history) >= 2:
        h0 = history[0]
        hb = min(history, key=lambda h: h["eff"])
        f0, fb = h0.get("fail_samples"), hb.get("fail_samples")
        p0, pb = h0.get("pass_samples"), hb.get("pass_samples")
        print(f"\n失败样本数：首轮 {f0}（池 {h0.get('pool_total')}）→ "
              f"最优轮（第 {hb['round']} 轮）{fb}（池 {hb.get('pool_total')}）")
        if f0 and fb:
            print(f"           下降 {f0 - fb} 个（{100.0*(f0-fb)/f0:.1f}%）"
                  f"；同期合格样本 {p0} → {pb}")

    print(f"\n明细：{args.out}/rounds_summary.json")
    if _BEST.get("spec") is not None and _BEST.get("round"):
        best_r = _BEST["round"]
        print(f"\n★ 推荐使用第 {best_r} 轮的结果（需撒 {_BEST['need']}）")
        try:
            import shutil
            src_s = os.path.join(args.out, f"r{best_r}", "samples.csv")
            src_j = os.path.join(args.out, f"r{best_r}", "zone_spec.json")
            if os.path.exists(src_s):
                shutil.copyfile(src_s, os.path.join(args.out, "best_samples.csv"))
            if os.path.exists(src_j):
                shutil.copyfile(src_j, os.path.join(args.out, "best_zone_spec.json"))
            print(f"   已复制为 {args.out}/best_samples.csv 与 best_zone_spec.json")
        except OSError as e:
            print(f"   （复制失败：{e}）")
    print(f"每轮样本：{args.out}/r<k>/samples.csv")
    print(f"每轮规格：{args.out}/r<k>/zone_spec.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
