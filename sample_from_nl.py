# -*- coding: utf-8 -*-
"""sample_from_nl.py —— 自然语言 → 固定参数 → 可行性判定 → 采样其余参数

流程（与需求一一对应）
--------------------------------------------------------------------------------
  ① 用户自然语言（可夹带定值结构参数）
  ② LLM 解析 → 严格 JSON：{"fixed": {...}, "ranges": {...}, "n_samples": int}
  ③ 程序校验
       - 键名是否合法（只认 8 个规范名）
       - 定值是否落在宽边界内
       - **这些定值是否与 13 条几何约束自相矛盾**
         （在「定值固定的切片」里做 20000 点可行域探测；一个合格点都没有 ⇒ 矛盾）
  ④ 矛盾 ⇒ 让 LLM 用中文说明「违反了哪几条约束、差多少、可以怎么改」（模板兜底）
     不矛盾 ⇒ 在切片内采样剩余参数，输出 CSV + 汇总

用法
--------------------------------------------------------------------------------
  # 正常流程（会调云端 LLM 两次：解析 + 轮次不需要）
  .venv\\Scripts\\python.exe sample_from_nl.py --text "重型机，轴距 250mm，臂厚 6mm，其余你定"

  # 用现成 JSON 跳过 LLM 解析（调试/回归测试）
  .venv\\Scripts\\python.exe sample_from_nl.py --json '{"fixed":{"L":340,"D":45}}'

  # 解析与采样域都依赖云端 LLM；没有 key 会直接报错（不再有离线兜底）

输出
--------------------------------------------------------------------------------
  out/nl_<时间>/result.json      完整结构化结果（parsed / validation / samples）
  out/nl_<时间>/samples.csv      合格样本（8 变量 + margin + zone）
  out/nl_<时间>/diag.json        失败标签统计（矛盾时）

契约（LLM 必须输出这个结构；程序只认这些键）
--------------------------------------------------------------------------------
  {
    "fixed":  {"L": 250.0, "arm_t": 6.0},      # 用户给死的定值，数值型，只允许 8 个规范名
    "ranges": {"n": [2.2, 2.5]},               # 用户给区间（仍可自由采）
    "n_samples": 150,                          # 没提就给 null
    "intent": "重型穿越机",
    "unsupported": ["能装 6S 电池"]             # 无法落到 8 变量上的要求
  }
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import random
import re
import statistics as st
import sys
from collections import Counter
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT, os.path.join(ROOT, "sampling"), os.path.join(ROOT, "rag")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import doe
import geom_guard as guard

NAMES = [b[0] for b in doe.BOUNDS]
BOUND = {b[0]: (b[1], b[2]) for b in doe.BOUNDS}
CN = {"L": "机身长度 mm", "D": "机身宽度/直径 mm", "wheelbase": "轴距 mm",
      "a_ratio": "前段比例系数 Ka（0.15~0.30）", "c_ratio": "尾段比例系数 Kc（0.15~0.30）",
      "n": "尾部形状指数 n（1.5~3.0）", "arm_t": "机臂厚度 mm", "arm_w": "机臂宽度 mm"}
TAG_CN = {c.tag: c.tag_cn for c in guard.CONSTRAINTS}
TAG_DOC = {c.tag: c.formula_doc for c in guard.CONSTRAINTS}

# 违反某条约束时，往哪个方向改最容易救活（只给方向，不自动改用户的定值）
TAG_HINT = {
    "PROP_BODY_GAP": "桨-机身间隙不足：增大 wheelbase，或减小 D",
    "ADJ_PROP_GAP": "相邻桨太近：增大 wheelbase",
    "ARM_W_MOTOR": "臂宽超过电机直径：减小 arm_w",
    "ARM_W_TOO_NARROW": "臂宽小于电机半径：增大 arm_w",
    "ARM_W_BODY_RADIUS": "臂宽超过机身半径：减小 arm_w 或增大 D",
    "KA_KC_TOO_SMALL": "Ka+Kc 太小（等直段过长）：增大 a_ratio 或 c_ratio",
    "KA_KC_TOO_LARGE": "Ka+Kc 太大：减小 a_ratio 或 c_ratio",
    "SLENDER_TOO_LOW": "机身太短粗：增大 L 或减小 D",
    "SLENDER_TOO_HIGH": "机身太细长：减小 L 或增大 D",
    "ARM_T_TOO_THICK": "臂厚超过安装高度：减小 arm_t",
    "FC_SPACE": "飞控空间不足：增大 D",
    "BATT_AXIAL": "电池舱轴向不足：减小 arm_t，或增大 L / 减小 Ka+Kc",
    "BATT_RADIAL": "电池舱直径不足：增大 D",
}


def violation_hints(violated) -> list:
    """把违反项翻译成可执行建议（方向 + 当前差多少）。"""
    out = []
    for v in violated or []:
        msg = TAG_HINT.get(v.get("tag"))
        if not msg:
            continue
        slack = v.get("slack")
        if slack is not None:
            msg += f"（当前差 {abs(float(slack)):g}）"
        out.append({"tag": v.get("tag"), "msg": msg})
    return out

# 工程优值区（rule.md §5.4 的默认先验，仅用于给样本贴 zone 标签，不参与判定）
GOOD_RANGES = {"L_over_D": (4.5, 5.5), "arm_w_over_arm_t": (1.5, 2.0),
               "Ka_plus_Kc": (0.42, 0.58)}
RISK_MARGIN_UPPER = 0.20

P_PARSE = """你是穿越机设计需求解析器。把用户的话翻译成严格 JSON。

可用的 8 个设计变量（**只能**用这些键名）：
{varhelp}

规则：
1. 用户给了**确定数值** → 放进 "fixed"（必须是数字，不要带单位）。
2. 用户给了**区间/上下限**（如"臂厚 5~8"、"臂宽不超过 20"） → 放进 "ranges"，
   格式 [下界, 上界]；只有单边限制时，另一边填该变量的物理宽边界。
3. 没提到的变量：**不要**出现在任何字段里。
4. 不要自己计算比值（如 L/D），也不要换算单位以外的推理。
5. 用户提了但无法映射到 8 个变量的要求（如"要装 6S 电池"） → 放进 "unsupported"。
6. 数值必须落在该变量的宽边界内；越界也照原样填，程序会报错（不要擅自夹取）。
7. "n_samples"：用户明确要几个样本时才给数字，否则 null。

用户需求：{text}

只输出 JSON，不要解释：
{{"fixed": {{"L": 250.0, "arm_t": 6.0}},
  "ranges": {{}},
  "n_samples": null,
  "intent": "一句话题解",
  "unsupported": []}}
"""

P_EXPLAIN = """你是穿越机结构设计助手。用户提出的固定参数与几何约束**自相矛盾**，
程序已在「其余变量自由取值」的可行域里探测了 20000 个点，一个合格点都没有。

用户原话：{text}
用户固定的参数：{fixed}
探测结果（失败标签 → 出现次数，按次数降序）：
{tags}
最紧的约束（每次都卡在这条上的次数）：
{tight}

请用中文写 3~5 句：
1. 直接告诉用户「这组参数不可行」；
2. 说明主要违反了哪 1~2 条约束（用工程语言，例如"机身长径比不足，机身会短粗"）；
3. 给出**可操作的修改建议**（把哪个变量放宽到大致什么范围就能救）；
4. 不要编造没有依据的数字。

只输出这段中文，不要 JSON，不要 Markdown 标题。"""


# =============================================================================
# 一、解析：自然语言 → JSON
# =============================================================================

def parse_llm(text: str, model: Optional[str], lc) -> Tuple[Dict, str]:
    varhelp = "\n".join(f"- {k}: {CN[k]}，宽边界 [{BOUND[k][0]:g}, {BOUND[k][1]:g}]"
                        for k in NAMES)
    prompt = P_PARSE.format(varhelp=varhelp, text=text)
    content, sec, _ev, meta = lc.call_ollama(prompt, model=model,
                                             temperature=0.1, return_meta=True)
    obj = lc.extract_json(content)
    if not isinstance(obj, dict):
        raise ValueError(f"LLM 输出不是 JSON 对象：{content[:120]}")
    return obj, f"llm/{meta.get('model') or model} ({sec:.1f}s)"


def llm_spec(n: int, model: Optional[str] = None,
             fixed: Optional[Dict[str, float]] = None,
             ranges: Optional[Dict[str, List[float]]] = None) -> Tuple[Dict, List[str]]:
    """调 LLM 生成一份 G4 规格（domain + 三区），并过 doe.validate_spec（含 3% 体积接管）。

    用户已固定的值会作为**硬上下文**塞进提示词，让模型把域放在这些定值周围
    （否则容易出现「域与定值错开 → 某区为空」）。
    """
    import llm_client as lc
    import sample_loop as sl
    prompt = sl.build_prompt(1, n, None, None)
    if fixed or ranges:
        extra = ["\n【用户已经指定的参数（必须保留，不能在 domain 里改掉）】"]
        for k, v in (fixed or {}).items():
            extra.append(f"  · {k} = {v:g}（定值）")
        for k, v in (ranges or {}).items():
            extra.append(f"  · {k} ∈ [{v[0]:g}, {v[1]:g}]（区间）")
        extra.append("请让 domain 覆盖这些取值，并让三区在这片切片里尽量可满足"
                     "（尤其 GOOD 的比值谓词必须与定值相容）。\n")
        prompt += "\n".join(extra)
    content, _sec, _ev, _meta = lc.call_ollama(prompt, model=model, return_meta=True)
    raw = lc.extract_json(content)
    spec, errs, warns = doe.validate_spec(raw, round_no=1, pinned=fixed)
    if errs or not spec:
        raise RuntimeError("LLM 规格校验失败：" + "；".join(errs[:3]))
    return spec, warns


def normalize_parsed(obj: Dict) -> Dict:
    """把 LLM 输出削成程序能吃的形状（未知键丢弃并登记）。"""
    dropped: List[str] = []
    fixed: Dict[str, float] = {}
    ranges: Dict[str, List[float]] = {}
    for k, v in (obj.get("fixed") or {}).items():
        if k not in BOUND:
            dropped.append(f"fixed.{k}")
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            dropped.append(f"fixed.{k}(非数值 {v!r})")
            continue
        fixed[k] = float(v)
    for k, v in (obj.get("ranges") or {}).items():
        if k not in BOUND:
            dropped.append(f"ranges.{k}")
            continue
        if not (isinstance(v, (list, tuple)) and len(v) == 2):
            dropped.append(f"ranges.{k}(不是区间 {v!r})")
            continue
        lo, hi = float(v[0]), float(v[1])
        ranges[k] = [min(lo, hi), max(lo, hi)]
    n = obj.get("n_samples")
    try:
        n = int(n) if n is not None else None
    except Exception:
        n = None
    return {"fixed": fixed, "ranges": ranges, "n_samples": n,
            "intent": str(obj.get("intent") or "")[:80],
            "unsupported": [str(x) for x in (obj.get("unsupported") or [])],
            "dropped": dropped}


# =============================================================================
# 二、校验：边界 + **定值自检（不采样）** + 可行性（矛盾检测）
# =============================================================================

CANON = {"L": "L", "D": "D", "wheelbase": "W", "a_ratio": "Ka",
         "c_ratio": "Kc", "n": "n", "arm_t": "arm_t", "arm_w": "arm_w"}
CANON_INV = {v: k for k, v in CANON.items()}
PARAMS = guard.Params()


class _Need(Exception):
    def __init__(self, key):
        self.key = key


class _Probe(dict):
    """缺键就抛 _Need(key)，用来探测某条约束依赖哪些变量。"""

    def __missing__(self, key):
        raise _Need(key)


def _deps_of(c) -> List[str]:
    """返回该约束依赖的规范变量名（如 ['L','D']）。"""
    s = _Probe()
    deps: List[str] = []
    for _ in range(16):
        try:
            c(s, PARAMS)          # 必须传 _Probe 本身，缺键才能触发 _Need
            return deps
        except _Need as e:
            deps.append(e.key)
            s[e.key] = BOUND.get(CANON_INV.get(e.key, e.key), (1.0, 2.0))[0]
        except Exception:
            return deps
    return deps


def check_direct(fixed: Dict[str, float], ranges: Dict[str, List[float]]) -> Dict:
    """**只凭用户给的定值**判断 13 条约束（不采样）。

    做法：先探出每条约束依赖哪些变量；
      - 依赖的变量全部由用户给定 → 直接判定（精确）；
      - 只给定一部分 → 把未定变量在其允许盒（宽边界 ∩ 用户区间）的**角点**上枚举：
        全部角点都违反 ⇒ 无论其余变量取什么都违反（必然矛盾）；
        全部角点都满足 ⇒ 只凭定值就满足；
        有中有 ⇒ 取决于其余变量（不判定）。
    13 条约束对每个变量都是线性的，因此角点即极值，结论是严格的（不是抽样）。
    """
    items, verdict = [], "OK"
    for c in guard.CONSTRAINTS:
        deps = _deps_of(c)                       # 规范名
        deps_user = [CANON_INV[d] for d in deps if d in CANON_INV]
        missing = [d for d in deps_user if d not in fixed]
        # 角点枚举
        free = [d for d in deps_user if d not in fixed]
        combos = 1
        for d in free:
            combos *= 2
        grid = []
        for mask in range(combos):
            s = {}
            for j, d in enumerate(deps):
                if d in fixed:
                    s[d] = fixed[d]
                else:
                    u = CANON_INV.get(d)
                    lo, hi = _span(fixed, ranges, u) if u else (0.0, 1.0)
                    k = free.index(d) if d in free else 0
                    s[d] = lo if ((mask >> k) & 1) == 0 else hi
            grid.append(s)
        res_list = []
        for s in grid:
            try:
                r = c(s, PARAMS)
            except Exception:
                r = None
            if r is not None:
                res_list.append(r)
        if not res_list:
            continue
        viol = [r for r in res_list if r.violated]
        # 选"最不严重"的违反（slack 最大）来展示差多少
        worst = max(viol, key=lambda r: r.slack) if viol else None
        best = min(res_list, key=lambda r: r.slack)
        if len(viol) == len(res_list):
            status = "violated"
            verdict = "VIOLATED"
            shown = worst
        elif not viol:
            status = "satisfied"
            shown = best
        else:
            status = "undecided"
            shown = best
        items.append({
            "id": c.id, "tag": c.tag, "tag_cn": c.tag_cn,
            "deps": deps_user,
            "missing": missing,
            "status": status,
            "determined": not missing,
            "lhs": round(shown.lhs, 6) if shown else None,
            "rhs": round(shown.rhs, 6) if shown else None,
            "slack": round(shown.slack, 6) if shown else None,
            "expr": shown.expr if shown else "",
            "formula": c.formula_doc,
            "msg": (f"{c.tag_cn}：{shown.expr}（{c.formula_doc}）"
                    if shown else c.formula_doc),
        })
    bad = [x for x in items if x["status"] == "violated"]
    return {"verdict": verdict, "violated": bad,
            "undecided": [x for x in items if x["status"] == "undecided"],
            "satisfied": [x for x in items if x["status"] == "satisfied"],
            "items": items}


def _slice_bounds(fixed: Dict[str, float], ranges: Dict[str, List[float]]):
    """自由变量的取值盒：宽边界 ∩ 用户区间。"""
    box = {}
    for k in NAMES:
        if k in fixed:
            continue
        lo, hi = BOUND[k]
        if k in ranges:
            lo, hi = max(lo, ranges[k][0]), min(hi, ranges[k][1])
        box[k] = (lo, hi)
    return box


def _direct_table(direct: Dict, fixed: Dict[str, float]) -> str:
    """控制台打印：定值自检结果表。"""
    lines = ["", "定值自检（不采样，逐条约束）：",
             f"  用户给定：{json.dumps(fixed, ensure_ascii=False)}", ""]
    head = f"  {'约束':<22}{'依赖':<26}{'状态':<10}说明"
    lines.append(head)
    lines.append("  " + "-" * 96)
    for it in direct["items"]:
        st_cn = {"violated": "违反", "satisfied": "满足", "undecided": "取决于其余"}[it["status"]]
        deps = "/".join(it["deps"])
        miss = f"（缺 {'/'.join(it['missing'])}）" if it["missing"] else ""
        lines.append(f"  {it['tag_cn']:<20}{deps + miss:<26}{st_cn:<10}"
                     f"{it['expr'] or it['formula']}")
    lines.append("")
    lines.append("  结论：" + _direct_message(direct, fixed).splitlines()[0])
    return "\n".join(lines)


def _direct_message(direct: Dict, fixed: Dict[str, float]) -> str:
    bad = direct["violated"]
    if not bad:
        und = direct["undecided"]
        s = f"用户给定的 {len(fixed)} 个参数没有直接违反任何约束。"
        if und:
            s += f"另有 {len(und)} 条约束需要其余变量才能判定：" + "、".join(
                x["tag_cn"] for x in und) + "。"
        return s
    lines = [f"这组参数自相矛盾：{len(bad)} 条约束被**用户给定的值本身**违反（与其余变量无关）。"]
    for v in bad:
        lines.append(f"· {v['tag_cn']}：{v['expr']}；要求 {v['formula']}")
    return "\n".join(lines)


def _prose_ok(s: str) -> bool:
    """粗判 LLM 返回的中文是否"像一句完整的话"（偶发截断/续写半句时丢弃）。"""
    s = (s or "").strip()
    if len(s) < 20:
        return False
    if s[0] in "，。；：、)]}】」,.;:[(（【":
        return False
    return True


def explain_direct(text: str, fixed: Dict[str, float], direct: Dict,
                   model: Optional[str], lc,
                   bounds_bad: Optional[List[Dict]] = None) -> str:
    """让 LLM 用中文解释『定值本身违反约束 / 越界』（模板兜底）。"""
    bounds_bad = bounds_bad or []
    facts = "\n".join(
        f"- {v['tag_cn']}：{v['expr']}；约束要求 {v['formula']}"
        for v in direct["violated"])
    bound_facts = "\n".join(f"- {b['msg']}" for b in bounds_bad)

    def _template() -> str:
        parts = []
        if bounds_bad:
            parts.append("参数越界：" + "；".join(b["msg"] for b in bounds_bad))
        if direct["violated"]:
            parts.append(_direct_message(direct, fixed))
        if not parts:
            return "这组参数没有直接违反任何约束。"
        return "\n".join(parts)

    if lc is None:
        return _template()
    prompt = (
        "你是穿越机结构设计助手。用户给定的一组参数**自身**就存在问题：\n"
        + (f"【越界】\n{bound_facts}\n" if bound_facts else "")
        + (f"【违反几何约束】\n{facts}\n" if facts else "")
        + f"\n用户原话：{text}\n用户给定：{json.dumps(fixed, ensure_ascii=False)}\n\n"
        "请只输出 JSON（不要 Markdown）：\n"
        '{"verdict": "一句话结论，说明这组参数不成立的原因",'
        ' "detail": "指出违反的约束与差多少，引用上面给出的数值",'
        ' "fix": "一句可操作的修改建议，给出具体区间"}')
    try:
        content, _s, _e, _m = lc.call_ollama(prompt, model=model, temperature=0.2,
                                             return_meta=True)
        obj = lc.extract_json(content)
        head = _template()
        if isinstance(obj, dict) and (obj.get("detail") or obj.get("verdict")):
            extra = "；".join(x for x in (obj.get("verdict"), obj.get("detail")) if x)
            tail = f"\n建议：{obj['fix']}" if obj.get("fix") else ""
            if _prose_ok(extra):
                return head + "\n" + extra + tail
        body = (content or "").strip()
        if _prose_ok(body):
            return head + "\n" + body
        return head
    except Exception:
        return _template()


def check_bounds(fixed: Dict[str, float], ranges: Dict[str, List[float]]) -> List[Dict]:
    bad = []
    for k, v in fixed.items():
        lo, hi = BOUND[k]
        if not (lo <= v <= hi):
            bad.append({"type": "OUT_OF_BOUNDS", "var": k, "value": v,
                        "allowed": [lo, hi],
                        "msg": f"{CN[k]} = {v:g} 超出允许范围 [{lo:g}, {hi:g}]"})
    for k, (lo, hi) in ranges.items():
        if lo > hi:
            bad.append({"type": "BAD_RANGE", "var": k, "value": [lo, hi],
                        "msg": f"{CN[k]} 的区间 [{lo:g}, {hi:g}] 上下界颠倒"})
        if hi < BOUND[k][0] or lo > BOUND[k][1]:
            bad.append({"type": "RANGE_OUT_OF_BOUNDS", "var": k, "value": [lo, hi],
                        "allowed": list(BOUND[k]),
                        "msg": f"{CN[k]} 的区间 [{lo:g}, {hi:g}] 与允许范围 "
                               f"[{BOUND[k][0]:g}, {BOUND[k][1]:g}] 不相交"})
    return bad


def probe_slice(fixed: Dict[str, float], ranges: Dict[str, List[float]],
                n_probe: int = 20000, seed: int = 7) -> Dict:
    """在「定值固定的切片」里做可行域探测：返回合格点数 / 失败标签 / 最紧约束。"""
    box = _slice_bounds(fixed, ranges)
    free = list(box)
    rng = random.Random(seed)
    tags: Counter = Counter()
    tight: Counter = Counter()
    best = None
    if not free:                       # 8 个全定死：直接判这一点
        rec = guard.judge(dict(fixed), with_slack=False)
        return {"n_probe": 1, "n_pass": 1 if rec["verdict"] == "PASS" else 0,
                "tags": {} if rec["verdict"] == "PASS" else
                        {t: 1 for t in rec["fail_tags"]},
                "tight": {rec.get("margin_tag"): 1} if rec["verdict"] != "PASS"
                         else {},
                "best_margin": rec.get("margin"), "all_fixed": True,
                "point": dict(fixed)}
    X = doe._lhs_raw(n_probe, len(free), rng)
    n_pass = 0
    for u in X:
        row = dict(fixed)
        for k, v in zip(free, u):
            lo, hi = box[k]
            row[k] = lo + (hi - lo) * v
        rec = guard.judge(row, with_slack=False)
        if rec["verdict"] == "PASS":
            n_pass += 1
            if best is None:
                best = dict(row)
                best["_margin"] = rec.get("margin")
            continue
        tags.update(rec["fail_tags"])
        if rec.get("margin_tag"):
            tight[rec["margin_tag"]] += 1
    return {"n_probe": n_probe, "tags": dict(tags), "tight": dict(tight),
            "best_point": best, "all_fixed": False, "free": free, "box": box,
            "n_pass": n_pass}


def relax_hints(fixed: Dict[str, float], ranges: Dict[str, List[float]],
                n_probe: int = 4000) -> List[Dict]:
    """逐个放开某个定值，看能不能救活——给用户「改哪个变量」的建议。"""
    if len(fixed) <= 1:
        return []
    hints = []
    for k in fixed:
        sub = {x: v for x, v in fixed.items() if x != k}
        r = probe_slice(sub, {kk: vv for kk, vv in ranges.items() if kk != k},
                        n_probe=n_probe, seed=11)
        if r["n_pass"] > 0:
            hints.append({"release": k, "var_cn": CN[k],
                          "range": list(BOUND[k]),
                          "msg": f"把 {CN[k]} 放开到 [{BOUND[k][0]:g}, {BOUND[k][1]:g}] "
                                 f"后约束可满足"})
    return hints


# =============================================================================
# 三、采样（切片内拒绝采样 + zone 贴标）
# =============================================================================

def _zone_of(row: Dict, rec: Dict) -> str:
    l, d = row["L"], row["D"]
    r1 = l / d if d else 0.0
    r2 = row["arm_w"] / row["arm_t"] if row["arm_t"] else 0.0
    r3 = row["a_ratio"] + row["c_ratio"]
    if (GOOD_RANGES["L_over_D"][0] <= r1 <= GOOD_RANGES["L_over_D"][1]
            and GOOD_RANGES["arm_w_over_arm_t"][0] <= r2 <= GOOD_RANGES["arm_w_over_arm_t"][1]
            and GOOD_RANGES["Ka_plus_Kc"][0] <= r3 <= GOOD_RANGES["Ka_plus_Kc"][1]):
        return "GOOD"
    if rec.get("margin") is not None and rec["margin"] <= RISK_MARGIN_UPPER:
        return "RISK"
    return "FILL"


def _span(fixed: Dict[str, float], ranges: Dict[str, List[float]], k: str):
    if k in fixed:
        return fixed[k], fixed[k]
    lo, hi = BOUND[k]
    if k in ranges:
        lo, hi = max(lo, ranges[k][0]), min(hi, ranges[k][1])
    return lo, hi


def good_unreachable(fixed: Dict[str, float], ranges: Dict[str, List[float]]) -> List[str]:
    """定值/区间是否让「工程优值区」不可达（不影响合格判定，只影响分层标签）。"""
    warn = []
    l_lo, l_hi = _span(fixed, ranges, "L")
    d_lo, d_hi = _span(fixed, ranges, "D")
    r1 = (l_lo / d_hi, l_hi / d_lo)
    g_lo, g_hi = GOOD_RANGES["L_over_D"]
    if r1[1] < g_lo or r1[0] > g_hi:
        warn.append(f"L/D 只能在 [{r1[0]:.2f}, {r1[1]:.2f}]，而 GOOD 区要求 "
                    f"[{g_lo}, {g_hi}] → GOOD 区不可达")
    w_lo, w_hi = _span(fixed, ranges, "arm_w")
    t_lo, t_hi = _span(fixed, ranges, "arm_t")
    r2 = (w_lo / t_hi, w_hi / t_lo)
    g_lo, g_hi = GOOD_RANGES["arm_w_over_arm_t"]
    if r2[1] < g_lo or r2[0] > g_hi:
        warn.append(f"arm_w/arm_t 只能在 [{r2[0]:.2f}, {r2[1]:.2f}]，而 GOOD 区要求 "
                    f"[{g_lo}, {g_hi}] → GOOD 区不可达")
    k_lo, _ = _span(fixed, ranges, "a_ratio")
    c_lo, _ = _span(fixed, ranges, "c_ratio")
    k_hi = _span(fixed, ranges, "a_ratio")[1]
    c_hi = _span(fixed, ranges, "c_ratio")[1]
    r3 = (k_lo + c_lo, k_hi + c_hi)
    g_lo, g_hi = GOOD_RANGES["Ka_plus_Kc"]
    if r3[1] < g_lo or r3[0] > g_hi:
        warn.append(f"Ka+Kc 只能在 [{r3[0]:.2f}, {r3[1]:.2f}]，而 GOOD 区要求 "
                    f"[{g_lo}, {g_hi}] → GOOD 区不可达")
    return warn


def sample_in_slice(fixed: Dict[str, float], ranges: Dict[str, List[float]],
                    n: int, seed: int = 1, batch: int = 48,
                    cap: int = 200000) -> Dict:
    box = _slice_bounds(fixed, ranges)
    free = list(box)
    rng = random.Random(seed)
    rows: List[Dict] = []
    drawn = 0
    tags: Counter = Counter()
    if not free:
        rec = guard.judge(dict(fixed), with_slack=False)
        drawn = 1
        if rec["verdict"] == "PASS":
            row = dict(fixed)
            row.update({"margin": rec["margin"], "margin_tag": rec.get("margin_tag"),
                        "zone": _zone_of(row, rec)})
            rows.append(row)
        else:
            tags.update(rec["fail_tags"])
        return {"rows": rows, "drawn": drawn, "tags": dict(tags)}

    while len(rows) < n and drawn < cap:
        m = max(1, min(batch, (n - len(rows)) * 3))
        for u in doe._lhs_raw(m, len(free), rng):
            row = dict(fixed)
            for k, v in zip(free, u):
                lo, hi = box[k]
                row[k] = lo + (hi - lo) * v
            drawn += 1
            rec = guard.judge(row, with_slack=False)
            if rec["verdict"] != "PASS":
                tags.update(rec["fail_tags"])
                if drawn >= cap:
                    break
                continue
            row["margin"] = rec["margin"]
            row["margin_tag"] = rec.get("margin_tag")
            row["zone"] = _zone_of(row, rec)
            rows.append(row)
            if len(rows) >= n:
                break
    return {"rows": rows, "drawn": drawn, "tags": dict(tags)}


# =============================================================================
# 四、报错文案（LLM 生成，模板兜底）
# =============================================================================

def explain_error(text: str, parsed: Dict, probe: Dict,
                  hints: List[Dict], model: Optional[str], lc) -> str:
    tags = probe.get("tags") or {}
    total = sum(tags.values()) or 1
    top = sorted(tags.items(), key=lambda x: -x[1])[:2]

    def _template() -> str:
        if probe.get("all_fixed"):
            lines = ["这组参数不可行：8 个变量都被指定为定值，该点直接判定不通过 13 条几何约束。"]
        else:
            lines = ["这组参数不可行：把其余变量都放开、在可行域里探了 "
                     f"{probe.get('n_probe', 0)} 个点，没有一个通过 13 条几何约束。"]
        if top:
            lines.append("主要矛盾：" + "；".join(
                f"{TAG_CN.get(t, t)}（占失败样本 {100 * c / total:.0f}%）"
                for t, c in top))
        if hints:
            lines.append("可以这样改：" + "；".join(h["msg"] for h in hints[:2]))
        return "\n".join(lines)

    if lc is None:
        return _template()
    tag_lines = "\n".join(
        f"- {t}（{TAG_CN.get(t, '?')}）：{c} 次"
        for t, c in sorted(tags.items(), key=lambda x: -x[1]))
    tight_lines = "\n".join(
        f"- {t}（{TAG_CN.get(t, '?')}）：{c} 次"
        for t, c in sorted((probe.get("tight") or {}).items(), key=lambda x: -x[1])[:3])
    hint_lines = "\n".join(f"- {h['msg']}" for h in hints) or "- （无法通过放开单个变量解决）"
    prompt = P_EXPLAIN.format(
        text=text, fixed=json.dumps(parsed["fixed"], ensure_ascii=False),
        tags=tag_lines or "- （无）", tight=tight_lines or "- （无）")
    prompt += f"\n程序算出的放宽建议：\n{hint_lines}\n"
    try:
        content, _sec, _ev, _meta = lc.call_ollama(prompt, model=model, temperature=0.2,
                                                   return_meta=True)
        body = (content or "").strip()
        if _prose_ok(body):
            return body
        return _template()
    except Exception:
        return _template()


# =============================================================================
# 五、主流程
# =============================================================================

def sample_global_olhs(fixed: Dict[str, float], ranges: Dict[str, List[float]],
                      n: int, seed: int = 0) -> List[Dict]:
    """全局基础层：在宽边界内做 OLHS + maximin，不受 LLM 分区/收缩影响。

    fixed 维固定；ranges 只收缩用户明确给的范围；其余维用 doe.BOUND（默认 expanded）。
    """
    import random
    import numpy as np

    if n <= 0:
        return []
    box = {}
    for name in NAMES:
        if name in fixed:
            box[name] = [float(fixed[name]), float(fixed[name])]
        else:
            lo, hi = BOUND[name]
            if name in ranges:
                lo = max(lo, float(ranges[name][0]))
                hi = min(hi, float(ranges[name][1]))
            box[name] = [lo, hi]
    free = [x for x in NAMES if box[x][1] > box[x][0] + 1e-12]
    if not free:
        r = {x: box[x][0] for x in NAMES}
        rec = guard.judge(r, with_slack=False)
        return [{**r, "zone": "BASE", "margin": rec.get("margin")}] if rec["verdict"] == "PASS" else []

    rng = random.Random(seed)
    pool = max(n * 6, n + 60)
    rows, pts = [], []
    for _ in range(4):
        X = doe._lhs_raw(pool, len(NAMES), rng)
        rows, pts = [], []
        for u in X:
            r = {name: box[name][0] + (box[name][1] - box[name][0]) * v
                 for name, v in zip(NAMES, u)}
            rec = guard.judge(r, with_slack=False)
            if rec["verdict"] != "PASS":
                continue
            rows.append({**r, "zone": "BASE", "margin": rec.get("margin")})
            pts.append([(r[x] - box[x][0]) / max(box[x][1] - box[x][0], 1e-12)
                        for x in free])
        if len(rows) >= n:
            break
        pool *= 2
    if len(rows) < n:
        return rows

    P = np.asarray(pts, float)
    center = np.full(len(free), 0.5)
    first = int(np.argmax(((P - center) ** 2).sum(axis=1)))
    selected = [first]
    dmin = ((P - P[first]) ** 2).sum(axis=1)
    dmin[first] = -1
    for _ in range(n - 1):
        i = int(np.argmax(dmin))
        selected.append(i)
        dmin = np.minimum(dmin, ((P - P[i]) ** 2).sum(axis=1))
        dmin[selected] = -1
    return [rows[i] for i in selected]


def _active_pick(existing, pool, k, fixed=None):
    """覆盖驱动的主动选点：从候选池里贪心选离已有样本最远的点。"""
    import numpy as np
    from scipy.spatial.distance import cdist
    fixed = fixed or {}
    names = [x for x in NAMES if x not in fixed]
    if not pool or k <= 0:
        return []
    span = np.array([max(1e-9, BOUND[x][1] - BOUND[x][0]) for x in names], float)
    E = np.array([[float(r[x]) for x in names] for r in existing], float)
    P = np.array([[float(r[x]) for x in names] for r in pool], float)
    if len(E):
        dmin = cdist(P / span, E / span).min(axis=1)
    else:
        dmin = np.full(len(P), np.inf)
    picked = []
    for _ in range(min(k, len(P))):
        i = int(np.argmax(dmin))
        picked.append(pool[i])
        d = cdist(P / span, (P[i:i+1]) / span).ravel()
        dmin = np.minimum(dmin, d)
        dmin[i] = -1
    return picked


def run(text: str = "", raw_json: Optional[Dict] = None, n: Optional[int] = None,
        model: Optional[str] = None, seed: int = 1, out_dir: str = "",
        quiet: bool = False,
        check_only: bool = False, pipeline: str = "slice",
        active_frac: float = 0.0) -> Dict:
    import llm_client as lc

    # ① 解析（只有两条路：现成 JSON，或云端 LLM 解析；没有离线兜底）
    if raw_json is not None:
        parsed = normalize_parsed(raw_json)
        parsed["source"] = "json"
    else:
        try:
            obj, how = parse_llm(text, model, lc)
            parsed = normalize_parsed(obj)
            parsed["source"] = how
        except Exception as e:
            return {"ok": False, "reason": "LLM_FAILED", "text": text,
                    "message": f"LLM 解析失败（需要云端 LLM）：{type(e).__name__}: {e}"}
    if n:
        parsed["n_samples"] = n
    fixed, ranges = parsed["fixed"], parsed["ranges"]
    if parsed.get("n_samples"):
        n_want = int(parsed["n_samples"])
    else:
        # 目标：总样本量 = 可变变量个数 × 40
        free = [x for x in doe.NAMES if x not in fixed]
        n_want = max(1, len(free)) * 40

    # ② 越界只是提示（用户要求：越界点也可能合格，不据此判错）
    oor = check_bounds(fixed, ranges)
    # 已经冲突的（定值同时出现在 ranges 里，以定值为准）
    for k in list(ranges):
        if k in fixed:
            ranges.pop(k)
    result: Dict = {"text": text, "parsed": parsed, "ok": False,
                    "out_of_range": oor}

    # ③ 定值自检（不采样）：用户给的数本身是否就造成矛盾
    direct = check_direct(fixed, ranges)
    result["direct_check"] = direct
    oor_note = ("；".join(b["msg"] for b in oor) + "（按你的要求，越界不作为判错依据）"
                if oor else "")
    if check_only:
        if not quiet:
            print(_direct_table(direct, fixed))
            if oor:
                print("\n  提示（不判错）：" + "；".join(b["msg"] for b in oor))
        msg = _direct_message(direct, fixed)
        if oor:
            msg += "\n提示：" + oor_note
        result.update({"ok": direct["verdict"] != "VIOLATED",
                       "direct_only": True,
                       "hints": violation_hints(direct["violated"]),
                       "message": msg})
        _dump(result, out_dir, quiet, write_csv=False)
        return result

    if direct["violated"]:
        msg = explain_direct(text, fixed, direct, model, lc, [])
        if oor:
            msg += "\n提示：" + oor_note
        result.update({"ok": False, "reason": "CONSTRAINT_VIOLATED",
                       "fixed": fixed,
                       "violations": [{"tag": v["tag"], "tag_cn": v["tag_cn"],
                                       "lhs": v["lhs"], "rhs": v["rhs"],
                                       "slack": v["slack"],
                                       "expr": v["expr"], "formula": v["formula"]}
                                      for v in direct["violated"]],
                       "hints": violation_hints(direct["violated"]),
                       "message": msg})
        _dump(result, out_dir, quiet)
        return result

    # ④ 可行性（定值自检通过才做；用于判断"其余变量能否补齐"）
    probe = None
    if True:
        probe = probe_slice(fixed, ranges)
        if probe.get("n_pass") == 0:
            hints = relax_hints(fixed, ranges)
            msg = explain_error(text, parsed, probe, hints, model, lc)
            result.update({"ok": False, "reason": "INFEASIBLE",
                           "fixed": fixed,
                           "violations": [{"tag": t, "tag_cn": TAG_CN.get(t, t),
                                           "count": c,
                                           "share": round(100.0 * c / max(1, sum(probe["tags"].values())), 1)}
                                          for t, c in sorted(probe["tags"].items(),
                                                             key=lambda x: -x[1])],
                           "hints": hints, "message": msg})
            _dump(result, out_dir, quiet)
            return result

    # ④ 支线 C：45% 全局 OLHS + 35% 原 LLM 分区/收缩 + 20% 主动选点
    if pipeline == "c":
        base_n = max(1, int(round(0.45 * n_want)))
        prior_n = max(0, int(round(0.35 * n_want)))
        active_n = max(0, int(round(active_frac * n_want))) if active_frac > 0 else max(0, n_want - base_n - prior_n)
        base_rows = sample_global_olhs(fixed, ranges, base_n, seed=seed + 1000)
        try:
            spec, swarns = llm_spec(min(prior_n, 2000), model, fixed, ranges)
            res = doe.sample_by_spec(spec, n_total=min(prior_n, 2000), seed=seed,
                                     verbose=False, batch=24, fixed=fixed or None)
            prior_rows = res["rows"]
        except Exception as e:
            return {"ok": False, "reason": "SPEC_FAILED", "fixed": fixed,
                    "ranges": ranges,
                    "message": f"方案 C 的 LLM 先验层失败：{type(e).__name__}: {e}"}
        if active_frac > 0:
            active_rows = []          # 主动层留给训练后的 active_learn
        else:
            pool = sample_global_olhs(fixed, ranges, max(active_n * 20, active_n + 20),
                                      seed=seed + 5000)
            active_rows = _active_pick(base_rows + prior_rows, pool, active_n, fixed)
        rows, seen = [], set()
        for r in base_rows + prior_rows + active_rows:
            key = tuple(round(float(r[k]), 6) for k in NAMES)
            if key in seen:
                continue
            seen.add(key); rows.append(r)
        if active_frac <= 0 and len(rows) < n_want:
            extra = sample_global_olhs(fixed, ranges, n_want - len(rows) + 20,
                                       seed=seed + 7000)
            for r in extra:
                key = tuple(round(float(r[k]), 6) for k in NAMES)
                if key not in seen:
                    seen.add(key); rows.append(r)
                if len(rows) >= n_want:
                    break
        rows = rows[:n_want]
        zc = {z: 0 for z in ("BASE", "GOOD", "RISK", "FILL")}
        for r in rows:
            zc[r.get("zone", "BASE")] = zc.get(r.get("zone", "BASE"), 0) + 1
        result = {"ok": len(rows) > 0, "reason": None if rows else "NO_SAMPLE",
                  "fixed": fixed, "ranges": ranges, "pipeline": "c",
                  "warnings": list(swarns or []),
                  "samples": {"requested": n_want, "delivered": len(rows),
                              "active_pending": active_n if active_frac > 0 else 0,
                              "zones": zc, "csv": os.path.join(out_dir, "samples.csv")},
                  "message": f"方案 C：{base_n} OLHS + {len(prior_rows)} LLM"
                             + (f"；主动 {active_n} 待训练后选" if active_frac > 0
                                else f" + {len(active_rows)} 主动"),
                  "_rows": rows}
        _dump(result, out_dir, quiet)
        return result

    # ④ 采样：全局基础层（OLHS）+ 先验加密层（LLM 分区/收缩域）
    base_n = max(1, int(round(0.35 * n_want)))
    prior_n = max(0, n_want - base_n)
    base_rows = sample_global_olhs(fixed, ranges, base_n, seed=seed + 1000)
    prior_rows = []
    pipe_note = ""
    warns_main = []
    judged = 0

    if pipeline == "main" and prior_n > 0:
        try:
            spec, swarns = llm_spec(min(prior_n, 2000), model, fixed, ranges)
            bnd = spec["domain"]["bounds"]
            for k, (lo, hi) in ranges.items():
                if k in bnd:
                    bnd[k] = [max(float(bnd[k][0]), lo), min(float(bnd[k][1]), hi)]
                    if bnd[k][1] <= bnd[k][0]:
                        raise RuntimeError(f"你给的 {k} 区间与 {k} 的三区域无交集")
            res = doe.sample_by_spec(spec, n_total=min(prior_n, 2000), seed=seed,
                                     verbose=False, batch=24, fixed=fixed or None)
            prior_rows = res["rows"]
            lg = res["log"]
            gm = {z["name"]: (lg.get("per_zone", {}).get(z["name"]) or {}).get("bench", 0)
                  for z in spec["zones"]}
            judged = int(lg.get("pool_size") or 0)
            pipe_note = (f"（两层：基础层 {base_n} OLHS + 先验层 {prior_n}；"
                         f"先验层 3% 收缩域 + 三区配额，N={lg.get('pool_size')}，"
                         f"池内合格率 {lg.get('pool_pass_rate')}%）")
            warns_main = list(swarns or [])
            if gm.get("GOOD", 0) == 0:
                warns_main.append("GOOD 区在给定定值下为空（域内没有满足 GOOD 谓词的点），"
                                  "缺口由 FILL_BACKFILL 回填")
        except Exception as e:
            return {"ok": False, "reason": "SPEC_FAILED", "fixed": fixed,
                    "ranges": ranges,
                    "message": f"先验加密层采样失败（需要云端 LLM）："
                               f"{type(e).__name__}: {e}"}
    elif prior_n > 0:
        smp = sample_in_slice(fixed, ranges, min(prior_n, 2000), seed=seed)
        prior_rows = smp["rows"]
        judged = int(smp.get("drawn") or len(prior_rows))
        pipe_note = f"（两层：基础层 {base_n} OLHS + 先验层 {len(prior_rows)}）"

    # 合并去重；不足时用全局 OLHS 回填
    rows, seen = [], set()
    for r in base_rows + prior_rows:
        key = tuple(round(float(r[k]), 6) for k in NAMES)
        if key in seen:
            continue
        seen.add(key)
        rows.append(r)
    if len(rows) < n_want:
        extra = sample_global_olhs(fixed, ranges, max(20, n_want - len(rows)),
                                   seed=seed + 3000)
        for r in extra:
            key = tuple(round(float(r[k]), 6) for k in NAMES)
            if key in seen:
                continue
            seen.add(key)
            rows.append(r)
            if len(rows) >= n_want:
                break
    judged = max(judged, len(rows), len(base_rows) + len(prior_rows))

    ms = [r["margin"] for r in rows if r.get("margin") is not None]
    zc = Counter(r.get("zone", "?") for r in rows)
    warns = warns_main + (good_unreachable(fixed, ranges) if pipeline != "main" else [])
    result.update({
        "ok": len(rows) > 0, "reason": None if rows else "NO_SAMPLE",
        "fixed": fixed,
        "pipeline": pipeline,
        "warnings": warns,
        "feasibility": {"probe_points": probe["n_probe"], "probe_pass": probe["n_pass"],
                        "slice_pass_rate": round(100.0 * probe["n_pass"] / probe["n_probe"], 2),
                        "free_vars": probe.get("free") or []},
        "samples": {"requested": n_want, "delivered": len(rows), "judged": judged,
                    "efficiency": round(100.0 * len(rows) / max(1, judged), 1),
                    "margin_median": round(st.median(ms), 4) if ms else None,
                    "margin_p10": (round(sorted(ms)[max(0, int(0.1 * (len(ms) - 1)))], 4)
                                   if ms else None),
                    "zones": dict(zc)},
        "message": ("8 个变量全部由用户指定：该点" +
                    ("通过 13 条约束" if rows else "未通过约束") +
                    "（无自由变量可采）" if probe.get("all_fixed") else
                    (f"可行：切片内合格率 {100.0 * probe['n_pass'] / probe['n_probe']:.1f}%，"
                     f"交付 {len(rows)}/{n_want} 个样本（判定 {judged} 点）"
                     + pipe_note
                     + ("；注意：" + "；".join(warns) if warns else "")
                     + ("\n提示：" + oor_note if oor else ""))),
    })
    result["_rows"] = rows
    _dump(result, out_dir, quiet)
    return result


def _dump(result: Dict, out_dir: str, quiet: bool,
          write_csv: bool = True) -> None:
    rows = result.pop("_rows", None) if write_csv else None
    if not out_dir:
        out_dir = os.path.join(ROOT, "out",
                               "nl_" + dt.datetime.now().strftime("%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    if rows:
        path = os.path.join(out_dir, "samples.csv")
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(NAMES + ["margin", "margin_tag", "zone"])
            for r in rows:
                w.writerow([f"{r[k]:.6g}" for k in NAMES]
                           + [f"{r['margin']:.6g}", r.get("margin_tag") or "",
                              r.get("zone") or ""])
        result["samples"]["csv"] = os.path.relpath(path, ROOT)
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    if not quiet:
        print(json.dumps({k: v for k, v in result.items() if k != "samples"},
                         ensure_ascii=False, indent=2))
        if result.get("samples"):
            print("[samples]", json.dumps(result["samples"], ensure_ascii=False))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="自然语言 → 固定参数 → 校验 → 采样")
    ap.add_argument("--text", default="", help="用户自然语言需求")
    ap.add_argument("--json", default="", help="直接给解析后的 JSON（跳过 LLM 解析）")
    ap.add_argument("--json-file", default="", help="从文件读解析后的 JSON（PowerShell 引号更省心）")
    ap.add_argument("--n", type=int, default=None, help="要几个样本（默认 自由变量数×40）")
    ap.add_argument("--model", default=None, help="模型名；不给用后端默认")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="", help="输出目录")
    ap.add_argument("--pipeline", default="slice", choices=["slice", "main", "c"],
                    help="采样器：slice=切片均匀采样；main=收缩域+三区配额（G4 主流程）")
    ap.add_argument("--check-only", action="store_true",
                    help="只做「定值自检」（不采样、不做可行域探测）")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    if a.json_file:
        with open(a.json_file, encoding="utf-8-sig") as f:
            raw = json.load(f)
    else:
        raw = json.loads(a.json) if a.json else None
    r = run(text=a.text, raw_json=raw, n=a.n, model=a.model, seed=a.seed,
            out_dir=a.out, quiet=a.quiet,
            check_only=a.check_only, pipeline=a.pipeline)
    return 0 if r.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
