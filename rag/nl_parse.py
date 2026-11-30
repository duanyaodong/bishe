# -*- coding: utf-8 -*-
"""
nl_parse.py —— 自然语言需求 → 结构化设计输入
================================================================================
把「我想设计一台竞速型 5 寸穿越机，机身长 500，机臂不要太厚」这种话，
解析成 spec_builder 能吃的结构：

    {"extracted": {"L": 500, "arm_t": {"max": 15}},
     "intent": "竞速",
     "constraints": ["装下 6S 电池"],
     "notes": "..."}

两条通道：
  · LLM 解析（主）—— 语义理解，能抓「不要太厚」这类模糊描述
  · 规则兜底 —— 正则提取「L=500」「长度 500 mm」，LLM 失败时接管

用法：
  .venv\\Scripts\\python.exe rag\\nl_parse.py --text "竞速型穿越机，机身长500，机臂不要太厚"
"""

import argparse
import json
import re
import sys
import os

RAG = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RAG)

VARS = {
    "L": "机身最大长度 mm",
    "d": "机身最大直径 mm",
    "wheelbase": "轴距 mm",
    "a_ratio": "艏段长度比例系数 Ka（0.15~0.30）",
    "c_ratio": "艉段长度比例系数 Kc（0.15~0.30）",
    "n": "艏部形状指数 n（1.5~2.5）",
    "arm_w": "机臂宽度 mm（15~27）",
    "arm_t": "机臂厚度 mm（10~20）",
}
INTENTS = ["竞速", "载重", "长航时", "通用"]

PROMPT = """你是穿越机设计需求解析器。从用户这句话里提取设计参数。

可用参数：
{varhelp}

规则：
1. 用户明确给了数值 → 放进 extracted（数字）
2. 用户给了区间 → 放进 extracted（格式 [下界, 上界]）
3. 用户用了模糊词（"不要太厚"/"尽量薄"）→ 只给单边限制，格式 {{"max": 数值}} 或 {{"min": 数值}}
4. 没提到的参数不要出现在 extracted 里
5. 判断机型倾向：竞速 / 载重 / 长航时 / 通用
6. 提取其他硬性要求（如"能装 6S 电池"）

用户需求：{text}

只输出 JSON：
{{
  "extracted": {{"L": 500, "arm_t": {{"max": 15}}}},
  "intent": "竞速",
  "constraints": ["能装 6S 电池"],
  "notes": "简短说明你的理解"
}}
"""


# ---------------------------------------------------------------- 规则兜底
UNIT_PATTERNS = [
    (r"(?:机身)?(?:最大)?长度\s*(?:为|是|=|：|:)?\s*([0-9.]+)", "L"),
    (r"L\s*=\s*([0-9.]+)", "L"),
    (r"(?:最大)?直径\s*(?:为|是|=|：|:)?\s*([0-9.]+)", "d"),
    (r"d\s*=\s*([0-9.]+)", "d"),
    (r"轴距\s*(?:为|是|=|：|:)?\s*([0-9.]+)", "wheelbase"),
    (r"wheelbase\s*=\s*([0-9.]+)", "wheelbase"),
    (r"(?:机)?臂厚\s*(?:为|是|=|：|:)?\s*([0-9.]+)", "arm_t"),
    (r"arm_t\s*=\s*([0-9.]+)", "arm_t"),
    (r"(?:机)?臂宽\s*(?:为|是|=|：|:)?\s*([0-9.]+)", "arm_w"),
    (r"arm_w\s*=\s*([0-9.]+)", "arm_w"),
]


def rule_parse(text):
    """正则兜底：只提明确写出的数值。"""
    out = {}
    for pat, key in UNIT_PATTERNS:
        m = re.search(pat, text)
        if m:
            try:
                out[key] = float(m.group(1))
            except ValueError:
                pass
    # 模糊词 → 单边限制
    if re.search(r"(不要|别)太?(厚|重)|尽量(薄|轻)", text):
        out["arm_t"] = {"max": 13.0}          # 模糊词映射为确定上限
    if re.search(r"(更|要)稳|刚度|强度", text):
        out.setdefault("arm_t", {"min": 15.0})
    return out


def rule_intent(text):
    for kw, it in (("竞速", "竞速"), ("速度", "竞速"), ("高速", "竞速"),
                   ("拦截", "竞速"), ("载重", "载重"), ("载荷", "载重"),
                   ("续航", "长航时"), ("长航时", "长航时"), ("航时", "长航时")):
        if kw in text:
            return it
    return "通用"


# ---------------------------------------------------------------- LLM 解析
def llm_parse(text, model="deepseek-r1:7b"):
    from llm_client import call_ollama, extract_json
    varhelp = "\n".join(f"  {k}: {v}" for k, v in VARS.items())
    prompt = PROMPT.format(varhelp=varhelp, text=text)
    raw, sec, ev = call_ollama(prompt, model=model, temperature=0.1)
    obj = extract_json(raw)
    return obj, raw, sec


def normalize(obj, text):
    """清洗 LLM 输出：只保留合法字段与合法值类型。"""
    out = {"extracted": {}, "intent": "通用", "constraints": [], "notes": ""}
    if not isinstance(obj, dict):
        return out
    ex = obj.get("extracted") or {}
    for k, v in ex.items():
        if k not in VARS:
            continue
        if isinstance(v, (int, float)):
            out["extracted"][k] = float(v)
        elif isinstance(v, list) and len(v) == 2 and all(
                isinstance(x, (int, float)) for x in v):
            out["extracted"][k] = [float(v[0]), float(v[1])]
        elif isinstance(v, dict) and ("max" in v or "min" in v):
            d = {kk: float(vv) for kk, vv in v.items()
                 if kk in ("max", "min") and isinstance(vv, (int, float))}
            if d:
                out["extracted"][k] = d
    it = str(obj.get("intent", "")).strip()
    out["intent"] = it if it in INTENTS else rule_intent(text)
    cons = obj.get("constraints")
    out["constraints"] = [str(c)[:60] for c in cons] if isinstance(cons, list) else []
    out["notes"] = str(obj.get("notes", ""))[:200]
    return out


def parse(text, model="deepseek-r1:7b", use_llm=True):
    log = {"text": text}
    result = {"extracted": {}, "intent": rule_intent(text),
              "constraints": [], "notes": ""}
    if use_llm:
        try:
            obj, raw, sec = llm_parse(text, model=model)
            log.update(llm_seconds=sec, llm_raw=raw[:1500])
            result = normalize(obj, text)
        except Exception as e:
            log["llm_error"] = str(e)[:200]
    # 规则兜底：
    #   明确数值 → 只补 LLM 没提到的（setdefault）
    #   模糊词映射 → 覆盖 LLM（7B 对「不要太厚」这类描述不稳定，
    #              实测同一句两次分别给出 max=15 和 max=27，不可信）
    for k, v in rule_parse(text).items():
        if isinstance(v, dict):
            result["extracted"][k] = v
        else:
            result["extracted"].setdefault(k, v)
    log["result"] = result
    return result, log


# ---------------------------------------------------------------- 转 spec 输入串
def to_input_string(parsed):
    """把解析结果转成 spec_builder --input 的格式。

    单边限制（"不要太厚"→{max:15}）要用知识库推荐区间的另一端补全，
    否则会出现 arm_t=0-15 这种物理上非法的区间。
    """
    try:
        from spec_builder import VARS as SV
    except Exception:
        SV = {}
    parts = []
    for k, v in parsed["extracted"].items():
        rec = (SV.get(k, {}) or {}).get("rec") or [None, None]
        if isinstance(v, (int, float)):
            parts.append(f"{k}={v:g}")
        elif isinstance(v, list):
            parts.append(f"{k}={v[0]:g}-{v[1]:g}")
        elif isinstance(v, dict):
            if "max" in v:
                lo = rec[0] if rec[0] is not None else v["max"] * 0.5
                lo = min(lo, v["max"])
                parts.append(f"{k}={lo:g}-{v['max']:g}")
            elif "min" in v:
                hi = rec[1] if rec[1] is not None else v["min"] * 2
                hi = max(hi, v["min"])
                parts.append(f"{k}={v['min']:g}-{hi:g}")
    return ",".join(parts)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--model", default="deepseek-r1:7b")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    parsed, log = parse(args.text, model=args.model, use_llm=not args.no_llm)
    print("=== 解析结果 ===")
    print(json.dumps(parsed, ensure_ascii=False, indent=2))
    print(f"\n=== 转成 spec_builder 输入 ===")
    print(to_input_string(parsed) or "（未提取到任何参数）")
    if log.get("llm_seconds"):
        print(f"\n（LLM 用时 {log['llm_seconds']} s）")
    if log.get("llm_error"):
        print(f"\n[LLM 失败，已用规则兜底] {log['llm_error']}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
