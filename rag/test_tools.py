# -*- coding: utf-8 -*-
"""
test_tools.py —— 检测一个 ollama 模型是否真的支持工具调用（function calling）
================================================================================
背景：
  本项目原先用 deepseek-r1:7b，实测**把 tools 参数传过去会被完全忽略**
  （返回 tool_calls = null，模型改用自然语言回复）。因此需要换一个
  真正支持 tools 的模型，并能自动验证，而不是靠官方页面标注。

四项检测：
  ① 单轮工具调用      给出 get_weather，问北京天气 → 应返回 tool_calls
  ② 工具结果回填      把工具返回值喂回去 → 应给出自然语言结论
  ③ 多工具选择        给两个工具，要求"先算 12+30 再查北京天气" → 看是否选对
  ④ JSON 结构化输出   本项目 spec_builder 依赖 format="json"，单测这一路

用法：
  .venv\\Scripts\\python.exe rag\\test_tools.py --model qwen2.5:7b
  .venv\\Scripts\\python.exe rag\\test_tools.py --model qwen2.5:7b --compare deepseek-r1:7b
"""

import argparse
import json
import sys
import time

import requests

OLLAMA = "http://127.0.0.1:11434"

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "查询指定城市的当前天气",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名，例如 北京"},
                "unit": {"type": "string", "enum": ["c", "f"], "description": "温度单位"},
            },
            "required": ["city"],
        },
    }},
    {"type": "function", "function": {
        "name": "add_numbers",
        "description": "计算两个数字的和",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {"type": "number", "description": "第一个加数"},
                "b": {"type": "number", "description": "第二个加数"},
            },
            "required": ["a", "b"],
        },
    }},
]


def chat(model, messages, tools=None, fmt=None, num_ctx=4096, timeout=300):
    body = {"model": model, "messages": messages, "stream": False,
            "options": {"temperature": 0.0, "num_ctx": num_ctx}}
    if tools:
        body["tools"] = tools
    if fmt:
        body["format"] = fmt
    t0 = time.time()
    r = requests.post(f"{OLLAMA}/api/chat", json=body, timeout=timeout)
    r.raise_for_status()
    d = r.json()
    return d.get("message", {}), round(time.time() - t0, 1)


def show_calls(calls):
    if not calls:
        return "（无）"
    out = []
    for c in calls:
        fn = c.get("function", {})
        out.append(f"{fn.get('name')}({json.dumps(fn.get('arguments'), ensure_ascii=False)})")
    return "；".join(out)


# ---------------------------------------------------------------- 四项检测
def t1_single(model):
    msg, sec = chat(model, [
        {"role": "user", "content": "帮我查一下北京现在的天气，默认摄氏度。"}
    ], tools=TOOLS)
    calls = msg.get("tool_calls")
    ok = bool(calls) and calls[0]["function"]["name"] == "get_weather"
    return {"name": "① 单轮工具调用", "ok": ok, "sec": sec,
            "detail": show_calls(calls) or str(msg.get("content"))[:120]}


def t2_roundtrip(model):
    user = "帮我查一下北京现在的天气。"
    msg1, sec1 = chat(model, [{"role": "user", "content": user}], tools=TOOLS)
    calls = msg1.get("tool_calls")
    if not calls:
        return {"name": "② 工具结果回填", "ok": False, "sec": sec1,
                "detail": "第一步就没调工具，无法回填"}
    msgs = [{"role": "user", "content": user}, msg1,
            {"role": "tool", "content": json.dumps({"city": "北京", "temp_c": 18,
                                                   "condition": "多云"}), "tool_name": "get_weather"}]
    msg2, sec2 = chat(model, msgs, tools=TOOLS)
    content = str(msg2.get("content") or "")
    ok = ("18" in content) or ("多云" in content)
    return {"name": "② 工具结果回填", "ok": ok, "sec": round(sec1 + sec2, 1),
            "detail": content[:160] or "（空回复）"}


def t3_multitool(model):
    msg, sec = chat(model, [
        {"role": "user", "content": "先算 12 加 30 等于多少，然后再查北京天气。两步都要用工具。"}
    ], tools=TOOLS)
    calls = msg.get("tool_calls") or []
    names = [c["function"]["name"] for c in calls]
    ok = ("add_numbers" in names) and ("get_weather" in names)
    return {"name": "③ 多工具选择", "ok": ok, "sec": sec,
            "detail": show_calls(calls) or str(msg.get("content"))[:120]}


def t4_json(model):
    prompt = ('为穿越机设计参数生成取值范围。只输出 JSON，不要解释。格式：\n'
              '{"a_ratio": {"range": [0.15, 0.30], "recommend": 0.225, "reason": "一句话"},'
              ' "arm_t": {"range": [10, 20], "recommend": 15, "reason": "一句话"}}')
    msg, sec = chat(model, [{"role": "user", "content": prompt}], fmt="json")
    raw = str(msg.get("content") or "")
    try:
        obj = json.loads(raw)
        ok = isinstance(obj, dict) and len(obj) >= 2
        detail = f"解析成功，键={list(obj)}"
    except Exception as e:
        ok = False
        detail = f"JSON 解析失败({e})，原文前 120 字：{raw[:120]}"
    return {"name": "④ JSON 结构化输出", "ok": ok, "sec": sec, "detail": detail}


def probe(model, timeout=300):
    print(f"\n{'='*72}\n检测模型：{model}\n{'='*72}", flush=True)
    results = []
    for fn in (t1_single, t2_roundtrip, t3_multitool, t4_json):
        try:
            results.append(fn(model))
        except Exception as e:
            results.append({"name": fn.__name__, "ok": False, "sec": 0,
                            "detail": f"异常：{type(e).__name__}: {e}"})
        r = results[-1]
        print(f"  [{'PASS' if r['ok'] else 'FAIL'}] {r['name']:16s} "
              f"{r['sec']:6.1f}s  {r['detail'][:110]}", flush=True)
    passed = sum(1 for r in results if r["ok"])
    verdict = "支持工具调用" if results[0]["ok"] else "不支持工具调用"
    print(f"\n  合计 {passed}/4 通过 → {verdict}")
    return {"model": model, "passed": passed, "results": results, "verdict": verdict}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--compare", default="", help="额外对比的模型名，逗号分隔")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    models = [args.model] + [m.strip() for m in args.compare.split(",") if m.strip()]
    summary = [probe(m) for m in models]

    print(f"\n{'='*72}\n汇总\n{'='*72}")
    for s in summary:
        print(f"  {s['model']:22s} {s['passed']}/4   {s['verdict']}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"\n[写出] {args.out}")
    return 0 if all(s["passed"] >= 3 for s in summary) else 1


if __name__ == "__main__":
    sys.exit(main())
