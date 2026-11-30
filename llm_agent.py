# -*- coding: utf-8 -*-
"""
llm_agent.py —— 本地 Ollama（DeepSeek-R1）驱动的参数化建模助手
================================================================================
你在对话框里用中文说需求，它让本地 R1 把话解析成参数，然后**直接调用建模脚本**：

    python llm_agent.py "机身长500，直径100，轴距230，出个模型"
    python llm_agent.py "用 80 个样本批量建模，机身 500，直径 100，轴距 230"
    python llm_agent.py                     # 交互模式，连续输入

支持的 action（由模型从你的话里判断）：
    build        单个模型   → 导出 STEP/STL 到桌面
    sample       只做采样   → samples.csv（不建模）
    build_batch  采样+批量建模 → 每例一个目录 + manifest.json

为什么不让 Ollama 直接 "function calling"：deepseek-r1 系列没有为工具调用训练，
但它的**结构化输出**很稳，所以用「一问一答的 JSON 解析 + 本地执行」两步走最可靠。
（如果以后换成 qwen2.5/qwen3 这类支持 tools 的模型，可以改成真正的 function calling。）

依赖：只用标准库 urllib，不需要 pip 装 ollama。
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

import aircraft
import doe
import make_model

OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
MODEL = os.environ.get("OLLAMA_MODEL", "deepseek-r1:7b")

SYSTEM_PROMPT = """你是一个参数解析器，把用户的中文建模需求转成 JSON，只输出 JSON，不要解释。

输出格式：
{"action": "build" | "sample" | "build_batch",
 "L": 机身最大长度(mm) 或 null,
 "d": 机身最大直径(mm) 或 null,
 "wheelbase": 轴距(mm) 或 null,
 "n_samples": 样本数量 或 null}

判断规则（严格按字面）：
- "生成/建一个模型"（单数）→ build
- 只出现"采样/样本/LHS/拉丁超立方"，**没有**"建模/模型/生成模型" → sample
- 出现"批量建模/批量生成 N 个模型/N 个模型" → build_batch
- 三个尺寸必须从用户话里取，取不到就给 null，不要编造数字
- 单位默认 mm；"5寸桨"不用管，桨直径不用你输出
"""


# ---------------------------------------------------------------- Ollama
def chat(prompt: str, system: str = SYSTEM_PROMPT, timeout: int = 300) -> str:
    """调 Ollama /api/chat，强制 JSON 输出，返回文本。"""
    payload = {
        "model": MODEL,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA}/api/chat", data=data,
        headers={"Content-Type": "application/json; charset=utf-8"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    return (out.get("message") or {}).get("content", "").strip()


def _normalize_plan(text: str, plan: dict) -> dict:
    """把 R1 吐出来的 JSON 规整成 {action, L, d, wheelbase, n_samples}。

    小模型偶尔会缺字段、或者把数量塞进别的键里，这里用关键字兜底，保证不会误解意图。
    """
    t = (text or "").lower()
    raw_text = text or ""

    # 1) 数量：先从原话里抠 "N 个模型 / N 个样本"，其次用模型给的
    n = None
    m = re.search(r"(\d+)\s*个?\s*(模型|样本|case)", raw_text)
    if m:
        n = int(m.group(1))
    if n is None:
        n = plan.get("n_samples")
    if n is None:
        for v in plan.values():
            if isinstance(v, str) and re.search(r"\d+", v):
                n = int(re.search(r"\d+", v).group())
                break
    try:
        n = int(n) if n is not None else None
    except (TypeError, ValueError):
        n = None

    # 2) 动作：先信模型，再不合法就按关键字判
    action = str(plan.get("action") or "").strip().lower()
    wants_samples = ("样本" in raw_text) or ("采样" in raw_text) or ("lhs" in t) \
        or ("拉丁" in raw_text)
    wants_models = ("建模" in raw_text) or ("模型" in raw_text)
    batch_word = ("批量" in raw_text) or ("多个" in raw_text) or ("个模型" in raw_text)

    if action not in ("build", "sample", "build_batch"):
        if wants_samples and not wants_models:
            action = "sample"
        elif batch_word:
            action = "build_batch"
        else:
            action = "build"
    if action == "build_batch" and wants_samples and not wants_models:
        action = "sample"
    if action == "build" and wants_samples and not wants_models:
        action = "sample"
    if action == "sample" and wants_models and batch_word:
        action = "build_batch"
    if action in ("sample", "build_batch") and not n:
        n = 80

    plan["action"] = action
    plan["n_samples"] = n if action != "build" else None
    return plan


def plan_from_text(text: str) -> dict:
    """让模型把自然语言解析成参数；解析失败重试一次。"""
    for attempt in range(2):
        raw = chat(text if attempt == 0 else
                   f"{text}\n\n（只输出 JSON，字段缺失填 null）")
        try:
            plan = json.loads(raw)
            if isinstance(plan, dict):
                plan = _normalize_plan(text, plan)
                return plan
        except json.JSONDecodeError:
            # 兜底：从文本里抠出第一个 {...}
            i, j = raw.find("{"), raw.rfind("}")
            if 0 <= i < j:
                try:
                    return json.loads(raw[i:j + 1])
                except json.JSONDecodeError:
                    pass
    raise ValueError(f"模型没能给出合法 JSON：{raw[:200]}")


# ---------------------------------------------------------------- 执行
def _require(plan: dict, *keys):
    miss = [k for k in keys if plan.get(k) is None]
    if miss:
        raise ValueError(f"还缺少：{', '.join(miss)}（请把机身长、直径、轴距都说清楚）")


def execute(plan: dict) -> dict:
    action = (plan.get("action") or "build").strip().lower()
    L, d, W = plan.get("L"), plan.get("d"), plan.get("wheelbase")
    n = plan.get("n_samples")

    if action == "build":
        _require(plan, "L", "d", "wheelbase")
        return {"action": action,
                "result": make_model.generate(L=float(L), d=float(d), wheelbase=float(W))}

    if action == "sample":
        n = int(n or 80)
        X, quality = doe.olhs(n, seed=None)
        rows = doe.to_physical(X, float(L or 500), float(d or 100))
        path = os.path.join("out", f"samples_{n}.csv")
        doe.write_csv(rows, path, {"n": n, "L": L, "d": d, "wheelbase": W,
                                   "quality": quality})
        return {"action": action, "result": {"ok": True, "csv": path,
                                             "n": n, "quality": quality}}

    if action == "build_batch":
        _require(plan, "L", "d", "wheelbase")
        n = int(n or 80)
        X, quality = doe.olhs(n, seed=None)
        samples = [{name: lo + (hi - lo) * v
                    for (name, lo, hi), v in zip(doe.BOUNDS, row)} for row in X]
        base = os.path.join(make_model.DESKTOP, "穿越机模型", f"batch{n}")
        base, note = make_model._ensure_dir(base)   # 桌面不可写时自动降级
        if note:
            print(f"  [提示] 桌面不可写，改存 {base}")
        ok, fail = 0, 0
        manifest = []
        t0 = time.time()
        for i, s in enumerate(samples):
            try:
                # 8 维边界下 L / D / wheelbase 本身就是设计变量，优先用样本自带值；
                # 若样本里没有（旧 5 维），再退回计划里的定值。
                Ls = float(s.pop("L", L or 500))
                ds = float(s.pop("D", d or 100))
                Ws = float(s.pop("wheelbase", W or 230))
                params = aircraft.make_params(Ls, ds, Ws, **s)
                assy = aircraft.build_assembly(params)
                info = aircraft.summary(params, assy=assy)
                info["files"] = aircraft.export_assembly(
                    assy, os.path.join(base, f"case_{i:04d}", f"case_{i:04d}"))
                info["ok"] = True
                ok += 1
            except Exception as exc:
                info = {"ok": False, "case": f"{i:04d}", "error": str(exc)}
                fail += 1
            manifest.append(info)
            print(f"  [{i + 1}/{n}] " + (f"ok {info['mass_g']:.0f} g" if info["ok"]
                                         else f"失败 {info['error'][:40]}"))
        os.makedirs(base, exist_ok=True)
        try:
            doe.write_csv(doe.to_physical(X, float(L), float(d)),
                          os.path.join(base, "samples.csv"),
                          {"n": n, "L": L, "d": d, "wheelbase": W, "quality": quality})
        except OSError as exc:                       # 目录不可写也不影响已生成的模型
            print(f"  [警告] samples.csv 写入失败：{exc}")
        with open(os.path.join(base, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump({"input": {"L": L, "d": d, "wheelbase": W},
                       "quality": quality, "n_ok": ok, "n_fail": fail,
                       "elapsed_s": round(time.time() - t0, 1), "cases": manifest},
                      fh, ensure_ascii=False, indent=2)
        return {"action": action,
                "result": {"ok": fail == 0, "dir": base, "n_ok": ok, "n_fail": fail,
                           "quality": quality,
                           "elapsed_s": round(time.time() - t0, 1)}}

    raise ValueError(f"不认识的动作：{action}")


def run_once(text: str, verbose: bool = True) -> int:
    if verbose:
        print(f"[你] {text}")
    t0 = time.time()
    try:
        plan = plan_from_text(text)
    except Exception as exc:
        print(f"[解析失败] {exc}")
        return 1
    if verbose:
        print(f"[模型解析] {json.dumps(plan, ensure_ascii=False)}  "
              f"({time.time() - t0:.1f}s)")

    try:
        out = execute(plan)
    except ValueError as exc:
        print(f"[参数不合法] {exc}")
        return 1
    except Exception as exc:
        print(f"[执行失败] {exc}")
        return 1

    res = out["result"]
    print("=" * 62)
    if out["action"] == "build":
        if res["ok"]:
            print("满足结构要求")
            print(f"质量 {res['mass_g']:.1f} g   包围盒 "
                  f"{' × '.join(str(v) for v in res['bbox_mm'])} mm")
            print("文件：" + "  ".join(res["files"]))
        else:
            print("失败：" + res["error"])
    elif out["action"] == "sample":
        print(f"采样完成：{res['n']} 个样本，Φp={res['quality']['phi_p']}，"
              f"max|ρ|={res['quality']['max_abs_corr']}")
        print("-> " + res["csv"])
    else:
        print(f"批量完成：成功 {res['n_ok']}，失败 {res['n_fail']}，"
              f"用时 {res['elapsed_s']} s")
        print("-> " + res["dir"])
    print("=" * 62)
    return 0 if res.get("ok") else 1


def main(argv=None) -> int:
    global MODEL, OLLAMA
    ap = argparse.ArgumentParser(description="本地 R1 驱动的参数化建模助手")
    ap.add_argument("text", nargs="*", help="一句话需求；不给则进入交互模式")
    ap.add_argument("--model", default=MODEL, help="Ollama 模型名")
    ap.add_argument("--host", default=OLLAMA, help="Ollama 地址")
    args = ap.parse_args(argv)

    MODEL, OLLAMA = args.model, args.host

    if args.text:
        return run_once(" ".join(args.text))

    print(f"交互模式（模型 {MODEL}）。直接说需求，输入 q 退出。")
    print('例：机身长500，直径100，轴距230，出个模型')
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if line.lower() in ("q", "quit", "exit"):
            break
        if line:
            run_once(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
