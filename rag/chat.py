# -*- coding: utf-8 -*-
"""
chat.py —— 对话式入口：在终端里跟本地大模型说话，自动路由到设计流程
================================================================================
为什么需要它：
  deepseek-r1:7b **不支持 function calling**（实测：给它 tools 参数，它完全不返回
  tool_calls，直接当普通聊天回答）。所以不能让模型「自己决定调用工具」。

  折中方案：由脚本做意图路由，LLM 只负责两步——
    ① 判断这句话是不是「设计需求」（语义分类，它擅长）
    ② 从需求里提取参数（nl_parse 已实现）

用法：
  .venv\\Scripts\\python.exe rag\\chat.py

  >>> 帮我设计一台竞速穿越机，机身长 500，机臂不要太厚
  [识别] 设计需求 → 启动流程
  ...
  >>> 帕累托前沿是什么
  [识别] 普通问答
  ...

  >>> /run 竞速型，机身 500      # 强制跑流程
  >>> /ask 什么是拥挤距离        # 强制问答
  >>> /quit
"""

import json
import os
import subprocess
import sys
import time

RAG = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(RAG)
sys.path.insert(0, RAG)

VENV = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
MODEL = "deepseek-r1:7b"

DESIGN_KW = ["设计", "做一台", "做一个", "建模", "画一个", "帮我做", "来一台",
             "需要一台", "想要一台", "穿越机", "机架", "机身", "轴距"]
ASK_KW = ["什么是", "为什么", "怎么", "如何", "解释", "区别", "原理", "分析一下"]

PROMPT_ROUTE = """判断下面这句话属于哪一类：

A = 用户想让我设计/建模一台穿越机（给出了尺寸、参数或性能要求）
B = 用户在问问题（概念、原理、方法）

只回答一个字母 A 或 B，不要解释。

句子：{text}
"""


def ask_model(prompt, temperature=0.1, timeout=180):
    import requests
    r = requests.post("http://127.0.0.1:11434/api/chat", json={
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": 8192},
    }, timeout=timeout)
    r.raise_for_status()
    return r.json().get("message", {}).get("content", "").strip()


def route(text):
    """返回 'design' 或 'ask'。规则优先，规则判不了再问 LLM。"""
    hits_d = sum(1 for k in DESIGN_KW if k in text)
    has_num = any(ch.isdigit() for ch in text)
    hits_a = sum(1 for k in ASK_KW if k in text)
    if hits_d >= 2 or (hits_d >= 1 and has_num):
        return "design", "关键词命中"
    if hits_a >= 1:
        return "ask", "疑问词命中"
    try:
        ans = ask_model(PROMPT_ROUTE.format(text=text))
        return ("design" if ans.upper().startswith("A") else "ask"), f"LLM 判定 {ans[:1]}"
    except Exception:
        return "ask", "兜底"


def run_pipeline(text, n=150, out=None):
    out = out or os.path.join(ROOT, "out", f"chat_{time.strftime('%m%d_%H%M%S')}")
    cmd = [VENV, os.path.join(RAG, "run_pipeline.py"),
           "--text", text, "--n", str(n), "--out", out]
    print(f"\n[启动流程] {os.path.basename(out)}  样本数 {n}\n" + "-" * 70, flush=True)
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    p = subprocess.Popen(cmd, cwd=ROOT, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        print("  " + line.rstrip(), flush=True)
    p.wait()
    print("-" * 70)
    print(f"[完成] 结果目录：{out}\n")


def main():
    print("=" * 70)
    print("本地穿越机设计助手（ollama " + MODEL + "）")
    print("直接说需求即可；/run 强制跑流程，/ask 强制问答，/quit 退出")
    print("=" * 70)
    while True:
        try:
            text = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见")
            return 0
        if not text:
            continue
        if text in ("/quit", "/exit", "quit", "exit"):
            return 0
        if text.startswith("/run "):
            run_pipeline(text[5:].strip())
            continue
        if text.startswith("/ask "):
            print("\n" + ask_model(text[5:].strip()))
            continue

        kind, why = route(text)
        print(f"[识别] {'设计需求' if kind == 'design' else '普通问答'}（{why}）")
        if kind == "design":
            # 先让用户确认样本数（默认 150，回车即用）
            try:
                n_in = input(f"     样本数（回车={150}）：").strip()
                n = int(n_in) if n_in.isdigit() else 150
            except (EOFError, KeyboardInterrupt):
                n = 150
            run_pipeline(text, n=n)
        else:
            print("\n" + ask_model(text))


if __name__ == "__main__":
    raise SystemExit(main())
