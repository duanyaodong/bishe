# -*- coding: utf-8 -*-
"""
system_prompt.py —— 把 rule.md 固定作为 system 消息前置到每次 Ollama 请求
================================================================================
做三件事：
  ① 定位并加载 rule.md（按 mtime 缓存，改文件不用重启进程）
  ② 组装 messages：[{"role":"system","content":rule}, {"role":"user","content":prompt}]
  ③ 暴露统计信息（行数/字符/估算 token），便于检查上下文预算

为什么单独一层：
  rule.md 是**内容**，不该写进代码字符串里。老师/自己改规则只改 Markdown，
  加载、缓存、缺失告警这些机制固定在代码里，两边职责不混。

路径优先级
  1) 环境变量 SAMPLING_RULE_PATH 指定的文件
  2) 本文件同目录的 rule.md
  3) 都没有 → 返回空串（不注入 system），并在 stderr 告警一次

用法（自检）
  python rag/system_prompt.py --show     # 打印将注入的 system 全文
  python rag/system_prompt.py --stats    # 只打印统计
  python rag/system_prompt.py --path     # 打印实际使用的文件路径
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional

RULE_ENV = "SAMPLING_RULE_PATH"
_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RULE = os.path.join(_HERE, "rule.md")

# mtime 缓存：{path: (mtime, text)}
_CACHE: Dict[str, tuple] = {}
_WARNED = False


def rule_path() -> str:
    """返回实际使用的 rule 文件路径（不保证存在）。"""
    return os.environ.get(RULE_ENV) or DEFAULT_RULE


def load_rule(refresh: bool = False) -> str:
    """读取规则文本；按 mtime 缓存，文件被改过会自动重新加载。

    文件不存在时返回空串（调用方据此决定不注入 system），只在首次告警一次。
    """
    global _WARNED
    path = rule_path()
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        if not _WARNED:
            print(f"[system_prompt] 未找到规则文件：{path}\n"
                  f"               本次不注入 system 消息（可用环境变量 "
                  f"{RULE_ENV} 指定路径）", file=sys.stderr)
            _WARNED = True
        return ""

    hit = _CACHE.get(path)
    if hit and not refresh and hit[0] == mtime:
        return hit[1]
    try:
        with open(path, encoding="utf-8-sig") as f:
            text = f.read().strip()
    except OSError as e:
        if not _WARNED:
            print(f"[system_prompt] 读取规则失败：{e}", file=sys.stderr)
            _WARNED = True
        return ""
    _CACHE[path] = (mtime, text)
    return text


def rule_stats(refresh: bool = False) -> Dict:
    """规则文件的规模信息。token 用 len/2 粗估（中英混排的经验系数）。"""
    text = load_rule(refresh=refresh)
    return {
        "path": rule_path(),
        "exists": bool(text),
        "lines": text.count("\n") + 1 if text else 0,
        "chars": len(text),
        "est_tokens": len(text) // 2 if text else 0,
        "chars_cjk": sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff"),
    }


def build_messages(user_prompt: str, system: Optional[str] = None,
                   use_rule: bool = True) -> List[Dict[str, str]]:
    """组装 messages 数组：system 永远在最前面。

    system 显式给了就用它；否则 use_rule=True 时用 rule.md；都没有就只发 user。
    """
    msgs: List[Dict[str, str]] = []
    sys_text = system if system is not None else (load_rule() if use_rule else "")
    if sys_text:
        msgs.append({"role": "system", "content": sys_text})
    msgs.append({"role": "user", "content": user_prompt})
    return msgs


def describe_messages(msgs: List[Dict[str, str]]) -> str:
    """一行摘要，便于日志：system 1200 字符 / user 800 字符。"""
    parts = []
    for m in msgs:
        role = m.get("role", "?")
        n = len(m.get("content") or "")
        parts.append(f"{role} {n} 字符")
    return " / ".join(parts)


# ---------------------------------------------------------------- CLI
def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="rule.md 加载与自检")
    ap.add_argument("--show", action="store_true", help="打印将注入的 system 全文")
    ap.add_argument("--stats", action="store_true", help="打印规模统计")
    ap.add_argument("--path", action="store_true", help="打印实际使用的路径")
    ap.add_argument("--demo", action="store_true",
                    help="演示 build_messages 的结构（不调模型）")
    args = ap.parse_args(argv)

    if args.path:
        print(rule_path())
        return 0
    if args.stats:
        s = rule_stats()
        print(f"路径     : {s['path']}")
        print(f"是否存在 : {s['exists']}")
        print(f"行数     : {s['lines']}")
        print(f"字符     : {s['chars']}（其中汉字 {s['chars_cjk']}）")
        print(f"估算token: {s['est_tokens']}")
        return 0
    if args.show:
        print(load_rule() or "（空：文件不存在）")
        return 0
    if args.demo:
        msgs = build_messages("请输出本轮 zone 规格 JSON。")
        print("messages 结构：")
        for i, m in enumerate(msgs):
            head = (m["content"][:60].replace("\n", "⏎"))
            print(f"  [{i}] role={m['role']:7s} {len(m['content']):5d} 字符  开头：{head}…")
        print(f"摘要：{describe_messages(msgs)}")
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
