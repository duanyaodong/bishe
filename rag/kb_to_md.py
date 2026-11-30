# -*- coding: utf-8 -*-
"""
kb_to_md.py —— 把三个 YAML 知识库渲染成一份 Markdown（只读镜像）
================================================================================
方向：YAML(单一真源) ──→ Markdown(派生视图)
      绝不反向。Markdown 里出现的任何数字都是 YAML 的副本，
      所以本文件头部必须写明「自动生成，请勿手改」。

用途：
  ① 人看：GitHub/VSCode/Typora 直接预览，比 YAML 好读
  ② LLM 看：Markdown 是模型最熟悉的格式，标题层级自带结构感
  ③ 论文附录：直接粘进第 6 章或附录，不用手抄

用法：
  .venv\\Scripts\\python.exe rag\\kb_to_md.py
  .venv\\Scripts\\python.exe rag\\kb_to_md.py --out docs\\knowledge_base.md
  .venv\\Scripts\\python.exe rag\\kb_to_md.py --compact      # 只出总表，不出逐条详解
"""

import argparse
import datetime as _dt
import os

import yaml

RAG = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(RAG)

KB1 = "kb1_bounds.yaml"
KB2 = "kb2_constraints.yaml"
KB3 = "kb3_diagnosis.yaml"

CONSUMER = {
    KB1: ("变量上下限生成（环节①）",
          "spec_builder.kb_hints() 取 name/range/note 进 prompt；"
          "VARS.hard/rec 是实际校验源"),
    KB2: ("采样预审（环节②）",
          "spec_builder.apply_kb2() 全量 eval(expr)"),
    KB3: ("Pareto 解读与反思（环节③）",
          "目前无代码消费（仅 validate_kb.py 查结构）—— 属待接线项"),
}


# ---------------------------------------------------------------- 工具
def load(name):
    with open(os.path.join(RAG, name), encoding="utf-8") as f:
        return yaml.safe_load(f)


def esc(v):
    """表格单元格转义：竖线与换行。"""
    if v is None:
        return "—"
    return str(v).replace("|", "\\|").replace("\n", " ").strip()


def fold(text, width=0):
    """把 YAML 的 folded 文本折成一整段（Markdown 里靠容器自动换行）。"""
    if not text:
        return "—"
    return " ".join(str(text).split())


def rng(v):
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return f"[{v[0]:g}, {v[1]:g}]"
    return esc(v)


# ---------------------------------------------------------------- 三段渲染
def render_kb1(doc, compact):
    out = []
    meta = doc.get("meta", {})
    vs = doc.get("variables", [])
    out.append("\n## 1　变量上下限知识库（kb1_bounds.yaml）\n")
    out.append(f"> {fold(meta.get('note'))}\n")
    out.append(f"> 建模单位：{esc(meta.get('modeling_units'))}　"
               f"版本：{esc(meta.get('version'))}　条目：{len(vs)}\n")

    out.append("\n### 1.1　总表\n")
    out.append("| ID | 变量 | 名称 | 类型 | 推荐区间 | 推荐值 | 置信度 |")
    out.append("|---|---|---|---|---|---|---|")
    for it in vs:
        out.append(f"| `{it.get('id')}` | `{esc(it.get('var'))}` | {esc(it.get('name'))} "
                   f"| {esc(it.get('kind'))} | {rng(it.get('range'))} "
                   f"| {esc(it.get('recommend'))} | {esc(it.get('confidence'))} |")

    if compact:
        return "\n".join(out)

    out.append("\n### 1.2　逐条详解\n")
    for it in vs:
        out.append(f"\n#### {it.get('id')}　{fold(it.get('name'))}\n")
        out.append("| 字段 | 内容 |")
        out.append("|---|---|")
        out.append(f"| 变量 | `{esc(it.get('var'))}` |")
        out.append(f"| 类型 | {esc(it.get('kind'))} |")
        if it.get("range") is not None:
            out.append(f"| 推荐区间 | {rng(it.get('range'))} |")
        if it.get("recommend") is not None:
            out.append(f"| 推荐值 | {esc(it.get('recommend'))} |")
        if it.get("expr"):
            out.append(f"| 判别式 | `{esc(it.get('expr'))}` |")
        if it.get("params"):
            ps = "　".join(f"`{k}={v}`" for k, v in it["params"].items())
            out.append(f"| 参数 | {ps} |")
        out.append(f"| 置信度 | {esc(it.get('confidence'))} |")
        out.append(f"| 适用条件 | {fold(it.get('applicable'))} |")
        out.append(f"\n**说明**　{fold(it.get('note'))}\n")
        out.append(f"**依据**　{fold(it.get('source'))}\n")
    return "\n".join(out)


def render_kb2(doc, compact):
    out = []
    meta = doc.get("meta", {})
    cs = doc.get("constraints", [])
    out.append("\n## 2　采样预审约束知识库（kb2_constraints.yaml）\n")
    out.append(f"> 设计变量：{esc(meta.get('design_vars'))}　"
               f"固定输入：{esc(meta.get('fixed_inputs'))}　条目：{len(cs)}\n")
    out.append("\n> **两段式调用**：① 程序逐条 `eval(expr)` 标记违规；"
               "② 只把「临界违规」（超出量在 `tolerance` 内）交 LLM 结合 "
               "`applicable` / `note` 裁决。\n")

    out.append("\n### 2.1　总表\n")
    out.append("| ID | 类别 | 名称 | 判别式（违规即 False） | 容差 | 动作 |")
    out.append("|---|---|---|---|---|---|")
    for it in cs:
        out.append(f"| `{it.get('id')}` | {esc(it.get('category'))} "
                   f"| {esc(it.get('name'))} | `{esc(it.get('expr'))}` "
                   f"| {esc(it.get('tolerance'))} | **{esc(it.get('action'))}** |")

    if compact:
        return "\n".join(out)

    out.append("\n### 2.2　逐条详解\n")
    for it in cs:
        out.append(f"\n#### {it.get('id')}　{fold(it.get('name'))}\n")
        out.append("| 字段 | 内容 |")
        out.append("|---|---|")
        out.append(f"| 类别 | {esc(it.get('category'))} |")
        out.append(f"| 判别式 | `{esc(it.get('expr'))}` |")
        if it.get("params"):
            ps = "　".join(f"`{k}={v}`" for k, v in it["params"].items())
            out.append(f"| 参数 | {ps} |")
        out.append(f"| 容差 | {esc(it.get('tolerance'))} |")
        out.append(f"| 动作 | **{esc(it.get('action'))}** |")
        out.append(f"| 置信度 | {esc(it.get('confidence'))} |")
        out.append(f"| 适用条件 | {fold(it.get('applicable'))} |")
        out.append(f"\n**说明**　{fold(it.get('note'))}\n")
        out.append(f"**依据**　{fold(it.get('source'))}\n")
    return "\n".join(out)


def _render_group(out, title, key, items, cols):
    """render kb3 的四个子库（同一套字段渲染）。"""
    if not items:
        return
    out.append(f"\n### {title}\n")
    head = "| ID | " + " | ".join(c[1] for c in cols) + " |"
    sep = "|---|" + "|".join("---" for _ in cols) + "|"
    out.append(head)
    out.append(sep)
    for it in items:
        row = f"| `{it.get('id')}` | " + " | ".join(
            esc(it.get(c[0])) for c in cols) + " |"
        out.append(row)
    out.append("")
    for it in items:
        out.append(f"\n#### {it.get('id')}　{fold(it.get('name') or it.get('symptom'))}\n")
        for k, v in it.items():
            if k in ("id", "name", "symptom"):
                continue
            if isinstance(v, list):
                v = "　".join(f"`{x}`" for x in v)
            out.append(f"- **{k}**：{fold(v)}")
        out.append("")


def render_kb3(doc, compact):
    out = []
    meta = doc.get("meta", {})
    ev = meta.get("evidence", {})
    ms = doc.get("mechanisms", [])
    cr = doc.get("criteria", [])
    pa = doc.get("pathologies", [])
    fm = doc.get("failure_modes", [])
    total = len(ms) + len(cr) + len(pa) + len(fm)
    out.append("\n## 3　Pareto 解读知识库（kb3_diagnosis.yaml）\n")
    out.append(f"> 证据基：{fold(ev.get('dataset'))}　条目：{total}"
               f"（机理 {len(ms)} / 判据 {len(cr)} / 病理 {len(pa)} / 失败模式 {len(fm)}）\n")

    # 注意：_render_group 会把条目里所有非 id/name 的字段逐条列出，
    # 因此不要在这里再单独追打 evidence / implication，否则同一内容出现两遍。
    _render_group(out, "3.1　机理（mechanisms）", "mechanisms", ms,
                  [("relation", "关系"), ("behavior", "行为"), ("confidence", "置信度")])

    _render_group(out, "3.2　判据（criteria）", "criteria", cr,
                  [("rule", "规则"), ("use", "用途")])

    out.append("\n### 3.3　病理（pathologies）\n")
    out.append("| ID | 现象 | 检测式 | 处置 |")
    out.append("|---|---|---|---|")
    for it in pa:
        out.append(f"| `{it.get('id')}` | {esc(it.get('symptom'))} "
                   f"| {esc(it.get('detect'))} | {esc(it.get('action'))} |")
    if not compact:
        for it in pa:
            out.append(f"\n#### {it.get('id')}　{fold(it.get('symptom'))}\n")
            for k in ("detect", "cause", "action", "evidence", "note"):
                if it.get(k):
                    out.append(f"- **{k}**：{fold(it.get(k))}")
            out.append("")

    _render_group(out, "3.4　失败模式（failure_modes）", "failure_modes", fm,
                  [("sign", "征兆"), ("caution", "注意")])
    return "\n".join(out)


# ---------------------------------------------------------------- 主
def build(out_path, compact=False):
    d1, d2, d3 = load(KB1), load(KB2), load(KB3)
    n1 = len(d1.get("variables", []))
    n2 = len(d2.get("constraints", []))
    n3 = sum(len(d3.get(k, [])) for k in
             ("mechanisms", "criteria", "pathologies", "failure_modes"))
    now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")

    L = []
    L.append("# 穿越机设计知识库（自动生成，请勿手改）\n")
    L.append("> **本文件由 `rag/kb_to_md.py` 从三个 YAML 自动渲染，是只读镜像。**\n"
             ">\n"
             "> 要改内容，请改原文件后重跑脚本；直接编辑本文件会在下次生成时被覆盖。\n"
             ">\n"
             f"> 生成时间：{now}　"
             f"条目合计：**{n1 + n2 + n3}**（{n1} + {n2} + {n3}）\n")

    L.append("\n## 0　总览\n")
    L.append("| 库 | 环节 | 条目 | 程序消费方 |")
    L.append("|---|---|---|---|")
    L.append(f"| [`{KB1}`](../rag/{KB1}) | {CONSUMER[KB1][0]} | {n1} | {CONSUMER[KB1][1]} |")
    L.append(f"| [`{KB2}`](../rag/{KB2}) | {CONSUMER[KB2][0]} | {n2} | {CONSUMER[KB2][1]} |")
    L.append(f"| [`{KB3}`](../rag/{KB3}) | {CONSUMER[KB3][0]} | {n3} | {CONSUMER[KB3][1]} |")

    L.append(render_kb1(d1, compact))
    L.append(render_kb2(d2, compact))
    L.append(render_kb3(d3, compact))
    L.append("\n---\n\n*END OF FILE — 由 kb_to_md.py 生成*\n")

    text = "\n".join(L)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    return text, (n1, n2, n3)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "knowledge_base.md"))
    ap.add_argument("--compact", action="store_true", help="只出总表")
    args = ap.parse_args(argv)

    text, (n1, n2, n3) = build(args.out, compact=args.compact)
    lines = text.count("\n") + 1
    print(f"[OK] entries kb1={n1} kb2={n2} kb3={n3} total={n1+n2+n3}")
    print(f"[OK] lines={lines}  chars={len(text)}  est_tokens={len(text)//3}")
    print(f"[OUT] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
