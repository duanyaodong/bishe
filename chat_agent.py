# -*- coding: utf-8 -*-
"""chat_agent.py —— 统一对话入口：采样 / 建模 / 多目标优化 都在同一个窗口里进行

用法
--------------------------------------------------------------------------------
  .venv\\Scripts\\python.exe chat_agent.py                  # 交互（推荐）
  .venv\\Scripts\\python.exe chat_agent.py --script "a|b|c"  # 非交互回放（自测）
  .venv\\Scripts\\python.exe chat_agent.py --no-llm          # 离线兜底（规则解析）

设计
--------------------------------------------------------------------------------
用户随便说（自然语言，不设格式限制）。每轮：
  1) 把「对话历史 + 当前参数状态 + 可用参数表 + 可用阶段」交给 LLM；
  2) LLM 只输出一个 JSON：{"action": reply|sample|model|optimize, "text": ..., 
                          "fixed": {...}, "ranges": {...}, "n_samples": 150, "reset": false}
  3) 程序执行对应阶段，把**结构化结果**回显给用户；本轮结果也进历史，供下一轮引用。
约束：LLM 负责「听懂 + 填参数」，程序负责「判定 + 采样」——数值永远由程序算。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT, os.path.join(ROOT, "sampling"), os.path.join(ROOT, "rag")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sample_from_nl as S                       # noqa: E402
import doe                                       # noqa: E402

NAMES = S.NAMES
BOUND = S.BOUND
CN = S.CN

TOOLS = [
    {"type": "function", "function": {
        "name": "check_parameters",
        "description": "只做参数自检：判断用户给定的定值/区间之间是否互相矛盾（不采样）。"
                       "如果用户问『这样行不行 / 会不会冲突』就用它。",
        "parameters": {"type": "object", "properties": {
            "fixed": {"type": "object", "description": "定值，如 {\"wheelbase\":250,\"arm_t\":6}"},
            "ranges": {"type": "object", "description": "区间，如 {\"arm_w\":[15,20]}"}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "run_sampling",
        "description": "按参数采样 n 个合格样本（内部会先做参数自检；矛盾或不可行则不采样并返回原因）。",
        "parameters": {"type": "object", "properties": {
            "fixed": {"type": "object"},
            "ranges": {"type": "object"},
            "n_samples": {"type": "integer", "minimum": 1, "maximum": 2000}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "get_parameter_spec",
        "description": "列出可输入的设计参数及其允许范围（用户问『能输入什么』时用）。",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "get_last_result",
        "description": "查看上一轮采样结果（交付数、判定数、池内合格率、分区、CSV 路径）。",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "start_modeling",
        "description": "进入批量建模阶段（当前未接入，会返回缺什么）。",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "run_optimization",
        "description": "进入多目标优化阶段（当前未接入，会返回前置条件）。",
        "parameters": {"type": "object", "properties": {}}}},
]

AGENT_GUIDE = """你是穿越机设计流程的**调度智能体**。你可以调用工具完成工作，不要凭空编造结果。

可用参数（用户没提就别设，只提醒他有哪些）：
{vars}

当前已记录参数：{state}
默认样本数：{n}

工作规则：
1. 用户问"能输入什么/有哪些参数" → 调 get_parameter_spec。
2. 用户给了一组参数并问"行不行/冲不冲突" → 调 check_parameters。
3. 用户要采样/给参数要求出样本 → 调 run_sampling（new 参数会自动与已记录参数合并；
   用户说"清空/重新开始"时，先把 fixed/ranges 都传空并在回答里说明已重置）。
4. 用户问"上一批结果/采了多少" → 调 get_last_result。
5. 用户说建模/优化 → 调 start_modeling / run_optimization，把返回的说明转述给他。
6. 工具返回的数字就是唯一事实，**不要修改或编造**；工具失败时如实说明原因。
7. 回答用中文，简短（3~6 行），必要时列要点。
"""

HELP = """可用参数（8 个，全部可选，给几个都行）：
  L 机身长度 200~350 mm        D 机身宽度/直径 40~100 mm
  wheelbase 轴距 200~300 mm    a_ratio 前段比例系数 Ka 0.15~0.30
  c_ratio 尾段比例系数 Kc 0.15~0.30   n 尾部形状指数 1.5~3.0
  arm_t 机臂厚度 3~15 mm       arm_w 机臂宽度 15~27 mm

可以直接说人话，例如：
  「前段 0.6，尾段 0.3」            → 判参数矛盾
  「轴距 250，臂厚 6，臂宽不超过 20，采 150 个」
  「把轴距改成 260，再跑一次」
  「现在开始建模」/「做多目标优化」

命令：/help  /params  /reset  /state  /quit
"""

SYSTEM = """你是穿越机设计流程的调度助手。用户用自然语言提需求，你要判断他这一轮想干什么，
并把参数结构化。只输出一个 JSON 对象，不要解释。

可用动作（action）：
- "reply"     只是聊天/问答/解释，不跑流程
- "sample"    要做采样（用户给了参数，或说"开始采样/再跑一次/采 N 个"）
- "model"     要做批量建模（CAD/几何）
- "optimize"  要做多目标优化

8 个设计变量（只能用这些键名，数值型）：
{vars}

当前已记录参数：{state}

规则：
1. 用户说了参数就填进 "fixed"（定值）或 "ranges"（区间 [下界,上界]）；没提到的**不要填**。
2. 用户说"改成/换成 X" → 用新值覆盖同名的旧值；其余旧参数保留。
3. 用户说"清空/重新开始/重置" → "reset": true。
4. 用户没明确要几个样本 → "n_samples": null（程序默认 150）。
5. 用户问"能给哪些参数"这类问题 → action="reply"，并在 "text" 里回答（可只写一句，程序会附参数表）。
6. "text" 永远填：给用户看的自然语言摘要（一句）。
7. 不要自己算约束、不要编造采样结果——那是程序的活。

输出示例：
{{"action": "sample", "text": "按轴距250、臂厚6采60个样本",
  "fixed": {{"wheelbase": 250, "arm_t": 6}}, "ranges": {{"arm_w": [15, 20]}},
  "n_samples": 150, "reset": false}}
"""


class Agent:
    def __init__(self, no_llm: bool = False, out_root: str = "out/chat",
                 model: Optional[str] = None, tool_calling: bool = False):
        self.no_llm = no_llm
        self.model = model
        self.tool_calling = tool_calling
        self.out_root = os.path.join(ROOT, out_root)
        self.state: Dict[str, Dict] = {"fixed": {}, "ranges": {}}
        self.n = 150
        self.last: Optional[Dict] = None
        self.history: List[Dict[str, str]] = []
        self.verbose = False
        os.makedirs(self.out_root, exist_ok=True)

    # ---------------------------------------------------------------- LLM
    def _vars_help(self) -> str:
        return "\n".join(f'- "{k}": {CN[k]}，范围 [{BOUND[k][0]:g}, {BOUND[k][1]:g}]'
                         for k in NAMES)

    def plan(self, text: str) -> Dict:
        if self.no_llm:
            return self._plan_rule(text)
        try:
            import llm_client as lc
            hist = "\n".join(f"{h['role']}: {h['text']}" for h in self.history[-6:])
            prompt = (SYSTEM.format(vars=self._vars_help(),
                                    state=json.dumps(self.state, ensure_ascii=False))
                      + (f"\n最近对话：\n{hist}\n" if hist else "")
                      + f"\n用户这轮说：{text}\n\n只输出 JSON：")
            content, _s, _e, _m = lc.call_ollama(prompt, model=self.model,
                                                 temperature=0.2, return_meta=True)
            obj = lc.extract_json(content)
            if isinstance(obj, dict) and obj.get("action") in (
                    "reply", "sample", "model", "optimize"):
                obj.setdefault("text", "")
                return obj
        except Exception as e:
            print(f"  [warn] LLM 规划失败（{type(e).__name__}），改用规则兜底")
        return self._plan_rule(text)

    def _plan_rule(self, text: str) -> Dict:
        """离线兜底：正则识别参数 + 关键词判断动作。"""
        p = S.normalize_parsed(S.parse_rule_based(text))
        import re as _re
        m = _re.search(r"(\d+)\s*个", text)
        n = int(m.group(1)) if m else None
        reset = any(k in text for k in ("清空", "重新开始", "重置", "重新来"))
        if any(k in text for k in ("哪些参数", "什么参数", "可以给", "参数有哪些",
                                   "能输入", "支持哪些")):
            return {"action": "reply", "text": HELP}
        if any(k in text for k in ("建模", "CAD", "画图", "三维模型")):
            return {"action": "model", "text": "开始建模", "reset": reset}
        if any(k in text for k in ("优化", "Pareto", "帕累托")):
            return {"action": "optimize", "text": "开始多目标优化", "reset": reset}
        if (p["fixed"] or p["ranges"] or n
                or any(k in text for k in ("采样", "样本", "再跑", "跑一次"))):
            return {"action": "sample", "text": "按你给的参数采样",
                    "fixed": p["fixed"], "ranges": p["ranges"],
                    "n_samples": n, "reset": reset}
        return {"action": "reply", "text": ""}

    # ---------------------------------------------------------------- run
    def _merge(self, plan: Dict) -> None:
        if plan.get("reset"):
            self.state = {"fixed": {}, "ranges": {}}
        for k, v in (plan.get("fixed") or {}).items():
            if k in BOUND:
                self.state["fixed"][k] = float(v)
                self.state["ranges"].pop(k, None)
        for k, v in (plan.get("ranges") or {}).items():
            if k in BOUND and not (isinstance(v, (list, tuple)) and len(v) == 2):
                continue
            if k in BOUND and k not in self.state["fixed"]:
                lo, hi = float(v[0]), float(v[1])
                self.state["ranges"][k] = [min(lo, hi), max(lo, hi)]
        if plan.get("n_samples"):
            self.n = int(plan["n_samples"])

    def sample(self) -> str:
        payload = {"fixed": self.state["fixed"], "ranges": self.state["ranges"],
                   "n_samples": self.n}
        r = S.run(raw_json=payload, n=self.n, seed=1,
                  out_dir=os.path.join(self.out_root, "sample"), quiet=True,
                  pipeline="main")
        self.last = r
        if not r.get("ok"):
            v = r.get("violations") or []
            head = {"CONSTRAINT_VIOLATED": "❌ 参数本身矛盾，没有开始采样",
                    "INFEASIBLE": "❌ 这些定值下其余变量补不齐，采不到合格样本",
                    "BAD_INPUT": "❌ 输入无法解析"}.get(r.get("reason"), "❌ 失败")
            lines = [head]
            for x in v[:4]:
                if "tag_cn" in x:
                    lines.append(f"   · {x['tag_cn']}（{x['tag']}）"
                                 + (f"：{x.get('expr','')}" if x.get("expr") else ""))
            for m in (r.get("message") or "").split("\n"):
                if m.startswith("建议") or m.startswith("可以这样改"):
                    lines.append("   💡 " + m)
            cur = json.dumps(self.state["fixed"], ensure_ascii=False)
            lines.append(f"   当前参数：{cur}（说「清空/重新开始」或 /reset 可重置）")
            return "\n".join(lines)
        s = r["samples"]
        lines = [
            f"✅ 采样完成：交付 {s['delivered']} 个样本（判定 {s['judged']} 点，"
            f"池内合格率 {s['efficiency']}%，margin 中位 {s['margin_median']}）",
            f"   分区构成：{s.get('zones')}",
            f"   文件：{s.get('csv')}",
        ]
        for w in (r.get("warnings") or []):
            lines.append("   ⚠ " + w)
        if r.get("out_of_range"):
            lines.append("   提示（不判错）：" + "；".join(b["msg"] for b in r["out_of_range"]))
        return "\n".join(lines)

    def model_stage(self) -> str:
        return ("🛠 建模脚本已支持 8 个设计变量逐行驱动，但还没接进这条对话链路。\n"
                "   现状：aircraft.py 的 build_from_csv() 已按每行自己的 L/D/wheelbase 建模"
                "（2026-12-01 修复）；缺的是把样例结果回显给对话。\n"
                "   接口已约定：输入 samples.csv（8 变量）→ 输出 cases/*.step + params.json + manifest.json。\n"
                "   命令行可用：python aircraft.py --from-csv <samples.csv> --out out\\cases")

    def optimize_stage(self) -> str:
        return ("🎯 多目标优化阶段还没有接入这条对话链路。\n"
                "   前置：需要建模+批量有限元产出的 mass/u/σ 三列。\n"
                "   接口已约定：输入 fea_results.csv → 代理模型(Kriging) → NSGA-II → pareto.csv。")

    def reply(self, head: str, raw: str = "") -> str:
        blob = (head or "") + " " + (raw or "")
        if any(k in blob for k in ("哪些参数", "什么参数", "可以给", "参数有哪些",
                                   "能输入", "支持哪些")):
            return HELP
        if head:
            return head
        return "（我可以帮你：判参数、采样、建模、多目标优化。输入 /help 看参数表）"

    # ---------------------------------------------------------------- tool calling
    def _combined(self, plan_fixed, plan_ranges) -> Dict:
        """把新参数合并到已记录参数上（不改 state，只返回合并结果）。"""
        fixed = dict(self.state["fixed"])
        ranges = dict(self.state["ranges"])
        for k, v in (plan_fixed or {}).items():
            if k in BOUND and isinstance(v, (int, float)) and not isinstance(v, bool):
                fixed[k] = float(v)
                ranges.pop(k, None)
        for k, v in (plan_ranges or {}).items():
            if (k in BOUND and k not in fixed and isinstance(v, (list, tuple))
                    and len(v) == 2):
                lo, hi = float(v[0]), float(v[1])
                ranges[k] = [min(lo, hi), max(lo, hi)]
        return {"fixed": fixed, "ranges": ranges}

    def invoke_tool(self, name: str, args: Dict) -> Dict:
        """执行一个工具调用，返回可 JSON 化的事实（数字都由程序算）。"""
        try:
            if name == "get_parameter_spec":
                return {"ok": True,
                        "params": {k: {"cn": CN[k], "range": list(BOUND[k])}
                                   for k in NAMES},
                        "tip": "可以直接用中文说，例如『轴距 250，臂厚 6，臂宽不超过 20』"}
            if name == "get_last_result":
                if not self.last:
                    return {"ok": False, "error": "还没有采样过"}
                s = self.last.get("samples") or {}
                return {"ok": True, **{k: s.get(k) for k in
                                       ("delivered", "judged", "efficiency",
                                        "margin_median", "zones", "csv")}}
            if name == "start_modeling":
                return {"ok": False, "stage": "modeling",
                        "missing": ["把 build_from_csv 接成对话工具（脚本本身已支持逐行 8 变量）",
                                    "对话侧回显：成功/失败数、质量、包围盒、产物路径"],
                        "message": self.model_stage()}
            if name == "run_optimization":
                return {"ok": False, "stage": "optimize",
                        "missing": ["批量有限元产出 mass/u/σ（fea_results.csv）",
                                    "Kriging 代理模型",
                                    "NSGA-II 多目标求解与 Pareto 筛选"],
                        "message": self.optimize_stage()}
            if name in ("check_parameters", "run_sampling"):
                merged = self._combined(args.get("fixed"), args.get("ranges"))
                if name == "check_parameters":
                    dc = S.check_direct(merged["fixed"], merged["ranges"])
                    return {"ok": dc["verdict"] != "VIOLATED",
                            "verdict": dc["verdict"],
                            "fixed": merged["fixed"],
                            "violations": [{"tag": v["tag"], "tag_cn": v["tag_cn"],
                                            "expr": v["expr"],
                                            "requirement": v["formula"]}
                                           for v in dc["violated"]],
                            "undecided_count": len(dc["undecided"]),
                            "message": S._direct_message(dc, merged["fixed"]).replace("**", "")}
                if args.get("n_samples"):
                    self.n = max(1, min(2000, int(args["n_samples"])))
                # 采样成功后把参数落进 state（供下一轮沿用）
                r = S.run(raw_json={**merged, "n_samples": self.n}, n=self.n, seed=1,
                          out_dir=os.path.join(self.out_root, "sample"), quiet=True,
                          pipeline="main")
                self.last = r
                if not r.get("ok"):
                    return {"ok": False, "reason": r.get("reason"),
                            "violations": [{k: v.get(k) for k in
                                            ("tag", "tag_cn", "expr")}
                                           for v in (r.get("violations") or [])][:4],
                            "message": (r.get("message") or "")[:500]}
                self.state = merged
                s = r["samples"]
                return {"ok": True, **{k: s.get(k) for k in
                                       ("delivered", "judged", "efficiency",
                                        "margin_median", "zones", "csv")},
                        "warnings": r.get("warnings") or []}
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
        return {"ok": False, "error": f"未知工具：{name}"}

    def turn_agent(self, text: str) -> str:
        """tool-calling 智能体一轮：模型自己决定调哪些工具、调几次。"""
        import llm_client as lc
        from system_prompt import load_rule
        msgs = [{"role": "system", "content": load_rule()},
                {"role": "system",
                 "content": AGENT_GUIDE.format(vars=self._vars_help(),
                                               state=json.dumps(self.state, ensure_ascii=False),
                                               n=self.n)}]
        for h in self.history[-6:]:
            msgs.append({"role": h["role"], "content": h["text"]})
        msgs.append({"role": "user", "content": text})
        trace: List[str] = []
        for _step in range(6):
            msg, meta = lc.chat_tools(msgs, TOOLS, model=self.model)
            calls = msg.get("tool_calls") or []
            if not calls:
                out = (msg.get("content") or "").strip() or "（模型没有返回内容）"
                if trace:
                    out += "\n\n〔工具轨迹〕" + " → ".join(trace)
                return out
            msgs.append(msg)
            for tc in calls:
                fn = tc.get("function") or {}
                name = fn.get("name")
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    args = {}
                res = self.invoke_tool(name, args)
                ok = "✓" if res.get("ok") else "✗"
                trace.append(f"{ok}{name}")
                msgs.append({"role": "tool", "tool_call_id": tc.get("id"),
                             "content": json.dumps(res, ensure_ascii=False)[:4000]})
        return "（达到最大工具调用步数，先停在这里；可以再问一句继续）"

    def turn(self, text: str) -> str:
        text = text.strip()
        if not text:
            return ""
        if text in ("/quit", "/exit", "quit", "exit"):
            return "__QUIT__"
        if text == "/help":
            return HELP
        if text == "/state":
            return ("当前参数：" + json.dumps(self.state, ensure_ascii=False)
                    + f"\n样本数：{self.n}"
                    + (f"\n上批结果：{self.last['samples']}" if self.last else ""))
        if text == "/params":
            return HELP
        if text == "/reset":
            self.state = {"fixed": {}, "ranges": {}}
            self.last = None
            return "已清空参数。"
        if self.tool_calling and not self.no_llm:
            return self.turn_agent(text)
        plan = self.plan(text)
        self._merge(plan)
        act = plan.get("action")
        head = (plan.get("text") or "").strip()
        if act == "sample":
            out = self.sample()
            return (head + "\n" + out) if head else out
        if act == "model":
            return (head + "\n" + self.model_stage()) if head else self.model_stage()
        if act == "optimize":
            return (head + "\n" + self.optimize_stage()) if head else self.optimize_stage()
        return self.reply(head, text)

    # ---------------------------------------------------------------- loop
    def repl(self) -> int:
        print("穿越机设计助手 · 对话入口（/help 看参数，/quit 退出）")
        print("提示：直接说人话即可，例如「轴距 250，臂厚 6，臂宽不超过 20，先采 150 个」")
        while True:
            try:
                text = input("\n你> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n再见。")
                return 0
            out = self.turn(text)
            if out == "__QUIT__":
                print("再见。")
                return 0
            print("\n助手> " + out)
            self.history.append({"role": "user", "text": text})
            self.history.append({"role": "assistant", "text": out[:400]})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="统一对话入口（采样/建模/优化）")
    ap.add_argument("--script", default="", help="用 | 分隔的多轮输入（自测用）")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="out/chat")
    ap.add_argument("--tool-calling", action="store_true",
                    help="智能体模式：由 LLM 自己决定调用哪个工具（默认走 JSON 协议）")
    a = ap.parse_args(argv)
    ag = Agent(no_llm=a.no_llm, out_root=a.out, model=a.model,
               tool_calling=a.tool_calling)
    if a.script:
        for line in a.script.split("|"):
            print(f"\n你> {line.strip()}")
            out = ag.turn(line)
            print(f"助手> {out}")
            ag.history.append({"role": "user", "text": line.strip()})
            ag.history.append({"role": "assistant", "text": out[:400]})
        return 0
    return ag.repl()


if __name__ == "__main__":
    raise SystemExit(main())
