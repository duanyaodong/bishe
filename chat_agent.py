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
import contextlib
import io
import json
import os
import sys
import time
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
        "name": "build_model",
        "description": "按参数生成 CAD 模型。**不补默认值**：8 个参数给全 → 建单个模型；"
                       "只给一部分 → 这些当定值，其余参数在上下限内**采样补齐**后再建模"
                       "（默认建 5 个样本的模型）。单个约 3~6 秒。"
                       "用户给了参数并说『建个模型 / 画出来 / 生成 CAD』时用它。",
        "parameters": {"type": "object", "properties": {
            "L": {"type": "number", "description": "机身长度 mm"},
            "D": {"type": "number", "description": "机身直径 mm"},
            "wheelbase": {"type": "number", "description": "轴距 mm"},
            "a_ratio": {"type": "number", "description": "前段比例 Ka"},
            "c_ratio": {"type": "number", "description": "尾段比例 Kc"},
            "n": {"type": "number", "description": "艏部形状指数 n"},
            "arm_t": {"type": "number", "description": "机臂厚度 mm"},
            "arm_w": {"type": "number", "description": "机臂宽度 mm"},
            "n_models": {"type": "integer", "minimum": 1, "maximum": 20,
                         "description": "参数不全时采样补齐并建几个模型（默认 5）"},
            "export_stl": {"type": "boolean", "description": "是否同时导出 STL（默认 false，只出 STEP）"}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "start_modeling",
        "description": "批量建模：把一份 samples.csv 逐行建成三维模型（每行用自己的 L/D/wheelbase）。"
                       "默认只建前 5 个（单个约 4 秒，不要一次建太多）；"
                       "用户明确说『全量/都建』时才传更大的 limit。不传 csv 就用上一轮采样的样本。",
        "parameters": {"type": "object", "properties": {
            "csv": {"type": "string", "description": "samples.csv 路径（可省，默认上一轮采样结果）"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 50,
                      "description": "建几个（默认 5，上限 50）"}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "get_last_model",
        "description": "查看上一次建模的结果（成功/失败数、质量范围、产物目录）。",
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
5. 用户给了**部分**参数并说"建模/画个模型/CAD/生成模型" → 调 build_model。
   他给的参数是**定值**，其余参数由程序在上下限内**采样补齐**（不是默认值），
   默认建 5 个样本的模型；回答要点明"哪几个是定值、哪几个是采样补齐的"。
6. 用户把 8 个参数都给全了 → 同样调 build_model，这次只建单个模型。
7. 用户说"把样本建出来/批量建模/建 N 个" → 调 start_modeling（不传 csv 就用上一批采样）。
   建模慢（单个 3~6 秒）：用户没说数量就只建 5 个，并告诉他"默认先建前 5 个，要全量再说一声"。
8. 用户问"模型建好了吗/上次建了多少" → 调 get_last_model。
9. 用户说优化 → 调 run_optimization，把返回的说明转述给他。
10. 工具返回的数字就是唯一事实，**不要修改或编造**；工具失败时如实说明原因
    （建模常见失败：轴距不够导致桨叶相撞、参数越界、采样没有可行解）。
11. 产物路径（files / out_dir / csv）要**原样引用**，不要自己改写或截断目录。
12. 上面的采样规则只约束 run_sampling 的取值；建模/优化按本说明做。
13. 回答用中文，简短（3~6 行），必要时列要点。
"""

HELP = """可用参数（8 个，全部可选，给几个都行）：
  L 机身长度 200~350 mm        D 机身宽度/直径 40~100 mm
  wheelbase 轴距 200~300 mm    a_ratio 前段比例系数 Ka 0.15~0.30
  c_ratio 尾段比例系数 Kc 0.15~0.30   n 尾部形状指数 1.5~3.0
  arm_t 机臂厚度 3~15 mm       arm_w 机臂宽度 15~27 mm

  ── 采样 ──
  「轴距 250，臂厚 6，臂宽不超过 20，采 150 个」
  「把轴距改成 260，再跑一次」
  ── 建模（CAD）──
  「L=300，D=60，建个模型」      → 这 2 个当定值，其余在上下限内采样补齐，建 5 个
  「8 个参数全给，建一个」        → 参数齐了就只建单个模型
  「把上一批样本建 5 个」         → 批量建模（每行用自己的几何）
  「刚才那个模型建好了吗」        → 查上次建模结果
  ── 优化 ──
  「做多目标优化」

命令：/help  /params  /state  /reset  /quit
"""

SYSTEM = """你是穿越机设计流程的调度助手。用户用自然语言提需求，你要判断他这一轮想干什么，
并把参数结构化。只输出一个 JSON 对象，不要解释。

可用动作（action）：
- "reply"     只是聊天/问答/解释，不跑流程
- "sample"    要做采样（用户给了参数，或说"开始采样/再跑一次/采 N 个"）
- "model"     要做建模（CAD/几何）：8 个参数给全→单个模型；只给一部分→其余采样补齐后建模
- "optimize"  要做多目标优化

8 个设计变量（只能用这些键名，数值型）：
{vars}

当前已记录参数：{state}

规则：
1. 用户说了参数就填进 "fixed"（定值）或 "ranges"（区间 [下界,上界]）；没提到的**不要填**。
2. 用户说"改成/换成 X" → 用新值覆盖同名的旧值；其余旧参数保留。
3. 用户说"清空/重新开始/重置" → "reset": true。
4. 用户没明确要几个样本 → "n_samples": null（程序默认 150）。
5. 用户要批量建模并说了个数 → "n_models": N；只说"建个模型" → "n_models": null
   （参数不全时程序默认采 5 个；参数全给时只建 1 个）。
6. 用户问"能给哪些参数"这类问题 → action="reply"，并在 "text" 里回答（可只写一句，程序会附参数表）。
7. "text" 永远填：给用户看的自然语言摘要（一句）。
8. 不要自己算约束、不要编造结果——那是程序的活。

输出示例：
{{"action": "model", "text": "按 L=300、D=60、轴距 250 建一个模型",
  "fixed": {{"L": 300, "D": 60, "wheelbase": 250}}, "ranges": {{}},
  "n_samples": null, "n_models": null, "reset": false}}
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
        self.last_model: Optional[Dict] = None
        self._model_seq = 0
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
        if _re.search(r"建模|CAD|画图|三维模型|模型|建\s*\d+\s*个", text):
            m2 = _re.search(r"建\s*(\d+)\s*个|(\d+)\s*个模型", text)
            n_models = int(m2.group(1) or m2.group(2)) if m2 else None
            return {"action": "model", "text": "开始建模", "fixed": p["fixed"],
                    "ranges": p["ranges"], "n_models": n_models, "reset": reset}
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

    # ---------------------------------------------------------------- 建模（CAD）
    def _model_dir(self, tag: str = "model") -> str:
        """给这一轮建模开一个不重名的输出目录。"""
        self._model_seq += 1
        name = time.strftime("%Y%m%d-%H%M%S") + f"-{self._model_seq:02d}"
        d = os.path.join(self.out_root, tag, name)
        os.makedirs(d, exist_ok=True)
        return d

    @staticmethod
    def _rel(path: str) -> str:
        try:
            return os.path.relpath(path, ROOT).replace("\\", "/")
        except Exception:
            return path

    def _judge(self, design: Dict) -> Dict:
        """用 geom_guard 判 13 条几何约束（与采样阶段同一个事实源）。"""
        try:
            import geom_guard as gg
            rep = gg.judge(dict(design))
            return {"verdict": rep["verdict"], "fail_tags": rep["fail_tags"],
                    "margin": rep["margin"], "margin_tag": rep["margin_tag"]}
        except Exception as e:
            return {"verdict": "UNKNOWN", "error": f"{type(e).__name__}: {e}"}

    def build_one(self, params: Dict, export_stl: bool = False) -> Dict:
        """按 8 个参数建**单个**模型，返回结构化结果（数字都由程序算）。

        参数必须给全——建模层不补默认值；缺的参数应先由采样补齐。
        """
        import aircraft
        import cadquery as cq
        kw = {k: float(v) for k, v in params.items()
              if k in aircraft.DESIGN_VARS
              and isinstance(v, (int, float)) and not isinstance(v, bool)}
        missing = [k for k in aircraft.DESIGN_VARS if k not in kw]
        if missing:
            return {"ok": False, "missing": missing,
                    "error": f"缺少设计参数 {'、'.join(missing)}：建模层不补默认值，"
                             "应在上下限内采样补齐"}
        try:
            p = aircraft.make_params(**kw)
            parts = aircraft.build_parts(p)
            assy = aircraft.build_assembly(p, parts)
            info = aircraft.summary(p, parts, assy)
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}", "params": kw}

        out = self._model_dir("model")
        stem = os.path.join(out, "aircraft")
        files = [f"{stem}.step"]
        try:
            cq.exporters.export(assy, files[0])
            if export_stl:
                stl = f"{stem}.stl"
                cq.exporters.export(assy, stl, tolerance=0.1)
                files.append(stl)
        except Exception as e:
            return {"ok": False, "error": f"导出失败：{type(e).__name__}: {e}"}

        # 建过的参数记进状态：下一轮说"把轴距改成 X 再建"能接上
        self.state["fixed"].update(kw)
        res = {"ok": True, "design": info["design"], "mass_g": info["mass_g"],
               "bbox_mm": info["bbox_mm"], "volume_mm3": info["volume_mm3"],
               "body": info["body"], "frame": info["frame"],
               "constraints": self._judge(info["design"]),
               "files": [self._rel(f) for f in files],
               "out_dir": self._rel(out)}
        self.last_model = {"kind": "single", **res}
        return res

    def fmt_model(self, r: Dict) -> str:
        if not r.get("ok"):
            return f"❌ 建模失败：{r.get('error')}"
        d, c = r["design"], r.get("constraints") or {}
        extra = ""
        if c.get("margin") is not None:
            extra = f"（margin {c['margin']:.3f}，最紧 {c.get('margin_tag')}）"
        if c.get("fail_tags"):
            extra += "　不满足：" + ", ".join(c["fail_tags"])
        return "\n".join([
            f"✅ 模型已生成：L={d['L']:g} D={d['D']:g} 轴距={d['wheelbase']:g} "
            f"Ka={d['a_ratio']:g} Kc={d['c_ratio']:g} n={d['n']:g} "
            f"arm_t={d['arm_t']:g} arm_w={d['arm_w']:g}",
            f"   质量 {r['mass_g']:.1f} g   包围盒 "
            + " × ".join(f"{v:g}" for v in r["bbox_mm"]) + " mm",
            f"   约束判定：{c.get('verdict')}{extra}",
            "   文件：" + "  ".join(r["files"]),
        ])

    def start_modeling(self, csv_path: str = None, limit: int = 5) -> Dict:
        """批量建模：逐行读 CSV，每行用自己的 L/D/wheelbase。"""
        import aircraft
        csv_path = csv_path or ((self.last or {}).get("samples") or {}).get("csv")
        if csv_path and not os.path.isabs(csv_path):
            csv_path = os.path.join(ROOT, csv_path)
        if not csv_path or not os.path.exists(csv_path):
            return {"ok": False,
                    "error": "找不到样本 CSV：先采一轮样本，或把 samples.csv 路径传给我"}
        limit = max(1, min(50, int(limit or 5)))
        out = self._model_dir("model_batch")
        args = argparse.Namespace(from_csv=csv_path, L=None, D=None, wheelbase=None,
                                  prop_d=aircraft.PROP_D, gap=aircraft.MIN_GAP,
                                  limit=limit, resume=False, out=out)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):      # build_from_csv 的进度输出不要刷屏
            aircraft.build_from_csv(args)
        with open(os.path.join(out, "manifest.json"), encoding="utf-8") as fh:
            man = json.load(fh)
        ok_cases = [c for c in man["cases"] if c.get("ok")]
        bad = [c for c in man["cases"] if not c.get("ok")]
        res = {"ok": bool(ok_cases), "csv": self._rel(csv_path),
               "out_dir": self._rel(out),
               "n_ok": man["n_ok"], "n_fail": man["n_fail"],
               "elapsed_s": man["elapsed_s"],
               "mass_range_g": ([round(min(c["mass_g"] for c in ok_cases), 1),
                                 round(max(c["mass_g"] for c in ok_cases), 1)]
                                if ok_cases else None),
               "bbox_L_range_mm": ([round(min(c["bbox_mm"][0] for c in ok_cases), 1),
                                    round(max(c["bbox_mm"][0] for c in ok_cases), 1)]
                                   if ok_cases else None),
               "errors": [str(c.get("error"))[:120] for c in bad[:3]],
               "manifest": self._rel(os.path.join(out, "manifest.json"))}
        if not res["ok"]:
            res["error"] = (bad[0]["error"] if bad else "没有可建的样本")
        self.last_model = {"kind": "batch", **res}
        return res

    def fmt_batch(self, r: Dict) -> str:
        if not r.get("ok"):
            return f"❌ 批量建模失败：{r.get('error')}"
        lines = [f"✅ 批量建模完成：成功 {r['n_ok']}，失败 {r['n_fail']}，"
                 f"用时 {r['elapsed_s']} s"]
        if r.get("mass_range_g"):
            lines.append(f"   质量范围 {r['mass_range_g'][0]:g}~{r['mass_range_g'][1]:g} g，"
                         f"包围盒长 {r['bbox_L_range_mm'][0]:g}~{r['bbox_L_range_mm'][1]:g} mm")
        if r.get("errors"):
            lines.append("   失败原因：" + "；".join(str(e)[:60] for e in r["errors"]))
        lines.append(f"   产物：{r['out_dir']}/（每例 STEP + params.json，索引 manifest.json）")
        return "\n".join(lines)

    def _fill_samples(self, fixed: Dict, n: int, seed: int = 1) -> tuple:
        """在上下限内 LHS 撒点 + 13 条约束过滤，补齐没给的参数。

        固定维直接取定值；自由维在 doe.BOUNDS（采样阶段知识库）内分层采样，
        用 geom_guard 过滤。返回 (rows, judged)。不依赖 LLM、不补默认值。
        """
        import doe
        import geom_guard as gg
        free = [k for k in NAMES if k not in fixed]
        if not free:
            return [dict(fixed)], 0
        rows, judged = [], 0
        batch = max(12, n * 4)
        for t in range(30):
            X, _q = doe.olhs(batch, seed=seed + t)
            for u in X:
                row = dict(fixed)
                for (name, lo, hi), v in zip(doe.BOUNDS, u):
                    if name in free:
                        row[name] = round(lo + (hi - lo) * v, 6)
                judged += 1
                if gg.judge(dict(row))["verdict"] == "PASS":
                    rows.append(row)
                    if len(rows) >= n:
                        return rows, judged
        return rows, judged

    def sample_then_build(self, fixed: Dict, n_models: int = 5) -> Dict:
        """参数不全时的正路：给定值当定值，其余在上下限内**采样**补齐，再逐行建模。

        不做任何默认值填补——没给的参数只有采样一个来源。
        """
        import aircraft
        import doe
        fixed = {k: float(v) for k, v in fixed.items()
                 if k in BOUND and isinstance(v, (int, float)) and not isinstance(v, bool)}
        missing = [k for k in NAMES if k not in fixed]
        n_models = max(1, min(20, int(n_models or 5)))
        rows, judged = self._fill_samples(fixed, n_models, seed=1)
        if not rows:
            return {"ok": False, "mode": "sampled", "fixed": fixed,
                    "missing": missing, "judged": judged,
                    "error": f"上下限内试了 {judged} 个候选点，没有满足 13 条约束的样本"}
        sample_dir = os.path.join(self.out_root, "sample")
        os.makedirs(sample_dir, exist_ok=True)
        csv = os.path.join(sample_dir, "fill_" + time.strftime("%Y%m%d-%H%M%S") + ".csv")
        doe.write_csv(aircraft._rows_from_samples(rows), csv)
        res = self.start_modeling(csv, n_models)
        out = {"ok": bool(res.get("ok")), "mode": "sampled", "fixed": fixed,
               "sampled": missing, "n_models": n_models,
               "sampling": {"delivered": len(rows), "judged": judged,
                            "efficiency": round(100.0 * len(rows) / max(1, judged), 1),
                            "csv": self._rel(csv)},
               **{k: res.get(k) for k in ("n_ok", "n_fail", "mass_range_g",
                                          "bbox_L_range_mm", "out_dir",
                                          "elapsed_s", "errors", "manifest")}}
        if not res.get("ok"):
            out["error"] = res.get("error")
        self.last_model = {"kind": "sampled", **out}
        return out

    def fmt_sampled(self, r: Dict) -> str:
        if not r.get("ok"):
            return (f"❌ 没建成：定值 {r.get('fixed')}，还需要在上下限内补齐 "
                    f"{r.get('missing')}；采样没给出可行样本"
                    f"（{r.get('error') or r.get('reason') or '未知原因'}）。\n"
                    "   可以放宽某个定值，或先单独说『采 20 个』看行不行。")
        s = r.get("sampling") or {}
        rg = r.get("mass_range_g") or [0, 0]
        return "\n".join([
            f"✅ 你给的 {list(r['fixed'])} 当定值；其余 {len(r['sampled'])} 个参数"
            f"在上下限内采样补齐（{'、'.join(r['sampled'])}）",
            f"   采样：交付 {s.get('delivered')} 个（判定 {s.get('judged')}，"
            f"合格率 {s.get('efficiency')}%），全部满足 13 条约束",
            f"   建模：成功 {r['n_ok']}，失败 {r['n_fail']}，用时 {r['elapsed_s']} s；"
            f"质量 {rg[0]:g}~{rg[1]:g} g",
            f"   产物：{r['out_dir']}/（每例 STEP + params.json；样本 {s.get('csv')}）",
            "   下一步：这批样本可接着做批量有限元 → 代理模型 → 多目标优化"
            "（定值维固定，最优解只动被采样那几维）。",
        ])

    def _turn_model(self, plan: Dict) -> str:
        """JSON 协议模式：参数全→单模型；不全→采样补齐；有 n_models→批量。"""
        n_models = plan.get("n_models")
        fixed = dict(self.state["fixed"])
        missing = [k for k in NAMES if k not in fixed]
        if missing and fixed:
            return self.fmt_sampled(self.sample_then_build(fixed, int(n_models or 5)))
        if not fixed and self.state["ranges"]:
            return ("❌ 区间没法确定一组定值；把要固定的几个值说成定值"
                    "（例如「L=300，D=60，建个模型」），其余我会在上下限内采样。")
        if not fixed:
            return ("要建模的话，先给我至少一个参数（例如「L=300，D=60，建个模型」）——"
                    "这几个当定值，其余参数由程序在上下限内采样补齐。")
        if n_models:
            return self.fmt_batch(self.start_modeling(limit=int(n_models)))
        return self.fmt_model(self.build_one(fixed))

    def optimize_stage(self) -> str:
        return ("🎯 多目标优化阶段还没有接入这条对话链路。\n"
                "   前置：批量有限元产出的 mass/u/σ（fea_results.csv）。\n"
                "   设计：你给的定值维固定（搜索边界=[v,v]），只优化被采样补齐的那几维；\n"
                "   接口：fea_results.csv → Kriging 代理模型 → NSGA-II → pareto.csv。")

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
            if name == "build_model":
                import aircraft
                got = {k: args[k] for k in aircraft.DESIGN_VARS
                       if isinstance(args.get(k), (int, float))
                       and not isinstance(args.get(k), bool)}
                merged = self._combined(got, None)["fixed"]
                missing = [k for k in aircraft.DESIGN_VARS if k not in merged]
                if missing:      # 参数不全：走采样补齐，绝不补默认值
                    return self.sample_then_build(merged,
                                                  int(args.get("n_models") or 5))
                return self.build_one(merged, bool(args.get("export_stl")))
            if name == "start_modeling":
                return self.start_modeling(args.get("csv"),
                                           int(args.get("limit") or 5))
            if name == "get_last_model":
                lm = self.last_model
                if not lm:
                    return {"ok": False, "error": "还没有建模过"}
                keys = ("kind", "mode", "fixed", "sampled", "design", "mass_g",
                        "bbox_mm", "constraints", "n_ok", "n_fail",
                        "mass_range_g", "bbox_L_range_mm", "sampling",
                        "out_dir", "files", "elapsed_s", "csv")
                return {"ok": True, **{k: lm.get(k) for k in keys
                                       if lm.get(k) is not None}}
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
            out = ("当前参数：" + json.dumps(self.state, ensure_ascii=False)
                   + f"\n样本数：{self.n}"
                   + (f"\n上批采样：{self.last['samples']}" if self.last else ""))
            if self.last_model:
                out += (f"\n上次建模：{self.last_model.get('kind')}"
                        f" n_ok={self.last_model.get('n_ok')}"
                        f" out={self.last_model.get('out_dir')}")
            return out
        if text == "/params":
            return HELP
        if text == "/reset":
            self.state = {"fixed": {}, "ranges": {}}
            self.last = None
            self.last_model = None
            return "已清空参数与上次结果。"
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
            out = self._turn_model(plan)
            return (head + "\n" + out) if head else out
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
