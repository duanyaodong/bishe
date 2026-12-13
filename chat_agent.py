# -*- coding: utf-8 -*-
"""chat_agent.py —— 穿越机设计助手（只保留 LLM 工具调用这一条链路）

工作流（每一轮）：
  用户自然语言 → LLM 解析并**自主调用工具**：
     ① check_parameters  定值自检（13 条约束，不采样）
     ② run_sampling      其余参数当变量，在上下限内采样
     ③ start_modeling    CSV 逐行建模；8 个参数全给时可直接 build_model
  工具失败（矛盾 / 不可行）时 LLM 如实报错，不继续往下走。

用法
--------------------------------------------------------------------------------
  .venv\\Scripts\\python.exe chat_agent.py                  # 交互
  .venv\\Scripts\\python.exe chat_agent.py --script "a|b|c"  # 非交互回放（自测）

约束：LLM 负责「听懂 + 决定调哪个工具」，数值与判定永远由程序算。
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional

ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT, os.path.join(ROOT, "sampling"), os.path.join(ROOT, "rag")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sample_from_nl as S                       # noqa: E402

NAMES = S.NAMES
BOUND = S.BOUND
CN = S.CN

TOOLS = [
    {"type": "function", "function": {
        "name": "check_parameters",
        "description": "只做参数自检：判断用户给定的定值/区间之间是否互相矛盾（不采样）。"
                       "返回违反的约束、代入值、要求、差多少和修改建议。"
                       "**用户给出参数后先调它**：VIOLATED 就报错停下，通过再采样。",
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
        "description": "按 8 个参数生成**单个** CAD 模型（STEP，可选 STL），返回质量、包围盒、"
                       "体积和 13 条几何约束判定。8 个参数必须给全；不全时只返回缺失清单，"
                       "由调用方先 run_sampling 采样补齐（本工具不补默认值）。单个约 3~6 秒。",
        "parameters": {"type": "object", "properties": {
            "L": {"type": "number", "description": "机身长度 mm"},
            "D": {"type": "number", "description": "机身直径 mm"},
            "wheelbase": {"type": "number", "description": "轴距 mm"},
            "a_ratio": {"type": "number", "description": "前段比例 Ka"},
            "c_ratio": {"type": "number", "description": "尾段比例 Kc"},
            "n": {"type": "number", "description": "艏部形状指数 n"},
            "arm_t": {"type": "number", "description": "机臂厚度 mm"},
            "arm_w": {"type": "number", "description": "机臂宽度 mm"},
            "export_stl": {"type": "boolean", "description": "是否同时导出 STL（默认 false，只出 STEP）"}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "start_modeling",
        "description": "批量建模：把一份 samples.csv 逐行建成三维模型（每行用自己的 L/D/wheelbase）。"
                       "默认只建前 5 个（单个约 4 秒，不要一次建太多）；"
                       "用户明确说『全量/都建』时才传更大的 limit。不传 csv 就用上一轮采样的样本。",
        "parameters": {"type": "object", "properties": {
            "csv": {"type": "string", "description": "samples.csv 路径（可省，默认上一轮采样结果）"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 2000,
                      "description": "建几个；**不传 = 全部（与采样数量一致）**，调试时传前 N 个"}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "get_last_model",
        "description": "查看上一次建模的结果（成功/失败数、质量范围、产物目录）。",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "run_fea",
        "description": "对建模产出的**机架**做静力仿真（ANSYS MAPDL）：固定中心盘、四电机座净力 + 自重，"
                       "输出每例的 u_max（σ/ε 已移除）。默认对最近一次建模批次的全部机架；"
                       "240 个约 15~20 分钟，先告知用户；试算可传 limit。",
        "parameters": {"type": "object", "properties": {
            "run_dir": {"type": "string", "description": "建模批次目录；不传 = 最近一次"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 500,
                      "description": "只算前 N 个（调试用）"},
            "k": {"type": "number", "description": "悬停拉力系数，默认 1.5"}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "run_optimization",
        "description": "进入多目标优化阶段：自动找最新代理模型（没有就先训练），"
                       "用 NSGA-II + LCB 求 Pareto 前沿，返回 knee/范围/产物。",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "run_workflow",
        "description": "后台提交端到端工作流（返回 job_id）：采样→建模→FEA→Cd→"
                       "覆盖补点→合并 registry→训练→NSGA-II→独立验证；内置失败重试/回填。",
        "parameters": {"type": "object", "properties": {
            "fixed": {"type": "object", "description": "固定参数，如 {L:300,D:60}"},
            "n": {"type": "integer", "description": "样本数，默认沿用当前"}}}}},
    {"type": "function", "function": {
        "name": "get_job",
        "description": "查询后台工作流任务状态（run_workflow 返回的 job_id）。",
        "parameters": {"type": "object", "properties": {
            "job_id": {"type": "string"}}, "required": ["job_id"]}}},
]

AGENT_GUIDE = """你是穿越机设计流程的**调度智能体**。你可以调用工具完成工作，不要凭空编造结果。

可用参数（用户没提就别设，只提醒他有哪些）：
{vars}

当前已记录参数：{state}
默认样本数：{n}

用户给出参数后的**标准流程（必须按顺序执行）**：
1. **先 check_parameters**：判断"用户给的这些值本身"是否违反 13 条几何约束（不采样）。
   - verdict=VIOLATED → **直接报错并停下**：列出违反的约束（中文名）、代入值、要求、差多少，
     再给 1~2 条修改建议（用返回的 hints）。**不要**采样、不要建模。
   - verdict=OK / UNDECIDED（后者表示要看其余变量，属正常）→ 继续第 2 步。
2. **run_sampling**：用户给的参数当**定值**，其余参数当**变量**在上下限内采样
   （默认 自由变量数×40，固定 L/D 时 240 个；他说数量就传 n_samples）。若返回 ok=false（INFEASIBLE 等），如实报错并停止；
   若 ok=true 但带 warnings（例如某个 GOOD 判据被定值锁死而自动降级、域体积被程序改写），
   要用一句话转述给用户，不要隐瞒。
3. **start_modeling**：采样成功后，用返回的 csv 批量建模，**默认建全部样本**
   （与采样数量一致，机身/机架分开导出）；只有他说"先建几个看看"时才传 limit。
   建模成功后**自动接着调 run_fea**（这批机架的静力仿真，默认全部机架）；
   只有他明确说"只建模/先不仿真"才跳过。
4. 例外：用户把 8 个参数**全部给全**、且只要一个模型 → 直接 build_model（不必采样）。
5. **run_fea**：通常由第 3 步自动调用；用户单独说"仿真/有限元/算变形和应力"时也调它
   （默认对最近一次建模批次的全部机架；150 个约 10~15 分钟，先告知用户；
   他只想先看几个就传 limit）。结果里报告 u_max 的范围和结果文件路径。

其它规则：
6. 用户问"能输入什么/有哪些参数" → 调 get_parameter_spec。
7. 用户问"上一批结果/采了多少" → 调 get_last_result；"模型建好了吗" → 调 get_last_model。
8. 用户说“完整跑一遍/从采样到优化验证” → 调 run_workflow；只说“优化” → 调 run_optimization。
9. run_workflow 会返回 job_id；用 get_job 轮询，不要同步等。它内置 FEA 重试、Cd 必跑、覆盖补点、holdout 排除、验证回填。
10. 工具返回的数字就是唯一事实，**不要修改或编造**；工具失败时如实说明原因
   （常见失败：定值自相矛盾、采样不可行、轴距不够导致桨叶相撞）。
11. 产物路径（files / out_dir / csv）要**原样引用**，不要自己改写或截断目录。
12. 不要凭空补参数、不要让程序补默认值——没给的参数只能由采样在上下限内产生。
13. 回答用中文，简短（3~6 行），必要时列要点。
"""

HELP = """可用参数（8 个，全部可选，给几个都行）：
  L 机身长度 200~350 mm        D 机身宽度/直径 40~100 mm
  wheelbase 轴距 200~300 mm    a_ratio 前段比例系数 Ka 0.15~0.30
  c_ratio 尾段比例系数 Kc 0.15~0.30   n 尾部形状指数 1.5~3.0
  arm_t 机臂厚度 3~18 mm       arm_w 机臂宽度 15~27 mm

  ── 参数自检（不采样）──
  「前段 0.6，尾段 0.3，行不行」   → 只判定值是否矛盾；矛盾会列出约束和差值
  ── 采样 ──
  「轴距 250，臂厚 6，臂宽不超过 20，采 240 个」
  「把轴距改成 260，再跑一次」
  ── 建模（CAD）──
  「L=300，D=60，建个模型」      → 先采 240 个（6 个自由变量×40），再批量建模
  「8 个参数全给，建一个」        → 参数齐了只建单个模型
  「把上一批样本建 5 个」         → 只建前 5 个（不说数量 = 全部，机身+机架分开导出）
  「刚才那个模型建好了吗」        → 查上次建模结果
  ── 结构仿真 ──
  「把这批机架做有限元」          → 对最近一批机架算 u_max（σ/ε 已移除）
  ── 优化 ──
  「做多目标优化」

命令：/help  /params  /state  /reset  /quit
"""

class Agent:
    def __init__(self, out_root: str = "out/chat", model: Optional[str] = None):
        self.model = model
        self.out_root = os.path.join(ROOT, out_root)
        self.state: Dict[str, Dict] = {"fixed": {}, "ranges": {}}
        self.n = 150
        self.last: Optional[Dict] = None
        self.last_model: Optional[Dict] = None
        self._model_seq = 0
        self.history: List[Dict[str, str]] = []
        self.verbose = False
        self.workflow = {}
        _cfg = os.path.join(ROOT, "config", "workflow.json")
        if os.path.exists(_cfg):
            self.workflow = json.load(open(_cfg, encoding="utf-8"))
        os.makedirs(self.out_root, exist_ok=True)

    # ---------------------------------------------------------------- LLM
    def _vars_help(self) -> str:
        return "\n".join(f'- "{k}": {CN[k]}，范围 [{BOUND[k][0]:g}, {BOUND[k][1]:g}]'
                         for k in NAMES)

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

    def start_modeling(self, csv_path: str = None, limit=None) -> Dict:
        """批量建模：逐行读 CSV；机身/机架分开导出，并做 6 项 QC。

        默认建**全部**样本（与采样数量一致）；limit 只用于调试时先建前 N 个。
        """
        import aircraft
        csv_path = csv_path or ((self.last or {}).get("samples") or {}).get("csv")
        if csv_path and not os.path.isabs(csv_path):
            csv_path = os.path.join(ROOT, csv_path)
        if not csv_path or not os.path.exists(csv_path):
            return {"ok": False,
                    "error": "找不到样本 CSV：先采一轮样本，或把 samples.csv 路径传给我"}
        limit = None if limit in (None, "", 0) else max(1, min(2000, int(limit)))
        root = os.path.join(self.out_root, "model_batch")
        args = argparse.Namespace(from_csv=csv_path, L=None, D=None, wheelbase=None,
                                  prop_d=aircraft.PROP_D, gap=aircraft.MIN_GAP,
                                  limit=limit or 0, resume=False, assembly=False,
                                  keep=5, flat=False, out=root)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):      # build_from_csv 的进度输出不要刷屏
            aircraft.build_from_csv(args)
        out = args.run_dir
        with open(os.path.join(out, "manifest.json"), encoding="utf-8") as fh:
            man = json.load(fh)
        pruned = getattr(args, "pruned", [])
        ok_cases = [c for c in man["cases"] if c.get("ok")]
        bad = [c for c in man["cases"] if not c.get("ok")]
        errs = []
        for c in bad[:3]:
            if c.get("status") == "rejected":
                why = []
                for pn in (c.get("rejected_parts") or []):
                    why.append(pn + "." + "/".join(c["parts"][pn]["qc"]["failed"]))
                errs.append(f"{c['case']}: " + ",".join(why))
            else:
                errs.append(f"{c['case']}: {str(c.get('error'))[:100]}")
        res = {"ok": bool(ok_cases), "csv": self._rel(csv_path),
               "out_dir": self._rel(out),
               "n_ok": man["n_ok"], "n_rejected": man.get("n_rejected", 0),
               "n_fail": man["n_fail"], "n_parts": man.get("n_parts", 0),
               "elapsed_s": man["elapsed_s"],
               "mass_range_g": ([round(min(c["mass_est_g"] for c in ok_cases), 1),
                                 round(max(c["mass_est_g"] for c in ok_cases), 1)]
                                if ok_cases else None),
               "bbox_L_range_mm": ([round(min(c["bbox_mm"][0] for c in ok_cases), 1),
                                    round(max(c["bbox_mm"][0] for c in ok_cases), 1)]
                                   if ok_cases else None),
               "errors": errs,
               "pruned": pruned,
               "manifest": self._rel(os.path.join(out, "manifest.json"))}
        if not res["ok"]:
            res["error"] = (errs[0] if errs else "没有可建的样本")
        self.last_model = {"kind": "batch", **res}
        return res

    def fmt_batch(self, r: Dict) -> str:
        if not r.get("ok"):
            return f"❌ 批量建模失败：{r.get('error')}"
        lines = [f"✅ 批量建模完成：合格 {r['n_ok']}，QC 剔除 {r.get('n_rejected', 0)}，"
                 f"异常 {r['n_fail']}，用时 {r['elapsed_s']} s"]
        if r.get("mass_range_g"):
            lines.append(f"   质量范围 {r['mass_range_g'][0]:g}~{r['mass_range_g'][1]:g} g，"
                         f"包围盒长 {r['bbox_L_range_mm'][0]:g}~{r['bbox_L_range_mm'][1]:g} mm")
        lines.append(f"   零件：机身 + 机架分开导出，合格样本各 2 个 STEP"
                     f"（共 {2 * r['n_ok']} 个）；QC = isNull→isValid→Closed→体积→碎面→自交")
        if r.get("errors"):
            lines.append("   剔除/失败：" + "；".join(str(e)[:80] for e in r["errors"]))
        if r.get("pruned"):
            lines.append(f"   清理：已删除 {len(r['pruned'])} 个更早的运行目录（只保留最近 5 次）")
        lines.append(f"   产物：{r['out_dir']}/（每例 case_xxxx_body.step / _frame.step / params.json；"
                     f"索引 manifest.json）")
        return "\n".join(lines)

    def run_fea(self, run_dir: str = None, limit: int = 0,
                k: float = 1.5) -> Dict:
        """调 .venv_fea 里的批量仿真脚本，对机架算 u_max。"""
        root = os.path.join(self.out_root, "model_batch")
        if not run_dir:
            dirs = sorted(d for d in os.listdir(root)
                          if os.path.isdir(os.path.join(root, d))) if os.path.isdir(root) else []
            if not dirs:
                return {"ok": False, "error": "还没有建模批次，先建一批模型"}
            run_dir = os.path.join(root, dirs[-1])
        elif not os.path.isabs(run_dir):
            run_dir = os.path.join(ROOT, run_dir)
        man = os.path.join(run_dir, "manifest.json")
        if not os.path.exists(man):
            return {"ok": False, "error": f"找不到 manifest：{man}"}

        py = os.path.join(ROOT, ".venv_fea", "Scripts", "python.exe")
        script = os.path.join(ROOT, "fea", "run_frames_batch.py")
        if not os.path.exists(py):
            return {"ok": False, "error": "缺少 .venv_fea（需要 ansys-mapdl-core）"}
        env = dict(os.environ)
        env.pop("NOLICENSECHECK", None)      # 防止 MAPDL 落到 VERIFICATION 模式
        cmd = [py, script, "--manifest", man, "--k", str(k)]
        if limit:
            cmd += ["--limit", str(int(limit))]
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True,
                                  text=True, encoding="utf-8", errors="replace",
                                  timeout=7200)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "仿真超时（>2 h）"}
        res_path = os.path.join(run_dir, "fea_results.json")
        if not os.path.exists(res_path):
            return {"ok": False, "elapsed_s": round(time.time() - t0, 1),
                    "error": "仿真脚本没有产出结果：" + (proc.stdout or "")[-400:]}
        with open(res_path, encoding="utf-8") as fh:
            summ = json.load(fh)
        return {"ok": summ.get("n_ok", 0) > 0,
                "n_ok": summ.get("n_ok"), "n_fail": summ.get("n_fail"),
                "u_range": summ.get("u_max_mm"),
                "elapsed_s": summ.get("elapsed_s"),
                "csv": self._rel(summ.get("results_csv", "")),
                "run_dir": self._rel(run_dir),
                "error": (proc.stderr or "")[-300:] if proc.returncode and not summ.get("n_ok") else ""}

    def fmt_fea(self, r: Dict) -> str:
        if not r.get("ok"):
            return f"❌ 结构仿真没跑成：{r.get('error')}"
        u = r["u_range"]
        return "\n".join([
            f"✅ 机架静力仿真完成：成功 {r['n_ok']}，失败 {r['n_fail']}，用时 {r['elapsed_s']} s",
            f"   变形 u_max：{u['min']:.4g} ~ {u['max']:.4g} mm（中位 {u['median']:.4g}）",
            f"   结果：{r['csv']}（同目录 fea_results.json）",
        ])

    def _latest_model_run(self):
        root = os.path.join(self.out_root, "model_batch")
        best = None
        if not os.path.isdir(root):
            return None
        for base, _dirs, files in os.walk(root):
            if os.path.basename(base) != "models" or "u_avg_mm.npz" not in files:
                continue
            run = os.path.dirname(os.path.dirname(base))
            if not os.path.exists(os.path.join(run, "manifest.json")):
                continue
            score = ((2 if "surrogate_hybrid" in base else 1), os.path.getmtime(base))
            if best is None or score > best[0]:
                best = (score, run, base)
        return (best[1], best[2]) if best else None

    def _latest_fea_run(self, min_cases: int = 20):
        root = os.path.join(self.out_root, "model_batch")
        best = None
        if not os.path.isdir(root):
            return None
        for base, _dirs, files in os.walk(root):
            if "manifest.json" not in files or "fea_results.csv" not in files:
                continue
            p = os.path.join(base, "fea_results.csv")
            try:
                import csv as _csv
                n = sum(1 for r in _csv.DictReader(open(p, encoding="utf-8-sig"))
                        if str(r.get("ok", "")).lower() == "true")
            except Exception:  # noqa: BLE001
                continue
            if n < min_cases:
                continue
            m = os.path.getmtime(p)
            if best is None or m > best[0]:
                best = (m, base)
        return best[1] if best else None

    def run_optimization(self) -> Dict:
        """自动准备模型并跑 NSGA-II；u 按 15% 工程误差、LCB k=1.5 保守处理。"""
        py = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
        model = self._latest_model_run()
        fea_run = self._latest_fea_run()
        use_new_fea = False
        if fea_run:
            fea_m = os.path.getmtime(os.path.join(fea_run, "fea_results.csv"))
            if model is None or fea_m > os.path.getmtime(model[1]):
                use_new_fea = True
        if use_new_fea:
            run_dir = fea_run
            models_dir = os.path.join(run_dir, "surrogate_agent", "models")
        elif model:
            run_dir, models_dir = model
        else:
            return {"ok": False, "error": "还没有建模/仿真批次"}

        # 新 FEA 批次或模型缺失时，先训练代理
        if use_new_fea or not os.path.exists(os.path.join(models_dir, "u_avg_mm.npz")):
            cd = os.path.join(run_dir, "cd_empirical.csv")
            if not os.path.exists(cd):
                rc = subprocess.run([py, os.path.join(ROOT, "aero", "empirical_cd.py"),
                                     "--manifest", os.path.join(run_dir, "manifest.json")],
                                    cwd=ROOT, capture_output=True, text=True,
                                    encoding="utf-8", errors="replace", timeout=600)
                if rc.returncode:
                    return {"ok": False, "error": "经验 Cd 生成失败：" + (rc.stderr or "")[-300:]}
            models_dir = os.path.join(run_dir, "surrogate_agent", "models")
            cmd = [py, os.path.join(ROOT, "surrogate", "train_surrogate.py"),
                   "--manifest", os.path.join(run_dir, "manifest.json"),
                   "--empirical", "--cd-file", cd,
                   "--out", os.path.join(run_dir, "surrogate_agent"),
                   "--trend", "auto", "--accept-metric", "medape",
                   "--log-y", "auto", "--bounds-profile", "expanded",
                   "--cv-folds", "5", "--cv-repeats", "5", "--nugget", "0.01"]
            tr = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=3600)
            if tr.returncode:
                return {"ok": False, "error": "代理训练失败：" + (tr.stderr or "")[-400:]}

        out = os.path.join(run_dir, "optimization_agent")
        if not os.path.exists(models_dir):
            return {"ok": False, "error": f"模型目录不存在：{models_dir}"}
        lcb_k = float(self.workflow.get("lcb_k", 1.5))
        profile = self.workflow.get("bounds_profile", "expanded")
        cmd = [py, os.path.join(ROOT, "optimization", "nsga2.py"),
               "--manifest", os.path.join(run_dir, "manifest.json"),
               "--models", models_dir, "--out", out,
               "--pop", "150", "--gen", "200", "--lcb-k", str(lcb_k),
               "--bounds-profile", profile]
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=3600)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "优化超时（>1 h）"}
        meta_path = os.path.join(out, "pareto_front.json")
        if not os.path.exists(meta_path):
            return {"ok": False, "error": "优化没有产出 Pareto：" + (proc.stderr or "")[-400:]}
        meta = json.load(open(meta_path, encoding="utf-8"))
        return {"ok": True, "run_dir": self._rel(run_dir),
                "n_pareto": meta.get("n_front"), "objectives": meta.get("objectives"),
                "ranges": meta.get("objective_ranges"), "knee": meta.get("knee"),
                "lcb_k": meta.get("lcb_k"),
                "u_error_accept": float(self.workflow.get("u_error_accept", 0.15)),
                "pareto": self._rel(meta_path), "elapsed_s": round(time.time() - t0, 1)}

    def fmt_optimization(self, r: Dict) -> str:
        if not r.get("ok"):
            return f"❌ 优化没跑成：{r.get('error')}"
        k = r.get("knee", {})
        lines = [f"✅ 多目标优化完成：{r['n_pareto']} 个 Pareto 点，用时 {r['elapsed_s']} s",
                 f"   LCB k={r['lcb_k']}；u 误差按 {r['u_error_accept']*100:.0f}% 接受"]
        if k:
            lines.append(f"   knee：mass={k.get('mass_total_g')} g，u={k.get('u_avg_mm')} mm，"
                         f"Cd={k.get('Cd')}")
        lines.append(f"   结果：{r['pareto']}")
        return "\n".join(lines)

    def run_workflow(self, fixed=None, n=None) -> Dict:
        """异步提交全流程，返回 job_id；用 get_job 轮询。"""
        from workflow.jobs import start
        fx = dict(self.state.get("fixed") or {})
        for k, v in (fixed or {}).items():
            if k in BOUND and isinstance(v, (int, float)):
                fx[k] = float(v)
        nn = int(n or self.n)
        base = os.path.join(self.out_root, "..", "workflow",
                            time.strftime("%Y%m%d-%H%M%S"))
        fixed_s = ",".join(f"{k}={v}" for k, v in fx.items())
        cmd = [os.path.join(ROOT, ".venv", "Scripts", "python.exe"),
               os.path.join(ROOT, "workflow", "engine.py"),
               "--fixed", fixed_s or "L=300,D=60", "--n", str(nn),
               "--out-root", os.path.join(self.out_root, ".."),
               "--base-dir", base, "--max-rounds", "2",
               "--sampling-scheme", self.workflow.get("sampling_scheme", "legacy")]
        jid = start(cmd, name="workflow")
        return {"ok": True, "job_id": jid, "status": "running",
                "base": base, "n": nn,
                "message": "工作流已提交后台；用 get_job 轮询状态。"}

    def get_job(self, job_id: str) -> Dict:
        from workflow.jobs import status
        return status(job_id)

    def fmt_workflow(self, r: Dict) -> str:
        if r.get("job_id"):
            return (f"🚀 工作流已提交后台：{r['job_id']}\n"
                    f"   输出：{r.get('base')}\n   用 get_job 查询状态。")
        if not r.get("ok"):
            return (f"❌ 端到端工作流未通过：{r.get('base')}\n"
                    f"   最后一轮验证：{json.dumps(r.get('validation', {}), ensure_ascii=False)[:600]}")
        v = r.get("validation", {})
        pts = v.get("points", [])
        lines = [f"✅ 端到端工作流完成，轮次 {r.get('rounds')}",
                 f"   输出：{r.get('base')}"]
        for p in pts:
            lines.append(f"   {p['reason']}: u {p['u_err']:+.1f}% | mass {p['mass_err']:+.1f}%")
        return "\n".join(lines)

    def optimize_stage(self) -> str:
        return self.fmt_optimization(self.run_optimization())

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
                if missing:      # 参数不全：先采样补齐，绝不补默认值
                    return {"ok": False, "missing": missing,
                            "hint": "参数不全：先调 check_parameters 判断值本身是否矛盾；"
                                    "通过后调 run_sampling（定值固定、其余在上下限内采样），"
                                    "再用返回的 CSV 调 start_modeling 批量建模"}
                return self.build_one(merged, bool(args.get("export_stl")))
            if name == "start_modeling":
                # limit 不传 = 全部（与采样数量一致）；只有显式传了才限制
                return self.start_modeling(args.get("csv"), args.get("limit"))
            if name == "get_last_model":
                lm = self.last_model
                if not lm:
                    return {"ok": False, "error": "还没有建模过"}
                keys = ("kind", "mode", "fixed", "sampled", "design", "mass_g",
                        "bbox_mm", "constraints", "n_ok", "n_rejected", "n_fail",
                        "n_parts", "mass_range_g", "bbox_L_range_mm", "sampling",
                        "out_dir", "files", "elapsed_s", "csv")
                return {"ok": True, **{k: lm.get(k) for k in keys
                                       if lm.get(k) is not None}}
            if name == "run_fea":
                return self.run_fea(args.get("run_dir"),
                                    int(args.get("limit") or 0),
                                    float(args.get("k") or 1.5))
            if name == "run_optimization":
                return self.run_optimization()
            if name == "run_workflow":
                r = self.run_workflow(args.get("fixed"), args.get("n"))
                return {**r, "message": self.fmt_workflow(r)}
            if name == "get_job":
                return self.get_job(args.get("job_id", ""))
            if name in ("check_parameters", "run_sampling"):
                merged = self._combined(args.get("fixed"), args.get("ranges"))
                if name == "check_parameters":
                    dc = S.check_direct(merged["fixed"], merged["ranges"])
                    return {"ok": dc["verdict"] != "VIOLATED",
                            "verdict": dc["verdict"],
                            "fixed": merged["fixed"],
                            "violations": [{k: v.get(k) for k in
                                            ("tag", "tag_cn", "expr", "formula",
                                             "lhs", "rhs", "slack")}
                                           for v in dc["violated"]],
                            "hints": S.violation_hints(dc["violated"]),
                            "undecided_count": len(dc["undecided"]),
                            "message": S._direct_message(dc, merged["fixed"]).replace("**", "")}
                if args.get("n_samples"):
                    self.n = max(1, min(2000, int(args["n_samples"])))
                else:
                    free = max(1, 8 - len(merged["fixed"]))
                    self.n = max(1, min(2000, free * 40))
                # 采样成功后把参数落进 state（供下一轮沿用）
                r = S.run(raw_json={**merged, "n_samples": self.n}, n=self.n, seed=1,
                          out_dir=os.path.join(self.out_root, "sample"), quiet=True,
                          pipeline="main")
                self.last = r
                if not r.get("ok"):
                    return {"ok": False, "reason": r.get("reason"),
                            "violations": [{k: v.get(k) for k in
                                            ("tag", "tag_cn", "expr", "formula",
                                             "lhs", "rhs", "slack")}
                                           for v in (r.get("violations") or [])][:4],
                            "hints": r.get("hints") or [],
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
            last_err = None
            msg = None
            for _try in range(2):
                try:
                    msg, meta = lc.chat_tools(msgs, TOOLS, model=self.model, timeout=90)
                    break
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    time.sleep(1)
            if msg is None:
                raise RuntimeError(f"LLM 调用失败：{last_err}")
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

    def _fallback_workflow(self, text: str):
        """LLM 失败时的确定性兜底：解析 L/D/采 N，直接跑全流程。"""
        import re
        if not any(k in text for k in ("采", "建模", "优化", "全流程")):
            return None
        fixed = dict(self.state.get("fixed") or {})
        for key, pat in (("L", r"L\s*=\s*(\d+(?:\.\d+)?)"),
                         ("D", r"D\s*=\s*(\d+(?:\.\d+)?)")):
            m = re.search(pat, text, re.I)
            if m:
                fixed[key] = float(m.group(1))
        m = re.search(r"采\s*(\d+)", text)
        n = int(m.group(1)) if m else self.n
        if "L" not in fixed or "D" not in fixed:
            return None
        try:
            return self.run_workflow(fixed=fixed, n=n)
        except Exception:
            return None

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
        try:
            return self.turn_agent(text)
        except Exception as e:
            # LLM 超时/解析失败：用确定性引擎兜底，不再卡住
            fb = self._fallback_workflow(text)
            if fb is not None:
                return "⚠️ LLM 解析失败，已自动降级到确定性全流程。\n" + self.fmt_workflow(fb)
            msg = f"{type(e).__name__}: {str(e)[:220]}"
            hint = ""
            if "LLM_API_KEY" in msg or "需要" in msg:
                hint = "\n   检查 rag\\llm_key.txt 是否为空，或设 LLM_API_KEY 环境变量。"
            return f"❌ 这一轮没跑起来：{msg}{hint}"

    # ---------------------------------------------------------------- loop
    def repl(self) -> int:
        print("穿越机设计助手 · 对话入口（/help 看参数，/quit 退出）")
        print("提示：直接说人话即可，例如「轴距 250，臂厚 6，臂宽不超过 20，先采 240 个」")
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
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="out/chat")
    a = ap.parse_args(argv)
    ag = Agent(out_root=a.out, model=a.model)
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
