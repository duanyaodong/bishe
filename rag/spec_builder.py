# -*- coding: utf-8 -*-
"""
spec_builder.py —— 从「用户部分输入」生成完整的设计变量规格（含上下限）
================================================================================
职责（对应工作流第一步）：
  1. 用户给出一个或多个变量（值 或 值+上下限），以用户为准
  2. 其余变量由 LLM 依据 kb1_bounds 生成「取值范围 + 推荐初始值 + 理由」
  3. **程序做硬校验**：格式、物理上下限、kb2 的几何/工艺/性能约束
  4. 不合格 → 把错误回喂 LLM 重新生成（最多 N 次）
  5. 输出 spec.json（可被 doe.py 直接消费）

三类变量：
  fixed   L / d / wheelbase —— 一旦确定即为定值，只有 LLM 分析 Pareto 后
          发出显式指令才允许更改（本脚本不主动改）
  bounded a_ratio / c_ratio / n / arm_w / arm_t —— 需要上下限

用法：
  # 只给机身长（其余由 LLM 补全）
  .venv_fea\\Scripts\\python.exe rag\\spec_builder.py --input "L=500"

  # 给多个，其中一些带上下限
  .venv_fea\\Scripts\\python.exe rag\\spec_builder.py ^
      --input "L=500,d=100,wheelbase=230,arm_t=12-18,a_ratio=0.20-0.28"

  # 全给（不调 LLM）
  ... --input "L=500,d=100,wheelbase=230,a_ratio=0.15-0.30,c_ratio=0.15-0.30,n=1.5-2.5,arm_w=15-27,arm_t=10-20"
"""

import argparse
import json
import os
import re
import sys

import yaml

RAG = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(RAG)
sys.path.insert(0, RAG)

# ---------------------------------------------------------------- 变量定义
VARS = {
    "L":         dict(kind="fixed",   unit="mm", label="机身最大长度"),
    "d":         dict(kind="fixed",   unit="mm", label="机身最大直径"),
    "wheelbase": dict(kind="fixed",   unit="mm", label="轴距"),
    "a_ratio":   dict(kind="bounded", unit="-",  label="艏段长度比例系数 Ka",
                      kb=["BND-001", "BND-002", "BND-003", "BND-004",
                          "BND-064", "BND-066"],
                      hard=[0.05, 0.45], rec=[0.15, 0.30], default=0.225),
    "c_ratio":   dict(kind="bounded", unit="-",  label="艉段长度比例系数 Kc",
                      kb=["BND-010", "BND-011", "BND-061", "BND-062"],
                      hard=[0.05, 0.45], rec=[0.15, 0.30],
                      default=0.175),
    "n":         dict(kind="bounded", unit="-",  label="艏部形状指数 n",
                      kb=["BND-020", "BND-021", "BND-065"],
                      hard=[1.0, 4.0], rec=[1.50, 2.50],
                      default=2.0),
    "arm_w":     dict(kind="bounded", unit="mm", label="机臂宽度",
                      kb=["BND-030", "BND-031"],
                      hard=[8.0, 35.0], rec=[15.0, 27.0],
                      default=21.0),
    "arm_t":     dict(kind="bounded", unit="mm", label="机臂厚度",
                      kb=["BND-040", "BND-041"],
                      hard=[3.0, 40.0], rec=[10.0, 20.0],
                      default=15.0),
}
BOUNDED = [k for k, v in VARS.items() if v["kind"] == "bounded"]
FIXED = [k for k, v in VARS.items() if v["kind"] == "fixed"]


# ---------------------------------------------------------------- 知识库提示
def load_yaml(name):
    with open(os.path.join(RAG, name), encoding="utf-8") as f:
        return yaml.safe_load(f)


def kb_hints(var, seen=None):
    """取某变量相关的知识库条目，拼成给 LLM 的参考文本。

    v1.1 改动（配合 kb1 的适用域声明）：
      · 加入 applicable（适用条件）与 source（依据）—— 否则「文献来自水下」
        这类前提根本到不了 LLM 眼前，模型会跨场景套用
      · note 截断 220 → 400 字符，让「适用域提醒」不被腰斩
      · seen 集合去重：同一 id 挂在多个变量上时只输出一次
    """
    try:
        kb = load_yaml("kb1_bounds.yaml")
    except Exception:
        return ""
    ids = VARS[var].get("kb", [])
    lines = []
    for it in kb.get("variables", []):
        iid = it.get("id")
        if iid not in ids:
            continue
        if seen is not None:
            if iid in seen:
                continue
            seen.add(iid)
        note = " ".join(str(it.get("note", "")).split())
        app = " ".join(str(it.get("applicable", "")).split())
        src = " ".join(str(it.get("source", "")).split())
        block = [f"- [{iid}] {it.get('name')}"]
        if it.get("range") is not None:
            rng = it["range"]
            block.append(f"  推荐区间：{rng}（推荐值 {it.get('recommend')}）")
        if it.get("expr"):
            block.append(f"  判据：{it['expr']}")
        block.append(f"  适用：{app[:140]}")
        block.append(f"  说明：{note[:400]}")
        if src:
            block.append(f"  依据：{src[:120]}")
        lines.append("\n".join(block))
    return "\n".join(lines)


# ---------------------------------------------------------------- 输入解析
def parse_input(text):
    """解析 "L=500,d=100,arm_t=12-18,a_ratio=0.20-0.28" 这种输入。

    返回 (given, errors)。given[k] = {"value": v} 或 {"range": [lo, hi]}
    """
    given, errors = {}, []
    if not text:
        return given, errors
    for part in re.split(r"[,;\s]+", text.strip()):
        if not part:
            continue
        m = re.match(r"^(\w+)\s*=\s*(.+)$", part)
        if not m:
            errors.append(f"无法解析片段：“{part}”（应为 name=value 或 name=lo-hi）")
            continue
        k, v = m.group(1), m.group(2).strip()
        if k not in VARS:
            errors.append(f"未知变量 {k}（可选：{', '.join(VARS)}）")
            continue
        # [lo, hi] / lo-hi / 单值
        rng = re.match(r"^\[?\s*([-\d.eE]+)\s*[,~-]\s*([-\d.eE]+)\s*\]?$", v)
        if rng:
            try:
                lo, hi = float(rng.group(1)), float(rng.group(2))
            except ValueError:
                errors.append(f"{k} 的区间无法解析：{v}")
                continue
            given[k] = {"range": [lo, hi]}
        else:
            try:
                given[k] = {"value": float(v)}
            except ValueError:
                errors.append(f"{k} 的值不是数字：{v}")
    return given, errors


# ---------------------------------------------------------------- LLM 补全
PROMPT_COMPLETE = """你是穿越机结构设计参数生成器。请为下面缺失的参数给出【取值范围】和【推荐初始值】。

用户已确定的参数：
{given}

需要你补全的参数（必须全部给出）：
{missing}

参考知识库（取值范围必须落在其中，除非有充分理由）：
{hints}

输出要求：只输出 JSON，不要任何解释。格式：
{{
  "a_ratio": {{"range": [0.15, 0.30], "recommend": 0.225, "reason": "一句话"}},
  "c_ratio": {{"range": [0.15, 0.30], "recommend": 0.175, "reason": "一句话"}},
  "n":       {{"range": [1.5, 2.5],  "recommend": 2.0,   "reason": "一句话"}},
  "arm_w":   {{"range": [15, 27],    "recommend": 21.0,  "reason": "一句话"}},
  "arm_t":   {{"range": [10, 20],    "recommend": 15.0,  "reason": "一句话"}}
}}
注意：range 必须是 [下界, 上界]，下界小于上界，recommend 必须落在 range 内。
"""


def complete_with_llm(given, missing, model="deepseek-r1:7b", feedback=""):
    from llm_client import call_ollama, extract_json
    seen = set()
    hints = "\n".join(h for v in missing if (h := kb_hints(v, seen)))
    prompt = PROMPT_COMPLETE.format(
        given=json.dumps(given, ensure_ascii=False),
        missing=", ".join(f"{v}（{VARS[v]['label']}，{VARS[v]['unit']}）" for v in missing),
        hints=hints or "（无）")
    if feedback:
        prompt += f"\n\n上一次生成不合格，问题和修正要求如下：\n{feedback}\n请重新输出完整 JSON。"
    raw, sec, ev = call_ollama(prompt, model=model)
    obj = extract_json(raw)
    return obj, raw, sec


# ---------------------------------------------------------------- 硬校验
def validate(spec):
    """spec = {"fixed": {...}, "bounds": {...}, "recommend": {...}} → (ok, errors, warns)"""
    errs, warns = [], []
    fx, bd, rec = spec["fixed"], spec["bounds"], spec["recommend"]

    # 1) 固定值
    for k in FIXED:
        if k not in fx:
            errs.append(f"缺少固定参数 {k}")
            continue
        if not (fx[k] > 0):
            errs.append(f"{k}={fx[k]} 必须为正")
    if "L" in fx and "d" in fx and fx["d"] > 0:
        ld = fx["L"] / fx["d"]
        if not 3.0 <= ld <= 9.0:
            errs.append(f"细长比 L/d={ld:.2f} 超出合理区间 3~9（kb1 BND-052 建议 4~7）")
        elif not 4.0 <= ld <= 7.0:
            warns.append(f"细长比 L/d={ld:.2f} 接近边界（kb1 建议 4~7）")

    # 2) 区间合法性 + 硬边界
    for k in BOUNDED:
        if k not in bd:
            errs.append(f"缺少区间 {k}")
            continue
        lo, hi = bd[k]
        if not (lo < hi):
            errs.append(f"{k} 区间非法：[{lo}, {hi}]（下界须小于上界）")
            continue
        hlo, hhi = VARS[k]["hard"]
        if lo < hlo - 1e-9 or hi > hhi + 1e-9:
            errs.append(f"{k} 区间 [{lo}, {hi}] 超出物理/检索边界 [{hlo}, {hhi}]")
        rlo, rhi = VARS[k]["rec"]
        if hi < rlo or lo > rhi:
            errs.append(f"{k} 区间 [{lo}, {hi}] 与推荐区间 [{rlo}, {rhi}] 无交集")
        elif lo < rlo - 1e-9 or hi > rhi + 1e-9:
            warns.append(f"{k} 区间 [{lo}, {hi}] 略超出推荐区间 [{rlo}, {rhi}]")
        if k in rec and not (lo - 1e-9 <= rec[k] <= hi + 1e-9):
            errs.append(f"{k} 的推荐值 {rec[k]} 不在区间 [{lo}, {hi}] 内")

    # 3) 派生几何约束（与 kb1 BND-004 / BND-050 一致）
    if all(k in bd for k in ("a_ratio", "c_ratio")) and "L" in fx:
        ks = rec.get("a_ratio", sum(bd["a_ratio"]) / 2)
        kc = rec.get("c_ratio", sum(bd["c_ratio"]) / 2)
        b = fx["L"] * (1 - ks - kc)
        if b <= 0.10 * fx["L"]:
            errs.append(f"推荐值下等直段 b={b:.1f} mm ≤ 0.1L，机架无处安放（BND-004）")
        # 区间下界/上界组合的最坏情况
        if 1 - bd["a_ratio"][1] - bd["c_ratio"][1] < 0.10:
            warns.append("Ka 与 Kc 同时取上界时等直段会不足 0.1L，采样可能产生无效样本")

    # 4) 跨变量比值（kb2 STR-001）
    if all(k in bd for k in ("arm_w", "arm_t")):
        ta = rec.get("arm_t", sum(bd["arm_t"]) / 2)
        wa = rec.get("arm_w", sum(bd["arm_w"]) / 2)
        if wa > 0 and ta / wa < 0.30:
            warns.append(f"推荐臂厚宽比 {ta/wa:.2f} < 0.30，薄板失稳风险（kb2 STR-001）")

    # 5) 轴距与直径（kb1 BND-050，桨径按 5 寸）
    if "wheelbase" in fx and "d" in fx:
        min_wb = fx["d"] + 127.0
        if fx["wheelbase"] < min_wb:
            errs.append(f"轴距 {fx['wheelbase']} < d+桨径 = {min_wb}，桨叶会撞机身（BND-050）")

    return (len(errs) == 0), errs, warns


def apply_kb2(spec):
    """用 kb2 的 expr 在推荐值上跑一遍，返回违规清单。"""
    try:
        kb2 = load_yaml("kb2_constraints.yaml")
    except Exception:
        return []
    import math
    env = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
    env["clip"] = lambda v, a, b: max(a, min(b, v))
    env["sqrt"] = math.sqrt
    # 组装变量环境
    env.update(spec["fixed"])
    env.update({k: v for k, v in spec["recommend"].items()})
    env["t"] = 2.0
    env["prop_d"] = 127.0
    env["nozzle_d"] = 0.4
    env["pad_d"] = 28.0
    env["ring_od"] = spec["fixed"].get("d", 100.0)
    env["rm"] = spec["fixed"].get("wheelbase", 230.0) / 2
    L = spec["fixed"].get("L", 500.0)
    env["a"] = env.get("a_ratio", 0.225) * L
    env["c"] = env.get("c_ratio", 0.175) * L
    env["b"] = L - env["a"] - env["c"]
    env["L_arm"] = env["rm"] - spec["fixed"].get("d", 100.0) / 2
    env["m_total"] = 735.0
    env["T_max_each"] = 13.5
    env["V_inner"] = 200000.0
    env["V_payload"] = 120000.0
    env["disc_load_max"] = 120.0
    env["min_b_ratio"] = 0.10
    env["x_top"] = env["a"] + env["b"] - 0.2 * env["b"] - spec["recommend"].get("arm_t", 15.0)

    violations = []
    for it in kb2.get("constraints", []):
        expr = it.get("expr")
        if not expr or expr == "True":
            continue
        e = dict(env)
        e.update(it.get("params") or {})
        try:
            ok = bool(eval(expr, {"__builtins__": {}}, e))   # noqa: S307
        except Exception:
            continue          # 变量不全的条目跳过
        if not ok:
            violations.append(f"{it['id']} {it['name']}（{it.get('action')}）")
    return violations


# ---------------------------------------------------------------- 主流程
def build(user_input, model="deepseek-r1:7b", max_rounds=3, verbose=True):
    given, perr = parse_input(user_input)
    log = {"input": user_input, "given": given, "parse_errors": perr, "rounds": []}
    if not given:
        raise SystemExit("至少需要给出一个变量，例如 --input \"L=500\"")

    missing = [v for v in BOUNDED if v not in given]
    feedback = ""
    for rnd in range(1, max_rounds + 1):
        rec = dict(log["rounds"][-1] if log["rounds"] else {})
        rounds_info = {"round": rnd, "missing": missing}
        # 1) LLM 补全缺失的
        llm_out = {}
        if missing:
            if verbose:
                print(f"[第 {rnd} 轮] 让 LLM 补全 {missing} ...", flush=True)
            try:
                llm_out, raw, sec = complete_with_llm(given, missing, model, feedback)
                rounds_info["llm_seconds"] = sec
                rounds_info["llm_raw"] = raw[:2000]
            except Exception as e:
                feedback = f"你的输出无法解析为 JSON：{e}。请只输出 JSON。"
                rounds_info["llm_error"] = str(e)
                log["rounds"].append(rounds_info)
                continue

        # 2) 组装 spec
        fixed, bounds, recommend, source = {}, {}, {}, {}
        for k in FIXED:
            if k in given and "value" in given[k]:
                fixed[k] = given[k]["value"]
                source[k] = "user"
        for k in BOUNDED:
            if k in given:
                if "range" in given[k]:
                    bounds[k] = list(given[k]["range"])
                    dflt = VARS[k].get("default")
                    recommend[k] = (dflt if dflt is not None
                                    and bounds[k][0] <= dflt <= bounds[k][1]
                                    else sum(bounds[k]) / 2)
                else:
                    # 用户只给了值：以该值为中心、按 kb1 推荐宽度展开 ±20%
                    v = given[k]["value"]
                    rlo, rhi = VARS[k]["rec"]
                    width = (rhi - rlo) * 0.4
                    bounds[k] = [max(VARS[k]["hard"][0], v - width),
                                 min(VARS[k]["hard"][1], v + width)]
                    recommend[k] = v
                source[k] = "user"
            elif k in llm_out:
                item = llm_out[k]
                rng = item.get("range")
                if isinstance(rng, list) and len(rng) == 2:
                    bounds[k] = [float(rng[0]), float(rng[1])]
                    recommend[k] = float(item.get("recommend", sum(bounds[k]) / 2))
                    source[k] = "llm"
                    rounds_info.setdefault("llm_reason", {})[k] = item.get("reason", "")

        # 固定值缺失时用常识默认（并在 warn 里说明）
        defaults = {"L": 500.0, "d": 100.0, "wheelbase": 230.0}
        for k in FIXED:
            if k not in fixed:
                fixed[k] = defaults[k]
                source[k] = "default"

        spec = dict(fixed=fixed, bounds=bounds, recommend=recommend, source=source)
        ok, errs, warns = validate(spec)
        viol = apply_kb2(spec) if ok else []
        rounds_info.update(ok=ok, errors=errs, warnings=warns, kb2_violations=viol)
        log["rounds"].append(rounds_info)

        if ok:
            spec["validated"] = True
            spec["warnings"] = warns
            spec["kb2_violations"] = viol
            spec["attempts"] = rnd
            spec["source_note"] = ("fixed 值一经确定即锁定，仅当 LLM 分析 Pareto 后"
                                   "发出显式更改指令时才允许修改")
            log["spec"] = spec
            return spec, log

        feedback = "；".join(errs[:6])
        if verbose:
            print(f"[第 {rnd} 轮] 校验失败：{errs[:3]}", flush=True)

    log["ok"] = False
    log["errors"] = log["rounds"][-1].get("errors")
    return None, log


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help='例如 "L=500,d=100,arm_t=12-18"')
    ap.add_argument("--model", default="deepseek-r1:7b")
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--out", default="")
    ap.add_argument("--log", default="")
    args = ap.parse_args(argv)

    spec, log = build(args.input, model=args.model, max_rounds=args.max_rounds)
    out = args.out or os.path.join(ROOT, "out", "design_spec.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(spec if spec else log, f, ensure_ascii=False, indent=2)
    if args.log:
        with open(args.log, "w", encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False, indent=2)

    if spec:
        print("\n=== 生成的设计规格 ===")
        print("固定参数：", spec["fixed"])
        print("取值范围：")
        for k in BOUNDED:
            print(f"  {k:10s} [{spec['bounds'][k][0]:g}, {spec['bounds'][k][1]:g}]"
                  f"  推荐 {spec['recommend'][k]:g}   来源 {spec['source'][k]}")
        if spec["warnings"]:
            print("警告：", spec["warnings"])
        if spec["kb2_violations"]:
            print("kb2 约束提示：", spec["kb2_violations"])
        print(f"\n[写出] {out}")
        return 0
    print("\n[失败] 多轮重试后仍未生成合法规格")
    print(json.dumps(log.get("rounds")[-1], ensure_ascii=False, indent=2)[:1200])
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
