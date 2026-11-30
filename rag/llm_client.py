# -*- coding: utf-8 -*-
"""
llm_client.py —— 统一 LLM 入口（**默认云端 DeepSeek**，本地 ollama 仅作离线兜底）
================================================================================
设计要点：
  · 一个入口 call_ollama()，两种后端：OpenAI 兼容云 API / 本地 ollama
  · 默认后端 = 云端 deepseek-chat（优先级：--model > 环境变量 > rag/llm_config.json）
  · 云端强制 JSON 输出（response_format），失败自动降级重试
  · 解析失败时把错误回喂一次（自修复），最多重试 2 次
  · 保存原始响应，便于复查

用法：
  .venv_fea\\Scripts\\python.exe rag\\llm_client.py --digest out\\batch150\\iteration_digest.json
"""

import argparse
import json
import os
import re
import time

import requests

try:                                     # 同目录的规则加载器
    from system_prompt import build_messages, describe_messages, rule_stats
except Exception:                        # 极端情况下退化为不注入 system
    def build_messages(prompt, system=None, use_rule=True):
        return [{"role": "user", "content": prompt}]

    def describe_messages(msgs):
        return " / ".join(f"{m['role']} {len(m['content'])}" for m in msgs)

    def rule_stats(refresh=False):
        return {}

OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")

# ---------------------------------------------------------------- 一个入口，两种后端
# 切云 API 只需三个环境变量，所有调用方（sample_loop / experiment* / exp_boundary /
# nl_parse / spec_builder）零改动——它们都只调 call_ollama()。
#
#   $env:LLM_PROVIDER = "deepseek"      # 见下面的 PROVIDERS 表
#   $env:LLM_BASE_URL = "https://api.deepseek.com"    # 可省，用表里的默认
#   $env:LLM_API_KEY  = "sk-..."        # 必填（ollama 不需要）
#   $env:LLM_MODEL    = "deepseek-chat" # 也可用 --model 传
#
# 国内主流厂商都提供「OpenAI 兼容」端点，所以 kind="openai" 的一支通吃。
PROVIDERS = {
    "ollama":      {"kind": "ollama", "base": OLLAMA,
                    "model": "qwen2.5:7b"},
    "deepseek":    {"kind": "openai", "base": "https://api.deepseek.com",
                    "model": "deepseek-chat"},
    "moonshot":    {"kind": "openai", "base": "https://api.moonshot.cn/v1",
                    "model": "moonshot-v1-32k"},
    "zhipu":       {"kind": "openai", "base": "https://open.bigmodel.cn/api/paas/v4",
                    "model": "glm-4-plus"},
    "dashscope":   {"kind": "openai",
                    "base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                    "model": "qwen-max"},
    "siliconflow": {"kind": "openai", "base": "https://api.siliconflow.cn/v1",
                    "model": "deepseek-ai/DeepSeek-V3"},
    "openai":      {"kind": "openai", "base": "https://api.openai.com/v1",
                    "model": "gpt-4o-mini"},
}
# 默认后端：云端 DeepSeek（本地 ollama 需显式 LLM_PROVIDER=ollama 才用）
DEFAULT_MODEL = os.environ.get("LLM_MODEL") or PROVIDERS["deepseek"]["model"]

# 项目级默认后端：rag/llm_config.json（不含密钥，密钥只走环境变量）
# 优先级：命令行 --model > 环境变量 > 本文件 > 内置默认（云端 deepseek）
_CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "llm_config.json")


def _load_cfg() -> dict:
    try:
        with open(_CFG_PATH, encoding="utf-8-sig") as f:
            return json.load(f)
    except Exception:
        return {}

# 上下文预算：num_ctx 由「规则 + prompt」长度自动决定，避免规则把上下文挤爆
CTX_TIERS = (8192, 16384, 32768)


def resolve_backend(model=None) -> dict:
    """决定这次请求打到哪儿。

    优先级：命令行 model > 环境变量 > rag/llm_config.json > 内置默认（云端 deepseek）
    密钥只从环境变量 LLM_API_KEY 读，绝不写进配置文件。
    """
    cfg_file = _load_cfg()
    name = (os.environ.get("LLM_PROVIDER")
            or cfg_file.get("provider") or "deepseek").strip().lower()
    cfg = dict(PROVIDERS.get(name) or PROVIDERS["openai"])
    return {
        "name": name,
        "kind": cfg["kind"],
        "base": (os.environ.get("LLM_BASE_URL") or cfg_file.get("base_url")
                 or cfg["base"]).rstrip("/"),
        "key": os.environ.get("LLM_API_KEY") or "",
        "model": (model or os.environ.get("LLM_MODEL") or cfg_file.get("model")
                  or cfg["model"]),
    }

PROMPT = """你是穿越机结构优化专家。下面是一个四旋翼穿越机的第 {rnd} 轮迭代摘要。

设计变量：Ka(艏段比例) Kc(艉段比例) n(艏部饱满度) arm_w(臂宽) arm_t(臂厚)
优化目标：最小质量 mass_g、最小最大位移 u_mm
约束：最大应力 sigma_mpa 不超过 {allow} MPa

[第 {rnd} 轮摘要]
{digest}

任务：分析这轮结果，给出第 {nxt} 轮的调整建议。

分析时必须注意：
1. 若 PCA 第一主成分解释超过 90%，说明目标空间维度不足
2. 若某约束裕度接近 1（如 sigma_vs_allow>0.95），说明该约束没有起作用
3. 若某变量的代理模型 R2 偏低（<0.9），说明该响应预测不可靠
4. 若 arm_t 与质量的相关系数很高，说明臂厚主导质量

【关键规则：相关系数的正负含义完全不同，必须区分】
- 相关系数为**正**且 |r| > 0.95（例如 u↔sigma = +0.94）：
  两个目标同向变化，是**冗余**，可以合并成一个目标。
- 相关系数为**负**且 |r| > 0.8（例如 mass↔u = -0.878）：
  一个变好另一个变差，是真实的**权衡关系（trade-off）**，这是多目标优化的核心价值，
  **两个目标必须都保留，绝对不可以合并或删除**。
- 合并目标时：只删除被合并掉的那一个，保留合并后的新指标。不可以把两个都删。
- 任何情况下，优化目标数量不得少于 2 个。删除目标的建议必须说明保留哪几个。

输出要求（只输出 JSON，不要解释文字）：
{{
  "diagnosis": [
    {{"finding": "一句话结论", "cite": {{"字段名": 实际数值}}}}
  ],
  "changes": [
    {{"type": "bounds", "target": "arm_t", "value": [8, 20], "reason": "理由", "cite": {{"字段名": 数值}}}},
    {{"type": "objective", "action": "merge|add|remove", "target": "...", "reason": "...", "cite": {{}}}},
    {{"type": "samples", "target": "n", "value": 200, "reason": "...", "cite": {{}}}}
  ],
  "expected_effect": "预期效果一句话",
  "confidence": "high|medium|low",
  "kept_objectives": ["合并/删除后仍然保留的目标名列表，至少 2 个"]
}}
"""


def _pick_num_ctx(msgs, reserve: int = 1200) -> int:
    """按「rule + prompt 估算 token + 输出预留」挑最小够用的上下文档。

    系数按实测标定：qwen2.5 + 中文规则混排时约 **1.5 字符/token**
    （实测 7506 字符 → prompt_eval_count 4866）。早期用 2 字符/token 会低估约 30%，
    导致规则把 8192 档挤爆而静默截断。
    """
    total = sum(len(m.get("content") or "") for m in msgs)
    need = int(total / 1.5) + reserve
    for tier in CTX_TIERS:
        if tier >= need:
            return tier
    return CTX_TIERS[-1]


def _call_ollama_native(messages, model, fmt, temperature, num_ctx, timeout):
    r = requests.post(f"{OLLAMA}/api/chat",
                      json={"model": model, "messages": messages,
                            "stream": False,
                            "format": (fmt or None),
                            "options": {"temperature": temperature,
                                        "num_ctx": num_ctx}},
                      timeout=timeout)
    r.raise_for_status()
    data = r.json()
    return (data.get("message", {}).get("content", ""),
            data.get("eval_count"),
            {"prompt_tokens": data.get("prompt_eval_count"),
             "completion_tokens": data.get("eval_count")})


# 记住「哪些模型在 json 模式下会被截断」：推理模型实测会先把 max_tokens 烧在
# reasoning 上，finish_reason=length、content 为空。第一次失败后就不再尝试，
# 否则每轮都要多打一次 API（实测 v4-pro 每轮 70s → 150s）。
_JSON_MODE_PREF: dict = {}


def _call_openai_compat(messages, model, fmt, temperature, timeout,
                        key, base, max_tokens=8192, retries=2):
    """OpenAI 兼容的 /chat/completions（DeepSeek / Kimi / GLM / 通义 / 硅基流动 通用）。

    四个兼容性处理（都是实测踩出来的）：
      · json 模式先带 response_format；厂商不支持（400）就自动去掉重发。
      · **推理模型在 json 模式下会把输出预算烧在思考上**：实测 deepseek-v4-pro
        带 response_format 时 finish_reason="length"、reasoning_tokens=8192、
        content 为空；去掉 response_format 后 45s 就吐回干净 JSON。
        所以一旦发现被截断/正文为空，自动降级为「无 response_format + 靠提示词约束」。
      · 正文为空但有 reasoning_content：先尝试从 reasoning 里抠 JSON（标记 from_reasoning）。
      · 429 / 5xx 退避重试。
    """
    url = f"{base}/chat/completions"
    body = {"model": model, "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens, "stream": False}
    if fmt == "json" and _JSON_MODE_PREF.get(model, True):
        body["response_format"] = {"type": "json_object"}
    attempts = 0
    while attempts < 6:
        attempts += 1
        try:
            r = requests.post(url, json=body, timeout=timeout,
                              headers={"Authorization": f"Bearer {key}",
                                       "Content-Type": "application/json"})
        except requests.RequestException as e:
            if attempts <= retries:
                time.sleep(2.0 * attempts)
                continue
            raise
        if r.status_code == 400 and "response_format" in body:
            body.pop("response_format", None)
            continue
        if r.status_code in (429, 500, 502, 503, 504) and attempts <= retries:
            time.sleep(2.0 * attempts)
            continue
        if r.status_code >= 400:
            detail = ""
            try:
                detail = (r.text or "")[:300].replace("\n", " ")
            except Exception:
                pass
            raise requests.HTTPError(
                f"{r.status_code} {r.reason} :: {detail}", response=r)

        data = r.json()
        ch = (data.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        finish = ch.get("finish_reason")
        usage = data.get("usage") or {}

        if (finish == "length" or not content.strip()) and "response_format" in body:
            _JSON_MODE_PREF[model] = False         # 记住：这个模型别用 json 模式
            body.pop("response_format", None)      # 降级：交给提示词约束 JSON
            continue
        from_reasoning = False
        if not content.strip() and reasoning:
            content, from_reasoning = reasoning, True

        return (content, usage.get("completion_tokens"),
                {"prompt_tokens": usage.get("prompt_tokens"),
                 "completion_tokens": usage.get("completion_tokens"),
                 "reasoning_tokens": (usage.get("completion_tokens_details")
                                      or {}).get("reasoning_tokens"),
                 "finish_reason": finish,
                 "json_mode": "response_format" in body,
                 "from_reasoning": from_reasoning})
    raise RuntimeError("请求失败：多次降级后仍未拿到有效响应")


def chat_tools(messages, tools, model=None, temperature=0.2, timeout=300,
               max_tokens=4096, tool_choice="auto", retries=2):
    """OpenAI 兼容的 **tool calling** 单轮调用（DeepSeek / Kimi / GLM 等通用）。

    只负责"发一次请求、拿回 assistant 消息"；要不要继续循环由调用方决定。
    返回：(message_dict, meta)
        message_dict = {"role": "assistant", "content": str|None,
                        "tool_calls": [ {id, type, function:{name, arguments}} ] }
    """
    be = resolve_backend(model)
    if be["kind"] != "openai":
        raise RuntimeError("tool calling 需要 OpenAI 兼容的云端后端"
                           f"（当前是 {be['name']}/{be['kind']}）")
    if not be["key"]:
        raise RuntimeError('云端后端需要 LLM_API_KEY。示例：\n'
                           '  $env:LLM_PROVIDER="deepseek"\n'
                           '  $env:LLM_API_KEY="sk-..."\n')
    url = f"{be['base']}/chat/completions"
    body = {"model": be["model"], "messages": messages,
            "temperature": temperature, "max_tokens": max_tokens,
            "stream": False, "tools": tools}
    if tool_choice:
        body["tool_choice"] = tool_choice
    attempts = 0
    while attempts < 6:
        attempts += 1
        try:
            r = requests.post(url, json=body, timeout=timeout,
                              headers={"Authorization": f"Bearer {be['key']}",
                                       "Content-Type": "application/json"})
        except requests.RequestException:
            if attempts <= retries:
                time.sleep(2.0 * attempts)
                continue
            raise
        if r.status_code in (429, 500, 502, 503, 504) and attempts <= retries:
            time.sleep(2.0 * attempts)
            continue
        if r.status_code >= 400:
            detail = ""
            try:
                detail = (r.text or "")[:300].replace("\n", " ")
            except Exception:
                pass
            raise requests.HTTPError(f"{r.status_code} {r.reason} :: {detail}",
                                     response=r)
        data = r.json()
        ch = (data.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        usage = data.get("usage") or {}
        msg.setdefault("role", "assistant")
        msg.setdefault("content", None)
        if msg.get("tool_calls"):
            msg.setdefault("content", None)
        return msg, {"model": be["model"],
                     "prompt_tokens": usage.get("prompt_tokens"),
                     "completion_tokens": usage.get("completion_tokens"),
                     "finish_reason": ch.get("finish_reason")}
    raise RuntimeError("tool calling 请求失败：多次重试后仍无有效响应")


def call_ollama(prompt, model=None, fmt="json", temperature=0.2,
                num_ctx=None, timeout=300, system=None, use_rule=True,
                return_meta=False, max_tokens=8192):
    """统一入口：本地 ollama 或 OpenAI 兼容云 API（由 LLM_PROVIDER 决定）。

    system / use_rule：
        默认把 rag/rule.md 作为**第一条 system 消息**拼在最前面；
        传 system="..." 可覆盖内容，use_rule=False 可关闭（例如纯格式转换任务）。
    num_ctx（仅 ollama）：
        None = 按「规则 + prompt」长度自动选 8192 / 16384 / 32768。
    max_tokens（仅云 API）：输出上限，默认 4096。
    返回契约与旧版完全一致：(content, 秒数, 输出 token[, meta])
    """
    be = resolve_backend(model)
    messages = build_messages(prompt, system=system, use_rule=use_rule)
    t0 = time.time()

    if be["kind"] == "ollama":
        if num_ctx is None:
            num_ctx = _pick_num_ctx(messages)
        content, out_tok, raw = _call_ollama_native(
            messages, be["model"], fmt, temperature, num_ctx, timeout)
    else:
        if not be["key"]:
            raise RuntimeError(
                "云端后端需要 LLM_API_KEY。示例：\n"
                '  $env:LLM_PROVIDER="deepseek"\n'
                '  $env:LLM_API_KEY="sk-..."\n'
                '  $env:LLM_MODEL="deepseek-chat"')
        content, out_tok, raw = _call_openai_compat(
            messages, be["model"], fmt, temperature, timeout,
            be["key"], be["base"], max_tokens=max_tokens)
    elapsed = round(time.time() - t0, 1)

    if return_meta:
        return content, elapsed, out_tok, {
            "provider": be["name"], "model": be["model"], "base": be["base"],
            "num_ctx": (num_ctx if be["kind"] == "ollama" else None),
            "messages": describe_messages(messages),
            "system_chars": sum(len(m["content"]) for m in messages
                                if m["role"] == "system"),
            "prompt_tokens": raw.get("prompt_tokens"),
            "completion_tokens": raw.get("completion_tokens"),
            "reasoning_tokens": raw.get("reasoning_tokens"),
            "finish_reason": raw.get("finish_reason"),
            "json_mode": raw.get("json_mode"),
            "from_reasoning": raw.get("from_reasoning"),
        }
    return content, elapsed, out_tok


def extract_json(text):
    """从模型输出里抠出 JSON 对象（R1 可能带思考过程或 markdown 围栏）。"""
    if not text:
        raise ValueError("空响应")
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        return json.loads(t)
    except Exception:
        pass
    # 找第一个 { 到配对的 }
    start = t.find("{")
    if start < 0:
        raise ValueError("响应里没有 JSON")
    depth = 0
    for i in range(start, len(t)):
        if t[i] == "{":
            depth += 1
        elif t[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(t[start:i + 1])
    raise ValueError("JSON 不完整")


def analyze(digest, round_no=1, model=None, sigma_allow=20.0,
            retries=2, out_path=None, use_rule: bool = True):
    ds = json.dumps(digest, ensure_ascii=False, separators=(",", ":"))
    prompt = PROMPT.format(rnd=round_no, nxt=round_no + 1, digest=ds,
                           allow=sigma_allow)
    rs = rule_stats()
    log = {"model": model, "round": round_no,
           "prompt_chars": len(prompt), "attempts": [],
           "system_rule": {"path": rs.get("path"), "chars": rs.get("chars"),
                           "est_tokens": rs.get("est_tokens"),
                           "enabled": bool(use_rule)}}
    for k in range(retries + 1):
        content, sec, ev, meta = call_ollama(prompt, model=model,
                                             use_rule=use_rule,
                                             return_meta=True)
        rec = {"attempt": k + 1, "seconds": sec, "eval_count": ev,
               "chars": len(content), "raw": content, "ctx": meta}
        try:
            obj = extract_json(content)
            rec["parsed"] = True
            log["attempts"].append(rec)
            log["result"] = obj
            log["ok"] = True
            break
        except Exception as e:
            rec["parsed"] = False
            rec["error"] = str(e)
            log["attempts"].append(rec)
            # 把错误回喂，要求只输出 JSON
            prompt = (prompt + f"\n\n你上一次的输出无法解析为 JSON（{e}）。"
                      f"请只输出一个合法的 JSON 对象，不要任何解释文字。")
    else:
        log["ok"] = False

    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False, indent=2)
    return log


def probe(model=None, timeout=60) -> int:
    """最小连通性测试：发一句「只输出 JSON」，打印后端、用量与解析结果。"""
    be = resolve_backend(model)
    print(f"[后端] {be['name']}  kind={be['kind']}")
    print(f"[地址] {be['base']}")
    print(f"[模型] {be['model']}")
    print(f"[密钥] {'已设置（%d 位）' % len(be['key']) if be['key'] else '未设置'}")
    if be["kind"] == "ollama":
        try:
            r = requests.get(f"{be['base']}/api/tags", timeout=5)
            names = [m.get("name") for m in r.json().get("models", [])]
            print(f"[服务] 在线  本地模型：{names}")
        except Exception as e:
            print(f"[服务] 离线：{e}")
            return 1
    try:
        content, sec, tok, meta = call_ollama(
            '只输出一个 JSON：{"ok":true}', model=be["model"],
            timeout=timeout, use_rule=False, return_meta=True)
    except Exception as e:
        print(f"[请求] 失败：{type(e).__name__}: {e}")
        return 1
    print(f"[请求] {sec}s  输出 {tok} token  prompt {meta.get('prompt_tokens')} token")
    print(f"[响应] {(content or '')[:200]}")
    try:
        extract_json(content)
        print("[解析] JSON 正常")
        return 0
    except Exception as e:
        print(f"[解析] 失败：{e}")
        return 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="LLM 统一入口（ollama / OpenAI 兼容云 API）")
    ap.add_argument("--digest", default="", help="迭代摘要 JSON；不给则只做连通性测试")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--model", default=None)
    ap.add_argument("--sigma-allow", type=float, default=20.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--probe", action="store_true", help="只测连通性")
    args = ap.parse_args(argv)

    if args.probe or not args.digest:
        return probe(args.model)

    digest = json.load(open(args.digest, encoding="utf-8"))
    out = args.out or args.digest.replace("iteration_digest.json",
                                          f"llm_response_round{args.round}.json")
    log = analyze(digest, round_no=args.round, model=args.model,
                  sigma_allow=args.sigma_allow, out_path=out)

    print(f"[模型] {log['model']}   prompt {log['prompt_chars']} 字符")
    for a in log["attempts"]:
        print(f"[尝试 {a['attempt']}] {a['seconds']}s  {a['chars']} 字符  "
              f"解析{'成功' if a['parsed'] else '失败 ' + a.get('error', '')}")
    if log.get("ok"):
        print("\n[解析结果]")
        print(json.dumps(log["result"], ensure_ascii=False, indent=2))
    else:
        print("\n[失败] 模型输出无法解析，原始响应已保存")
        print(log["attempts"][-1]["raw"][:800])
    print(f"\n[保存] {out}")
    return 0 if log.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
