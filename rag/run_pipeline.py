# -*- coding: utf-8 -*-
"""
run_pipeline.py —— 自然语言需求 → 一键跑完整流程
================================================================================
你只需说一句需求，剩下全部自动：

  需求文本
   ① nl_parse      自然语言 → 结构化变量 + 机型倾向
   ② spec_builder  LLM 补全缺失变量 + 代码校验 + 不合格重试
   ③ doe           最优拉丁超立方采样
   ④ batch_geo     批量建模（7 子模型）+ 质量表
   ⑤ batch_solve   SCDM 转 Parasolid + PyMAPDL 批量静力
   ⑥ fit_kriging   Kriging 代理模型 + LOO 验证
   ⑦ make_digest   解集摘要（程序算指标）
   ⑧ llm_client    LLM 解读 → 下一轮方向建议

用法：
  # 完整跑
  .venv\\Scripts\\python.exe rag\\run_pipeline.py ^
      --text "竞速型5寸穿越机，机身长500，机臂不要太厚" --n 150 --out out\\run01

  # 只跑到建模（调试）
  ... --only nl,spec,doe,geo

  # 跳过已完成的步骤
  ... --skip fea,proxy

依赖：ollama 服务在 127.0.0.1:11434 上跑着（模型 deepseek-r1:7b）
"""

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
VENV_FEA = os.path.join(ROOT, ".venv_fea", "Scripts", "python.exe")
RAG = os.path.join(ROOT, "rag")
FEA = os.path.join(ROOT, "fea")

ALL_STEPS = ["nl", "spec", "doe", "geo", "fea", "proxy", "digest", "llm"]


def call(py, script, args, cwd=ROOT, timeout=3600):
    cmd = [py, script] + args
    t0 = time.time()
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True,
                       text=True, encoding="utf-8", errors="replace",
                       timeout=timeout)
    return dict(ok=p.returncode == 0, seconds=round(time.time() - t0, 1),
                code=p.returncode,
                out=(p.stdout or "")[-3000:], err=(p.stderr or "")[-2000:])


def step_nl(text, out_dir, model):
    log = os.path.join(out_dir, "nl_parsed.json")
    r = call(VENV, os.path.join(RAG, "nl_parse.py"),
             ["--text", text, "--model", model, "--out", log])
    if not r["ok"]:
        return r, None
    d = json.load(open(log, encoding="utf-8"))
    return r, d


def step_spec(input_str, out_dir, model):
    spec = os.path.join(out_dir, "design_spec.json")
    r = call(VENV, os.path.join(RAG, "spec_builder.py"),
             ["--input", input_str, "--model", model, "--out", spec,
              "--log", os.path.join(out_dir, "spec_log.json")])
    return r, spec


def step_doe(spec, n, out_dir):
    doe_dir = os.path.join(out_dir, "doe")
    os.makedirs(doe_dir, exist_ok=True)
    samples = os.path.join(doe_dir, "samples.csv")
    r = call(VENV, os.path.join(ROOT, "doe.py"),
             ["--n", str(n), "--spec", spec, "--out", samples])
    return r, samples


def step_geo(samples, batch_dir):
    r = call(VENV, os.path.join(FEA, "batch_geo.py"),
             ["--samples", samples, "--out", batch_dir])
    return r, batch_dir


def step_fea(batch_dir):
    r = call(VENV_FEA, os.path.join(FEA, "batch_solve.py"),
             ["--batch", batch_dir], timeout=7200)
    return r, batch_dir


def step_proxy(batch_dir):
    r = call(VENV_FEA, os.path.join(FEA, "fit_kriging.py"),
             ["--batch", batch_dir])
    return r, batch_dir


def step_digest(batch_dir, rnd=1):
    out = os.path.join(batch_dir, "iteration_digest.json")
    r = call(VENV_FEA, os.path.join(RAG, "make_digest.py"),
             ["--batch", batch_dir, "--round", str(rnd), "--out", out])
    return r, out


def step_llm(digest, rnd=1):
    out = digest.replace("iteration_digest.json", f"llm_response_round{rnd}.json")
    r = call(VENV_FEA, os.path.join(RAG, "llm_client.py"),
             ["--digest", digest, "--round", str(rnd), "--out", out])
    return r, out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True, help="自然语言需求")
    ap.add_argument("--n", type=int, default=150, help="采样数（默认 150）")
    ap.add_argument("--out", default="out/run01", help="批次输出目录")
    ap.add_argument("--model", default="deepseek-r1:7b")
    ap.add_argument("--only", default="", help="只跑这些步骤，逗号分隔")
    ap.add_argument("--skip", default="", help="跳过这些步骤")
    args = ap.parse_args(argv)

    only = {s.strip() for s in args.only.split(",") if s.strip()} or set(ALL_STEPS)
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    steps = [s for s in ALL_STEPS if s in only and s not in skip]

    out_dir = os.path.abspath(args.out)
    batch_dir = os.path.join(out_dir, "batch")
    os.makedirs(batch_dir, exist_ok=True)
    # 放一个批次说明
    json.dump({"requirement": args.text, "n_samples": args.n, "model": args.model,
               "started": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(os.path.join(out_dir, "run_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("=" * 78)
    print(f"需求：{args.text}")
    print(f"输出：{out_dir}")
    print(f"步骤：{' → '.join(steps)}")
    print("=" * 78)

    state = {}
    t_all = time.time()

    def do(name, fn, *a, **kw):
        print(f"\n[{name}] 开始 ...", flush=True)
        r, val = fn(*a, **kw)
        flag = "OK " if r["ok"] else "ERR"
        print(f"[{name}] {flag} {r['seconds']}s", flush=True)
        if not r["ok"]:
            tail = (r["out"] + "\n" + r["err"]).strip().splitlines()
            for line in tail[-8:]:
                print("   ", line)
        return r, val

    # 1) 自然语言解析
    parsed = None
    if "nl" in steps:
        r, d = do("nl", step_nl, args.text, out_dir, args.model)
        if not r["ok"]:
            return 1
        parsed = d["result"]
        print(f"     提取 {parsed['extracted']}，倾向 {parsed['intent']}")

    # 2) 规格
    spec_path = os.path.join(out_dir, "design_spec.json")
    if "spec" in steps:
        if parsed is None:
            if os.path.exists(os.path.join(out_dir, "nl_parsed.json")):
                parsed = json.load(open(os.path.join(out_dir, "nl_parsed.json"),
                                        encoding="utf-8"))["result"]
            else:
                print("[spec] 缺少 nl 结果，跳过")
                return 1
        # 用 nl_parse 的转换函数拼输入串
        sys.path.insert(0, RAG)
        from nl_parse import to_input_string
        inp = to_input_string(parsed)
        print(f"     转成 spec 输入：{inp}")
        r, spec_path = do("spec", step_spec, inp, out_dir, args.model)
        if not r["ok"]:
            return 1

    # 3) 采样
    samples = os.path.join(out_dir, "doe", "samples.csv")
    if "doe" in steps:
        if not os.path.exists(spec_path):
            print("[doe] 缺少 design_spec.json，跳过")
            return 1
        r, samples = do("doe", step_doe, spec_path, args.n, out_dir)
        if not r["ok"]:
            return 1

    # 4) 几何
    if "geo" in steps:
        if not os.path.exists(samples):
            print(f"[geo] 缺少 {samples}，跳过")
            return 1
        r, _ = do("geo", step_geo, samples, batch_dir)
        if not r["ok"]:
            return 1

    # 5) 有限元
    if "fea" in steps:
        r, _ = do("fea", step_fea, batch_dir)
        if not r["ok"]:
            return 1

    # 6) 代理模型
    if "proxy" in steps:
        r, _ = do("proxy", step_proxy, batch_dir)

    # 7) 摘要
    digest = os.path.join(batch_dir, "iteration_digest.json")
    if "digest" in steps:
        r, digest = do("digest", step_digest, batch_dir, 1)

    # 8) LLM 解读
    if "llm" in steps:
        if not os.path.exists(digest):
            print("[llm] 缺少 digest，跳过")
        else:
            r, resp = do("llm", step_llm, digest, 1)
            if r["ok"]:
                try:
                    d = json.load(open(resp, encoding="utf-8"))
                    print("\n=== LLM 的下一轮建议 ===")
                    print(json.dumps(d.get("result", {}), ensure_ascii=False, indent=2)[:2500])
                except Exception as e:
                    print(f"[llm] 读取结果失败：{e}")

    print("\n" + "=" * 78)
    print(f"全流程完成，用时 {time.time()-t_all:.0f} s")
    print(f"产物目录：{out_dir}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
