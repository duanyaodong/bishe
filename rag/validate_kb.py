# -*- coding: utf-8 -*-
"""
validate_kb.py —— 校验三个知识库 YAML 的结构与可执行性
================================================================================
检查项：
  ① YAML 能否解析
  ② 必填字段是否齐全
  ③ id 是否唯一
  ④ kb2 的 expr 能否在默认参数下求值（语法 + 变量名）
  ⑤ 条目统计

用法：
  .venv\\Scripts\\python.exe rag\\validate_kb.py
"""

import math
import os
import sys

import yaml

RAG = os.path.dirname(os.path.abspath(__file__))

REQUIRED = {
    "kb1_bounds.yaml": {
        "top": ["meta", "variables"],
        "item": ["id", "var", "name", "kind", "source", "applicable", "note"],
    },
    "kb2_constraints.yaml": {
        "top": ["meta", "constraints"],
        "item": ["id", "category", "name", "expr", "action", "applicable", "note"],
    },
    "kb3_diagnosis.yaml": {
        "top": ["meta"],
        "item": [],
    },
}

# 供 expr 求值用的名字
ENV = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
ENV.update({"sqrt": math.sqrt, "atan": math.atan, "degrees": math.degrees,
            "radians": math.radians, "clip": lambda v, a, b: max(a, min(b, v))})

# 默认设计点（用于 expr 求值）
DEFAULTS = dict(L=500.0, d=100.0, wheelbase=230.0, prop_d=127.0, t=2.0,
                a_ratio=0.225, c_ratio=0.175, n=2.0, arm_w=21.0, arm_t=15.0,
                nozzle_d=0.4, pad_d=28.0, ring_od=100.0,
                L_arm=65.0, rm=115.0, x_top=337.5, x_bottom=352.5,
                a=112.5, b=300.0, c=87.5,
                m_total=735.0, T_max_each=13.5, V_inner=200000.0,
                V_payload=120000.0, disc_load_max=120.0, min_b_ratio=0.10)


def check_file(name, path):
    errs = []
    try:
        doc = yaml.safe_load(open(path, encoding="utf-8"))
    except Exception as e:
        return None, [f"YAML 解析失败：{e}"]
    if doc is None:
        return None, ["文件为空"]
    for key in REQUIRED[name]["top"]:
        if key not in doc:
            errs.append(f"缺少顶层键 {key}")
    items = []
    for key in ("variables", "constraints", "mechanisms", "criteria",
                "pathologies", "failure_modes"):
        if isinstance(doc.get(key), list):
            items.extend([(key, it) for it in doc[key]])
    ids = set()
    for key, it in items:
        if not isinstance(it, dict):
            errs.append(f"{key} 下出现非字典条目")
            continue
        iid = it.get("id")
        if not iid:
            errs.append(f"{key} 有缺 id 的条目")
        elif iid in ids:
            errs.append(f"id 重复：{iid}")
        else:
            ids.add(iid)
        for f in REQUIRED[name]["item"]:
            if f not in it:
                errs.append(f"{iid or '?'} 缺字段 {f}")
    return (doc, items), errs


def check_exprs(doc):
    """对 kb2 的 expr 求值，检查语法与变量名。"""
    problems = []
    for it in doc.get("constraints", []):
        expr = it.get("expr")
        if not expr:
            continue
        env = dict(DEFAULTS)
        env.update(ENV)
        env.update(it.get("params") or {})
        try:
            val = eval(expr, {"__builtins__": {}}, env)   # noqa: S307
            if isinstance(val, bool):
                ok = "True" if val else "False"
            else:
                ok = f"{val:.4g}"
        except NameError as e:
            problems.append(f"{it['id']}: 未定义变量 {e}")
            continue
        except Exception as e:
            problems.append(f"{it['id']}: {type(e).__name__}: {e}")
            continue
        # 明显空缺的检查
        if "nan" in str(ok).lower():
            ok = "NaN?"
    return problems


def main() -> int:
    total_ok = True
    summary = {}
    for name in REQUIRED:
        path = os.path.join(RAG, name)
        if not os.path.exists(path):
            print(f"[缺失] {name}")
            total_ok = False
            continue
        res, errs = check_file(name, path)
        if res is None:
            print(f"[FAIL] {name}")
            for e in errs:
                print("   ", e)
            total_ok = False
            continue
        doc, items = res
        summary[name] = len(items)
        print(f"[OK]   {name:24s} 条目 {len(items):3d} 个", end="")
        if errs:
            print(f"  ⚠ {len(errs)} 个结构问题")
            for e in errs:
                print("        -", e)
            total_ok = False
        else:
            print("  结构完整")

        if name == "kb2_constraints.yaml":
            probs = check_exprs(doc)
            if probs:
                print(f"       expr 求值问题 {len(probs)} 个：")
                for p in probs:
                    print("        ·", p)
                total_ok = False
            else:
                print("       expr 全部可在默认点求值")

    print("\n条目合计：", sum(summary.values()))
    for k, v in summary.items():
        print(f"  {k:24s} {v}")
    print("\n校验结果：", "全部通过" if total_ok else "存在问题，见上")
    return 0 if total_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
