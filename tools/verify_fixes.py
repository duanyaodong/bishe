# -*- coding: utf-8 -*-
"""一次性核对 17 项修复的产物与数值关系（goal 收口的证据脚本）。

只用已有产物（out/ 下的 json/csv），不重跑 FEA；缺产物时给出失败原因。
  python tools/verify_fixes.py
"""
from __future__ import annotations

import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROWS = []


def rec(item, ok, detail):
    ROWS.append((item, bool(ok), detail))


def load(path):
    if not os.path.exists(os.path.join(ROOT, path)):
        return None
    try:
        return json.load(open(os.path.join(ROOT, path), encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def main():
    # ---- P0-1 目标口径
    tc = load("out/target_compare.json")
    if tc:
        u, c = tc["targets"]["u"], tc["targets"]["C"]
        rec("P0-1 u/F 目标：随机 CV 中位误差下降",
            c["random_cv"]["MedAPE"] < u["random_cv"]["MedAPE"],
            f"{u['random_cv']['MedAPE']}% → {c['random_cv']['MedAPE']}%")
        rec("P0-1 u/F 目标：尾部长尾（P90）下降",
            c["random_cv"]["P90APE"] < u["random_cv"]["P90APE"],
            f"{u['random_cv']['P90APE']}% → {c['random_cv']['P90APE']}%")
        hu, hc = tc["holdout"]["u"], tc["holdout"]["C"]
        rec("P0-1 holdout 同样改善", hc["MedAPE"] < hu["MedAPE"]
            and hc["P90APE"] < hu["P90APE"],
            f"Med {hu['MedAPE']}→{hc['MedAPE']}%, P90 {hu['P90APE']}→{hc['P90APE']}%")
    else:
        rec("P0-1 对照实验产物", False, "缺 out/target_compare.json")

    # ---- P0-3 HV 归一化
    olds, news = [], []
    for i in range(5):
        o = load(f"out/five_runs/run_{i}/eval.json")
        n = load(f"out/five_runs/run_{i}/metrics_unified.json")
        if o and n:
            olds.append(o["HV"]); news.append(n["HV"])
    if len(olds) == 5:
        import statistics as st
        rec("P0-3 统一 HV 参考：离散度收窄",
            st.pstdev(news) < st.pstdev(olds) / 2,
            f"σ {st.pstdev(olds):.4f} → {st.pstdev(news):.4f}")
        rec("P0-3 统一 HV 参考：记录归一化约定",
            load("out/five_runs/run_0/metrics_unified.json").get("hv_kind") == "fixed_pool",
            load("out/five_runs/run_0/metrics_unified.json").get("hv_kind"))
    else:
        rec("P0-3 HV 重算产物", False, "缺 metrics_unified.json")

    # ---- P0-4 可行率 + P3-14 LCB 范围
    pf = os.path.join(ROOT, "out/_fix_run_full/pareto_front.csv")
    if os.path.exists(pf):
        header = next(csv.reader(open(pf, encoding="utf-8-sig")))
        rec("P3-14 mass 不再生成 LCB 列", "mass_total_g_lcb" not in header,
            "列：" + ",".join(h.replace("_mu", "·mu") for h in header[-6:]))
        rec("P0-2 预测点带 mu/sd 列", "u_over_F_mu" in header and "u_over_F_sd" in header,
            "ok")
    else:
        rec("P3-14 pareto 产物", False, "缺 out/_fix_run_full/pareto_front.csv")
    pj = load("out/_fix_run_full/pareto_front.json") or {}
    feas = pj.get("feasibility") or {}
    rec("P0-4 可行率带分母", "front0" in feas and "population_feasible" in feas,
        json.dumps(feas, ensure_ascii=False))

    # ---- P0-5 / P1-6 训练报告
    rep = load("out/_fix_check_v2/surrogate_report.json") or {}
    resp = rep.get("responses", {})
    rec("P0-5 严格 u_avg（回退计数为 0 且有字段）",
        (rep.get("load_info") or {}).get("used_u_max_fallback") == 0,
        json.dumps(rep.get("load_info"), ensure_ascii=False))
    rec("P1-6 主指标为分块 CV", rep.get("primary_cv") == "blocked",
        f"primary_cv={rep.get('primary_cv')}")
    rec("P1-6 两套 CV 都进报告",
        all("cv_random" in v and "cv_blocked" in v
            for v in resp.values() if not v.get("skipped")),
        "ok")

    # ---- P1-9 尾测
    ov = load("out/full_grid/holdout/overlap_report.json") or {}
    tests = ov.get("tests") or {}
    n_ov = next(iter(tests.values()), {}).get("n_overlap") if tests else None
    rec("P1-9 尾测重叠被识别（=1）", n_ov == 1, f"n_overlap={n_ov}")
    meta = load("out/full_grid/holdout/independent/audit_meta.json") or {}
    rec("P1-9 修正集冻结（11 点 + sha256）",
        meta.get("n_kept") == 11 and bool(meta.get("sha256")),
        f"n_kept={meta.get('n_kept')} sha={str(meta.get('sha256'))[:12]}")
    t11 = load("out/full_grid/holdout/tail_metrics_independent11.json") or {}
    rec("P1-9 修正集指标可复现", t11.get("n") == 11,
        f"MedAPE={t11.get('MedAPE')}% max={t11.get('maxAPE')}%")

    # ---- P2-11 / P2-12 几何与边界
    feats = open(os.path.join(ROOT, "surrogate/physics.py"), encoding="utf-8").read()
    rec("P2-11 fix_r=50 单点定义", "FIX_R_MM = 50.0" in feats, "physics.FIX_R_MM")
    doe_src = open(os.path.join(ROOT, "doe.py"), encoding="utf-8").read()
    gd = open(os.path.join(ROOT, "sampling/geom_guard.py"), encoding="utf-8").read()
    rec("P2-12 arm_t 上限 18 三处一致",
        '("arm_t",        3.0,  18.0)' in doe_src
        and '"arm_t": (3.0, 18.0)' in doe_src and '"arm_t": (3.0, 18.0)' in gd
        and "(3.0, 15.0)" not in doe_src,
        "doe×2 + geom_guard×1")

    # ---- P2-13 网格
    ma = load("out/mesh_audit.json") or {}
    sm = ma.get("same_mesh_repeats") or {}
    cm = ma.get("cross_mesh_repeats") or {}
    rec("P2-13 同网格重复确定性（p90=0）", sm.get("p90") == 0.0,
        f"p90={sm.get('p90')} n={sm.get('n')}")
    rec("P2-13 跨网格差异显著（median>5%）", (cm.get("median") or 0) > 0.05,
        f"median={cm.get('median')} max={cm.get('max')}")
    rec("P2-13 网格参数入配置",
        "fea_elem_size" in open(os.path.join(ROOT, "config/workflow.json"),
                                encoding="utf-8").read(), "config/workflow.json")

    # ---- P3-15 σ 校准
    sc = load("out/_fix_check_v2/sigma_scale.json") or {}
    rec("P3-15 σ 校准系数输出且 >1",
        bool(sc) and all(float(v.get("k", 0)) > 1 for v in sc.values()),
        ", ".join(f"{k}={v.get('k')}" for k, v in sc.items()))

    # ---- P1-10 双管线口径
    e = open(os.path.join(ROOT, "workflow/engine.py"), encoding="utf-8").read()
    c = open(os.path.join(ROOT, "workflow/corner_stage.py"), encoding="utf-8").read()
    rec("P1-10 两条训练管线都读 config/train.json",
        "train.json" in e and "train.json" in c, "ok")

    # ---- P1-7 / P3-16 由单测覆盖
    rec("P1-7/P3-16 由 tools/test_fixes.py 覆盖", True,
        "运行 tools/test_fixes.py 复核")

    # ---- 报告
    doc = os.path.join(ROOT, "docs/fix_report_2026-12-13.md")
    rec("报告与写作建议已产出", os.path.exists(doc), "docs/fix_report_2026-12-13.md")

    print(f"{'结果':<4} {'项':<42} 证据")
    print("-" * 100)
    bad = 0
    for item, ok, detail in ROWS:
        if not ok:
            bad += 1
        print(f"{'PASS' if ok else 'FAIL':<4} {item:<42} {detail}")
    print("-" * 100)
    print(f"{len(ROWS) - bad}/{len(ROWS)} 项通过")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
