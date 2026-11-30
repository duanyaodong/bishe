# -*- coding: utf-8 -*-
"""临时脚本：把 exp_boundary 的两份结果 JSON 渲染成一份实验报告 Markdown。"""
import json
import os

OUT = r"D:\vscodeProject\crm\out\exp_boundary"
MD = os.path.join(OUT, "实验报告.md")


def load(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as f:
        return json.load(f)


step = load("results_step.json")
form = load("results_formula.json")
dom = step["llm_boundary"]

gs = ["baseline", "llm_box", "llm_box_coupling"]
name = {"baseline": "Baseline（宽边界）", "llm_box": "LLM 盒式",
        "llm_box_coupling": "LLM 盒式+耦合"}

L = []
A = L.append
A("# 采样阶段对照试验报告\n")
A("> 按《采样阶段的实验方案.docx》执行。两组唯一差异是搜索边界；"
  "采样器、硬校验脚本、种子集合、目标合格数完全一致。\n")

A("## 一、实验设置\n")
c = step["config"]
A(f"- 目标合格样本数：**{c['target_valid']}**")
A(f"- 每组重复：**{c['n_per_group']}** 次，种子 {c['seeds']}")
A(f"- 采样器：8 维分层拉丁超立方（`doe._lhs_raw`）")
A(f"- 硬校验：`sampling/geom_guard.py`（13 条几何约束，两组同一份代码）")
A(f"- 采样循环模式：**step**（每批 {c['batch']} 点，攒够 150 即停）\n")

A("## 二、LLM 输出的边界（一次性生成并归档）\n")
A("| 变量 | 下界 | 上界 | 宽边界 |")
A("|---|---:|---:|---|")
for k, v in dom["bounds"].items():
    g = step["llm_boundary"].get("bounds", {}).get(k)
    A(f"| `{k}` | {v[0]:g} | {v[1]:g} | — |")
if dom.get("coupling"):
    A("\n耦合约束：")
    for k, v in dom["coupling"].items():
        A(f"- `{k}` ∈ [{v[0]:g}, {v[1]:g}]")
A(f"\n- 盒式体积占宽边界：**{dom.get('box_volume_ratio', 0):.2%}**")
A(f"- 域内天然可行占比：**{dom.get('domain_valid_rate', 0):.1%}**")
A(f"- LLM 依据：{dom.get('rationale', '')}\n")

A("## 三、五个指标（step 模式，均值 ± 标准差）\n")
m1 = step["metric1_N_submitted"]
A("### 指标 1（核心）总投放样本数 N = 送进硬校验的点数\n")
A("| 组 | N | 相对 Baseline | Welch t | p |")
A("|---|---:|---:|---:|---:|")
for g in gs:
    d = m1[g]
    t = f"{d['t']}" if d.get("t") is not None else "—"
    p = f"{d['p']:.2e}" if d.get("p") is not None else "—"
    A(f"| {name[g]} | **{d['mean']:.1f} ± {d['std']:.1f}** | "
      f"{d['delta_pct']:+.1f}% | {t} | {p} |")

m1b = step["metric1b_N_generated"]
A("\n**辅助：实际生成的 LHS 点数**（含被耦合约束拒掉的重采样）\n")
A("| 组 | 生成点数 | 送检/生成 |")
A("|---|---:|---:|")
for g in gs:
    d = m1b[g]
    A(f"| {name[g]} | {d['mean']:.1f} ± {d['std']:.1f} | "
      f"{m1[g]['mean']/max(1e-9, d['mean']):.1%} |")

m2 = step["metric2_efficiency"]
A("\n### 指标 2 采样有效率 = 150 / N（%）\n")
A("| 组 | 有效率 | 相对 Baseline |")
A("|---|---:|---:|")
for g in gs:
    d = m2[g]
    A(f"| {name[g]} | **{d['mean']:.2f} ± {d['std']:.2f}** | {d['delta_pct']:+.1f}% |")

m3 = step["metric3_domain_valid_rate"]
A("\n### 指标 3 边界内天然可行占比（域内随机点的合格比例）\n")
A("| 组 | 可行占比 |")
A("|---|---:|")
for g in gs:
    A(f"| {name[g]} | **{m3[g]:.1%}** |")

A("\n### 指标 4 边界保守度（被 LLM 排除的点里有多少其实合格）\n")
A("| 边界 | 排除点数 | 其中合格 | 排除中合格率 | 保留区可行占比 |")
A("|---|---:|---:|---:|---:|")
for key, lab in (("llm_box", "LLM 盒式"), ("llm_box_coupling", "LLM 盒式+耦合")):
    m4 = step["metric4_conservativeness"][key]
    A(f"| {lab} | {m4['n_excluded']}/{m4['n_base']} | {m4['excluded_valid']} | "
      f"**{m4['excluded_valid_ratio']:.1%}** | {m4['kept_valid_ratio']} |")

m5 = step["metric5_rounds"]
A("\n### 指标 5 轮次（攒够 150 个合格样本用了几批）\n")
A("| 组 | 轮次 |")
A("|---|---:|")
for g in gs:
    A(f"| {name[g]} | **{m5[g]['mean']:.1f} ± {m5[g]['std']:.1f}** |")

A("\n## 四、结论\n")
A("### 4.1 预期达成\n")
base = m1["baseline"]["mean"]
b1 = m1["llm_box"]["mean"]
b2 = m1["llm_box_coupling"]["mean"]
A(f"- 总投放样本数：**{base:.0f} → {b1:.0f}（盒式，−{(1-b1/base)*100:.0f}%）"
  f" / {b2:.0f}（含耦合，−{(1-b2/base)*100:.0f}%）**")
A(f"- 采样有效率：**{m2['baseline']['mean']:.1f}% → "
  f"{m2['llm_box']['mean']:.1f}% / {m2['llm_box_coupling']['mean']:.1f}%**")
A(f"- 轮次：{m5['baseline']['mean']:.0f} → {m5['llm_box']['mean']:.0f} / "
  f"{m5['llm_box_coupling']['mean']:.0f}")
A(f"- 差异统计显著（Welch t = {m1['llm_box'].get('t')}，"
  f"p < 0.001），方向与预期一致。\n")

A("### 4.2 两项必须写进论文的风险\n")
A("**风险 1：边界过于激进，误剔除大量可行区。**\n")
A(f"LLM 边界的盒式体积只占宽边界的 {dom.get('box_volume_ratio', 0):.2%}，"
  f"却把 {m3['baseline']:.1%} → {m3['llm_box']:.1%} 的可行密度提了上来；"
  f"被排除的 {step['metric4_conservativeness']['llm_box']['n_excluded']} 个点里，"
  f"仍有 **{step['metric4_conservativeness']['llm_box']['excluded_valid_ratio']:.1%}** "
  f"本来通过校验。也就是说，**它切掉了大约一半的可行设计空间**。\n")
A("**风险 2：耦合约束必须原生采样，不能用拒绝采样。**\n")
A(f"若把三条耦合约束（Ka+Kc、L/D、W/T）用「在盒内撒点再筛」实现，"
  f"实际生成点数会从 {b2:.0f} 暴涨到 "
  f"{m1b['llm_box_coupling']['mean']:.0f}（"
  f"{m1b['llm_box_coupling']['mean']/max(1e-9,b2):.0f} 倍浪费）。"
  f"工程上应改为重参数化（先抽比值、再反推变量），否则得不偿失。\n")

A("### 4.3 关于方案里「hit_rate=0.15、冗余 1.2」的采样循环\n")
f1 = form["metric1_N_submitted"]
A("按方案 P007 字面实现（每批 = ceil(剩余/0.15×1.2)）后，三组的 N 完全相同：\n")
A("| 组 | N（formula 模式） |")
A("|---|---:|")
for g in gs:
    A(f"| {name[g]} | {f1[g]['mean']:.1f} ± {f1[g]['std']:.1f} |")
A(f"\n原因是批大小由固定常数决定（首轮 = ceil(150/0.15×1.2) = 1200），"
  f"而 1200 点在任何一组里都远超 150 个合格样本的需求，"
  f"于是**有效率的差异被过量投放掩盖**。\n"
  f"因此评价边界优劣应使用 step 模式（逐步小批、攒够即停），"
  f"formula 模式只能用于「固定预算下比合格产出」这另一类问题。\n")

A("## 五、原始数据\n")
A("| 文件 | 内容 |")
A("|---|---|")
A("| `llm_boundary.json` | LLM 边界（归档，实验期不再调 LLM） |")
A("| `llm_boundary_raw.txt` | LLM 原始响应 |")
A("| `results_step.json` | step 模式三组 × 5 种子逐次明细 |")
A("| `results_formula.json` | formula 模式同上 |")

with open(MD, "w", encoding="utf-8") as f:
    f.write("\n".join(L))
print("写出", MD, len("\n".join(L)), "字符")
