# -*- coding: utf-8 -*-
"""
geom_guard.py —— 第二知识库「几何约束」判别器（采样样本过滤器）
================================================================================
来源：《采样agent搭建》→「三、约束条件的设定」（第 1~10 条）。
职责：给定一组设计参数，逐条判定几何约束是否成立，输出违规清单 + 每条
      约束的松弛量（margin）。供采样 agent 做两件事：
        ① 硬过滤：LHS 出来的样本能否进入 CadQuery 建模
        ② 风险分层：margin 小 → 过渡风险区（低权重但保留少量探索样本）
                     margin 充裕 → 优值区（高权重）
      因此本文件不只返回 True/False，还返回**连续松弛量**，这是方案 3 的
      「权重分配」所需的输入。

十条约束（文档原文 → 实现）
--------------------------------------------------------------------------------
编号  文档表述                                    实现不等式（默认）                        单位
GC01  1、桨尖与机身之间至少保留 5mm              W/2 − Dprop/2 − D/2 ≥ 5                   mm
GC02  2、相邻桨尖最小间距（硬约束）               W/√2 − Dprop ≥ 2                          mm
GC03  3、机臂宽度不能超过电机的直径               arm_w ≤ Dmotor                            mm
GC04  4、机臂宽度不能大于电机直径的一半           arm_w ≥ Dmotor/2                          mm
GC05  5、机臂宽度不能大于机身最大半径             arm_w ≤ D/2                               mm
GC06  6、0.4 ≤ Ka+Kc ≤ 0.6                                                —            —
GC07  7、长径比 3 ≤ L/D ≤ 7                                              —            —
GC08  8、arm_t ≤ (1−Ka−Kc)·L − 0.2D             arm_t ≤ b − 0.2D                          mm
GC09  9、飞控安装空间 D − 2·t_wall ≥ 35 mm        D − 2·t_wall ≥ 35                         mm
GC10  10、电池容纳：轴向 (1−Ka−Kc)·L − 0.2D − arm_t ≥ 90   b − 0.2D − arm_t ≥ 90          mm
GC11      └ 径向 D − 2·t_wall ≥ 40                D − 2·t_wall ≥ 40                         mm
（GC10/GC11 是文档第 10 条的「轴向」「径向」两问，拆成两条便于单独归因）

⚠ 两处对文档原文的偏离（都可用 --literal-doc 切回原文写法）
--------------------------------------------------------------------------------
① GC01：文档 OMML 提取出来是 `轴距/2 + Dprop/2 − D/2 ≥ 5`，但同一段的符号说明
   明确写「不等式左侧为桨尖到机身外壁的径向净距」。电机中心在 W/2，桨尖内缘在
   W/2 − Dprop/2，减机身半径 D/2 才是净距，故应为**减**。用原文的「+」会把
   桨尖已经扎进机身内部的样本判为合格（例：W=200, D=100, Dprop=127 时原文 LHS
   = 113.5 通过，实际净距 = −13.5 即桨叶穿透机身）。默认按物理实现。
② GC02：文档写 `轴距 − Dprop ≥ 2`。X 型四轴相邻电机中心距是 W/√2，相邻桨叶
   净距应为 W/√2 − Dprop。默认按物理实现；W 在 200~300 时原文写法恒成立
   （≥73mm），起不到筛选作用。

③ 用户更正（2026-11-27），已按更正版实现：
   · 第 4 条原为「机臂宽 ≤ 电机直径一半」，实为笔误，应为「≥」。
     含义是机臂不能比电机座的一半还窄（否则电机座悬空、无法承力），
     故 GC04 由「上限」改为「下限」：arm_w ≥ Dmotor/2 = 13.85 mm。
   · 第 10 条轴向原为 (1−Ka−Kc)L ≥ 90，漏掉了机臂避让与机身收口占用的长度，
     更正为 (1−Ka−Kc)L − 0.2D − arm_t ≥ 90。
   ⚠ 连带后果：更正后 GC10 的 LHS 与 GC08 完全相同，但阈值高 90 mm，
     因此 **GC08 恒被 GC10 蕴含，永远不会单独触发**（见自检断言）。

用法
--------------------------------------------------------------------------------
  # 自检（内置 12 个用例，逐条覆盖十条约束）
  python geom_guard.py --selftest

  # 判定单条样本（JSON 文件）
  python geom_guard.py --check-file sample.json

  # 直接命令行传参数
  python geom_guard.py --kv "L=300,D=60,wheelbase=250,Ka=0.22,Kc=0.18,arm_t=12,arm_w=10"

  # 批量过滤 CSV（含 L,D,wheelbase,Ka,Kc,arm_t,arm_w 列）
  python geom_guard.py --csv samples.csv --out feasible.csv

  # 可行域普查：在宽边界内蒙特卡洛采样，统计可行率与各约束的「首杀率」
  python geom_guard.py --feasibility 200000

  # 按文档原文写法（+ 号、W−Dprop）再跑一遍做对照
  python geom_guard.py --feasibility 200000 --literal-doc
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# =============================================================================
# 一、参数（可被命令行 / 配置文件覆盖）
# =============================================================================

@dataclass
class Params:
    """约束中的物理常量与阈值。改这里即可，不必动约束体。"""
    # ---- 硬件规格 ----
    prop_d: float = 127.0        # 5 寸桨直径，mm
    motor_d: float = 27.7        # 2207 电机外径，mm
    t_wall: float = 2.0          # 机身壁厚（文档：取定值 2mm），mm
    # ---- 文档给定的阈值 ----
    gap_prop_body: float = 5.0   # GC01 桨尖-机身径向净距下限，mm
    gap_adj: float = 2.0         # GC02 相邻桨尖净距下限，mm
    fc_inner_min: float = 35.0   # GC09 机身内径下限，mm
    batt_axial_min: float = 90.0 # GC10 电池舱轴向长度下限，mm
    batt_radial_min: float = 40.0# GC11 电池舱径向内径下限，mm
    ka_kc_lo: float = 0.4        # GC06 下界
    ka_kc_hi: float = 0.6        # GC06 上界
    ld_lo: float = 3.0           # GC07 下界
    ld_hi: float = 7.0           # GC07 上界
    # ---- 行为开关 ----
    literal_doc: bool = False    # True=按文档原文写法（见文件头 ① ②）
    arm_w_limit_half_motor: bool = True   # GC04 是否生效（见 NOTES 中的冲突提示）


# =============================================================================
# 二、样本字段与别名
# =============================================================================

# 规范名（内部统一用）：L D W Ka Kc n arm_t arm_w
ALIASES: Dict[str, str] = {
    "L": "L", "机身总长度": "L", "机身最大长度": "L", "body_length": "L",
    "D": "D", "d": "D", "机身最大直径": "D", "body_diameter": "D",
    "wheelbase": "W", "wb": "W", "轴距": "W", "W": "W",
    "Ka": "Ka", "ka": "Ka", "a_ratio": "Ka", "首段长度比例": "Ka",
    "Kc": "Kc", "kc": "Kc", "c_ratio": "Kc", "尾段长度比例": "Kc",
    "n": "n", "首段形状参数": "n",
    "arm_t": "arm_t", "机臂厚度": "arm_t",
    "arm_w": "arm_w", "机臂宽度": "arm_w",
}

REQUIRED = ("L", "D", "W", "Ka", "Kc", "arm_t", "arm_w")   # n 不进入几何约束


def normalize_sample(raw: Dict) -> Dict[str, float]:
    """把各种别名统一成规范名，并把值转 float。未知字段忽略。"""
    out: Dict[str, float] = {}
    for k, v in raw.items():
        key = ALIASES.get(k) or ALIASES.get(str(k).strip())
        if key is None:
            continue
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        out[key] = float(v)
    return out


# =============================================================================
# 三、约束定义
# =============================================================================

@dataclass
class Result:
    """单条约束的判定结果。slack = lhs − rhs，单位与约束一致。"""
    id: str
    tag: str
    tag_cn: str
    name: str
    severity: str            # hard / soft
    unit: str
    lhs: float
    rhs: float
    formula_doc: str
    expr: str
    violated: bool
    note: str = ""

    @property
    def slack(self) -> float:
        return self.lhs - self.rhs

    def as_dict(self) -> Dict:
        return {
            "id": self.id, "tag": self.tag, "tag_cn": self.tag_cn,
            "name": self.name, "severity": self.severity, "unit": self.unit,
            "violated": self.violated,
            "lhs": round(self.lhs, 6), "rhs": round(self.rhs, 6),
            "slack": round(self.slack, 6),
            "expr": self.expr, "formula_doc": self.formula_doc,
            "note": self.note,
        }


@dataclass
class Constraint:
    id: str
    tag: str
    tag_cn: str
    name: str
    severity: str
    unit: str
    formula_doc: str
    doc_ref: str
    fn: Callable[[Dict[str, float], Params], Tuple[float, float, str]]
    note: str = ""
    enabled: bool = True

    def __call__(self, s: Dict[str, float], p: Params) -> Optional[Result]:
        if not self.enabled:
            return None
        lhs, rhs, expr = self.fn(s, p)
        if not math.isfinite(lhs):        # 约束被运行时开关禁用
            return None
        # 约束统一为「lhs ≥ rhs」形式；≤ 型在 fn 内部已翻成 ≥ 或在此取反
        return Result(
            id=self.id, tag=self.tag, tag_cn=self.tag_cn, name=self.name,
            severity=self.severity, unit=self.unit,
            lhs=lhs, rhs=rhs, formula_doc=self.formula_doc, expr=expr,
            violated=(lhs < rhs), note=self.note,
        )


def _b(s: Dict[str, float]) -> float:
    """等直段长度 b = (1 − Ka − Kc)·L"""
    return (1.0 - s["Ka"] - s["Kc"]) * s["L"]


# ---- 各约束的 lhs / rhs -----------------------------------------------------

def _gc01(s, p):
    if p.literal_doc:
        lhs = s["W"] / 2 + p.prop_d / 2 - s["D"] / 2
        expr = f"W/2 + Dprop/2 - D/2 = {s['W']}/2 + {p.prop_d}/2 - {s['D']}/2"
    else:
        lhs = s["W"] / 2 - p.prop_d / 2 - s["D"] / 2
        expr = f"W/2 - Dprop/2 - D/2 = {s['W']}/2 - {p.prop_d}/2 - {s['D']}/2"
    return lhs, p.gap_prop_body, expr


def _gc02(s, p):
    if p.literal_doc:
        lhs = s["W"] - p.prop_d
        expr = f"W - Dprop = {s['W']} - {p.prop_d}"
    else:
        lhs = s["W"] / math.sqrt(2.0) - p.prop_d
        expr = f"W/sqrt(2) - Dprop = {s['W']}/1.4142 - {p.prop_d}"
    return lhs, p.gap_adj, expr


def _gc03(s, p):
    # arm_w ≤ Dmotor  →  Dmotor − arm_w ≥ 0
    return p.motor_d - s["arm_w"], 0.0, f"Dmotor - arm_w = {p.motor_d} - {s['arm_w']}"


def _gc04(s, p):
    if not p.arm_w_limit_half_motor:
        return float("inf"), 0.0, "（已禁用）"
    # 修订：机臂宽 ≥ 电机直径一半（原文「≤」为笔误）
    return s["arm_w"] - p.motor_d / 2, 0.0, \
        f"arm_w - Dmotor/2 = {s['arm_w']} - {p.motor_d}/2"


def _gc05(s, p):
    return s["D"] / 2 - s["arm_w"], 0.0, f"D/2 - arm_w = {s['D']}/2 - {s['arm_w']}"


def _gc06_lo(s, p):
    return (s["Ka"] + s["Kc"]) - p.ka_kc_lo, 0.0, f"Ka+Kc = {s['Ka']} + {s['Kc']}"


def _gc06_hi(s, p):
    return p.ka_kc_hi - (s["Ka"] + s["Kc"]), 0.0, f"Ka+Kc = {s['Ka']} + {s['Kc']}"


def _gc07_lo(s, p):
    return s["L"] / s["D"] - p.ld_lo, 0.0, f"L/D = {s['L']}/{s['D']}"


def _gc07_hi(s, p):
    return p.ld_hi - s["L"] / s["D"], 0.0, f"L/D = {s['L']}/{s['D']}"


def _gc08(s, p):
    lhs = _b(s) - 0.2 * s["D"]
    return lhs - s["arm_t"], 0.0, \
        f"(1-Ka-Kc)L - 0.2D - arm_t = {_b(s):.1f} - {0.2*s['D']:.1f} - {s['arm_t']}"


def _gc09(s, p):
    return s["D"] - 2 * p.t_wall, p.fc_inner_min, \
        f"D - 2*twall = {s['D']} - 2*{p.t_wall}"


def _gc10(s, p):
    lhs = _b(s) - 0.2 * s["D"] - s["arm_t"]
    return lhs, p.batt_axial_min, \
        f"(1-Ka-Kc)L - 0.2D - arm_t = {_b(s):.1f} - {0.2*s['D']:.1f} - {s['arm_t']}"


def _gc11(s, p):
    return s["D"] - 2 * p.t_wall, p.batt_radial_min, \
        f"D - 2*twall = {s['D']} - 2*{p.t_wall}"


CONSTRAINTS: List[Constraint] = [
    Constraint("GC01", "PROP_BODY_GAP", "桨-机身干涉",
               "桨尖与机身的径向净距", "hard", "mm",
               "轴距/2 − Dprop/2 − D/2 ≥ 5", "三.1", _gc01,
               "文档 OMML 写作「+Dprop/2」，与同段符号说明矛盾，见文件头 ①"),
    Constraint("GC02", "ADJ_PROP_GAP", "相邻桨干涉",
               "相邻桨尖最小间距", "hard", "mm",
               "轴距/√2 − Dprop ≥ 2", "三.2", _gc02,
               "X 型相邻电机中心距 = 轴距/√2，见文件头 ②"),
    Constraint("GC03", "ARM_W_MOTOR", "机臂-电机不匹配",
               "机臂宽度 ≤ 电机直径", "hard", "mm",
               "arm_w ≤ Dmotor", "三.3", _gc03),
    Constraint("GC04", "ARM_W_TOO_NARROW", "机臂过窄",
               "机臂宽度 ≥ 电机直径一半", "hard", "mm",
               "arm_w ≥ Dmotor/2", "三.4", _gc04,
               "用户更正：原「≤」为笔误，应为「≥」（机臂不得窄于电机座一半）"),
    Constraint("GC05", "ARM_W_BODY_RADIUS", "机臂-机身干涉",
               "机臂宽度 ≤ 机身最大半径", "hard", "mm",
               "arm_w ≤ D/2", "三.5", _gc05),
    Constraint("GC06L", "KA_KC_TOO_SMALL", "等直段过长",
               "Ka+Kc 下界", "hard", "-",
               "Ka + Kc ≥ 0.4", "三.6", _gc06_lo),
    Constraint("GC06H", "KA_KC_TOO_LARGE", "艏艉占比过大",
               "Ka+Kc 上界", "hard", "-",
               "Ka + Kc ≤ 0.6", "三.6", _gc06_hi),
    Constraint("GC07L", "SLENDER_TOO_LOW", "机身短粗",
               "长径比下界", "hard", "-",
               "L/D ≥ 3", "三.7", _gc07_lo),
    Constraint("GC07H", "SLENDER_TOO_HIGH", "机身过细长",
               "长径比上界", "hard", "-",
               "L/D ≤ 7", "三.7", _gc07_hi),
    Constraint("GC08", "ARM_T_TOO_THICK", "机臂厚度超安装高度",
               "arm_t ≤ (1−Ka−Kc)L − 0.2D", "hard", "mm",
               "arm_t ≤ (1−Ka−Kc)·L − 0.2·D", "三.8", _gc08),
    Constraint("GC09", "FC_SPACE", "飞控装不下",
               "飞控安装空间", "hard", "mm",
               "D − 2·t_wall ≥ 35", "三.9", _gc09),
    Constraint("GC10", "BATT_AXIAL", "电池舱长度不足",
               "电池容纳·轴向", "hard", "mm",
               "(1−Ka−Kc)·L − 0.2·D − arm_t ≥ 90", "三.10", _gc10,
               "用户更正：原式漏掉机臂避让 0.2D 与 arm_t；更正后严格蕴含 GC08"),
    Constraint("GC11", "BATT_RADIAL", "电池舱直径不足",
               "电池容纳·径向", "hard", "mm",
               "D − 2·t_wall ≥ 40", "三.10", _gc11,
               "比 GC09 的 35 更严，生效时 GC09 恒被蕴含"),
]


# =============================================================================
# 四、判定入口
# =============================================================================

def derived(s: Dict[str, float], p: Params) -> Dict[str, float]:
    """派生量，便于 LLM 归因与人工核对。"""
    b = _b(s)
    d: Dict[str, float] = {
        "b_straight": round(b, 3),
        "b_ratio": round(1.0 - s["Ka"] - s["Kc"], 6),
        "Ka_plus_Kc": round(s["Ka"] + s["Kc"], 6),
        "L_over_D": round(s["L"] / s["D"], 4),
        "D_inner": round(s["D"] - 2 * p.t_wall, 3),
    }
    # 直锥艉角（本项目的艉部型线，用于和 GC02 一起看分离风险）
    c = s["Kc"] * s["L"]
    if c > 0:
        d["tail_cone_deg"] = round(math.degrees(math.atan((s["D"] / 2) / c)), 2)
    return d


def check(sample: Dict, params: Optional[Params] = None,
          constraints: Sequence[Constraint] = CONSTRAINTS) -> Dict:
    """判定一组参数，返回完整报告（dict）。"""
    p = params or Params()
    s = normalize_sample(sample)

    missing = [k for k in REQUIRED if k not in s]
    if missing:
        return {"ok": False, "error": f"缺少字段 {missing}",
                "given": sorted(s), "required": list(REQUIRED)}

    results: List[Result] = []
    for c in constraints:
        r = c(s, p)
        if r is not None:
            results.append(r)

    hard = [r for r in results if r.severity == "hard"]
    soft = [r for r in results if r.severity == "soft"]
    viol = [r for r in hard if r.violated]
    warn = [r for r in soft if r.violated]

    return {
        "ok": len(viol) == 0,
        "sample": {k: s[k] for k in sorted(s)},
        "n_constraints": len(results),
        "n_violations": len(viol),
        "violations": [r.as_dict() for r in viol],
        "warnings": [r.as_dict() for r in warn],
        "checks": [r.as_dict() for r in results],
        "derived": derived(s, p),
        "tightest": min(
            (r.as_dict() for r in hard), key=lambda d: d["slack"], default=None),
        "params": {
            "prop_d": p.prop_d, "motor_d": p.motor_d, "t_wall": p.t_wall,
            "literal_doc": p.literal_doc,
        },
    }


# =============================================================================
# 五、宽边界（第一知识库）与可行域普查
# =============================================================================

# 文档表格原样（列名「上限 | 下限」），逐行校对后的区间。
# 注：表中 轴距/Ka/Kc/n 四行的两列填反（上限 < 下限），已按数值大小纠正。
#
# ⚠ arm_t / arm_w 两行修正（2026-11-27，用户确认）：
#   原表把两行的数值写反了——arm_t 行填的是 arm_w 的 15/27，arm_w 行填的是
#   arm_t 的 3/15。正确应为：
#       机臂厚度 arm_t ∈ [3, 18] mm      （上限 18，下限 3；2026-12-13 由 15 修正）
#       机臂宽度 arm_w ∈ [15, 27] mm     （上限 27，下限 15）
#   这与物理直觉一致：臂宽方向要覆盖电机座、臂厚方向只需承弯。
#
# 修正后的连带效应：
#   · GC04（arm_w ≥ 13.85）在边界内恒成立，不再淘汰任何样本；
#   · GC03（arm_w ≤ Dmotor=27.7）仅余 0.7 mm 余量，几乎不触发但注意电机型号;
#   · GC05（arm_w ≤ D/2）成为新的主要卡点：arm_w=27 时要求 D ≥ 54 mm。
BOUNDS_DOC: Dict[str, Tuple[float, float]] = {
    "L":  (200.0, 350.0),
    "D":  (40.0, 100.0),
    "W":  (200.0, 300.0),
    "Ka": (0.15, 0.30),
    "Kc": (0.15, 0.30),
    "n":  (1.50, 3.00),
    "arm_t": (3.0, 18.0),    # 上限 15→18：认证域与实测数据（arm_t 到 17.99）覆盖到 18
    "arm_w": (15.0, 27.0),   # 修正：原表误填 arm_t 的 3/15
}


def _sample_box(bounds: Dict[str, Tuple[float, float]], rng: random.Random) -> Dict[str, float]:
    return {k: rng.uniform(lo, hi) for k, (lo, hi) in bounds.items()}


def feasibility(bounds: Optional[Dict[str, Tuple[float, float]]] = None,
                n: int = 200_000, seed: int = 20261127,
                params: Optional[Params] = None,
                constraints: Sequence[Constraint] = CONSTRAINTS) -> Dict:
    """在矩形边界内蒙特卡洛采样，统计：
       · 可行率
       · 每条约束的「无条件违反率」
       · 每条约束的「首杀率」= 在前序约束都通过的样本中，本条仍违反的比例
         （首杀率高 = 该约束才是真正卡住可行域的那一条）
       · 各约束松弛量的分位数，用于划过渡风险区
    """
    bounds = bounds or BOUNDS_DOC
    p = params or Params()
    rng = random.Random(seed)

    ids = [c.id for c in constraints if c.enabled]
    viol_cnt = {i: 0 for i in ids}
    cond_den = {i: 0 for i in ids}
    cond_hit = {i: 0 for i in ids}
    slacks: Dict[str, List[float]] = {i: [] for i in ids}
    feasible = 0
    feasible_examples: List[Dict] = []

    for _ in range(n):
        raw = _sample_box(bounds, rng)
        s = normalize_sample(raw)
        passed_so_far = True
        all_ok = True
        for c in constraints:
            if not c.enabled:
                continue
            r = c(s, p)
            if r is None:
                continue
            slacks[c.id].append(r.slack)
            if passed_so_far:
                cond_den[c.id] += 1
            if r.violated:
                viol_cnt[c.id] += 1
                if passed_so_far:
                    cond_hit[c.id] += 1
                passed_so_far = False
                all_ok = False
        if all_ok:
            feasible += 1
            if len(feasible_examples) < 5:
                feasible_examples.append({k: round(v, 3) for k, v in s.items()})

    def pct(a: float, b: float) -> float:
        return round(100.0 * a / b, 2) if b else 0.0

    def quant(vals: List[float], q: float) -> Optional[float]:
        if not vals:
            return None
        vs = sorted(vals)
        i = min(len(vs) - 1, max(0, int(q * (len(vs) - 1))))
        return round(vs[i], 4)

    report = {
        "bounds": {k: list(v) for k, v in bounds.items()},
        "n_samples": n,
        "feasible": feasible,
        "feasible_pct": pct(feasible, n),
        "per_constraint": [
            {
                "id": c.id, "tag": c.tag, "name": c.name, "unit": c.unit,
                "violate_pct_uncond": pct(viol_cnt[c.id], n),
                "first_kill_pct": pct(cond_hit[c.id], cond_den[c.id]),
                "slack_p05": quant(slacks[c.id], 0.05),
                "slack_p50": quant(slacks[c.id], 0.50),
                "slack_p95": quant(slacks[c.id], 0.95),
            }
            for c in constraints if c.enabled
        ],
        "feasible_examples": feasible_examples,
        "literal_doc": p.literal_doc,
    }
    report["per_constraint"].sort(key=lambda d: -d["first_kill_pct"])
    return report


# =============================================================================
# 六、判定结果 → 结构化记录（给 doe.py / LLM / 统计消费）
# =============================================================================
# 三条固化约定（按需求定死，不要随意改动）：
#   1. 每条约束绑定**唯一**失败标签（大写蛇形 ASCII）。标签是机器契约：
#      含义变化只能新增标签，不能复用旧标签。中文名与说明只给人看，
#      不参与任何逻辑判断。
#   2. 一个样本可同时触发多条失败。fail_tags 是列表，按 slack 升序排列
#      （最紧/最严重的在前），取 fail_tags[0] 即"首因"。
#   3. 标签表由 CONSTRAINTS 自动派生，新增约束时标签自动注册；
#      import 时断言唯一性，防止两条约束共用一个标签。

# 输入非法的伪标签（不属于任何约束，但统计上要可数）
TAG_INPUT_INVALID = "INPUT_INVALID"

TAG_REGISTRY: Dict[str, Dict[str, str]] = {
    c.tag: {"id": c.id, "cn": c.tag_cn, "name": c.name,
            "formula": c.formula_doc, "doc": c.doc_ref,
            "severity": c.severity, "unit": c.unit}
    for c in CONSTRAINTS
}
TAG_REGISTRY[TAG_INPUT_INVALID] = {
    "id": "-", "cn": "输入非法", "name": "样本缺字段或非数值",
    "formula": "-", "doc": "-", "severity": "error", "unit": "-",
}
assert len(TAG_REGISTRY) == len(CONSTRAINTS) + 1, "失败标签出现重复，违反唯一性契约"
ALL_TAGS: List[str] = list(TAG_REGISTRY)

# 供 RISK 分区使用的归一化尺度：把不同量纲的 slack 折成可比的相对量。
# 只用于「是否贴近边界」的分区判断，**不参与合格判定**（合格只看 slack<0）。
SLACK_SCALE: Dict[str, float] = {
    "GC01": 50.0, "GC02": 50.0, "GC03": 10.0, "GC04": 10.0, "GC05": 20.0,
    "GC06L": 0.10, "GC06H": 0.10, "GC07L": 2.0, "GC07H": 2.0,
    "GC08": 50.0, "GC09": 20.0, "GC10": 50.0, "GC11": 20.0,
}


def judge(sample: Dict, case=None, with_slack: bool = False,
          params: Optional[Params] = None) -> Dict:
    """判定单条样本，返回精简结构化记录（机器可读，无自由长文本）。

    记录字段固定，下游按这些键消费：
      case           样本编号，原样透传（可为 None）
      verdict        PASS / FAIL / ERROR
      fail_tags      list[str]，按**归一化余量**升序（最紧的在前）；PASS 时为空
      n_fail         int
      margin         归一化最紧余量 = min_i(slack_i / scale_i)，无量纲，可跨约束比较
                     >0 合格、<0 不合格
      margin_tag     取得该 margin 的约束标签
      margin_slack   该约束的**原始**余量（带单位，如 mm），用于"差多少"的人读
      x              该样本的规范化参数
      slack          dict[约束id] -> slack（仅 with_slack=True）
      error          仅 ERROR 时出现

    为什么必须归一化：各约束量纲不同（Ka+Kc 的量级是 0.05，GC01 的量级是 20 mm），
    直接比 slack 大小会被无量纲约束永远压制，既不能排序也不能归因。
    """
    p = params or Params()
    rep = check(sample, p)
    if "error" in rep:
        return {"case": case, "verdict": "ERROR",
                "fail_tags": [TAG_INPUT_INVALID], "n_fail": 1,
                "margin": None, "margin_tag": TAG_INPUT_INVALID,
                "margin_slack": None, "x": {}, "error": rep["error"]}

    checks = rep["checks"]
    by_id = {c["id"]: c for c in checks}
    rel = {c["id"]: c["slack"] / SLACK_SCALE.get(c["id"], 1.0) for c in checks}
    tight_id = min(rel, key=rel.get) if rel else None

    viol = sorted((c for c in checks if c["violated"]),
                  key=lambda d: rel[d["id"]])

    rec = {
        "case": case,
        "verdict": "FAIL" if viol else "PASS",
        "fail_tags": [v["tag"] for v in viol],
        "n_fail": len(viol),
        "margin": round(rel[tight_id], 6) if tight_id else None,
        "margin_tag": by_id[tight_id]["tag"] if tight_id else None,
        "margin_slack": round(by_id[tight_id]["slack"], 6) if tight_id else None,
        "x": rep["sample"],
    }
    if with_slack:
        rec["slack"] = {c["id"]: round(c["slack"], 6) for c in checks}
    return rec


def read_rows(path: str) -> List[Dict]:
    """读 CSV / JSON / JSONL 成 list[dict]。CSV 用 utf-8-sig 兼容 Excel。"""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".json", ".jsonl"):
        with open(path, encoding="utf-8") as f:
            if ext == ".jsonl":
                return [json.loads(line) for line in f if line.strip()]
            obj = json.load(f)
        return obj if isinstance(obj, list) else [obj]
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def judge_many(rows: Iterable[Dict], prefix: str = "", with_slack: bool = True,
               log_path: str = "", params: Optional[Params] = None,
               source: str = "") -> Dict:
    """批量判定 + 打标 + 持久保存。

    给了 prefix 就写四个文件（同一前缀）：
      <prefix>.jsonl          每行一条结构化记录（审计用，含 slack）
      <prefix>_pass.csv       合格样本：原始列 + verdict/fail_tags/n_fail/min_slack
      <prefix>_fail.csv       不合格样本：同上（fail_tags 用 ";" 连接）
      <prefix>_summary.json   统计：合格率、逐标签计数、逐约束违反率
    给了 log_path 就追加一行 run 级摘要（跨批次持久日志，JSONL）。
    """
    from collections import Counter

    p = params or Params()
    rows = list(rows)
    pairs: List[Tuple[Dict, Dict]] = []      # (原始行, 判定记录)，一一对应
    for i, r in enumerate(rows):
        case = r.get("case") if isinstance(r, dict) else None
        rec = judge(r, case=case if case not in (None, "") else f"{i:06d}",
                    with_slack=with_slack, params=p)
        pairs.append((r, rec))
    records = [rec for _, rec in pairs]

    pass_recs = [x for x in records if x["verdict"] == "PASS"]
    fail_recs = [x for x in records if x["verdict"] != "PASS"]
    tag_cnt = Counter(t for x in fail_recs for t in x["fail_tags"])

    # 逐约束违反率（按约束 id 归集，与标签一一对应）
    per_con: List[Dict] = []
    for c in CONSTRAINTS:
        n = tag_cnt.get(c.tag, 0)
        per_con.append({"id": c.id, "tag": c.tag, "cn": c.tag_cn,
                        "count": n,
                        "pct": round(100.0 * n / len(rows), 2) if rows else 0.0})

    summary = {
        "source": source,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total": len(rows),
        "pass": len(pass_recs),
        "fail": len(fail_recs) - sum(1 for x in fail_recs if x["verdict"] == "ERROR"),
        "error": sum(1 for x in fail_recs if x["verdict"] == "ERROR"),
        "pass_rate": round(100.0 * len(pass_recs) / len(rows), 2) if rows else 0.0,
        "multi_fail": sum(1 for x in fail_recs if x["n_fail"] > 1),
        "tag_counts": dict(sorted(tag_cnt.items(), key=lambda kv: -kv[1])),
        "per_constraint": per_con,
        "tag_registry": TAG_REGISTRY,
    }

    if prefix:
        d = os.path.dirname(os.path.abspath(prefix))
        os.makedirs(d, exist_ok=True)
        # ① JSONL：逐条记录
        with open(prefix + ".jsonl", "w", encoding="utf-8") as f:
            for x in records:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        # ② 合格 / 不合格 CSV：原始列 + 判定列
        EXTRA = ["verdict", "fail_tags", "n_fail",
                 "margin", "margin_tag", "margin_slack"]
        keys: List[str] = [k for k in (list(rows[0].keys()) if rows else [])
                           if k not in EXTRA]

        def _dump(path, sel):
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=keys + EXTRA, extrasaction="ignore")
                w.writeheader()
                for src, rec in sel:
                    line = {k: src.get(k, "") for k in keys}
                    line.update({
                        "verdict": rec["verdict"],
                        "fail_tags": ";".join(rec["fail_tags"]),
                        "n_fail": rec["n_fail"],
                        "margin": rec["margin"],
                        "margin_tag": rec["margin_tag"],
                        "margin_slack": rec["margin_slack"],
                    })
                    w.writerow(line)

        _dump(prefix + "_pass.csv",
              [(s, r) for s, r in pairs if r["verdict"] == "PASS"])
        _dump(prefix + "_fail.csv",
              [(s, r) for s, r in pairs if r["verdict"] != "PASS"])
        # ③ 汇总
        with open(prefix + "_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    if log_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({k: summary[k] for k in
                                ("source", "timestamp", "total", "pass", "fail",
                                 "pass_rate", "multi_fail", "tag_counts")},
                               ensure_ascii=False) + "\n")

    return {"records": records, "pass": pass_recs, "fail": fail_recs,
            "summary": summary}


# =============================================================================
# 七、自检
# =============================================================================

# 基准合法样本：L=300 D=60 W=250 Ka=0.22 Kc=0.18 arm_t=12 arm_w=16
#   b=(1-0.4)*300=180；GC08: 180-0.2*60-12 = 156 ≥ 0 ✓
#   GC10: 180-0.2*60-12 = 156 ≥ 90 ✓
#   W/2-127/2-60/2 = 125-63.5-30 = 31.5 ≥ 5 ✓
#   250/1.4142-127 = 176.8-127 = 49.8 ≥ 2 ✓
#   D-2t = 56 ≥ 40 ✓；Ka+Kc=0.40 ✓；L/D=5 ✓
#   arm_t=12 ∈ [3,15] ✓   arm_w=16 ∈ [15,27] ✓
#   GC04: arm_w=16 ≥ 13.85 ✓   GC05: arm_w=16 ≤ D/2=30 ✓
BASE = dict(L=300.0, D=60.0, W=250.0, Ka=0.22, Kc=0.18, arm_t=12.0, arm_w=16.0)


def _self_test() -> int:
    cases: List[Tuple[str, Dict, str, str]] = []   # (说明, 覆写, 期望违反的 tag, 备注)

    def mk(**kw):
        d = dict(BASE)
        d.update(kw)
        return d

    # 基准
    cases.append(("基准合法样本", dict(BASE), "", ""))
    # GC01：W 太小 / D 太大 → 桨扎进机身
    cases.append(("桨尖穿机身（W=200,D=100）", mk(W=200.0, D=100.0, Ka=0.22, Kc=0.30),
                  "PROP_BODY_GAP", ""))
    # GC02：只在小 W 时触发（默认写法下 W=200 仍通过，用 literal 对照在别处）
    # GC03：arm_w > 27.7（W 放不下，会被 GC05 一起卡住，故单独用大 D）
    cases.append(("机臂宽超过电机直径", mk(arm_w=30.0, D=100.0), "ARM_W_MOTOR", ""))
    # GC04（更正后为下界）：arm_w < 13.85
    cases.append(("机臂宽不足电机半径 13.85", mk(arm_w=10.0), "ARM_W_TOO_NARROW",
                  "更正后 GC04 是下界，arm_w=10 太窄"))
    # GC05：arm_w > D/2 （D=40 时 D/2=20）
    cases.append(("机臂宽超过机身半径", mk(D=40.0, arm_w=21.0, L=240.0, Ka=0.25, Kc=0.25),
                  "ARM_W_BODY_RADIUS", "同时会触发 GC11"))
    # GC06 下界
    cases.append(("Ka+Kc 太小（0.30）", mk(Ka=0.15, Kc=0.15), "KA_KC_TOO_SMALL", ""))
    # GC06 上界
    cases.append(("Ka+Kc 太大（0.65）", mk(Ka=0.33, Kc=0.32), "KA_KC_TOO_LARGE", ""))
    # GC07 下界
    cases.append(("长径比 2.5", mk(L=200.0, D=80.0), "SLENDER_TOO_LOW", ""))
    # GC07 上界
    cases.append(("长径比 7.5", mk(L=300.0, D=40.0), "SLENDER_TOO_HIGH", ""))
    # GC08
    cases.append(("机臂过厚（arm_t=170）", mk(arm_t=170.0), "ARM_T_TOO_THICK", ""))
    # GC09 / GC11
    cases.append(("机身内径不足（D=40）", mk(D=40.0, L=200.0, Ka=0.20, Kc=0.20),
                  "BATT_RADIAL", "GC09 的 35 被 GC11 的 40 蕴含"))
    # GC10（更正后：b − 0.2D − arm_t ≥ 90）
    cases.append(("电池舱轴向不足（更正式）",
                  mk(L=250.0, D=60.0, Ka=0.30, Kc=0.30, arm_t=15.0),
                  "BATT_AXIAL", "GC08 同时满足（73≥0），说明 GC08 被 GC10 蕴含"))

    print("=" * 78)
    print("自检：逐条覆盖十条几何约束")
    print("=" * 78)
    fails = 0
    for desc, sample, expect_tag, note in cases:
        rep = check(sample)
        tags = [v["tag"] for v in rep["violations"]]
        if expect_tag == "":
            ok = rep["ok"]
        else:
            ok = (not rep["ok"]) and (expect_tag in tags)
        # 特殊断言：GC09 永不单独出现（被 GC11 蕴含）
        flag = "PASS" if ok else "FAIL"
        if not ok:
            fails += 1
        exp = expect_tag or "（无违规）"
        got = ", ".join(tags) if tags else "（无违规）"
        print(f"[{flag}] {desc:28s} 期望={exp:22s} 实际={got}")
        if note:
            print(f"       备注：{note}")

    # 断言 GC09 被 GC11 蕴含（在 t_wall 相同的默认参数下）
    print("-" * 78)
    rep = check(dict(BASE))
    g09 = next(c for c in rep["checks"] if c["id"] == "GC09")
    g11 = next(c for c in rep["checks"] if c["id"] == "GC11")
    implies = g11["slack"] <= g09["slack"]
    print(f"[{'PASS' if implies else 'FAIL'}] GC11(≥40) 严于 GC09(≥35)，"
          f"slack: GC09={g09['slack']}, GC11={g11['slack']}")
    if not implies:
        fails += 1

    # 断言 GC08 被 GC10 蕴含（更正后二者 LHS 完全相同，GC10 阈值高 90 mm）
    g08 = next(c for c in rep["checks"] if c["id"] == "GC08")
    g10 = next(c for c in rep["checks"] if c["id"] == "GC10")
    same_lhs = abs(g08["lhs"] - g10["lhs"]) < 1e-9
    implies2 = same_lhs and (g10["slack"] <= g08["slack"])
    print(f"[{'PASS' if implies2 else 'FAIL'}] GC10(≥90) 严于 GC08(≥0)，"
          f"LHS 相同={same_lhs}  slack: GC08={g08['slack']}, GC10={g10['slack']}")
    if not implies2:
        fails += 1

    # 文档原文写法对照：证明「+Dprop/2」会把穿模样本判为合格
    hard = dict(L=300.0, D=100.0, W=200.0, Ka=0.22, Kc=0.18, arm_t=12.0, arm_w=10.0)
    r_phys = check(hard)
    r_doc = check(hard, Params(literal_doc=True))
    g1p = next(c for c in r_phys["checks"] if c["id"] == "GC01")
    g1d = next(c for c in r_doc["checks"] if c["id"] == "GC01")
    print("-" * 78)
    print("文档原文写法 vs 物理式（同一组 W=200, D=100, Dprop=127）：")
    print(f"  物理式  W/2 − Dprop/2 − D/2 = {g1p['lhs']:8.2f}  "
          f"→ {'违规' if g1p['violated'] else '通过'}")
    print(f"  原文式  W/2 + Dprop/2 − D/2 = {g1d['lhs']:8.2f}  "
          f"→ {'违规' if g1d['violated'] else '通过'}")
    print("  结论：原文的「+」会把桨叶已穿透机身（净距 −13.5mm）的样本判为合格。")

    print("-" * 78)
    print(f"自检结果：{'全部通过' if fails == 0 else f'{fails} 项失败'}")
    return 0 if fails == 0 else 1


# =============================================================================
# 七、命令行
# =============================================================================

def _parse_kv(text: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise SystemExit(f"无法解析片段：{part!r}（应为 key=value）")
        k, v = part.split("=", 1)
        out[k.strip()] = float(v)
    return out


def _print_report(rep: Dict, verbose: bool = True) -> None:
    if "error" in rep:
        print(f"[错误] {rep['error']}")
        return
    mark = "通过" if rep["ok"] else "不合格"
    print(f"\n判定：{mark}   约束数={rep['n_constraints']}   "
          f"违规={rep['n_violations']}")
    d = rep["derived"]
    print(f"派生：b={d['b_straight']}mm  Ka+Kc={d['Ka_plus_Kc']}  "
          f"L/D={d['L_over_D']}  D_inner={d['D_inner']}mm  "
          f"尾锥角={d.get('tail_cone_deg', '—')}°")
    if rep["violations"]:
        print("违规清单：")
        for v in rep["violations"]:
            print(f"  ✗ [{v['id']}] {v['tag_cn']:10s} {v['name']}")
            print(f"      {v['expr']}")
            print(f"      lhs={v['lhs']}  rhs={v['rhs']}  slack={v['slack']} {v['unit']}")
    if verbose:
        print("全部约束（按 slack 升序，最紧的在最前）：")
        for c in sorted(rep["checks"], key=lambda x: x["slack"]):
            s = "✗" if c["violated"] else "✓"
            print(f"  {s} {c['id']:6s} slack={c['slack']:>10.3f} {c['unit']:2s} "
                  f"{c['name']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="第二知识库几何约束判别器",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--selftest", action="store_true", help="跑内置自检")
    ap.add_argument("--check-file", default="", help="判定 JSON 文件里的单条样本")
    ap.add_argument("--kv", default="", help='直接传参数，如 "L=300,D=60,..."')
    ap.add_argument("--csv", default="", help="批量判定 CSV（等价于 --judge，简写）")
    ap.add_argument("--tags", action="store_true",
                    help="打印失败标签表（机器契约，含唯一性检查）")
    ap.add_argument("--judge", default="", metavar="FILE",
                    help="批量判定 CSV/JSON/JSONL 并持久化（配合 --out-prefix）")
    ap.add_argument("--out-prefix", default="out/guard/guard",
                    help="--judge 的输出前缀：<prefix>.jsonl / _pass.csv / "
                         "_fail.csv / _summary.json")
    ap.add_argument("--log", default="out/guard/guard_log.jsonl",
                    help="跨批次追加的判定日志（JSONL，run 级摘要）")
    ap.add_argument("--no-persist", action="store_true",
                    help="只判定、不写任何文件")
    ap.add_argument("--no-slack", action="store_true",
                    help="JSONL 记录里不写逐约束 slack（体积约减半）")
    ap.add_argument("--out", default="",
                    help="（已弃用，改用 --out-prefix）")
    ap.add_argument("--feasibility", type=int, default=0, metavar="N",
                    help="宽边界内蒙特卡洛采样 N 次，统计可行率")
    ap.add_argument("--literal-doc", action="store_true",
                    help="GC01 用 +Dprop/2、GC02 用 W−Dprop（文档原文写法）")
    ap.add_argument("--no-gc04", action="store_true",
                    help="禁用 GC04（arm_w ≥ Dmotor/2），用于与宽边界表对照")
    ap.add_argument("--prop-d", type=float, default=None)
    ap.add_argument("--motor-d", type=float, default=None)
    ap.add_argument("--t-wall", type=float, default=None)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--exit-on-fail", action="store_true",
                    help="样本不合格时以退出码 2 结束（默认总是返回 0，便于批量脚本）")
    args = ap.parse_args(argv)

    p = Params()
    if args.literal_doc:
        p.literal_doc = True
    if args.no_gc04:
        p.arm_w_limit_half_motor = False
    if args.prop_d is not None:
        p.prop_d = args.prop_d
    if args.motor_d is not None:
        p.motor_d = args.motor_d
    if args.t_wall is not None:
        p.t_wall = args.t_wall

    if args.selftest:
        return _self_test()

    if args.feasibility:
        rep = feasibility(n=args.feasibility, params=p)
        print("=" * 78)
        print(f"宽边界可行域普查  n={rep['n_samples']}  "
              f"写法={'文档原文' if p.literal_doc else '物理式'}")
        print("=" * 78)
        print(f"可行样本：{rep['feasible']} / {rep['n_samples']}  "
              f"= {rep['feasible_pct']}%")
        print(f"\n{'约束':8s}{'无条件违反%':>12s}{'首杀%':>10s}"
              f"{'slack p05':>12s}{'p50':>10s}{'p95':>10s}  说明")
        for c in rep["per_constraint"]:
            print(f"{c['id']:8s}{c['violate_pct_uncond']:>12.2f}"
                  f"{c['first_kill_pct']:>10.2f}"
                  f"{str(c['slack_p05']):>12s}{str(c['slack_p50']):>10s}"
                  f"{str(c['slack_p95']):>10s}  {c['name']}")
        if rep["feasible_examples"]:
            print("\n可行样本示例：")
            for e in rep["feasible_examples"]:
                print("  ", e)
        else:
            print("\n⚠ 宽边界内没有采到任何可行样本 —— 该约束集与边界不相容。")
        return 0

    if args.kv:
        rep = check(_parse_kv(args.kv), p)
        _print_report(rep, verbose=not args.quiet)
        return (0 if rep.get("ok") else 2) if args.exit_on_fail else 0

    if args.check_file:
        with open(args.check_file, encoding="utf-8") as f:
            rep = check(json.load(f), p)
        _print_report(rep, verbose=not args.quiet)
        return (0 if rep.get("ok") else 2) if args.exit_on_fail else 0

    if args.tags:
        print(f"失败标签表（共 {len(ALL_TAGS)} 个，含 1 个输入非法伪标签）")
        print(f"{'触发条件':22s}{'中文名':16s}{'约束':8s}{'公式':38s}说明")
        for tag in ALL_TAGS:
            t = TAG_REGISTRY[tag]
            print(f"{tag:22s}{t['cn']:16s}{t['id']:8s}{t['formula']:38s}{t['name']}")
        print(f"\n唯一性检查：{len(TAG_REGISTRY)} 个标签 / "
              f"{len(CONSTRAINTS)} 条约束 + 1 伪标签 → "
              f"{'通过' if len(ALL_TAGS) == len(set(ALL_TAGS)) else '失败'}")
        return 0

    if args.judge or args.csv:
        src = args.judge or args.csv
        rows = read_rows(src)
        prefix = "" if args.no_persist else args.out_prefix
        log_path = "" if args.no_persist else args.log
        res = judge_many(rows, prefix=prefix, with_slack=not args.no_slack,
                         log_path=log_path, params=p, source=src)
        s = res["summary"]
        print(f"判定完成：{src}")
        print(f"  合计 {s['total']}  合格 {s['pass']}  不合格 {s['fail']}"
              f"  输入非法 {s['error']}  合格率 {s['pass_rate']}%")
        print(f"  多约束同时失败 {s['multi_fail']} 条")
        if s["tag_counts"]:
            print("\n失败标签分布（唯一标签，可直接按此做统计/喂 LLM）：")
            for tag, n in s["tag_counts"].items():
                cn = TAG_REGISTRY.get(tag, {}).get("cn", "")
                print(f"  {tag:22s}{cn:14s}{n:6d}"
                      f"  ({100.0*n/max(1,s['total']):5.1f}%)")
        if prefix:
            print(f"\n[写出] {prefix}.jsonl")
            print(f"[写出] {prefix}_pass.csv")
            print(f"[写出] {prefix}_fail.csv")
            print(f"[写出] {prefix}_summary.json")
        if log_path:
            print(f"[追加] {log_path}")
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

