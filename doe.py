# -*- coding: utf-8 -*-
"""
doe.py —— 分区采样器（8 维）：只按 LLM 推理出的三区规格撒点
================================================================================
职责边界（严格）
--------------------------------------------------------------------------------
  · 三个区怎么划、各分多少样本 → **由 LLM 推理决定**，本文件不定义、不兜底猜测。
  · 本文件只做三件事：
        ① 在宽边界内撒点（分层拉丁超立方，纯标准库）
        ② 把点交给 sampling/geom_guard.py 判定与打标（唯一判定来源）
        ③ 按传入的 zone 规格把合格样本分配进三个区，凑够各区预算
  · 本文件不产生任何失败标签，也不自定义约束。

LLM 输出的 zone 规格（本文件唯一输入）
--------------------------------------------------------------------------------
{
  "round": 1,
  "source": "llm",
  "confidence": "high",
  "summary": "一句话思路",
  "zones": [
    {"name": "GOOD", "weight": 0.65,
     "rationale": "依据（引用 MECH-00x 或失败标签）",
     "ranges": {"L_over_D": [4.5, 5.5], "arm_w_over_arm_t": [1.5, 2.0],
                "margin": [0.10, 999999]}},
    {"name": "RISK", "weight": 0.25,
     "rationale": "贴近约束边界，保留边界探索",
     "ranges": {"margin": [0.0, 0.20]}},
    {"name": "FILL", "weight": 0.10,
     "rationale": "宽边界全域兜底",
     "ranges": {}}
  ]
}

ranges 允许的键（键名照抄，别名会自动归一）
--------------------------------------------------------------------------------
  基本量    L  D  W(轴距)  Ka  Kc  n  arm_t  arm_w
  派生比值  L_over_D = L/D
            arm_w_over_arm_t = arm_w/arm_t
            Ka_plus_Kc = Ka+Kc
            b_over_L = 1-Ka-Kc
  判定量    margin  归一化最紧余量（无量纲，≥0 才合格，越接近 0 越贴约束边界）
            n_fail  触发的失败约束条数
  语义：多个键之间是**合取**（AND）；ranges 为空 = 全域。

权重带（硬约束，来自文档）
--------------------------------------------------------------------------------
  GOOD ∈ [0.60, 0.70]   RISK ∈ [0.20, 0.30]   FILL ∈ [0.05, 0.10]，和归一为 1。
  越带的会被夹回并记 warning，不会让一次 LLM 幻觉毁掉整轮采样。

算法
--------------------------------------------------------------------------------
  区谓词可含任意组合（比值、margin、基本量），无法预先写出逆变换，
  因此采用「大池过滤」：撒点 → 判定 → 按谓词归区 → 凑够即止；
  每区多收 30% 候选，再用 maximin（最远点贪心）挑选，保证子集空间填充性。
  几千点 × 13 约束的判定成本约 0.1 s，可以忽略。

用法
--------------------------------------------------------------------------------
  # 0) 打印规格 schema（直接贴给 LLM 当输出契约）
  python doe.py --schema

  # 1) 按 LLM 产出的规格文件采样
  python doe.py --n 150 --spec out/r1/zone_spec.json --out out/r1/samples.csv

  # 2) 规格从标准输入来（方便管道接 LLM）
  Get-Content out/r1/zone_spec.json | python doe.py --n 150 --spec - --out out/r1/samples.csv

  # 3) 对照组：不判约束、不分区，纯 8 维 OLHS
  python doe.py --n 150 --no-filter --out out/raw.csv
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import random
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "sampling"))
sys.path.insert(0, _HERE)

try:
    import geom_guard as guard          # 判定与打标的唯一来源
except Exception as _e:                 # pragma: no cover
    raise SystemExit(f"无法导入 sampling/geom_guard.py：{_e}") from _e

# 收缩域的体积带：越出就等比缩放
DOMAIN_VOL_LO = 0.02
DOMAIN_VOL_HI = 0.10
# 程序统一设定的目标体积：None = 只把越界值夹回带内；给定值 = 无条件缩放到该体积。
# 为什么默认接管：实测 7B 在「绝对体积」上**双向**失准——
#   旧示例（0.545%）下 15/15 次给 0.545%（照抄示例）；
#   换掉示例后立刻变成 10%（9/10）与 35.6%（主流程 r1）。
# 它能表达「位置与相对形状」，但没有体积标定能力，所以体积由程序定，模型只提供载体。
# 3% 的依据见 out/domain_vol_calibration.md：只收缩成本 185、Φp（盒内）3.76，
# 且「收缩+分区」一档对体积不敏感（277~297），故按覆盖度取 3%。
DOMAIN_VOL_TARGET: Optional[float] = 0.03
# 口径：这是「自由维体积」。用户给定若干定值后，定值维在采样时被压成零宽，
# 不再占用 3% 预算（见 _db_volume / _rescale_db 的 pinned 参数）。


# =============================================================================
# 一、宽边界（第一知识库，8 维）
# =============================================================================
# (doe 内部名, 下界, 上界) —— 与《采样agent搭建》宽边界表逐行一致
BOUNDS_ORIGINAL: List[Tuple[str, float, float]] = [
    ("L",         200.0, 350.0),
    ("D",          40.0, 100.0),
    ("wheelbase", 200.0, 300.0),
    ("a_ratio",     0.15, 0.30),
    ("c_ratio",     0.15, 0.30),
    ("n",           1.50, 3.00),
    ("arm_t",        3.0,  18.0),   # P2-12：上限 15 是首版知识库，已被认证域/数据推翻
    ("arm_w",       15.0,  27.0),
]
NAMES = [b[0] for b in BOUNDS_ORIGINAL]
BOUND = {b[0]: (b[1], b[2]) for b in BOUNDS_ORIGINAL}
K = len(BOUNDS_ORIGINAL)

# ---- 边界 profile（2026-12-07）------------------------------------------
# original：现状；expanded：放宽人为边界；process：扩域 + 工艺下限
BOUNDS_EXPANDED: List[Tuple[str, float, float]] = [
    ("L",         200.0, 350.0),
    ("D",          40.0, 100.0),
    ("wheelbase", 190.0, 320.0),
    ("a_ratio",     0.10, 0.35),
    ("c_ratio",     0.10, 0.35),
    ("n",           1.30, 3.50),
    ("arm_t",        3.0,  18.0),
    ("arm_w",       15.0,  27.0),
]
BOUNDS_PROCESS: List[Tuple[str, float, float]] = [
    ("L",         200.0, 350.0),
    ("D",          40.0, 100.0),
    ("wheelbase", 190.0, 320.0),
    ("a_ratio",     0.10, 0.35),
    ("c_ratio",     0.10, 0.35),
    ("n",           1.30, 3.50),
    ("arm_t",        4.0,  18.0),   # 工艺下限：PLA 3 mm 偏薄
    ("arm_w",       16.0,  27.0),   # 工艺下限：电机座安装余量
]
BOUNDS_CERTIFIED: List[Tuple[str, float, float]] = [
    ("L",         200.0, 350.0),
    ("D",          40.0, 100.0),
    ("wheelbase", 190.0, 320.0),
    ("a_ratio",     0.10, 0.35),
    ("c_ratio",     0.10, 0.35),
    ("n",           1.30, 3.50),
    ("arm_t",        4.0,  18.0),   # 方案 A：只把臂厚下界改为 4
    ("arm_w",       15.0,  27.0),
]
PROFILES = {
    "original": {b[0]: (b[1], b[2]) for b in BOUNDS_ORIGINAL},
    "expanded": {b[0]: (b[1], b[2]) for b in BOUNDS_EXPANDED},
    "process": {b[0]: (b[1], b[2]) for b in BOUNDS_PROCESS},
    "certified": {b[0]: (b[1], b[2]) for b in BOUNDS_CERTIFIED},
}
# 方案 A：默认 certified（arm_t ≥ 4）；expanded 仅用于历史数据对照
BOUNDS = BOUNDS_CERTIFIED
NAMES = [b[0] for b in BOUNDS]
BOUND = {b[0]: (b[1], b[2]) for b in BOUNDS}
K = len(BOUNDS)
ACTIVE_BOUND = PROFILES["certified"]


def set_profile(name: str) -> None:
    """建模/校验时切换当前边界 profile（默认 original）。"""
    global ACTIVE_BOUND
    if name not in PROFILES:
        raise ValueError(f"未知 bounds profile: {name}")
    ACTIVE_BOUND = PROFILES[name]

# 方式 2 采样器（域内分块 + 重参数化）。
# 必须放在 BOUNDS 定义之后导入：domain_zones 在模块级读 doe.BOUNDS，否则循环导入失败。
try:
    import domain_zones as dz
except Exception:                       # 缺这个模块时退回原路径
    dz = None


# =============================================================================
# 二、base 工具（纯标准库，不依赖 numpy）
# =============================================================================

def _lhs_raw(n: int, k: int, rng: random.Random) -> List[List[float]]:
    """分层拉丁超立方（只分层，不做 Φp 优化）。O(n·k)，可撑几千点。"""
    X = [[0.0] * k for _ in range(n)]
    for j in range(k):
        perm = list(range(n))
        rng.shuffle(perm)
        for i in range(n):
            X[i][j] = (perm[i] + rng.random()) / n
    return X


def _denorm(X: Sequence[Sequence[float]]) -> List[Dict[str, float]]:
    out = []
    for u in X:
        row = {}
        for (name, lo, hi), v in zip(BOUNDS, u):
            row[name] = lo + (hi - lo) * v
        out.append(row)
    return out


def phi_p(X, p: float = 15.0) -> float:
    n, k = len(X), len(X[0])
    s = 0.0
    for i in range(n - 1):
        xi = X[i]
        for j in range(i + 1, n):
            xj = X[j]
            d2 = 0.0
            for c in range(k):
                t = xi[c] - xj[c]
                d2 += t * t
            s += (d2 if d2 > 1e-12 else 1e-12) ** (-p / 2.0)
    return s ** (1.0 / p)


def _col_pearson(X, a: int, b: int) -> float:
    n = len(X)
    xa = [r[a] for r in X]
    xb = [r[b] for r in X]
    ma, mb = sum(xa) / n, sum(xb) / n
    sa = math.sqrt(sum((v - ma) ** 2 for v in xa))
    sb = math.sqrt(sum((v - mb) ** 2 for v in xb))
    if sa == 0 or sb == 0:
        return 0.0
    return sum((xa[i] - ma) * (xb[i] - mb) for i in range(n)) / (sa * sb)


def max_abs_corr(X) -> float:
    k = len(X[0])
    if k < 2:
        return 0.0
    return max(abs(_col_pearson(X, a, b)) for a, b in itertools.combinations(range(k), 2))


def olhs(n: int = 80, k: int = None, seed: int = None,
         restarts: int = 5, iters: int = 300, p: float = 15.0):
    """带 Φp 局部搜索的 OLHS（小样本用）。"""
    k = k or K
    rng = random.Random(seed)
    best_X, best_phi = None, float("inf")
    for _ in range(max(1, restarts)):
        X = _lhs_raw(n, k, rng)
        cur = phi_p(X, p)
        for _ in range(max(0, iters)):
            j = rng.randrange(k)
            a, b = rng.sample(range(n), 2)
            X[a][j], X[b][j] = X[b][j], X[a][j]
            new = phi_p(X, p)
            if new < cur:
                cur = new
            else:
                X[a][j], X[b][j] = X[b][j], X[a][j]
        if cur < best_phi:
            best_phi, best_X = cur, [row[:] for row in X]
    return best_X, {"phi_p": round(best_phi, 4),
                    "max_abs_corr": round(max_abs_corr(best_X), 4)}


def _maximin_select(pts: List[List[float]], k: int, m: int) -> List[int]:
    """最远点贪心：返回前 m 个点的索引（空间填充）。"""
    n = len(pts)
    if n == 0 or m <= 0:
        return []
    if n <= m:
        return list(range(n))
    centroid = [sum(p[c] for p in pts) / n for c in range(k)]
    d0 = [sum((p[c] - centroid[c]) ** 2 for c in range(k)) for p in pts]
    first = max(range(n), key=lambda i: d0[i])
    order = [first]
    md = [sum((pts[i][c] - pts[first][c]) ** 2 for c in range(k)) for i in range(n)]
    md[first] = -1.0
    while len(order) < m:
        nxt = max(range(n), key=lambda i: md[i])
        if md[nxt] < 0:
            break
        order.append(nxt)
        pn = pts[nxt]
        for i in range(n):
            d2 = sum((pts[i][c] - pn[c]) ** 2 for c in range(k))
            if d2 < md[i]:
                md[i] = d2
        md[nxt] = -1.0
    return order


def _to_norm(row: Dict[str, float]) -> List[float]:
    u = []
    for name, lo, hi in BOUNDS:
        v = row[name]
        u.append(0.0 if hi <= lo else min(1.0, max(0.0, (v - lo) / (hi - lo))))
    return u


def _add_derived(r: Dict[str, float]) -> None:
    r["a"] = r["a_ratio"] * r["L"]
    r["c"] = r["c_ratio"] * r["L"]
    r["b"] = r["L"] - r["a"] - r["c"]
    r["theta_cone"] = (math.degrees(math.atan((r["D"] / 2.0) / r["c"]))
                       if r["c"] > 0 else 0.0)


# =============================================================================
# 四、zone 规格：schema / 校验 / 谓词求值（全部内嵌，不依赖外部模块）
# =============================================================================
ZONE_NAMES: Tuple[str, str, str] = ("GOOD", "RISK", "FILL")

# 文档给定的权重带（硬约束）
WEIGHT_BAND: Dict[str, Tuple[float, float]] = {
    "GOOD": (0.60, 0.70),
    "RISK": (0.20, 0.30),
    "FILL": (0.05, 0.10),
}

# 基本量的别名 → 规范名（规范名与 geom_guard 记录里的 x 一致）
BASE_ALIASES: Dict[str, str] = {
    "L": "L", "D": "D", "d": "D",
    "W": "W", "wheelbase": "W", "轴距": "W",
    "Ka": "Ka", "a_ratio": "Ka",
    "Kc": "Kc", "c_ratio": "Kc",
    "n": "n",
    "arm_t": "arm_t", "arm_w": "arm_w",
}
BASE_KEYS = set(BASE_ALIASES.values())

RATIO_FN = {
    "L_over_D": lambda x: x["L"] / x["D"],
    "arm_w_over_arm_t": lambda x: x["arm_w"] / x["arm_t"],
    "Ka_plus_Kc": lambda x: x["Ka"] + x["Kc"],
    "b_over_L": lambda x: 1.0 - x["Ka"] - x["Kc"],
}
JUDGE_KEYS = {"margin", "n_fail"}
ALL_KEYS = BASE_KEYS | set(RATIO_FN) | JUDGE_KEYS

# 全局宽边界（规范名），用于把 LLM 给的区间夹回去
GLOBAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "L": (200.0, 350.0),
    "D": (40.0, 100.0),
    "W": (200.0, 300.0),
    "Ka": (0.15, 0.30),
    "Kc": (0.15, 0.30),
    "n": (1.50, 3.00),
    "arm_t": (3.0, 18.0),
    "arm_w": (15.0, 27.0),
}

SCHEMA_HINT: Dict = {
    "round": 1,
    "source": "llm",
    "confidence": "high|medium|low",
    "summary": "一句话说明本轮分区思路",
    "zones": [
        {"name": "GOOD", "weight": 0.65,
         "rationale": "依据（引用 MECH-00x 或失败标签）",
         "ranges": {"L_over_D": [4.5, 5.5],
                    "arm_w_over_arm_t": [1.5, 2.0],
                    "margin": [0.10, 999999]}},
        {"name": "RISK", "weight": 0.25,
         "rationale": "贴近硬禁区、保留边界探索",
         "ranges": {"margin": [0.0, 0.20]}},
        {"name": "FILL", "weight": 0.10,
         "rationale": "宽边界全域兜底，防止可行域遗漏",
         "ranges": {}},
    ],
}


def _pred_value(key: str, x: Dict[str, float], rec: Optional[Dict]) -> Optional[float]:
    if key in BASE_KEYS:
        return x.get(key)
    if key in RATIO_FN:
        try:
            return RATIO_FN[key](x)
        except (KeyError, ZeroDivisionError, TypeError):
            return None
    if rec is not None:
        return rec.get(key)
    return None


# GOOD 三大指标各自的依赖维（pinned 用规范名：L/D/arm_w/arm_t/a_ratio/c_ratio）
GOOD_PRIORITY_DEPS = {
    "L_over_D": ("L", "D"),
    "arm_w_over_arm_t": ("arm_w", "arm_t"),
    "Ka_plus_Kc": ("a_ratio", "c_ratio"),
    "b_over_L": ("a_ratio", "c_ratio"),
}


def _locked_indicator_value(key: str, pinned: Dict[str, float]) -> Optional[float]:
    try:
        if key == "L_over_D":
            return float(pinned["L"]) / float(pinned["D"])
        if key == "arm_w_over_arm_t":
            return float(pinned["arm_w"]) / float(pinned["arm_t"])
        if key == "Ka_plus_Kc":
            return float(pinned["a_ratio"]) + float(pinned["c_ratio"])
        if key == "b_over_L":
            return 1.0 - float(pinned["a_ratio"]) - float(pinned["c_ratio"])
    except (KeyError, ZeroDivisionError, TypeError):
        return None
    return None


def _apply_good_priority(ranges: Dict, pinned: Optional[Dict[str, float]]):
    """GOOD 的分层优先级：被定值锁死的指标不再参与判定，避免 GOOD 恒空。

    规则（与用户约定一致）：
      A. 三个指标都可调           → 原规则（三者同时落在稳健区间）
      B. 部分指标被锁死           → 剔除锁死维度的判据，其余可调指标同时满足
         · 锁在稳健带外 → 必须剔除（否则 GOOD 必空）
         · 锁在稳健带内 → 恒真，移出筛选（不改变结果，只让规格更干净）
      C. 全部指标被锁死、没有可调 → 不存在几何 GOOD 子域（用不可能谓词占位，全部回填）

    返回 (new_ranges, info, warnings)。info 可 JSON 化，随规格一起返回给上层/LLM。
    """
    pinned = dict(pinned or {})
    info = {"status": "A", "free": [], "locked_in": [], "locked_out": [],
            "pinned": sorted(pinned.keys()),
            "original": {k: list(v) for k, v in ranges.items()}}
    if not ranges:
        info["status"] = "A" if not pinned else "B"
        return {}, info, []
    if not pinned:
        info["free"] = [k for k in ranges if k in GOOD_PRIORITY_DEPS]
        return {k: list(v) for k, v in ranges.items()}, info, []

    any_free_dim = any(n not in pinned for n in NAMES)
    new: Dict[str, List[float]] = {}
    warns: List[str] = []
    for key, rng in ranges.items():
        try:
            lo, hi = float(rng[0]), float(rng[1])
        except (TypeError, IndexError, ValueError):
            continue
        deps = GOOD_PRIORITY_DEPS.get(key)
        if deps is None:
            # margin 这类整体判据：只要还有自由维就仍然可调
            if any_free_dim:
                info["free"].append(key)
                new[key] = [lo, hi]
            else:
                info["locked_out"].append({"key": key, "value": None, "range": [lo, hi]})
                warns.append(f"GOOD：{key} 在所有维度都被定值时无法构成区间，已剔除")
            continue
        if all(d in pinned for d in deps):
            v = _locked_indicator_value(key, pinned)
            if v is None:
                continue
            if lo - 1e-9 <= v <= hi + 1e-9:
                info["locked_in"].append({"key": key, "value": round(v, 6), "range": [lo, hi]})
                warns.append(f"GOOD：{key} 被定值锁定为 {v:.3g}，仍在稳健带 "
                             f"[{lo:g}, {hi:g}] 内 → 恒真，已移出筛选")
            else:
                info["locked_out"].append({"key": key, "value": round(v, 6), "range": [lo, hi]})
                warns.append(f"GOOD：{key} 被定值锁定为 {v:.3g}，超出稳健带 "
                             f"[{lo:g}, {hi:g}] → 已剔除（否则 GOOD 必空）")
            continue
        info["free"].append(key)
        new[key] = [lo, hi]

    if not new:
        info["status"] = "C"
        warns.append("当前参数下没有可调的 GOOD 指标（全部被定值锁定）→ "
                     "不存在几何 GOOD 子域，样本将由 FILL/回填产生")
        # 占位谓词：PASS 样本的 n_fail 恒为 0，永远不命中 → GOOD 区为空
        return {"n_fail": [1, 10 ** 6]}, info, warns

    info["status"] = "B" if (info["locked_in"] or info["locked_out"]) else "A"
    return new, info, warns


def zone_hit(x: Dict[str, float], rec: Optional[Dict], zone: Dict) -> bool:
    """判断一条样本是否落在某个区内（所有谓词取合取）。"""
    for key, rng in (zone.get("ranges") or {}).items():
        if not (isinstance(rng, (list, tuple)) and len(rng) == 2):
            return False
        lo, hi = float(rng[0]), float(rng[1])
        v = _pred_value(key, x, rec)
        if v is None or not (lo - 1e-9 <= v <= hi + 1e-9):
            return False
    return True


def describe_ranges(ranges: Dict) -> str:
    if not ranges:
        return "全域（无谓词）"
    parts = []
    for k, v in ranges.items():
        try:
            lo, hi = float(v[0]), float(v[1])
        except (TypeError, IndexError, ValueError):
            parts.append(f"{k}?")
            continue
        if hi >= 1e8:
            parts.append(f"{k} ≥ {lo:g}")
        elif lo <= -1e8:
            parts.append(f"{k} ≤ {hi:g}")
        else:
            parts.append(f"{k} ∈ [{lo:g}, {hi:g}]")
    return "；".join(parts)


def _weights_in_band(raw: Dict[str, float]) -> Tuple[Dict[str, float], List[str]]:
    """把三个权重投影到「落在文档带内 + 和为 1」的可行集上。

    为什么不能「先夹回再按比例归一」：夹回后和往往不是 1（如 0.7+0.2+0.05=0.95），
    按比例归一会把 GOOD 顶到 0.737，又越出 [0.60,0.70]。
    正确做法是在**带内剩余空间**里做比例调整，迭代几次即收敛
    （三条带的并集覆盖 1，可行集非空）。
    """
    notes: List[str] = []
    lo = {n: WEIGHT_BAND[n][0] for n in ZONE_NAMES}
    hi = {n: WEIGHT_BAND[n][1] for n in ZONE_NAMES}

    w: Dict[str, float] = {}
    for n in ZONE_NAMES:
        try:
            v = float(raw.get(n, (lo[n] + hi[n]) / 2))
        except (TypeError, ValueError):
            v = (lo[n] + hi[n]) / 2
        w[n] = min(hi[n], max(lo[n], v))

    for _ in range(300):
        d = 1.0 - sum(w.values())
        if abs(d) < 1e-12:
            break
        room = ({n: max(0.0, hi[n] - w[n]) for n in ZONE_NAMES} if d > 0
                else {n: max(0.0, w[n] - lo[n]) for n in ZONE_NAMES})
        tot = sum(room.values())
        if tot < 1e-12:
            break
        for n in ZONE_NAMES:
            w[n] += d * room[n] / tot
        for n in ZONE_NAMES:
            w[n] = min(hi[n], max(lo[n], w[n]))

    out = {n: round(w[n], 4) for n in ZONE_NAMES}
    # 四位小数取整后可能出现 1e-4 级缺口，微调最大项补齐（仍尽量留在带内）
    diff = round(1.0 - sum(out.values()), 4)
    if abs(diff) > 0:
        for n in sorted(ZONE_NAMES, key=lambda x: -out[x]):
            cand = round(out[n] + diff, 4)
            if lo[n] - 1e-9 <= cand <= hi[n] + 1e-9:
                out[n] = cand
                break
        else:
            n = max(ZONE_NAMES, key=lambda x: out[x])
            out[n] = round(out[n] + diff, 4)

    s0 = sum(float(raw.get(n, 0.0)) for n in ZONE_NAMES)
    if abs(s0 - 1.0) > 1e-6:
        notes.append(f"权重之和 {s0:.4f} ≠ 1，已在带内归一 → "
                     + " / ".join(f"{n}={out[n]:.3f}" for n in ZONE_NAMES))
    return out, notes


# ---------------------------------------------------------------- 区体积约束
# 为什么需要：闭环实验发现，只给「效率」信号（需撒点数）时，LLM 会把 GOOD 不断放宽，
# 用语义换效率——GOOD 体积从 2% 膨胀到 20%，效率提升 11.5 倍，但"优值区"已名存实亡。
# 因此给 GOOD 设体积上限，由程序收窄，而不是指望模型自觉。
VOLUME_CAP: Dict[str, float] = {"GOOD": 0.08}     # 硬上限：超过由程序收窄
# 下限与上限取同一个值 ⇒ 体积被**固定**为 8%。
# 理由：需撒倍数 ≈ 1/(体积 × 区内合格率)。体积固定后，候选之间的差异就纯粹来自
# 「位置」（区内合格率），才能把位置选择变成一个可比较、可优化的单一维度。
VOLUME_FLOOR: Dict[str, float] = {"GOOD": 0.08}   # 低于则自动放宽到 8%
VOLUME_N = 6000                                   # 蒙特卡洛点数

# RISK 区 margin 上界的允许带（程序带，硬约束）。
# 为什么单独管这一个数：它是**成本主因**——实测（n=150，域 3%）margin 上界
#   0.30 → 每个 RISK 样本约 2.3 点
#   0.25 → 约 2.6 点
#   0.20 → 约 3.4 点
#   0.15 → 约 4.5 点
#   0.10 → 约 6.5 点
# 而 RISK 占 30% 配额，所以上界每收 0.05，总需撒就涨 15%~30%。
# 7B 对这个数的语义直觉（"RISK 就该更贴边界"）与成本目标正好相反：
# 实测它一边在 summary 里写"放宽 RISK 区谓词"，一边把 0.2 收成 0.1，
# 把需撒从 2.03 推到 3.31。所以上界由程序夹住，下限与权重仍留给模型。
RISK_MARGIN_UPPER_BAND: Tuple[float, float] = (0.20, 0.30)

# 放宽时单个比值谓词的最大跨度 = 该比值观测范围的这个比例。
# 没有这个约束，程序为了凑够目标体积会把几何谓词撑成几乎全域
# （实测出现过 L/D ∈ [3.25, 6.75]，而全域是 2~8.75），分区就退化了。
MAX_RATIO_SPAN = 0.70
_VOL_CACHE: Dict[str, object] = {"pts": None, "ratio_obs": None}


def _ratio_bounds(pts=None):
    """在合格点上统计各比值的**观测范围**，作为放宽时的物理上限。

    没有这个，放宽 `L_over_D` 会把区间扩成 [−10, 20] 这种没有意义的区间。
    """
    if _VOL_CACHE.get("ratio_obs") is not None:
        return _VOL_CACHE["ratio_obs"]
    pts = pts if pts is not None else _volume_points()
    obs: Dict[str, List[float]] = {}
    for x, rec in pts:
        if rec.get("verdict") != "PASS":
            continue
        for k, fn in RATIO_FN.items():
            try:
                v = fn(x)
            except (KeyError, ZeroDivisionError, TypeError):
                continue
            if k not in obs:
                obs[k] = [v, v]
            else:
                obs[k][0] = min(obs[k][0], v)
                obs[k][1] = max(obs[k][1], v)
    _VOL_CACHE["ratio_obs"] = obs
    return obs


def _volume_points(n: int = VOLUME_N, seed: int = 20261127):
    """宽边界内均匀撒点并判定一次，缓存供体积估计复用。

    存 (规范名 x, judge 记录)：既能算比值谓词，也能算 margin 谓词。
    FAIL 样本 margin<0，因此不会被"要求 margin≥0"的区命中——与
    「只有合格样本才可能进区」的语义一致。
    """
    if _VOL_CACHE.get("pts") is not None:
        return _VOL_CACHE["pts"]
    rng = random.Random(seed)
    pts = []
    for _ in range(n):
        row = {name: rng.uniform(lo, hi) for name, lo, hi in BOUNDS}
        rec = guard.judge(row, with_slack=False)
        pts.append((rec.get("x") or {}, rec))
    _VOL_CACHE["pts"] = pts
    return pts


def _volume_points_in(domain: Dict, n: int = VOLUME_N, seed: int = 20261127,
                      pinned: Optional[Iterable[str]] = None):
    """在给定**域内**均匀撒点并判定，用于计算「区占域的比例」。

    pinned 给定时，定值维取定值（模拟真实采样切片），只在自由维撒点——
    区的占比必须在这个切片上量，否则定值一压，"GOOD 占域 x%" 会失真。
    """
    skip = set(pinned or ())
    rng = random.Random(seed)
    pts = []
    for _ in range(n):
        row = {}
        for name in NAMES:
            if name in skip:
                row[name] = float(pinned[name])
            else:
                row[name] = rng.uniform(domain["bounds"][name][0],
                                        domain["bounds"][name][1])
        rec = guard.judge(row, with_slack=False)
        pts.append((rec.get("x") or {}, rec))
    return pts


def estimate_volume(zone: Dict, pts=None) -> float:
    """估计某区在给定点集上的体积占比（0~1）。"""
    pts = pts if pts is not None else _volume_points()
    if not pts:
        return 0.0
    hit = sum(1 for x, rec in pts if zone_hit(x, rec, zone))
    return hit / len(pts)


def _shrink_zone(zone: Dict, f: float) -> Dict:
    """按比例 f 把各区间向中点收窄（f=1 不变，f→0 收成一点）。

    margin / n_fail 不收窄：它们表达「离边界多远」，收窄没有几何含义。
    """
    out = {"name": zone["name"], "weight": zone["weight"],
           "rationale": zone.get("rationale", ""), "ranges": {}}
    for k, v in (zone.get("ranges") or {}).items():
        lo, hi = float(v[0]), float(v[1])
        if k in JUDGE_KEYS:
            out["ranges"][k] = [lo, hi]
            continue
        mid = (lo + hi) / 2.0
        nlo = mid - (mid - lo) * f
        nhi = mid + (hi - mid) * f
        if k in GLOBAL_BOUNDS:
            g_lo, g_hi = GLOBAL_BOUNDS[k]
            nlo, nhi = max(g_lo, nlo), min(g_hi, nhi)
        if nhi - nlo < 1e-9:
            nhi = nlo + 1e-6
        out["ranges"][k] = [round(nlo, 8), round(nhi, 8)]
    return out


def _expand_zone(zone: Dict, f: float, rob: Dict[str, List[float]]) -> Dict:
    """按比例 f≥1 把各区间围绕中点向外扩（f=1 不变）。

    裁剪规则：基本量夹回全局宽边界；比值夹回**合格点上的观测范围**；
    margin / n_fail 不动。
    """
    out = {"name": zone["name"], "weight": zone["weight"],
           "rationale": zone.get("rationale", ""), "ranges": {}}
    for k, v in (zone.get("ranges") or {}).items():
        lo, hi = float(v[0]), float(v[1])
        if k in JUDGE_KEYS:
            out["ranges"][k] = [lo, hi]
            continue
        mid = (lo + hi) / 2.0
        nlo = mid - (mid - lo) * f
        nhi = mid + (hi - mid) * f
        if k in GLOBAL_BOUNDS:
            g_lo, g_hi = GLOBAL_BOUNDS[k]
            nlo, nhi = max(g_lo, nlo), min(g_hi, nhi)
        elif k in rob:
            nlo, nhi = max(rob[k][0], nlo), min(rob[k][1], nhi)
            # 跨度上限：防止把谓词撑成接近全域（那等于没有谓词）
            obs_span = rob[k][1] - rob[k][0]
            max_w = MAX_RATIO_SPAN * obs_span
            if obs_span > 1e-12 and (nhi - nlo) > max_w:
                c = (nlo + nhi) / 2.0
                nlo, nhi = c - max_w / 2.0, c + max_w / 2.0
                nlo, nhi = max(rob[k][0], nlo), min(rob[k][1], nhi)
        if nhi - nlo < 1e-9:
            nhi = nlo + 1e-6
        out["ranges"][k] = [round(nlo, 8), round(nhi, 8)]
    return out


def clamp_zone_volume(zone: Dict, lo_target: Optional[float],
                      hi_target: Optional[float], pts=None,
                      min_f: float = 0.02, max_f: float = 12.0,
                      iters: int = 14):
    """把区体积夹到 [lo_target, hi_target] 带内：超上限收窄，低于下限**自动放宽**。

    为什么下限也要程序管：闭环实验里，只要提示词出现"0.4%"这种锚点，7B 模型就会
    一路把 GOOD 收窄到 0.4%，需撒倍数升到 235 倍。与其反复改提示词，不如把体积
    交给程序夹死，把 LLM 的自由度留给「区放哪里、用什么谓词」。

    返回 (zone_new, v_before, v_after, f, action)，action ∈ {"none","shrink","expand"}。
    """
    pts = pts if pts is not None else _volume_points()
    v0 = estimate_volume(zone, pts)

    # ① 超上限 → 收窄
    if hi_target is not None and v0 > hi_target:
        lo_f, hi_f = min_f, 1.0
        best = None
        for _ in range(iters):
            f = (lo_f + hi_f) / 2.0
            z = _shrink_zone(zone, f)
            v = estimate_volume(z, pts)
            if v <= hi_target:
                best = (z, v, f)
                lo_f = f
            else:
                hi_f = f
        if best is None:
            z = _shrink_zone(zone, min_f)
            best = (z, estimate_volume(z, pts), min_f)
        return best[0], v0, best[1], best[2], "shrink"

    # ② 低于下限 → 放宽（找能满足下限的最小 f，避免冲到上限）
    if lo_target is not None and v0 < lo_target:
        rob = _ratio_bounds(pts)
        lo_f, hi_f = 1.0, max_f
        best = None
        for _ in range(iters):
            f = (lo_f + hi_f) / 2.0
            z = _expand_zone(zone, f, rob)
            v = estimate_volume(z, pts)
            if v >= lo_target:
                best = (z, v, f)
                hi_f = f                      # 还能更小，继续压
            else:
                lo_f = f
        if best is None:                      # 放到最大仍不够
            z = _expand_zone(zone, max_f, rob)
            best = (z, estimate_volume(z, pts), max_f)
        return best[0], v0, best[1], best[2], "expand"

    return zone, v0, v0, 1.0, "none"


def validate_spec(spec: Dict, round_no: int = 0,
                  pinned: Optional[Dict[str, float]] = None
                  ) -> Tuple[Optional[Dict], List[str], List[str]]:
    """校验并修正 LLM 给出的 zone 规格。

    返回 (spec_fixed | None, errors, warnings)。
    errors 非空 → 规格不可用（调用方应让 LLM 重写或换用上一轮规格）。
    """
    errors: List[str] = []
    warnings: List[str] = []

    if not isinstance(spec, dict):
        return None, ["规格不是 JSON 对象"], warnings
    zones_in = spec.get("zones")
    if not isinstance(zones_in, list) or not zones_in:
        return None, ["缺少 zones 列表"], warnings

    by_name: Dict[str, Dict] = {}
    for z in zones_in:
        if not isinstance(z, dict):
            warnings.append("zones 里有非对象条目，已丢弃")
            continue
        name = str(z.get("name", "")).strip().upper()
        if name not in ZONE_NAMES:
            warnings.append(f"未知区名 {name!r}，已丢弃（只允许 {ZONE_NAMES}）")
            continue
        if name in by_name:
            warnings.append(f"区 {name} 重复，保留第一条")
            continue
        by_name[name] = z

    missing = [n for n in ZONE_NAMES if n not in by_name]
    if missing:
        return None, [f"缺少区 {missing}（三区必须齐全，兜底区不能省）"], warnings

    out_zones: List[Dict] = []
    for name in ZONE_NAMES:
        z = by_name[name]
        # ---- 权重：夹回文档带 ----
        lo_w, hi_w = WEIGHT_BAND[name]
        try:
            w = float(z.get("weight"))
        except (TypeError, ValueError):
            w = round((lo_w + hi_w) / 2, 3)
            warnings.append(f"{name}.weight 非数值，取带内中值 {w}")
        if w < lo_w - 1e-9 or w > hi_w + 1e-9:
            wc = min(hi_w, max(lo_w, w))
            warnings.append(f"{name}.weight={w:g} 越出文档带 "
                            f"[{lo_w:g},{hi_w:g}]，夹回 {wc:g}")
            w = wc

        # ---- 谓词 ----
        ranges_in = z.get("ranges") or {}
        if not isinstance(ranges_in, dict):
            warnings.append(f"{name}.ranges 不是对象，按空处理（=全域）")
            ranges_in = {}
        ranges: Dict[str, List[float]] = {}
        for k, v in ranges_in.items():
            key = BASE_ALIASES.get(k, k)
            if key not in ALL_KEYS:
                warnings.append(f"{name}.ranges 含未知键 {k!r}，已丢弃")
                continue
            if not (isinstance(v, (list, tuple)) and len(v) == 2):
                warnings.append(f"{name}.{key} 不是 [lo,hi]，已丢弃")
                continue
            try:
                a, b = float(v[0]), float(v[1])
            except (TypeError, ValueError):
                warnings.append(f"{name}.{key} 非数值，已丢弃")
                continue
            if a > b:
                a, b = b, a
                warnings.append(f"{name}.{key} 上下界颠倒，已交换")
            if key in GLOBAL_BOUNDS:                       # 基本量夹回全局边界
                g_lo, g_hi = GLOBAL_BOUNDS[key]
                if a < g_lo - 1e-9 or b > g_hi + 1e-9:
                    a2, b2 = max(g_lo, a), min(g_hi, b)
                    if b2 <= a2:
                        warnings.append(f"{name}.{key} 与全局边界无交集，已丢弃")
                        continue
                    warnings.append(
                        f"{name}.{key}=[{a:g},{b:g}] 超出全局 "
                        f"[{g_lo:g},{g_hi:g}]，夹为 [{a2:g},{b2:g}]")
                    a, b = a2, b2
            ranges[key] = [round(a, 8), round(b, 8)]

        # margin 语义修正：GOOD 只要"离边界够远"，上界没有意义。
        # 若 LLM 写成双边（如 [0.1, 0.2]），会切掉最稳健的样本，还会让程序为了凑体积
        # 把几何谓词撑成几乎全域 —— 实测出现过这种退化。RISK 的双边是有意义的
        # （margin ∈ [0, 0.2] 表示"贴边界"），所以只对 GOOD 开上界。
        if name == "GOOD" and "margin" in ranges and ranges["margin"][1] < 1e6:
            warnings.append(
                f"GOOD.margin 上界 {ranges['margin'][1]:g} 无意义（越高越稳健），"
                f"已改为开区间 margin ≥ {ranges['margin'][0]:g}")
            ranges["margin"][1] = 1e9

        if name != "FILL" and not ranges:
            warnings.append(f"{name} 没有任何谓词，等价全域，会吞掉所有样本")

        # RISK.margin 上界：程序带（成本主因，见 RISK_MARGIN_UPPER_BAND 注释）
        if name == "RISK" and "margin" in ranges:
            lo_m, hi_m = ranges["margin"]
            b_lo, b_hi = RISK_MARGIN_UPPER_BAND
            if hi_m < b_lo - 1e-9 or hi_m > b_hi + 1e-9:
                new_hi = min(b_hi, max(b_lo, hi_m))
                warnings.append(
                    f"RISK.margin 上界 {hi_m:g} 越出程序带 "
                    f"[{b_lo:g}, {b_hi:g}]（每收 0.05 总需撒涨 15%~30%），"
                    f"已夹为 {new_hi:g}")
                ranges["margin"] = [lo_m, new_hi]

        out_zones.append({
            "name": name,
            "weight": round(w, 4),
            "rationale": str(z.get("rationale", ""))[:300],
            "ranges": ranges,
        })

    # ---- 权重归一（必须在带内归一，否则夹回后被归一又顶出带外）----
    raw_w = {z["name"]: z["weight"] for z in out_zones}
    fixed_w, wnotes = _weights_in_band(raw_w)
    warnings.extend(wnotes)
    for z in out_zones:
        z["weight"] = fixed_w[z["name"]]

    # ---- GOOD 分层优先级：定值锁死的指标不参与判定 ----
    good_zone = next((z for z in out_zones if z["name"] == "GOOD"), None)
    good_rule = None
    if good_zone is not None:
        nr, good_rule, gw = _apply_good_priority(good_zone.get("ranges") or {},
                                                 pinned)
        good_zone["ranges"] = nr
        if good_rule["status"] == "C":
            good_zone["status"] = "empty"
        warnings.extend(gw)

    # ---- 收缩域（可选）：先解析，因为它决定后面用哪种体积口径 ----
    domain = _parse_domain(spec.get("domain"), warnings, pinned=pinned)

    # ---- 区体积 ----
    # 有 domain 时，区的体积是相对「域」而非全局框，因此不做全局口径的收窄/放宽，
    # 只统计各区的**相对占比**并给告警（域内分块采样本身就会落在区内）。
    pts = _volume_points()
    vol_info: Dict = {"n_points": len(pts), "caps": dict(VOLUME_CAP),
                      "floors": dict(VOLUME_FLOOR)}
    if domain is not None:
        zpts = _volume_points_in(domain, len(pts), pinned=pinned)
        vol_info["mode"] = "relative_to_domain"
        vol_info["pinned"] = sorted((pinned or {}).keys())
        vol_info["domain_volume"] = round(_db_volume(domain["bounds"],
                                                     (pinned or {}).keys()), 6)
        for z in out_zones:
            if z.get("status") == "empty":
                vol_info[z["name"]] = {"empty": True}
                continue
            frac = estimate_volume(z, zpts)
            vol_info[z["name"]] = {"fraction_of_domain": round(frac, 4)}
            where = "切片（自由维域）" if pinned else "域"
            if z["name"] == "GOOD" and frac < 0.10:
                warnings.append(f"GOOD 只占{where}的 {frac:.1%}，配额会很难填（建议 ≥10%）")
            if z["name"] == "GOOD" and frac > 0.90:
                warnings.append(f"GOOD 占{where}的 {frac:.1%}，几乎等于全域，分区失去意义")
    else:
        for i, z in enumerate(out_zones):
            if z.get("status") == "empty":
                vol_info[z["name"]] = {"empty": True}
                continue
            cap = VOLUME_CAP.get(z["name"])
            floor = VOLUME_FLOOR.get(z["name"])
            v0 = estimate_volume(z, pts)
            z2, vb, va, f, act = clamp_zone_volume(z, floor, cap, pts)
            if act == "shrink":
                z2["weight"] = z["weight"]
                out_zones[i] = z2
                warnings.append(
                    f"{z['name']} 体积 {vb:.2%} 超过上限 {cap:.0%}，"
                    f"已按 f={f:.2f} 向中点收窄 → {va:.2%}")
            elif act == "expand":
                z2["weight"] = z["weight"]
                out_zones[i] = z2
                warnings.append(
                    f"{z['name']} 体积 {vb:.2%} 低于下限 {floor:.0%}，"
                    f"已按 f={f:.2f} 自动放宽 → {va:.2%}（避免采样代价爆炸）")
            vol_info[z["name"]] = {
                "before": round(vb, 4), "after": round(va, 4),
                "cap": cap, "floor": floor,
                "action": act,
                **({"f": round(f, 3)} if act != "none" else {}),
            }

    fixed = {
        "good_rule": good_rule,
        "round": int(round_no or spec.get("round") or 0),
        "source": str(spec.get("source", "llm")),
        "confidence": str(spec.get("confidence", "medium")),
        "summary": str(spec.get("summary", ""))[:600],
        "zones": out_zones,
        "volume": vol_info,
    }

    # ---- 收缩域：上面已解析，这里只挂到规格上 ----
    # 有 domain 时走「收缩边界 + 分区」（方式 2）；没有则保持原行为（全框撒点 + 事后筛选）。
    if domain is not None:
        fixed["domain"] = domain
    return fixed, errors, warnings


def _db_volume(db: Dict[str, List[float]],
               pinned: Optional[Iterable[str]] = None) -> float:
    """矩形域相对宽边界的体积比。

    pinned：用户给定的定值维。这些维在采样时会被压成 [v, v]，
    **不应再占用 3% 的体积预算**——否则固定维拿的带宽越大，其余维被放得越宽
    （实测固定 L/D 时 8 维口径 3%、自由维实际 49%）。
    """
    skip = set(pinned or ())
    v = 1.0
    for n in NAMES:
        if n in skip:
            continue
        v *= (db[n][1] - db[n][0]) / (BOUND[n][1] - BOUND[n][0])
    return v


def _rescale_db(db: Dict[str, List[float]], target: float,
                pinned: Optional[Iterable[str]] = None,
                iters: int = 8) -> Dict[str, List[float]]:
    """围绕各维中点**等比**缩放，使体积逼近 target；位置与相对比例不变。

    pinned：定值维不参与缩放（它本来就会被压成零宽），只缩自由维。
    因为贴着宽边界时缩放会被 BOUND 截断，体积与缩放因子不是解析关系，迭代逼近。
    """
    skip = set(pinned or ())
    free = [n for n in NAMES if n not in skip]
    if not free:
        return db
    for _ in range(iters):
        cur = _db_volume(db, pinned)
        if cur <= 0 or abs(cur - target) <= 0.002 * target:
            break
        k = (target / cur) ** (1.0 / len(free))
        for n in free:
            c = (db[n][0] + db[n][1]) / 2.0
            half = (db[n][1] - db[n][0]) / 2.0 * k
            g_lo, g_hi = BOUND[n]
            db[n] = [max(g_lo, c - half), min(g_hi, c + half)]
    return db


def _parse_domain(dom_in, warnings: List[str],
                  pinned: Optional[Iterable[str]] = None) -> Optional[Dict]:
    """解析 LLM 给的收缩域：bounds 只表达「位置 + 相对形状」，体积由程序夹到 [2%,10%]。

    为什么体积归程序管：7B 没有成本模型。实测 15/15 次（主流程 5 轮 + 冷启动 10 次）
    都给出同一个远低于下限的 0.545%——而且那是从 rule.md §6 的示例照抄来的，
    不是它自己算的。夹回后**位置与相对比例不变、只改刻度**，所以「夹取」不是纠错，
    而是把体积的决定权明确收归程序（标定见 out/domain_vol_calibration.md）。
    """
    if not isinstance(dom_in, dict):
        return None
    raw_b = dom_in.get("bounds")
    if not isinstance(raw_b, dict) or not raw_b:
        return None
    REV = {"L": "L", "D": "D", "W": "wheelbase", "Ka": "a_ratio",
           "Kc": "c_ratio", "n": "n", "arm_t": "arm_t", "arm_w": "arm_w"}
    db: Dict[str, List[float]] = {}
    for k, v in raw_b.items():
        ck = BASE_ALIASES.get(k, k)
        if ck not in REV:
            warnings.append(f"domain.bounds 未知键 {k!r}，已丢弃")
            continue
        dn = REV[ck]
        if not (isinstance(v, (list, tuple)) and len(v) == 2):
            warnings.append(f"domain.{k} 格式错误，已丢弃")
            continue
        try:
            a, b = float(v[0]), float(v[1])
        except (TypeError, ValueError):
            warnings.append(f"domain.{k} 非数值，已丢弃")
            continue
        if a > b:
            a, b = b, a
        g_lo, g_hi = BOUND[dn]
        a, b = max(g_lo, a), min(g_hi, b)
        if b - a < 1e-9:
            if dn in set(pinned or {}):
                db[dn] = [a, b]      # 定值维零宽 band 是正常的（LLM 按定值写）
                continue
            warnings.append(f"domain.{k} 与宽边界无交集，已丢弃")
            continue
        db[dn] = [a, b]
    if len(db) < len(NAMES):
        missing = [n for n in NAMES if n not in db]
        for n in missing:
            db[n] = list(BOUND[n])
        warnings.append(f"domain 缺少 {missing}，这些维度按宽边界处理")

    pinned_set = set(pinned or {})
    pinned = sorted(pinned_set)
    vol = _db_volume(db, pinned_set)
    vol0 = vol
    label = "自由维体积" if pinned else "domain 体积"
    if DOMAIN_VOL_TARGET is not None and abs(vol - DOMAIN_VOL_TARGET) > 1e-4:
        # 程序统一设定体积（默认 3%）：模型只提供位置与相对形状。
        db = _rescale_db(db, DOMAIN_VOL_TARGET, pinned)
        vol = _db_volume(db, pinned)
        warnings.append(
            f"{label}由程序统一设定：模型原给 {vol0:.2%} → {vol:.2%}"
            f"（位置与相对形状完整保留"
            + ("，定值维不计入体积）" if pinned else "）"))
    elif vol < DOMAIN_VOL_LO or vol > DOMAIN_VOL_HI:
        t = min(DOMAIN_VOL_HI, max(DOMAIN_VOL_LO, vol))
        db = _rescale_db(db, t, pinned)
        vol = _db_volume(db, pinned)
        warnings.append(
            f"{label} {vol0:.2%} 越出允许带 "
            f"[{DOMAIN_VOL_LO:.0%}, {DOMAIN_VOL_HI:.0%}]，"
            f"已由程序夹到 {vol:.2%}（位置与相对形状保留）")
    return {"bounds": db, "volume": round(vol, 5),
            "volume_raw": round(vol0, 5),
            "pinned": sorted(pinned),
            "source": str(dom_in.get("source", "llm"))}


def load_spec(path: str) -> Dict:
    """读规格文件；path='-' 表示从 stdin 读（便于管道接 LLM 输出）。

    统一用 utf-8-sig 读：Windows 下 PowerShell / 记事本写出的 JSON 常带 BOM，
    用 utf-8 读会直接 JSONDecodeError。
    """
    if path == "-":
        raw = sys.stdin.read()
    else:
        with open(path, encoding="utf-8-sig") as f:
            raw = f.read()
    raw = raw.lstrip("\ufeff")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as e:
        raise SystemExit(f"zone 规格不是合法 JSON：{e}")
    fixed, errs, warns = validate_spec(obj)
    if errs:
        raise SystemExit(f"zone 规格校验失败：{errs}")
    for w in warns:
        print(f"[规格告警] {w}")
    return fixed


def spec_table(spec: Dict) -> str:
    lines = [f"round={spec.get('round')}  source={spec.get('source')}  "
             f"confidence={spec.get('confidence')}"]
    dom = spec.get("domain")
    if dom:
        b = dom["bounds"]
        v = dom.get("volume", 0)
        raw = dom.get("volume_raw")
        extra = (f"（程序设定；模型原给 {raw:.2%}）"
                 if isinstance(raw, (int, float)) and abs(raw - v) > 1e-4 else "")
        lines.append(f"  收缩域：体积 {v:.2%}{extra}  "
                     f"L∈{b['L'][0]:g}~{b['L'][1]:g}  D∈{b['D'][0]:g}~{b['D'][1]:g}  "
                     f"arm_t∈{b['arm_t'][0]:g}~{b['arm_t'][1]:g}")
    if spec.get("summary"):
        lines.append(f"  说明：{spec['summary']}")
    vol = spec.get("volume") or {}
    rel = vol.get("mode") == "relative_to_domain"
    for z in spec["zones"]:
        vinfo = vol.get(z["name"]) or {}
        vtxt = ""
        if vinfo and rel:
            frac = vinfo.get("fraction_of_domain")
            if frac is not None:
                vtxt = f"  占域 {frac:.1%}"
        elif vinfo:
            vtxt = f"  体积 {vinfo.get('after', 0):.2%}"
            if vinfo.get("action") in ("shrink", "expand"):
                vtxt += (f"（原 {vinfo.get('before', 0):.2%}，"
                         f"已{'收窄' if vinfo['action'] == 'shrink' else '放宽'}）")
        lines.append(f"  {z['name']:5s} w={z['weight']:.2f}  "
                     f"{describe_ranges(z['ranges'])}{vtxt}")
        if z.get("rationale"):
            lines.append(f"        依据：{z['rationale'][:120]}")
    return "\n".join(lines)


# =============================================================================
# 五、按规格采样
# =============================================================================

def sample_by_spec(spec: Dict, n_total: int = 150, seed: Optional[int] = None,
                   overshoot: float = 1.3, batch0: int = 400,
                   max_batches: int = 40, params: Optional[guard.Params] = None,
                   guard_prefix: str = "", log_path: str = "",
                   verbose: bool = True, batch: Optional[int] = None,
                   fixed: Optional[Dict[str, float]] = None) -> Dict:
    """按 zone 规格生成 n_total 个合格样本。

    spec 必须已通过 validate_spec。返回 {"rows": [...], "log": {...}}。
    """
    # ---- 有 domain 就走「收缩边界 + 分区」（方式 2）----
    if spec.get("domain") and dz is not None:
        return _sample_by_domain(spec, n_total, seed, params,
                                 guard_prefix, log_path, verbose, batch=batch,
                                 fixed=fixed)

    zones = spec["zones"]
    by_name = {z["name"]: z for z in zones}
    need = {z["name"]: (0 if z.get("status") == "empty"
                        else int(round(z["weight"] * n_total))) for z in zones}
    rem = n_total - sum(need.values())
    if rem:
        anchor = ("GOOD" if need.get("GOOD", 0) > 0
                  else ("FILL" if "FILL" in need else zones[0]["name"]))
        need[anchor] += rem
    target = {n: max(need[n], int(math.ceil(need[n] * overshoot))) for n in need}

    got: Dict[str, List[Tuple[Dict, Dict]]] = {n: [] for n in need}
    hit_total: Dict[str, int] = {n: 0 for n in need}

    rng = random.Random(seed)
    t0 = time.time()
    pool_rows: List[Dict] = []
    pass_cnt = 0
    batches = 0

    while batches < max_batches and not all(len(got[n]) >= target[n] for n in need):
        batches += 1
        remaining = sum(max(0, target[n] - len(got[n])) for n in need)
        hit_rate = ((sum(len(v) for v in got.values()) / len(pool_rows))
                    if pool_rows else 0.15)
        size = int(max(batch0, min(4000, remaining / max(hit_rate, 0.02) * 1.2)))

        rows = _denorm(_lhs_raw(size, K, rng))
        for off, r in enumerate(rows):
            r["case"] = f"p{len(pool_rows) + off:06d}"
            pool_rows.append(r)

        recs = [guard.judge(r, case=r["case"], with_slack=False, params=params)
                for r in rows]
        for r, rec in zip(rows, recs):
            if rec["verdict"] != "PASS":
                continue
            pass_cnt += 1
            x = rec["x"]
            cands = [z for z in zones if zone_hit(x, rec, z)]
            if not cands:
                continue
            for z in cands:
                hit_total[z["name"]] += 1
            cands.sort(key=lambda z: target[z["name"]] - len(got[z["name"]]),
                       reverse=True)
            for z in cands:
                n = z["name"]
                if len(got[n]) < target[n]:
                    got[n].append((r, rec))
                    break

        if verbose:
            print(f"  [batch {batches}] 撒点 {size}  池 {len(pool_rows)}  "
                  f"合格 {pass_cnt}  已收 "
                  + " ".join(f"{n}={len(got[n])}/{target[n]}" for n in need))

    # ---- maximin 挑选到 need ----
    final: List[Dict] = []
    achieved: Dict[str, int] = {}
    for n in need:
        zone = by_name[n]
        pool = got[n]
        picked = ([pool[i] for i in
                   _maximin_select([_to_norm(r) for r, _ in pool], K, need[n])]
                  if pool else [])
        achieved[n] = len(picked)
        for r, rec in picked:
            row = dict(r)
            row["zone"] = zone["name"]
            row["zone_weight"] = zone["weight"]
            row["margin"] = rec["margin"]
            row["margin_slack"] = rec["margin_slack"]
            row["margin_tag"] = rec["margin_tag"]
            _add_derived(row)
            final.append(row)

    Xn = [_to_norm(r) for r in final]
    metrics = {
        "phi_p": round(phi_p(Xn), 4) if len(Xn) > 1 else None,
        "max_abs_corr": round(max_abs_corr(Xn), 4) if len(Xn) > 1 else None,
    }

    log = {
        "spec_round": spec.get("round"),
        "spec_source": spec.get("source"),
        "n_requested": n_total,
        "n_final": len(final),
        "need": need,
        "achieved": achieved,
        "zone_coverage": {n: round(100.0 * achieved[n] / max(1, need[n]), 1)
                          for n in need},
        "achieved_pct": {n: round(100.0 * achieved[n] / max(1, len(final)), 1)
                         for n in need},
        "batches": batches,
        "pool_size": len(pool_rows),
        "pool_pass": pass_cnt,
        "pool_pass_rate": round(100.0 * pass_cnt / max(1, len(pool_rows)), 2),
        "zone_hits": hit_total,
        "metrics": metrics,
        "elapsed_s": round(time.time() - t0, 2),
        "bounds": {k: list(v) for k, v in BOUND.items()},
        "zone_ranges": {z["name"]: z["ranges"] for z in zones},
    }

    if guard_prefix:
        gres = guard.judge_many(pool_rows, prefix=guard_prefix,
                                with_slack=False, log_path=log_path,
                                source="doe.pool")
        log["guard_summary"] = {k: gres["summary"][k] for k in
                                ("total", "pass", "fail", "pass_rate",
                                 "multi_fail", "tag_counts")}

    if verbose:
        print(f"  [汇总] 请求 {need} → 实际 {achieved}"
              f"  池 {len(pool_rows)} 点，合格率 {log['pool_pass_rate']}%"
              f"  用时 {log['elapsed_s']} s")
        short = [n for n in need if achieved[n] < need[n]]
        if short:
            print(f"  ⚠ 未达预算：{ {n: (need[n], achieved[n]) for n in short} }"
                  f" —— 该区候选不足，宜让 LLM 放宽谓词或调高权重")

    return {"rows": final, "log": log}


# =============================================================================
# 五-B、方式 2：收缩边界 + 分区（域内分块采样）
# =============================================================================

def _sample_by_domain(spec: Dict, n_total: int, seed: Optional[int],
                      params: Optional[guard.Params], guard_prefix: str,
                      log_path: str, verbose: bool,
                      batch: Optional[int] = None,
                      fixed: Optional[Dict[str, float]] = None) -> Dict:
    """调用 sampling/domain_zones 在「域 ∩ 区」内分块采样，并映射成统一日志。

    与旧路径的区别只在撒点范围：从全宽边界换成 box_k = 域 ∩ 区。
    其余（判定、打标、报告格式）完全一致，上层无需改动。
    """
    t0 = time.time()
    dom = {"bounds": spec["domain"]["bounds"], "coupling": {}}
    res = dz.sample_domain_zones({"domain": dom, "zones": spec["zones"]},
                                 n_total=n_total, seed=seed,
                                 **({"batch": int(batch)} if batch else {}),
                                 **({"fixed": fixed} if fixed else {}))
    rows, lg = res["rows"], res["log"]
    # 补上 zone_weight（下游 CSV 要这一列）
    wz = {z["name"]: z["weight"] for z in spec["zones"]}
    for r in rows:
        r.setdefault("zone_weight", wz.get(r.get("zone"), ""))

    Xn = [_to_norm(r) for r in rows]
    metrics = {
        "phi_p": round(phi_p(Xn), 4) if len(Xn) > 1 else None,
        "max_abs_corr": round(max_abs_corr(Xn), 4) if len(Xn) > 1 else None,
    }
    need = lg["need"]
    achieved = lg["achieved"]
    log = {
        "spec_round": spec.get("round"),
        "spec_source": spec.get("source"),
        "sampling_mode": "domain_zones(方式2)",
        "n_requested": n_total,
        "n_final": lg["n_final"],
        "need": need,
        "achieved": achieved,
        "zone_coverage": {k: round(100.0 * achieved.get(k, 0) / max(1, need[k]), 1)
                          for k in need},
        "batches": lg["batches"],
        "pool_size": lg["N"],
        "pool_pass": lg["valid_seen"],
        "pool_pass_rate": lg["pool_pass_rate"],
        "zone_hits": achieved,
        "metrics": metrics,
        "elapsed_s": round(time.time() - t0, 2),
        "bounds": {k: list(v) for k, v in BOUND.items()},
        "domain": {"volume": lg["domain_volume"], "bounds": dom["bounds"]},
        "per_zone": lg["per_zone"],
        "backfilled": lg["backfilled"],
        "zone_ranges": {z["name"]: z["ranges"] for z in spec["zones"]},
    }

    pool_rows = lg.get("pool") or []
    if guard_prefix and pool_rows:
        gres = guard.judge_many(pool_rows, prefix=guard_prefix,
                                with_slack=False, log_path=log_path,
                                source="doe.domain_pool")
        log["guard_summary"] = {k: gres["summary"][k] for k in
                                ("total", "pass", "fail", "pass_rate",
                                 "multi_fail", "tag_counts")}

    if verbose:
        print(f"  [域内分块] 域体积 {lg['domain_volume']:.2%}  "
              f"撒点 {lg['N']}  合格率 {lg['pool_pass_rate']}%  "
              f"入册 {lg['n_final']}  批 {lg['batches']}  "
              f"用时 {log['elapsed_s']} s")
        short = [k for k in need if achieved.get(k, 0) < need[k]]
        if short:
            print(f"  ⚠ 未达配额：{ {k: (need[k], achieved.get(k, 0)) for k in short} }"
                  f"（回填 {lg['backfilled']} 个）")
    return {"rows": rows, "log": log}


# =============================================================================
# 六、写盘
# =============================================================================

OUT_COLS = ["case", "zone", "zone_weight", "L", "D", "wheelbase",
            "a_ratio", "c_ratio", "n", "arm_t", "arm_w",
            "a", "b", "c", "theta_cone",
            "margin", "margin_slack", "margin_tag"]


def write_csv(rows: List[Dict], path: str, meta: Optional[Dict] = None) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=OUT_COLS, extrasaction="ignore")
        w.writeheader()
        for i, r in enumerate(rows):
            line = {"case": r.get("case") or f"{i:04d}"}
            for k in OUT_COLS:
                if k == "case":
                    continue
                v = r.get(k)
                line[k] = round(v, 5) if isinstance(v, float) else v
            w.writerow(line)
    if meta is not None:
        with open(os.path.splitext(path)[0] + "_meta.json", "w",
                  encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)
    return path


# =============================================================================
# 七、命令行
# =============================================================================

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="分区采样器：只按传入的 zone 规格撒点",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--n", type=int, default=150, help="目标合格样本数")
    ap.add_argument("--spec", default="",
                    help="zone 规格 JSON（LLM 产物）；'-' 表示从 stdin 读")
    ap.add_argument("--schema", action="store_true",
                    help="打印规格 schema（贴给 LLM 当输出契约）")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="out/samples.csv")
    ap.add_argument("--overshoot", type=float, default=1.3,
                    help="每区多收多少候选再 maximin 挑选")
    ap.add_argument("--no-persist", action="store_true",
                    help="不写 guard 的审计文件")
    ap.add_argument("--no-filter", action="store_true",
                    help="不判约束、不分区，纯 8 维 OLHS（对照组）")
    args = ap.parse_args(argv)

    if args.schema:
        print(json.dumps(SCHEMA_HINT, ensure_ascii=False, indent=2))
        print("\n权重带：GOOD 0.60~0.70  RISK 0.20~0.30  FILL 0.05~0.10（和归一为 1）",
              file=sys.stderr)
        print("允许的谓词键：" + "  ".join(sorted(ALL_KEYS)), file=sys.stderr)
        return 0

    base, _ = os.path.splitext(args.out)
    guard_prefix = "" if args.no_persist else base + "_guard/pool"
    log_path = "" if args.no_persist else base + "_guard/pool_log.jsonl"

    if args.no_filter:
        X, m = olhs(args.n, seed=args.seed)
        rows = _denorm(X)
        for r in rows:
            r["zone"] = "RAW"
            _add_derived(r)
        write_csv(rows, args.out)
        print(f"[no-filter] {len(rows)} 个未筛选样本 → {args.out}")
        print(f"  Φp={m['phi_p']}  max|ρ|={m['max_abs_corr']}")
        return 0

    if not args.spec:
        raise SystemExit(
            "必须给 --spec（分区由 LLM 决定，本脚本不内置任何默认分区）。\n"
            "先跑 `python doe.py --schema` 拿到输出契约，让 LLM 生成规格后再传进来。")

    spec = load_spec(args.spec)
    print("[规格]")
    print(spec_table(spec))

    res = sample_by_spec(spec, n_total=args.n, seed=args.seed,
                         overshoot=args.overshoot,
                         guard_prefix=guard_prefix, log_path=log_path)
    write_csv(res["rows"], args.out)
    meta_path = base + "_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(res["log"], f, ensure_ascii=False, indent=2)

    print(f"\n[写出] {args.out}（{len(res['rows'])} 行）")
    print(f"[写出] {meta_path}")
    if guard_prefix:
        print(f"[写出] {guard_prefix}*.jsonl / _pass.csv / _fail.csv / _summary.json")
    gs = res["log"].get("guard_summary") or {}
    if gs.get("tag_counts"):
        print("\n候选池失败标签分布（来自 geom_guard）：")
        for tag, n in gs["tag_counts"].items():
            print(f"  {tag:22s}{n:6d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
