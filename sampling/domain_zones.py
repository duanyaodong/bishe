# -*- coding: utf-8 -*-
"""
domain_zones.py —— 「收缩边界 + 分区」的域内分块采样器（方式 2）
================================================================================
解决的问题
--------------------------------------------------------------------------------
  此前主流程只有「分区」：在**全宽边界**撒点，再事后按三区谓词筛选。
  这种做法下，落在域外的点全部浪费，命中率 = 域体积 × 域内合格率，
  当域体积 5% 时需要撒几千点（实测 4073~6173）。

  本模块改为**方式 2**：直接在「域 ∩ 区」的范围内撒点。
  命中率跃升到「域内合格率」，成本降 2.5~64 倍（见可行性评估）。

两个概念在这里同时落地
--------------------------------------------------------------------------------
  domain（收缩边界）：决定"去哪撒"    —— 给 LHS 的映射范围
  zones （分区）    ：决定"各撒多少"  —— 每个区按权重分配配额
  FILL 区在域内采样语境下 = 「域内剩余空间」，不再是全宽边界。

采样算法（关键：不是全域撒点再筛）
--------------------------------------------------------------------------------
  for 每个区 k:
      配额 need_k = round(weight_k × N)
      box_k = domain.bounds ∩ 该区的「基本量」区间（比值谓词无法并入矩形，留作事后筛）
      循环：在 box_k 内做分层 LHS → 过 domain 检查 → 过 zone 谓词 → 过硬校验 → 收满 need_k
      统计所有生成点（含被拒的），作为成本 N

  与旧做法的差别只在第一步：**撒点范围**从全宽边界换成 box_k。

与已有模块的关系
--------------------------------------------------------------------------------
  只读依赖：doe._lhs_raw（分层）、doe.zone_hit / RATIO_FN（谓词）、geom_guard.judge（判定）。
  不修改任何既有文件。

用法
--------------------------------------------------------------------------------
  from domain_zones import sample_domain_zones
  res = sample_domain_zones(spec, n_total=150, seed=1)
  res["rows"]   # 150 个带 zone 标签的样本
  res["log"]    # N、各区配额与达成、拒绝率等
"""

from __future__ import annotations

import json
import math
import random
from typing import Dict, List, Optional, Tuple

import doe                      # 只读：_lhs_raw / zone_hit / RATIO_FN
import geom_guard as guard      # 只读：13 条约束判定

NAMES = [b[0] for b in doe.BOUNDS]
GLOBAL = {b[0]: (b[1], b[2]) for b in doe.BOUNDS}
CANON = {"L": "L", "D": "D", "wheelbase": "W", "a_ratio": "Ka",
         "c_ratio": "Kc", "n": "n", "arm_t": "arm_t", "arm_w": "arm_w"}

ZONE_NAMES = ("GOOD", "RISK", "FILL")


# =============================================================================
# 一、域与区的边界运算
# =============================================================================

def full_domain() -> Dict:
    return {"bounds": {n: list(GLOBAL[n]) for n in NAMES}, "coupling": {}}


def domain_volume(dom: Dict, exclude=()) -> float:
    """域相对宽边界的体积比；exclude 里的维（定值维）不计入。"""
    skip = set(exclude)
    v = 1.0
    for n in NAMES:
        if n in skip:
            continue
        lo, hi = dom["bounds"][n]
        g_lo, g_hi = GLOBAL[n]
        v *= (hi - lo) / (g_hi - g_lo)
    return v


def rescale_domain(dom: Dict, target_vol: float) -> Dict:
    """围绕各维中心等比缩放域，使其体积接近 target_vol。

    体积 = ∏(区间宽/全局宽)，缩放因子 k 使体积乘 k^8 ⇒ k = (target/current)^(1/8)。
    用于把 LLM 给的过窄域（实测会给出 0.7%）拉回可用区间。
    """
    cur = domain_volume(dom)
    if cur <= 0 or target_vol <= 0:
        return dom
    k = (target_vol / cur) ** (1.0 / len(NAMES))
    out = {"bounds": {}, "coupling": dom.get("coupling") or {},
           "source": dom.get("source", "raw")}
    for n in NAMES:
        lo, hi = dom["bounds"][n]
        g_lo, g_hi = GLOBAL[n]
        c, half = (lo + hi) / 2.0, (hi - lo) / 2.0 * k
        a, b = max(g_lo, c - half), min(g_hi, c + half)
        if b - a < 1e-9:
            a, b = lo, hi
        out["bounds"][n] = [a, b]
    return out


def in_domain(row: Dict[str, float], dom: Dict) -> bool:
    for n in NAMES:
        lo, hi = dom["bounds"][n]
        if not (lo - 1e-9 <= row[n] <= hi + 1e-9):
            return False
    for key, (lo, hi) in (dom.get("coupling") or {}).items():
        try:
            v = doe.RATIO_FN[key]({CANON[n]: row[n] for n in NAMES})
        except Exception:
            return False
        if not (lo - 1e-9 <= v <= hi + 1e-9):
            return False
    return True


def zone_box(dom: Dict, zone: Dict) -> Dict[str, List[float]]:
    """把「域」与「区的基本量区间」取交集，得到该区的轴对齐采样盒。

    比值谓词（L_over_D 等）无法并入矩形，保留为事后筛选条件。
    """
    box = {n: list(dom["bounds"][n]) for n in NAMES}
    for key, rng in (zone.get("ranges") or {}).items():
        if key in CANON and CANON[key] in NAMES:
            n = CANON[key]
            lo, hi = max(box[n][0], float(rng[0])), min(box[n][1], float(rng[1]))
            if hi - lo < 1e-9:                 # 无交集 → 该区在域内为空
                return {}
            box[n] = [lo, hi]
    return box


def in_zone(row: Dict[str, float], zone: Dict) -> bool:
    """完整谓词判定：基本量 + 比值（复用 doe.zone_hit，需规范名）。"""
    x = {CANON[n]: row[n] for n in NAMES}
    return doe.zone_hit(x, None, zone) if not _needs_rec(zone) else False


def _needs_rec(zone: Dict) -> bool:
    """区谓词里是否用了 margin / n_fail（需要判定记录，不能在采样时求值）。"""
    return any(k in doe.JUDGE_KEYS for k in (zone.get("ranges") or {}))


def _zone_ok(row: Dict[str, float], rec: Dict, zone: Dict) -> bool:
    """用判定记录做完整谓词判定（支持 margin）。"""
    x = {CANON[n]: row[n] for n in NAMES}
    return doe.zone_hit(x, rec, zone)


# =============================================================================
# 二、方式 2：域内分块采样
# =============================================================================

def _lhs_in_box(n: int, box: Dict[str, List[float]], rng: random.Random
                ) -> List[Dict[str, float]]:
    X = doe._lhs_raw(n, len(NAMES), rng)
    out = []
    for u in X:
        out.append({name: box[name][0] + (box[name][1] - box[name][0]) * v
                    for name, v in zip(NAMES, u)})
    return out


def _maximin_pick(pool: List[Tuple[Dict, Dict]], k: int) -> List[Tuple[Dict, Dict]]:
    """从候选里按最远点贪心挑 k 个（空间填充）。"""
    if len(pool) <= k:
        return pool
    pts = [[(r[n] - GLOBAL[n][0]) / (GLOBAL[n][1] - GLOBAL[n][0]) for n in NAMES]
           for r, _ in pool]
    dim = len(NAMES)
    cen = [sum(p[j] for p in pts) / len(pts) for j in range(dim)]
    d0 = [sum((p[j] - cen[j]) ** 2 for j in range(dim)) for p in pts]
    first = max(range(len(pts)), key=lambda i: d0[i])
    order = [first]
    md = [sum((pts[i][j] - pts[first][j]) ** 2 for j in range(dim))
          for i in range(len(pts))]
    md[first] = -1.0
    while len(order) < k:
        nxt = max(range(len(pts)), key=lambda i: md[i])
        if md[nxt] < 0:
            break
        order.append(nxt)
        for i in range(len(pts)):
            d = sum((pts[i][j] - pts[nxt][j]) ** 2 for j in range(dim))
            if d < md[i]:
                md[i] = d
        md[nxt] = -1.0
    return [pool[i] for i in order]


def _gen_points(n: int, zone: Dict, box: Dict[str, List[float]], rng: random.Random
                ) -> List[Dict[str, float]]:
    """在 zone ∩ dom 内生成 n 个候选点，**对比值谓词做重参数化**。

    为什么必须重参数化：
      `L_over_D ∈ [4.5,5.5]` 在 (L,D) 平面上是双曲带，无法写成一个矩形盒。
      若只在矩形盒内撒点再筛，命中率会掉到 ~2%，方式 2 就退化成了方式 1。
      所以改成：先抽比值 r，再抽 D，令 L = r·D —— 点按构造落在带内。

    支持的重参数化：L_over_D、arm_w_over_arm_t、Ka_plus_Kc。
    其余谓词（基本量区间、margin）照常按盒裁剪或事后筛。
    """
    R = zone.get("ranges") or {}
    b = box
    X = doe._lhs_raw(n, len(NAMES), rng)
    out: List[Dict[str, float]] = []

    for u in X:
        row: Dict[str, float] = {}
        ok = True

        # ---- L 与 D ----
        if "L_over_D" in R:
            rlo, rhi = float(R["L_over_D"][0]), float(R["L_over_D"][1])
            r = rlo + (rhi - rlo) * u[0]
            d_lo = max(b["D"][0], b["L"][0] / r)
            d_hi = min(b["D"][1], b["L"][1] / r)
            if d_hi < d_lo - 1e-12:
                continue
            D = d_lo + (d_hi - d_lo) * u[1]
            L = r * D
        else:
            L = b["L"][0] + (b["L"][1] - b["L"][0]) * u[0]
            D = b["D"][0] + (b["D"][1] - b["D"][0]) * u[1]
        row["L"], row["D"] = L, D

        # ---- arm_w 与 arm_t ----
        if "arm_w_over_arm_t" in R:
            qlo, qhi = float(R["arm_w_over_arm_t"][0]), float(R["arm_w_over_arm_t"][1])
            q = qlo + (qhi - qlo) * u[2]
            t_lo = max(b["arm_t"][0], b["arm_w"][0] / q)
            t_hi = min(b["arm_t"][1], b["arm_w"][1] / q)
            if t_hi < t_lo - 1e-12:
                continue
            arm_t = t_lo + (t_hi - t_lo) * u[3]
            arm_w = q * arm_t
        else:
            arm_t = b["arm_t"][0] + (b["arm_t"][1] - b["arm_t"][0]) * u[2]
            arm_w = b["arm_w"][0] + (b["arm_w"][1] - b["arm_w"][0]) * u[3]
        row["arm_t"], row["arm_w"] = arm_t, arm_w

        # ---- Ka 与 Kc ----
        if "Ka_plus_Kc" in R:
            slo, shi = float(R["Ka_plus_Kc"][0]), float(R["Ka_plus_Kc"][1])
            s = slo + (shi - slo) * u[4]
            klo = max(b["a_ratio"][0], s - b["c_ratio"][1])
            khi = min(b["a_ratio"][1], s - b["c_ratio"][0])
            if khi < klo - 1e-12:
                continue
            Ka = klo + (khi - klo) * u[5]
            Kc = s - Ka
        else:
            Ka = b["a_ratio"][0] + (b["a_ratio"][1] - b["a_ratio"][0]) * u[4]
            Kc = b["c_ratio"][0] + (b["c_ratio"][1] - b["c_ratio"][0]) * u[5]
        row["a_ratio"], row["c_ratio"] = Ka, Kc

        # ---- n 与 wheelbase ----
        row["n"] = b["n"][0] + (b["n"][1] - b["n"][0]) * u[6]
        row["wheelbase"] = b["wheelbase"][0] + (b["wheelbase"][1] - b["wheelbase"][0]) * u[7]

        # ---- 兜底：只校验「不需要判定记录」的谓词（基本量 + 比值）----
        # margin / n_fail 必须等 guard.judge 之后才能判，这里跳过。
        if not _zone_ok_static(row, zone):
            continue
        out.append(row)
    return out


def _zone_ok_static(row: Dict[str, float], zone: Dict) -> bool:
    """校验不含 margin/n_fail 的谓词（采样阶段用）。"""
    x = {CANON[n]: row[n] for n in NAMES}
    for k, rng in (zone.get("ranges") or {}).items():
        if k in doe.JUDGE_KEYS:
            continue
        if k in doe.RATIO_FN:
            try:
                v = doe.RATIO_FN[k](x)
            except Exception:
                return False
        else:
            v = x.get(k)
            if v is None:
                return False
        if not (float(rng[0]) - 1e-9 <= v <= float(rng[1]) + 1e-9):
            return False
    return True


def sample_domain_zones(spec: Dict, n_total: int = 150, seed: Optional[int] = None,
                        batch: int = 24, overshoot: float = 1.15,
                        max_attempt_factor: int = 400,
                        backfill: bool = True,
                        fixed: Optional[Dict[str, float]] = None) -> Dict:
    """按「域 + 三区配额」采样，返回 rows（恰好 n_total 个）与日志。

    spec = {"domain": {...}, "zones": [{name, weight, ranges}, ...]}
    fixed = {"L": 250, ...}：用户指定的定值 → 把该维的域收成零宽（[v, v]），
            重参数化会自动退化（先抽比值再反解被固定的那一维），配额与 maximin 照旧。
    """
    dom = spec["domain"]
    zones = spec["zones"]
    rng = random.Random(seed)
    vol_domain = domain_volume(dom, exclude=tuple((fixed or {}).keys()))  # 定值维不计体积
    if fixed:
        dom = json.loads(json.dumps(dom))          # 深拷贝，别改调用方的 spec
        for k, v in fixed.items():
            if k in dom.get("bounds", {}):
                dom["bounds"][k] = [float(v), float(v)]

    # 被定值锁死的区（status=empty，见 doe._apply_good_priority）不分配配额，
    # 其份额转给 FILL——否则 GOOD 永远填不满，采样会空转几千个点才回填。
    need = {z["name"]: (0 if z.get("status") == "empty"
                        else int(round(z["weight"] * n_total))) for z in zones}
    rem = n_total - sum(need.values())
    if rem:
        anchor = ("GOOD" if need.get("GOOD", 0) > 0
                  else ("FILL" if "FILL" in need else zones[0]["name"]))
        need[anchor] = need.get(anchor, 0) + rem
    target = {n: max(need[n], int(math.ceil(need[n] * overshoot))) for n in need}

    rows_out: List[Dict] = []
    report = {}
    total_drawn = 0
    valid_seen = 0          # 生成点中通过硬校验的个数（算合格率用）
    batches = 0             # 撒点批次数
    pool: List[Dict] = []   # 所有生成过的点（含被拒的），供上层统计失败标签

    for z in zones:
        name = z["name"]
        box = zone_box(dom, z)
        got: List[Tuple[Dict, Dict]] = []
        drawn = 0
        attempts = 0          # 尝试生成的点数（含被比值约束静默丢弃的）
        cap = max_attempt_factor * max(1, target[name])
        if not box:
            report[name] = {"need": need[name], "bench": 0, "drawn": 0,
                            "note": "该区在域内为空（域与区无交集）"}
            continue
        while len(got) < target[name] and attempts < cap:
            batches += 1
            m = max(1, min(batch, target[name] - len(got)))
            pts = _gen_points(m, z, box, rng)
            attempts += max(m, len(pts))
            for r in pts:
                drawn += 1
                pr = dict(r)
                pr["case"] = f"p{len(pool):06d}"
                pool.append(pr)
                if not in_domain(r, dom):
                    continue
                rec = guard.judge(r, with_slack=False)
                if rec["verdict"] != "PASS":
                    continue
                valid_seen += 1
                if not _zone_ok(r, rec, z):
                    continue
                got.append((r, rec))
                if len(got) >= target[name]:
                    break
        picked = _maximin_pick(got, need[name])
        for r, rec in picked:
            row = dict(r)
            row["zone"] = name
            row["margin"] = rec["margin"]
            row["margin_slack"] = rec["margin_slack"]
            row["margin_tag"] = rec["margin_tag"]
            rows_out.append(row)
        total_drawn += drawn
        report[name] = {"need": need[name], "target": target[name],
                        "bench": len(picked), "drawn": drawn,
                        "success_rate": round(100.0 * len(picked) / max(1, drawn), 2)}

    # 派生量
    for r in rows_out:
        r["a"] = r["a_ratio"] * r["L"]
        r["c"] = r["c_ratio"] * r["L"]
        r["b"] = r["L"] - r["a"] - r["c"]
        r["theta_cone"] = (math.degrees(math.atan((r["D"] / 2.0) / r["c"]))
                           if r["c"] > 0 else 0.0)

    # ---- 配额不足时回填（记录清楚，不掩盖）----
    backfilled = 0
    if backfill and len(rows_out) < n_total:
        short = n_total - len(rows_out)
        drawn2 = 0
        cap = max_attempt_factor * n_total
        while backfilled < short and drawn2 < cap:
            m = max(1, min(batch, short - backfilled))
            for r in _lhs_in_box(m, {n: list(dom["bounds"][n]) for n in NAMES}, rng):
                drawn2 += 1
                if not in_domain(r, dom):
                    continue
                rec = guard.judge(r, with_slack=False)
                if rec["verdict"] != "PASS":
                    continue
                row = dict(r)
                row["zone"] = "FILL_BACKFILL"
                row["margin"] = rec["margin"]
                row["margin_slack"] = rec["margin_slack"]
                row["margin_tag"] = rec["margin_tag"]
                row["a"] = row["a_ratio"] * row["L"]
                row["c"] = row["c_ratio"] * row["L"]
                row["b"] = row["L"] - row["a"] - row["c"]
                row["theta_cone"] = (math.degrees(math.atan((row["D"] / 2.0) / row["c"]))
                                     if row["c"] > 0 else 0.0)
                rows_out.append(row)
                backfilled += 1
                if backfilled >= short:
                    break
        total_drawn += drawn2

    return {
        "rows": rows_out,
        "log": {
            "n_requested": n_total,
            "n_final": len(rows_out),
            "N": total_drawn,
            "efficiency": round(100.0 * len(rows_out) / max(1, total_drawn), 2),
            "domain_volume": round(vol_domain, 5),
            "per_zone": report,
            "need": need,
            "achieved": {z["name"]: report.get(z["name"], {}).get("bench", 0)
                         for z in zones},
            "backfilled": backfilled,
            "valid_seen": valid_seen,
            "batches": batches,
            "pool_pass_rate": round(100.0 * valid_seen / max(1, total_drawn), 2),
            "pool": pool,
        },
    }
