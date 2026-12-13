# -*- coding: utf-8 -*-
"""统一特征构造器：原始 6 维 + compliance。

compliance = wheelbase³ / (arm_w · arm_t³)     （无量纲化的"柔度指数"）

几何修正（P2-11）
-----------------
旧版把等效悬臂写成 ``wheelbase/2 − D/2``（D=60 时为 wb/2−30），但 FEA 实际
把中心盘 **r=50 的整圈** 固支（fea/batch_solve.py: fix_r=50.0），等效悬臂是
``wheelbase/2 − 50``。两者在 wb=190 时差 20 mm（≈ 30% 的 L），是 u 模型
"最难的残差"之一。这里统一从 ``physics.leff_mm`` 取，禁止再各自硬编码。

同时给出两项解析柔度（弯曲 + 剪切），用于特征消融与论文里的可解释性分析：
    log_C_bend  = log(4·L³/(E·w·t³))
    log_C_shear = log(L/(G·w·t))
    log_C_beam  = log(C_bend + C_shear)
这三项与 ``compliance`` 的区别：compliance 是纯几何量级（不含 E、不含 1/3 系数），
log_C_* 是真正的柔度（mm/N），因此可以直接解释"为什么 C/C_beam 只在 0.22–0.71"。

优化器只搜索原始变量；模型内部用 vector() 展开特征。
"""
import math

import doe
import physics

BASE8 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
DERIVED = {"compliance"}
FEATURE_VERSION = physics.FEATURE_VERSION


def add_features(row):
    d = {}
    for k in BASE8:
        if k in row and row[k] is not None:
            d[k] = float(row[k])
    for k, v in row.items():
        if k not in d and isinstance(v, (int, float)) and not isinstance(v, bool):
            d[k] = float(v)
    if all(k in d for k in ("wheelbase", "arm_w", "arm_t")):
        d["compliance"] = d["wheelbase"] ** 3 / (d["arm_w"] * d["arm_t"] ** 3)
    if all(k in d for k in ("wheelbase", "arm_w", "arm_t")):
        L_eff = physics.leff_mm(d["wheelbase"])
        r_blend = 0.08 * d.get("D", 60.0)
        t_eff = d["arm_t"] + 0.5 * r_blend
        d["L_eff_mm"] = L_eff
        d["L_eff_t"] = L_eff / d["arm_t"] if d["arm_t"] > 0 else 0.0
        if d["arm_w"] > 0 and d["arm_t"] > 0:
            d["log_C_bend_eff"] = math.log(
                4.0 * L_eff ** 3
                / (physics.E_PLA_MPA * d["arm_w"] * t_eff ** 3))
            d["log_C_shear"] = math.log(
                L_eff / ((physics.E_PLA_MPA / 2.6) * d["arm_w"] * d["arm_t"]))
            d["log_C_beam"] = math.log(
                physics.beam_compliance(L_eff, d["arm_w"], d["arm_t"])
                + physics.shear_compliance(L_eff, d["arm_w"], d["arm_t"]))
        d["pad_ratio"] = (28.0 / d["arm_t"]) ** 2
    return d


def vector(row, names):
    d = add_features(row)
    return [float(d[n]) for n in names]


def bounds_for(name, profile="expanded"):
    b = doe.PROFILES[profile]
    if name in b:
        return b[name]
    if name == "compliance":
        lo = b["wheelbase"][0] ** 3 / (b["arm_w"][1] * b["arm_t"][1] ** 3)
        hi = b["wheelbase"][1] ** 3 / (b["arm_w"][0] * b["arm_t"][0] ** 3)
        return lo, hi
    if name in ("log_C_bend_eff", "log_C_shear", "log_C_beam"):
        # 用四个角点的解析柔度包络，保证代理外推时仍在物理范围内
        lo_c, hi_c = float("inf"), 0.0
        for wb in (b["wheelbase"][0], b["wheelbase"][1]):
            for w in (b["arm_w"][0], b["arm_w"][1]):
                for t in (b["arm_t"][0], b["arm_t"][1]):
                    L = physics.leff_mm(wb)
                    cb = physics.beam_compliance(L, w, t)
                    cs = physics.shear_compliance(L, w, t)
                    lo_c = min(lo_c, cb, cs)
                    hi_c = max(hi_c, cb + cs)
        lo_c = max(lo_c, 1e-12)
        return math.log(lo_c), math.log(hi_c)
    raise KeyError(f"未知特征 {name}")


def feature_bounds(feats, profile="expanded"):
    lo = [bounds_for(f, profile)[0] for f in feats]
    hi = [bounds_for(f, profile)[1] for f in feats]
    return lo, hi
