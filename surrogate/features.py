# -*- coding: utf-8 -*-
"""统一特征构造器：原始 6 维 + compliance（E 组）。

compliance = wheelbase³ / (arm_w · arm_t³)

优化器只搜索原始变量；模型内部用 vector() 展开特征。
"""
import doe

BASE8 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
DERIVED = {"compliance"}


def add_features(row):
    d = {}
    for k in BASE8:
        if k in row and row[k] is not None:
            d[k] = float(row[k])
    if all(k in d for k in ("wheelbase", "arm_w", "arm_t")):
        d["compliance"] = d["wheelbase"] ** 3 / (d["arm_w"] * d["arm_t"] ** 3)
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
    raise KeyError(f"未知特征 {name}")


def feature_bounds(feats, profile="expanded"):
    lo = [bounds_for(f, profile)[0] for f in feats]
    hi = [bounds_for(f, profile)[1] for f in feats]
    return lo, hi
