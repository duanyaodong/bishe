# -*- coding: utf-8 -*-
"""联合角点专家：全局模型 + 盒内专家 + 软门控混合。"""
from __future__ import annotations

import json
import os
import numpy as np
from kriging import Kriging


def _span(name, profile="expanded"):
    try:
        import doe
        lo, hi = doe.PROFILES[profile][name]
        return max(1e-9, hi - lo)
    except Exception:
        return 1.0


def box_distance(design, ranges, profile="expanded"):
    """归一化盒外距离；盒内=0，盒外=max(超出边界/跨度)。"""
    d = 0.0
    for k, (lo, hi) in ranges.items():
        v = float(design[k]); span = _span(k, profile)
        if v < lo:
            d = max(d, (lo - v) / span)
        elif v > hi:
            d = max(d, (v - hi) / span)
    return float(d)


def gate_weight(design, ranges, tau=0.15, profile="expanded"):
    d = box_distance(design, ranges, profile)
    return 1.0 if d <= 0 else float(np.exp(-(d / max(tau, 1e-9)) ** 2))


class CornerMoE:
    """base 可以是 Kriging 或 HybridU；experts=[(name,ranges,model)]。"""
    def __init__(self, base, experts, tau=0.15):
        self.base = base
        self.experts = list(experts)
        self.tau = float(tau)
        self.features = list(base.features)
        self.y_std = getattr(base, "y_std", 1.0)
        # 用特征名找原始变量位置
        self._idx = {k: self.features.index(k) for k in
                     ("wheelbase", "arm_t", "arm_w", "c_ratio", "n") if k in self.features}

    def _weights(self, X):
        X = np.asarray(X, float)
        W = []
        for _name, ranges, _m in self.experts:
            w = np.ones(len(X))
            for k, (lo, hi) in ranges.items():
                if k not in self._idx:
                    continue
                v = X[:, self._idx[k]]
                span = _span(k, "expanded")
                out = np.maximum(0, np.maximum(lo - v, v - hi)) / span
                w = np.minimum(w, np.exp(-(out / max(self.tau, 1e-9)) ** 2))
            W.append(w)
        return np.array(W)  # (n_experts,n)

    def predict(self, X, return_std=False):
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X[None, :]
        if not self.experts:
            return self.base.predict(X, return_std=return_std)
        W = self._weights(X)
        W = np.clip(W.sum(axis=0), 0.0, 1.0)
        base_m, base_s = self.base.predict(X, return_std=True)
        mean = (1.0 - W) * base_m
        var = ((1.0 - W) ** 2) * (base_s ** 2)
        for i, (_name, _ranges, model) in enumerate(self.experts):
            wi = self._weights(X)[i]
            if not np.any(wi > 1e-12):
                continue
            em, es = model.predict(X, return_std=True)
            mean += wi * em
            var += (wi ** 2) * (es ** 2)
        if return_std:
            return mean, np.sqrt(np.maximum(var, 0.0))
        return mean


def save_expert_meta(models_dir, boxes, tau, adopted):
    os.makedirs(models_dir, exist_ok=True)
    meta = {"tau": float(tau), "boxes": boxes, "adopted": adopted,
            "experts": [{"name": b["name"], "file": f"corner_{b['name']}.npz",
                         "ranges": b["ranges"]} for b in boxes if b["name"] in adopted]}
    with open(os.path.join(models_dir, "corner_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def load_corner_moe(models_dir, base):
    p = os.path.join(models_dir, "corner_meta.json")
    if not os.path.exists(p):
        return base
    meta = json.load(open(p, encoding="utf-8"))
    experts = []
    base_feats = list(getattr(base, "features", []))
    for e in meta.get("experts", []):
        fp = os.path.join(models_dir, e["file"])
        if not os.path.exists(fp):
            continue
        m = Kriging.load(fp)
        if list(getattr(m, "features", [])) != base_feats:
            continue
        experts.append((e["name"], e["ranges"], m))
    if not experts:
        return base
    return CornerMoE(base, experts, tau=meta.get("tau", 0.15))
