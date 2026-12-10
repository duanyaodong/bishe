# -*- coding: utf-8 -*-
"""u 的混合模型：arm_t 局部区间用局部 Kriging，其余用全局 Kriging。"""
import os
import numpy as np
from kriging import Kriging


class HybridU:
    def __init__(self, global_model, local_model, lo=4.5, hi=6.0):
        self.global_model = global_model
        self.local_model = local_model
        self.lo, self.hi = float(lo), float(hi)
        self.features = list(global_model.features)
        self.y_std = getattr(global_model, "y_std", 1.0)
        self._idx = self.features.index("arm_t")

    def predict(self, X, return_std=False):
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X[None, :]
        arm = X[:, self._idx]
        use_local = (arm >= self.lo) & (arm < self.hi)
        n = len(X)
        mean = np.empty(n)
        std = np.empty(n) if return_std else None
        for mask, model in ((use_local, self.local_model),
                            (~use_local, self.global_model)):
            if not mask.any():
                continue
            if return_std:
                m, s = model.predict(X[mask], return_std=True)
                mean[mask], std[mask] = m, s
            else:
                mean[mask] = model.predict(X[mask])
        return (mean, std) if return_std else mean


def load_hybrid(models_dir, global_model=None):
    """加载 u 的混合模型；没有局部模型时退回全局。"""
    if global_model is None:
        global_model = Kriging.load(os.path.join(models_dir, "u_avg_mm.npz"))
    p = os.path.join(models_dir, "u_avg_mm_local.npz")
    if not os.path.exists(p):
        return global_model
    local = Kriging.load(p)
    return HybridU(global_model, local)
