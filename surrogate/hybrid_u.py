# -*- coding: utf-8 -*-
"""u 的混合模型：arm_t 局部区间用局部 Kriging，其余用全局 Kriging。"""
import os
import numpy as np
from kriging import Kriging


class HybridU:
    def __init__(self, global_model, local_models):
        # local_models: [(lo, hi, model), ...]
        self.global_model = global_model
        self.local_models = list(local_models)
        self.features = list(global_model.features)
        self.y_std = getattr(global_model, "y_std", 1.0)
        self._idx = self.features.index("arm_t")

    def predict(self, X, return_std=False):
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X[None, :]
        arm = X[:, self._idx]
        n = len(X)
        mean = np.empty(n)
        std = np.empty(n) if return_std else None
        covered = np.zeros(n, dtype=bool)
        for lo, hi, model in self.local_models:
            mask = (arm >= lo) & (arm < hi) & (~covered)
            if not mask.any():
                continue
            if return_std:
                m, s = model.predict(X[mask], return_std=True)
                mean[mask], std[mask] = m, s
            else:
                mean[mask] = model.predict(X[mask])
            covered |= mask
        rest = ~covered
        if rest.any():
            if return_std:
                m, s = self.global_model.predict(X[rest], return_std=True)
                mean[rest], std[rest] = m, s
            else:
                mean[rest] = self.global_model.predict(X[rest])
        return (mean, std) if return_std else mean


def load_hybrid(models_dir, global_model=None):
    """加载 u 的多段局部模型；没有局部模型时退回全局。"""
    import glob, re
    if global_model is None:
        global_model = Kriging.load(os.path.join(models_dir, "u_avg_mm.npz"))
    locals_ = []
    for p in glob.glob(os.path.join(models_dir, "u_avg_mm_local_*.npz")):
        m = re.search(r"local_([0-9.]+)_([0-9.]+)\.npz$", p)
        if m:
            locals_.append((float(m.group(1)), float(m.group(2)), Kriging.load(p)))
    old = os.path.join(models_dir, "u_avg_mm_local.npz")
    if os.path.exists(old):
        locals_.append((4.5, 6.0, Kriging.load(old)))
    base = HybridU(global_model, locals_) if locals_ else global_model
    try:
        from corner_expert import load_corner_moe
        return load_corner_moe(models_dir, base)
    except Exception:
        return base
