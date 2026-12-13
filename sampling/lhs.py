# -*- coding: utf-8 -*-
"""批量拉丁超立方（LHS）。

为什么单独一个模块
------------------
审查发现三处采样（sampling/supplement.py、sampling/joint_corner.py、
sampling/make_holdout.py）都是"循环里每次调用 ``LatinHypercube(d).random(1)``"。

单点 LHS **等价于均匀随机**：n=1 的分层只有一层，没有任何分层约束可言。
真正的 LHS 必须一次性给出整批点：每一维分成 n 个等距层，每层一个点，
层号是这一维的随机排列（jittered LHS，比 scipy 的 centered 版更少格点效应）。
拒绝采样（几何约束）之后仍近似保持分层，因为候选是成批抽取的。
"""
from __future__ import annotations

import numpy as np


def jittered_lhs(n: int, d: int, rng) -> np.ndarray:
    """返回 (n, d) 的 [0,1) 批量 LHS；n=1 时退化为均匀随机（这是数学事实）。"""
    n = int(n)
    if n <= 0:
        return np.zeros((0, int(d)))
    u = np.empty((n, int(d)))
    for j in range(int(d)):
        perm = rng.permutation(n)
        u[:, j] = (perm + rng.random(n)) / n
    return u


def lhs_points(lo, hi, n: int, rng) -> np.ndarray:
    """在 [lo, hi] 盒内生成 n 个批量 LHS 点，形状 (n, d)。"""
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    return lo + jittered_lhs(n, len(lo), rng) * (hi - lo)


def oversample_ratio(default: float = 8.0) -> float:
    """几何约束通过率通常 40–70%，默认按 8 倍候选量抽样。"""
    return default
