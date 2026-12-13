# -*- coding: utf-8 -*-
"""目标函数求值（代理 + 解析 / LCB / 归一化）的唯一实现。

修复点
------
P3-14 mass/Cd 不是"带噪声的测量"，而是几何的确定性函数（Cd 有解析公式，
      mass 代理的样本内误差 0.05%、sd≈1e-5）。对它们加 LCB 等于给一个
      没有不确定性的量加罚项 —— 直接把目标值压低 2.4%（大于模型误差本身）。
      这里把 LCB 限制在 `--lcb-targets`（默认只有机架柔度 u / u_over_F）。
P3-15 Kriging 的 sd 是模型方差，不是误差分布（未校准）。train_surrogate 会
      输出 sigma_scale.json（k = std((y-ŷ)/σ)，理想值 1）。这里按 k 放大，
      不校准就退回不惩罚，避免"看起来稳健、其实偏乐观"。
P0-1  u 与 u_over_F 并列；优化默认用 u_over_F（柔度），u 只做工程响应报告。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "surrogate")):
    if p not in sys.path:
        sys.path.insert(0, p)

import physics  # noqa: E402
from features import vector  # noqa: E402
from kriging import Kriging  # noqa: E402

ALL8 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
DEFAULT_OBJ = ["mass_total_g", "u_over_F", "Cd"]
# 只有真正带实验噪声/插值不确定性的响应才加 LCB
NOISY_TARGETS = ("u_avg_mm", "u_over_F")


def load_models(models_dir):
    models = {}
    for f in sorted(os.listdir(models_dir)):
        if f.endswith(".npz") and "_local_" not in f and not f.endswith("_local.npz"):
            models[f[:-4]] = Kriging.load(os.path.join(models_dir, f))
    if "u_avg_mm" in models:
        from hybrid_u import load_hybrid
        models["u_avg_mm"] = load_hybrid(models_dir, models["u_avg_mm"])
    if "u_over_F" in models:
        from hybrid_u import load_hybrid
        models["u_over_F"] = load_hybrid(models_dir, models["u_over_F"])
    return models


def sigma_scales(models_dir):
    p = os.path.join(os.path.dirname(models_dir.rstrip("\\/")) if
                     os.path.basename(models_dir.rstrip("\\/")) == "models" else models_dir,
                     "sigma_scale.json")
    if not os.path.exists(p):
        return {}
    try:
        raw = json.load(open(p, encoding="utf-8"))
        return {k: float(v["k"]) for k, v in raw.items() if isinstance(v, dict) and "k" in v}
    except Exception:  # noqa: BLE001
        return {}


def lcb_targets_from_args(arg):
    if arg is None:
        return list(NOISY_TARGETS)
    if arg.strip() in ("", "none", "off"):
        return []
    return [s.strip() for s in arg.split(",") if s.strip()]


def _model_values(models, rows, responses, feat_cache):
    """对每个响应返回 (mu, sd)；解析响应边算边填。"""
    out = {}
    for o in responses:
        Z = np.array([vector(r, models[o].features) for r in rows], float)
        if o in feat_cache:
            pass
        mu, sd = models[o].predict(Z, return_std=True)
        out[o] = (np.asarray(mu, float), np.asarray(sd, float))
    return out


def evaluate(models, rows, objectives, lcb_k=0.0, lcb_targets=None,
             analytic=None, scales=None):
    """返回 dict：mu、sd、lcb、y（按 objectives 顺序的 N×M 矩阵）。

    rows: list[dict]，每个含 ALL8 设计变量。
    analytic: {name: callable(row)->float}，用于 Cd 这类可精确计算的响应。
    """
    analytic = analytic or {}
    scales = scales or {}
    lcb_targets = list(lcb_targets if lcb_targets is not None else NOISY_TARGETS)
    mu_cols, sd_cols, y_cols = [], [], []
    for o in objectives:
        if o in analytic:
            v = np.array([analytic[o](r) for r in rows], float)
            mu_cols.append(v)
            sd_cols.append(np.zeros_like(v))
            y_cols.append(v)
            continue
        if o not in models:
            raise KeyError(f"缺少模型：{o}")
        Z = np.array([vector(r, models[o].features) for r in rows], float)
        mu, sd = models[o].predict(Z, return_std=True)
        mu = np.asarray(mu, float)
        sd = np.asarray(sd, float)
        if o in lcb_targets and lcb_k:
            k_cal = float(scales.get(o, 1.0))
            y = mu - lcb_k * k_cal * sd
        else:
            y = mu.copy()
        mu_cols.append(mu)
        sd_cols.append(sd)
        y_cols.append(y)
    Y = np.column_stack(y_cols)
    Y = np.maximum(Y, 0.0)
    return {"mu": np.column_stack(mu_cols), "sd": np.column_stack(sd_cols),
            "Y": Y, "objectives": list(objectives),
            "lcb_targets": lcb_targets,
            "scales": {o: float(scales.get(o, 1.0)) for o in objectives}}


# ------------------------------------------------------------------ 归一化
def log_mask_for(F, ratio=20.0):
    """跨度 > ratio 倍的正目标轴用对数尺度（u 轴在 330–2000× 时线性 min-max 会退化）。"""
    F = np.asarray(F, float)
    m = []
    for j in range(F.shape[1]):
        col = F[:, j]
        pos = col[col > 0]
        if len(pos) == 0:
            m.append(False); continue
        span = pos.max() / max(pos.min(), 1e-300)
        m.append(bool(span > ratio))
    return np.array(m, bool)


def transform(F, log_mask):
    F = np.asarray(F, float)
    if log_mask is None:
        return F
    out = F.copy()
    for j, lg in enumerate(log_mask):
        if lg:
            out[:, j] = np.log(np.maximum(F[:, j], 1e-300))
    return out


def normalize(F, ideal, nadir, log_mask=None):
    Ft = transform(F, log_mask)
    it = transform(np.asarray(ideal, float)[None, :], log_mask)[0]
    nt = transform(np.asarray(nadir, float)[None, :], log_mask)[0]
    span = np.maximum(nt - it, 1e-12)
    return (Ft - it) / span
