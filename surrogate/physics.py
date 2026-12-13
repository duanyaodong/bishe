# -*- coding: utf-8 -*-
"""机架物理量的唯一权威定义（P0-1 / P2-11 / P3-14 修复的公共底座）。

为什么需要这个模块
------------------
审查发现同一个物理量在仓库里有 4 处不同口径：

1. FEA 侧（fea/batch_solve.py）每个电机净拉力
       F_net = k·m_total·g/4 − m_motor·g
2. u 代理把 ``u_avg_mm`` 直接当目标，没有除掉 F_net，导致 4.22 倍的载荷
   变化（m_total 223.9–637.0 g）被模型当成"难以解释的噪声"；
3. 柔度 ``C = u/F_net`` 在优化里没有出现，所以"刚度"目标其实混入了质量；
4. ``L_eff`` 在两个模块里用 ``wheelbase/2 − D/2``（= wb/2 − 30），
   而 FEA 实际把中心盘外圈 r=50 整圈固支（fix_r=50），等效悬臂应取
   ``wb/2 − 50``。

所有下游模块必须只从这里取常数与公式，禁止各自重写。

单位约定
--------
长度 mm，质量 g，力 N，位移 mm，柔度 mm/N。
``mass_total_g * 1e-3 * G_ACC`` 即 kg·m/s² = N。
"""
from __future__ import annotations

import math

# ---------------------------------------------------------------- 常数
G_ACC = 9.81                 # m/s²
K_HOVER = 1.5                # 悬停拉力储备系数（航模常用，见 fea/run_case.py）
MOTOR_EACH_G = 35.90         # 单个电机质量 g（4 个，见 fea/run_frames_batch.py）
FIX_R_MM = 50.0              # 中心盘固支半径 mm（fea/batch_solve.py: fix_r=50.0）
E_PLA_MPA = 3500.0           # PLA 弹性模量 MPa
RHO_PLA_G_MM3 = 1.24e-3      # PLA 密度 g/mm³

# 特征版本：几何口径变更后 +1，训练报告里带版本号，防止新旧模型混用
FEATURE_VERSION = 2


# ---------------------------------------------------------------- 载荷
def net_force_n(mass_total_g: float, k: float = K_HOVER,
                motor_each_g: float = MOTOR_EACH_G) -> float:
    """单电机净拉力（N）：悬停总拉力/4 减掉电机自重。

    与 fea/batch_solve.py 的 F_net_N 完全一致（数值回归见 tools/test_physics.py）。
    """
    return k * float(mass_total_g) * 1e-3 * G_ACC / 4.0 \
        - float(motor_each_g) * 1e-3 * G_ACC


def thrust_each_n(mass_total_g: float, k: float = K_HOVER) -> float:
    return k * float(mass_total_g) * 1e-3 * G_ACC / 4.0


# ---------------------------------------------------------------- 刚度
def compliance_mm_per_n(u_mm: float, f_net_n: float) -> float:
    """柔度 C = u / F_net（mm/N）。线性静力下 u = C·F 严格成立。"""
    f = float(f_net_n)
    if not math.isfinite(f) or f <= 0:
        raise ValueError(f"F_net 必须为正，得到 {f_net_n!r}")
    return float(u_mm) / f


def stiffness_n_per_mm(u_mm: float, f_net_n: float) -> float:
    return 1.0 / compliance_mm_per_n(u_mm, f_net_n)


def leff_mm(wheelbase: float, fix_r: float = FIX_R_MM) -> float:
    """等效悬臂长度：电机中心到固支圈外沿。"""
    return max(float(wheelbase) / 2.0 - float(fix_r), 1e-6)


def beam_compliance(leff: float, arm_w: float, arm_t: float,
                    e_mpa: float = E_PLA_MPA) -> float:
    """悬臂弯曲柔度 C = L³/(3EI)，I = w·t³/12 → C = 4L³/(E·w·t³)。"""
    t = max(float(arm_t), 1e-6)
    w = max(float(arm_w), 1e-6)
    return 4.0 * float(leff) ** 3 / (float(e_mpa) * w * t ** 3)


def shear_compliance(leff: float, arm_w: float, arm_t: float,
                     g_mpa: float = E_PLA_MPA / 2.6) -> float:
    """剪切柔度 C = L/(G·A)，A = w·t。"""
    return float(leff) / (float(g_mpa) * max(float(arm_w), 1e-6) * max(float(arm_t), 1e-6))


# ---------------------------------------------------------------- 气动
def analytic_cd(row: dict, v: float = 30.0) -> float:
    """机身 Cd 的解析值（Hoerner 形状因子 + ITTC-1957 摩擦）。

    与 aero/empirical_cd.py 同一公式，所以优化里用它就不需要 Cd 代理，
    也就不会把代理误差/LCB 罚项塞进一个本来可以精确算的目标。
    """
    import os
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for p in (os.path.join(root, "aero"), root):
        if p not in sys.path:
            sys.path.insert(0, p)
    from body_drag_batch import estimate  # noqa: E402
    r = estimate(float(row["L"]), float(row["D"]), float(row["a_ratio"]),
                 float(row["c_ratio"]), float(row["n"]), v)
    return float(r["Cd"])


# ---------------------------------------------------------------- 质量
def mass_prior_g(mass_frame_g: float, mass_body_g: float) -> float:
    """mass_total = 机架 + 机身 + 4 个电机；用于校验/重建缺失的 mass_total_g。"""
    return float(mass_frame_g) + float(mass_body_g) + 4.0 * MOTOR_EACH_G
