# -*- coding: utf-8 -*-
"""
assembly7.py —— 7 个子模型的参数化建模与装配（不 fuse）
================================================================================
按 2026-11-22 的方案，把整机拆成 7 个**互相独立**的子模型：

  1  frame       机架整体（中心圆盘 + 四臂 + 四个 φ28 电机座）
  2  body_upper  β 上段机身（x ∈ [0, x_top]）
  3  body_lower  下段机身（x ∈ [x_bottom, L]）
  4~7 motor1~4   四个电机（Φ27.7 × 19.5）

装配方式：每个零件先在自己的局部坐标系建模，再用 `cq.Location` 摆到位，
**不做布尔 fuse、不做约束求解**。这样每个子模型的体积/质量都能独立精确统计，
有限元只导入机架时就有一份干净的载荷表。

输出：
  · parts 字典（每个零件给 shape / location / volume / mass_g）
  · 机架 STEP（供 PyMAPDL 导入）
  · 质量汇总 JSON
"""

import json
import math
import os
import sys

import cadquery as cq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import frame_p as fp
import myring_body_p as mb

RHO_PLA = 1.24e-3        # g/mm³（PLA 1.24 g/cm³）
RHO_MOTOR = fp.MOTOR_RHO  # g/mm³（按实称质量反算）


# ---------------------------------------------------------------- 机身切段
def body_segment(p: dict, x0: float, x1: float) -> cq.Workplane:
    """从完整机身壳体上切出 x ∈ [x0, x1] 的一段（保持等壁厚空心）。"""
    body = mb.build_body(p)
    L = p["L"]
    big = p["d"] * 2.0
    half = (L + 10.0) / 2.0
    cut1 = cq.Workplane("XY").box(L + 10, big, big, centered=(True, True, True))
    cut1 = cut1.translate((x0 - half, 0, 0))          # 覆盖 x < x0
    cut2 = cq.Workplane("XY").box(L + 10, big, big, centered=(True, True, True))
    cut2 = cut2.translate((x1 + half, 0, 0))          # 覆盖 x > x1
    # 保留 [x0, x1]：先切掉 x < x0，再切掉 x > x1
    keep = body.cut(cut1).cut(cut2)
    return keep.clean()


# ---------------------------------------------------------------- 7 个零件
def build_parts7(L=500.0, d=100.0, wheelbase=230.0, arm_w=21.0, arm_t=None,
                 a_ratio=0.225, c_ratio=0.175, n=2.0) -> dict:
    bp = mb.make_params(L=L, d=d, a_ratio=a_ratio, c_ratio=c_ratio, n=n)
    fpp = fp.make_frame_params(bp, wheelbase=wheelbase, arm_w=arm_w, arm_t=arm_t)
    x_top, x_bottom = fpp["x_top"], fpp["x_bottom"]

    parts = {}

    # 1) 机架（局部坐标：机身轴 = X，机架板中面在 x=0）
    frame = fp.build_frame(fpp)
    parts["frame"] = dict(
        shape=frame,
        location=cq.Location(cq.Vector(0, 0, 0)),   # 零件已在绝对坐标建模
        material="PLA", rho=RHO_PLA,
    )

    # 2) 上段机身（x ∈ [0, x_top]）
    up = body_segment(bp, 0.0, x_top)
    parts["body_upper"] = dict(shape=up, location=cq.Location(cq.Vector(0, 0, 0)),
                               material="PLA", rho=RHO_PLA)

    # 3) 下段机身（x ∈ [x_bottom, L]）
    lo = body_segment(bp, x_bottom, bp["L"])
    parts["body_lower"] = dict(shape=lo, location=cq.Location(cq.Vector(0, 0, 0)),
                               material="PLA", rho=RHO_PLA)

    # 4~7) 四个电机
    for i, ang in enumerate(fp._ARM_ANGLES, start=1):
        m = fp._motor(fpp, fpp["x_top"], ang)
        parts[f"motor{i}"] = dict(shape=m, location=cq.Location(cq.Vector(0, 0, 0)),
                                  material="AL", rho=RHO_MOTOR)

    # 统计
    for name, d_ in parts.items():
        shp = d_["shape"].val() if hasattr(d_["shape"], "val") else d_["shape"]
        vol = shp.Volume()
        d_["volume"] = round(vol, 2)
        d_["mass_g"] = round(vol * d_["rho"], 3)
    return dict(body=bp, frame=fpp, parts=parts,
                x_top=x_top, x_bottom=x_bottom)


# ---------------------------------------------------------------- 装配（不 fuse）
def assemble(parts: dict) -> cq.Compound:
    shapes = []
    for name, d_ in parts.items():
        shp = d_["shape"].val() if hasattr(d_["shape"], "val") else d_["shape"]
        shapes.append(shp.moved(d_["location"]))
    return cq.Compound.makeCompound(shapes)


def summary(res: dict) -> dict:
    parts = res["parts"]
    rows = []
    tot = 0.0
    for name, d_ in parts.items():
        rows.append(dict(name=name, material=d_["material"],
                         volume_mm3=d_["volume"], mass_g=d_["mass_g"]))
        tot += d_["mass_g"]
    frame_m = parts["frame"]["mass_g"]
    body_m = parts["body_upper"]["mass_g"] + parts["body_lower"]["mass_g"]
    motor_m = sum(parts[f"motor{i}"]["mass_g"] for i in range(1, 5))
    return dict(
        rows=rows, total_g=round(tot, 2),
        frame_g=round(frame_m, 2), body_g=round(body_m, 2),
        body_upper_g=round(parts["body_upper"]["mass_g"], 2),
        body_lower_g=round(parts["body_lower"]["mass_g"], 2),
        motor_g=round(motor_m, 2), motor_each_g=round(parts["motor1"]["mass_g"], 2),
        x_top=round(res["x_top"], 2), x_bottom=round(res["x_bottom"], 2),
    )


def main(out_dir: str = "") -> int:
    res = build_parts7()
    s = summary(res)
    out_dir = out_dir or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "parts7")
    os.makedirs(out_dir, exist_ok=True)

    # 导出机架 STEP（FEA 只导入它）
    frame_step = os.path.join(out_dir, "frame.step")
    cq.exporters.export(res["parts"]["frame"]["shape"], frame_step)

    # 导出整机装配（仅用于目视检查，不参与 FEA）
    asm = assemble(res["parts"])
    asm_step = os.path.join(out_dir, "assembly7.step")
    cq.exporters.export(asm, asm_step)

    with open(os.path.join(out_dir, "parts7.json"), "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=2)

    print(json.dumps(s, ensure_ascii=False, indent=2))
    print(f"\nframe  : {frame_step}")
    print(f"assembly: {asm_step}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else ""))
