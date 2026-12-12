# -*- coding: utf-8 -*-
"""从 CadQuery 机架实体提取几何/局部几何特征（不改变几何）。"""
import math
import cadquery as cq

E_PLA = 3500.0  # MPa，仅用于归一化梁柔度


def _shape(obj):
    return obj.val() if hasattr(obj, "val") else obj


def _measure(shape):
    bb = shape.BoundingBox()
    return {"volume_mm3": float(shape.Volume()), "area_mm2": float(shape.Area()),
            "bbox_x_mm": float(bb.xlen), "bbox_y_mm": float(bb.ylen),
            "bbox_z_mm": float(bb.zlen)}


def frame_geometry_features(frame, p: dict) -> dict:
    """frame: cadquery Workplane/Solid; p: frame params."""
    s = _shape(frame)
    out = _measure(s)
    w = float(p["arm_w"]); t = float(p["arm_t"])
    rm = float(p["rm"]); ring = float(p["ring_od"]) / 2.0
    L_eff = max(1e-6, rm - ring)
    x_mid = 0.5 * (float(p["x_top"]) + float(p["x_bottom"]))
    out.update({
        "L_eff_mm": L_eff,
        "L_eff_t": L_eff / t,
        "ring_od_mm": float(p["ring_od"]),
        "r_blend_mm": float(p["blend_r"]),
        "r_blend_t": float(p["blend_r"]) / t,
        "pad_d_t": float(p["pad_d"]) / t,
        "pad_area_norm": math.pi * (float(p["pad_d"]) / 2.0) ** 2 / (w * t),
        "root_area_norm": (w * t) / (w * t),
        "I_root_mm4": w * t ** 3 / 12.0,
        "compliance_beam": L_eff ** 3 / (3.0 * 3500.0 * (w * t ** 3 / 12.0)),
        "stress_index": L_eff / (w * t ** 2),
    })
    r0, r1 = ring, ring + 0.25 * L_eff
    try:
        root_tool = (cq.Workplane("YZ", origin=(x_mid, 0, 0))
                     .circle(r1).circle(r0).extrude(t * 2.0, both=True))
        root = s.intersect(_shape(root_tool))
        if root is not None:
            root_m = _measure(root)
            out["root_vol_norm"] = root_m["volume_mm3"] / (w * t * L_eff)
            out["root_area_norm"] = root_m["area_mm2"] / (w * t)
    except Exception:
        pass
    try:
        pad_r = float(p["pad_d"]) / 2.0
        tool = None
        for ang in (45.0, 135.0, 225.0, 315.0):
            y = rm * math.cos(math.radians(ang))
            z = rm * math.sin(math.radians(ang))
            q = (cq.Workplane("YZ", origin=(x_mid, y, z))
                 .circle(pad_r).extrude(t * 2.0, both=True))
            tool = q if tool is None else tool.union(q)
        pad = s.intersect(_shape(tool))
        if pad is not None:
            pm = _measure(pad)
            out["pad_vol_norm"] = pm["volume_mm3"] / (w * t * L_eff)
            out["pad_area_norm_cad"] = pm["area_mm2"] / (w * t)
    except Exception:
        pass
    out["n_faces"] = int(len(s.Faces()))
    out["n_edges"] = int(len(s.Edges()))
    return {k: round(float(v), 6) for k, v in out.items() if isinstance(v, (int, float))}
