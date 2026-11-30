# -*- coding: utf-8 -*-
"""
assembly.py —— 机身 + 机架 + 子弹头 总装（命令行入口）

    python assembly.py                          # 建模 + 打印 + 在 OCP CAD Viewer 里显示
    python assembly.py --no-show                # 不显示，只建模/打印
    python assembly.py --wheelbase 120 --arm-w 8 --arm-t 3 --out out/case01
    python assembly.py --params '{"wheelbase":120,"arm_w":8,"arm_t":3}' --json

三个主参数：wheelbase（轴距）、arm_w（机臂宽度）、arm_t（机臂厚度），
其余尺寸由 frame_wing.make_params() 按比例派生；默认值在 frame_wing.py 顶部
WHEELBASE / ARM_W / ARM_T 三行里改。
"""

import argparse
import json

import cadquery as cq

import frame_wing as fw
import myring_body as mb

RHO = 1.24e-6        # kg/mm^3（PLA），仅用于报质量
BODY_D = mb.BODY["d"]     # 机身直径
BODY_T = mb.BODY["t"]     # 壳体壁厚

# 三个部件在 OCP CAD Viewer 里的显示配色
_SHOW = {
    "names": ["机身（1.5mm 壳）", "机架", "子弹头"],
    "colors": ["#8fb8dd", "#c9a227", "#5aa469"],
    "alphas": [0.55, 1.0, 1.0],
}


def _frame_band_cutter(p: dict) -> cq.Workplane:
    """挖掉机身筒壁的一段（机架所在位置），让机架中心环来替代那段筒壁。

    轴向：比机架板窄 0.15mm（两端各留 0.15 的搭接，保证布尔能连成一体）
    径向：从内腔到筒身外表面再外扩 0.3mm，把整层壁挖穿
    """
    x_top, x_bottom = fw.frame_x(p)
    r_in = (BODY_D / 2.0 - BODY_T) - 0.05      # 稍微进一点内腔，保证挖干净
    r_out = BODY_D / 2.0 + 0.3
    x_mid = (x_top + x_bottom) / 2.0
    half = (x_bottom - x_top) / 2.0 - 0.15
    return (cq.Workplane("YZ", origin=(x_mid, 0, 0))
            .circle(r_out).circle(r_in)
            .extrude(half, both=True))


def build_parts(p: dict = None) -> dict:
    """分别建三个部件（不互相 union），方便分件显示/分件有限元。

    body 已经按机架位置开了口（那段筒壁被机架环替代），所以三件是"装配"关系，
    不是两个实体互相插入。
    """
    p = p or fw.make_params()
    body = mb.build_body().cut(_frame_band_cutter(p))
    return {"body": body,
            "frame": fw.build_frame(p),
            "pods": fw.build_pods(p)}


def build_assembly(p: dict = None, parts: dict = None) -> cq.Workplane:
    """三个部件并成一个实体。

    机架中心环嵌在机身壁里、与壳体内外表面共面，clean() 会报 Courbes non jointives，
    因此这里关掉 clean（结果本身是有效单实体）。
    """
    parts = parts or build_parts(p)
    return parts["body"].union(parts["frame"], clean=False).union(parts["pods"], clean=False)


def summary(p: dict = None, parts: dict = None, assy: cq.Workplane = None) -> dict:
    p = p or fw.make_params()
    parts = parts or build_parts(p)
    assy = assy if assy is not None else build_assembly(p, parts)
    v_body = parts["body"].val().Volume()
    v_frame = parts["frame"].val().Volume()
    v_pod = parts["pods"].val().Volume()
    v_all = assy.val().Volume()
    bb = assy.val().BoundingBox()
    return {
        "params": {k: p[k] for k in ("wheelbase", "arm_w", "arm_t")},
        "body_mm3": round(v_body, 1),
        "frame_mm3": round(v_frame, 1),
        "pods_mm3": round(v_pod, 1),
        "total_mm3": round(v_all, 1),
        "total_g": round(v_all * RHO * 1000, 2),
        "bbox_mm": [round(bb.xlen, 1), round(bb.ylen, 1), round(bb.zlen, 1)],
        "solids": len(assy.val().Solids()),
        "valid": bool(assy.val().isValid()),
    }


def show_in_viewer(parts: dict, title: str = "") -> bool:
    """在 VS Code 的 OCP CAD Viewer 里显示；没装 / 窗口没开就跳过，不影响建模。"""
    try:
        from ocp_vscode import show, set_defaults, Camera
    except ImportError:
        print("[viewer] 未安装 ocp_vscode，跳过可视化。安装：pip install ocp-vscode")
        return False
    try:
        set_defaults(reset_camera=Camera.RESET)
        show(parts["body"], parts["frame"], parts["pods"],
             names=_SHOW["names"], colors=_SHOW["colors"], alphas=_SHOW["alphas"])
        print("[viewer] 已在 OCP CAD Viewer 中显示：机身(半透明) / 机架 / 子弹头")
        return True
    except Exception as exc:                      # 窗口没开、端口没起等
        print(f"[viewer] 显示失败（VS Code 里的 OCP 窗口开了吗？）：{exc}")
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Myring 机身 + 机架 + 子弹头 总装")
    ap.add_argument("--wheelbase", type=float, default=None, help="轴距 mm（60~300）")
    ap.add_argument("--arm-w", type=float, default=None, help="机臂宽度 mm（4~16）")
    ap.add_argument("--arm-t", type=float, default=None, help="机臂厚度 mm（2~8）")
    ap.add_argument("--params", default="", help="JSON 字符串形式的参数")
    ap.add_argument("--out", default="", help="导出 STEP 前缀，例如 out/myring_quad")
    ap.add_argument("--json", action="store_true", help="只输出 JSON 摘要")
    ap.add_argument("--no-show", action="store_true", help="不在 OCP CAD Viewer 里显示")
    args = ap.parse_args(argv)

    kw = {k: v for k, v in (("wheelbase", args.wheelbase), ("arm_w", args.arm_w),
                            ("arm_t", args.arm_t)) if v is not None}
    p = fw.params_from_json(args.params) if args.params else fw.make_params(**kw)

    parts = build_parts(p)
    assy = build_assembly(p, parts)
    info = summary(p, parts, assy)

    if args.out:
        cq.exporters.export(assy, f"{args.out}.step")
        cq.exporters.export(assy, f"{args.out}.stl", tolerance=0.05)
        info["files"] = [f"{args.out}.step", f"{args.out}.stl"]

    if args.json:
        print(json.dumps(info, ensure_ascii=False))
    else:
        print("=" * 58)
        print(f"轴距 {p['wheelbase']:g}  机臂 {p['arm_w']:g}×{p['arm_t']:g}  "
              f"中心环 φ{p['ring_od']:g}/φ{p['ring_hole']:g}  "
              f"子弹头 φ{p['pod_d']:g}×{p['pod_h']:g}")
        print(f"机身   {info['body_mm3']:9.1f} mm^3")
        print(f"机架   {info['frame_mm3']:9.1f} mm^3")
        print(f"子弹头 {info['pods_mm3']:9.1f} mm^3")
        print(f"合计   {info['total_mm3']:9.1f} mm^3   {info['total_g']:.2f} g  "
              f"({info['solids']} 个实体, isValid={info['valid']})")
        print(f"包围盒 {' × '.join(str(v) for v in info['bbox_mm'])} mm")
        print("=" * 58)
        if "files" in info:
            print("-> " + "  ".join(info["files"]))

    if not args.no_show:
        show_in_viewer(parts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
