# -*- coding: utf-8 -*-
"""
make_model.py —— 单个模型生成器（给大模型 / 命令行 / HTTP 服务共用）
================================================================================
核心就一个函数：

    generate(L, d, wheelbase, prop_d=127.0, out_dir=None) -> dict

只收 3 个主输入（机身长度 L、最大直径 d、轴距），自动：
  ① 用 aircraft.make_params 派生 Myring 参数和机架尺寸（含桨叶约束检查）
  ② 建模并做装配（机身挖口 + 机架中心盘顶替）
  ③ 导出 STEP / STL 到桌面（默认 ~/Desktop/穿越机模型/L500_d100_wb230/）
  ④ 返回 JSON 可序列化的结果（成功/失败、文件路径、质量、派生参数）

命令行：
    python make_model.py --L 500 --d 100 --wheelbase 230
    python make_model.py --L 500 --d 100 --wheelbase 230 --out "D:/models/case01" --json

被大模型调用时（HTTP 服务见 serve_model.py）：
    返回 {"ok": true, "files": [...], "mass_g": 997.7, ...}
    参数不合法返回 {"ok": false, "error": "桨叶与机身相撞：..."}
"""

import argparse
import datetime
import json
import os

import aircraft

DESKTOP = os.path.join(os.path.expanduser("~"), "Desktop")
DEFAULT_ROOT = os.path.join(DESKTOP, "穿越机模型")

INPUT_DOC = {
    "L": "机身最大长度 mm，例如 500",
    "d": "机身最大直径 mm，例如 100",
    "wheelbase": "轴距（对角电机中心距）mm，例如 230；5 寸桨 + φ100 机身时最小 227",
    "prop_d": "桨直径 mm，默认 127（5 寸）",
}


def _default_dir(L: float, d: float, wheelbase: float) -> str:
    return os.path.join(DEFAULT_ROOT, f"L{L:g}_d{d:g}_wb{wheelbase:g}")


def _ensure_dir(out_dir: str):
    """按 目标目录 → 文档 → 脚本目录/out 的顺序找一个可写目录。

    返回 (实际目录, 失败原因或 None)。Windows 的「受控文件夹访问」可能禁止写桌面，
    这时自动降级，避免整个流程失败。
    """
    name = os.path.basename(os.path.normpath(out_dir))
    candidates = [
        out_dir,
        os.path.join(os.path.expanduser("~"), "Documents", "穿越机模型", name),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", name),
    ]
    first_err = None
    for c in candidates:
        try:
            os.makedirs(c, exist_ok=True)
            return c, first_err
        except OSError as exc:
            first_err = first_err or str(exc)
    raise PermissionError(f"没有可写的输出目录：{first_err}")


def generate(L: float, d: float, wheelbase: float, prop_d: float = 127.0,
             out_dir: str = None, name: str = "aircraft",
             export_stl: bool = True, gap: float = 0.0,
             a_ratio: float = None, c_ratio: float = None, n: float = None,
             arm_t: float = None, arm_w: float = None) -> dict:
    """生成单个整机模型并导出，返回结果字典（不会抛异常，失败给 ok=False）。

    L / d / wheelbase 之外，其余 5 个设计变量（Ka、Kc、n、arm_t、arm_w）
    都是可选的；不给就走各模块默认值。
    """
    try:
        L, d, wheelbase = float(L), float(d), float(wheelbase)
        params = aircraft.make_params(L=L, D=d, wheelbase=wheelbase,
                                      prop_d=float(prop_d), gap=float(gap),
                                      a_ratio=a_ratio, c_ratio=c_ratio, n=n,
                                      arm_t=arm_t, arm_w=arm_w)
    except (TypeError, ValueError) as exc:
        return {"ok": False, "error": str(exc), "input": {"L": L, "d": d, "wheelbase": wheelbase}}

    try:
        parts = aircraft.build_parts(params)
        assy = aircraft.build_assembly(params, parts)
        info = aircraft.summary(params, parts, assy)
    except Exception as exc:                       # 几何/布尔异常
        return {"ok": False, "error": f"建模失败：{exc}",
                "input": {"L": L, "d": d, "wheelbase": wheelbase}}

    if not info["valid"]:
        return {"ok": False, "error": "生成的实体验证不通过", "input": info["input"]}

    out_dir = out_dir or _default_dir(L, d, wheelbase)
    out_dir, note = _ensure_dir(out_dir)
    if note:
        print(f"[提示] 目标目录不可写（{note}），已改存到 {out_dir}")
    stem = os.path.join(out_dir, name)
    files = aircraft.export_assembly(assy, stem)
    if not export_stl:
        files = [f for f in files if not f.endswith(".stl")]
        for f in os.listdir(out_dir):
            if f.endswith(".stl"):
                os.remove(os.path.join(out_dir, f))

    return {
        "ok": True,
        "files": files,
        "out_dir": out_dir,
        "input": info["input"],
        "body": info["body"],
        "frame": info["frame"],
        "prop": info["prop"],
        "volume_mm3": info["volume_mm3"],
        "mass_g": info["mass_g"],
        "bbox_mm": info["bbox_mm"],
        "valid": info["valid"],
        "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="生成单个穿越机整机模型并导出到桌面")
    ap.add_argument("--L", type=float, required=True, help=INPUT_DOC["L"])
    ap.add_argument("--d", type=float, required=True, help=INPUT_DOC["d"])
    ap.add_argument("--wheelbase", type=float, required=True, help=INPUT_DOC["wheelbase"])
    ap.add_argument("--prop-d", type=float, default=127.0, help=INPUT_DOC["prop_d"])
    ap.add_argument("--gap", type=float, default=0.0, help="桨叶最小间隙 mm")
    ap.add_argument("--a-ratio", type=float, default=None, help="Ka = 前段长度/L")
    ap.add_argument("--c-ratio", type=float, default=None, help="Kc = 尾段长度/L")
    ap.add_argument("--n", type=float, default=None, help="艏部饱和度 n")
    ap.add_argument("--arm-t", type=float, default=None, help="机臂厚度 mm")
    ap.add_argument("--arm-w", type=float, default=None, help="机臂宽度 mm")
    ap.add_argument("--out", default="", help="输出目录（默认 桌面/穿越机模型/L*_d*_wb*）")
    ap.add_argument("--name", default="aircraft", help="文件名前缀")
    ap.add_argument("--no-stl", action="store_true", help="只要 STEP")
    ap.add_argument("--json", action="store_true", help="只输出 JSON")
    args = ap.parse_args(argv)

    res = generate(args.L, args.d, args.wheelbase, prop_d=args.prop_d,
                   out_dir=args.out or None, name=args.name,
                   export_stl=not args.no_stl, gap=args.gap,
                   a_ratio=args.a_ratio, c_ratio=args.c_ratio, n=args.n,
                   arm_t=args.arm_t, arm_w=args.arm_w)

    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        if not res["ok"]:
            print("[失败] " + res["error"])
            return 1
        print("=" * 60)
        print(f"输入：L={res['input']['L']:g}  d={res['input']['d']:g}  "
              f"轴距={res['input']['wheelbase']:g}")
        print("满足结构要求")
        print(f"质量 {res['mass_g']:.1f} g   包围盒 "
              f"{' × '.join(str(v) for v in res['bbox_mm'])} mm")
        print("文件：" + "  ".join(res["files"]))
        print("=" * 60)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
