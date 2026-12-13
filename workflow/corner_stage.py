# -*- coding: utf-8 -*-
"""角点专家阶段：盒内采样 → 建模/FEA/Cd → 合并 → 训练专家 → 门控验证。"""
import argparse, csv, json, os, shutil, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
PYFEA = os.path.join(ROOT, ".venv_fea", "Scripts", "python.exe")


def run(cmd, timeout=3600):
    e = dict(os.environ); e["PYTHONIOENCODING"] = "utf-8"; e.pop("NOLICENSECHECK", None)
    p = subprocess.run(cmd, cwd=ROOT, env=e, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    if p.returncode:
        raise RuntimeError(f"命令失败: {' '.join(cmd)}: {(p.stderr or p.stdout)[-300:]}")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-registry", required=True)
    ap.add_argument("--boxes", default="config/corner_experts.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-per-box", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--L", type=float, default=300.0)
    ap.add_argument("--D", type=float, default=60.0)
    ap.add_argument("--candidate-registry", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfg = json.load(open(args.boxes, encoding="utf-8"))
    allrows = []
    for b in cfg["boxes"]:
        fn = os.path.join(args.out, f"box_{b['name']}.csv")
        run([PY, os.path.join(ROOT, "sampling", "supplement.py"),
             "--box", json.dumps(b["ranges"]), "--need", str(args.n_per_box),
             "--out", fn, "--L", str(args.L), "--D", str(args.D),
             "--seed", str(args.seed)])
        allrows += list(csv.DictReader(open(fn, encoding="utf-8-sig")))
    fields = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
    points = os.path.join(args.out, "corner_points.csv")
    with open(points, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in allrows: w.writerow({k: r[k] for k in fields})
    # 建模 + FEA + Cd
    run([PY, os.path.join(ROOT, "aircraft.py"), "--from-csv", points,
         "--out", os.path.join(args.out, "runs"), "--bounds-profile", "certified"])
    runs = [os.path.join(args.out, "runs", d) for d in os.listdir(os.path.join(args.out, "runs"))]
    run_dir = max([d for d in runs if os.path.exists(os.path.join(d, "manifest.json"))],
                  key=os.path.getmtime)
    run([PYFEA, os.path.join(ROOT, "fea", "run_frames_batch.py"),
         "--manifest", os.path.join(run_dir, "manifest.json"), "--smrtsize", "1"],
        timeout=7200)
    run([PY, os.path.join(ROOT, "aero", "empirical_cd.py"),
         "--manifest", os.path.join(run_dir, "manifest.json")], timeout=600)
    # 合并 registry
    reg = args.candidate_registry or os.path.join(args.out, "registry")
    run([PY, os.path.join(ROOT, "surrogate", "registry.py"),
         "--batch", args.base_registry, run_dir, "--out", reg, "--mesh-version", "sm1"], timeout=1800)
    # 训练全局 + 专家（训练脚本只写专家 meta，全局模型单独存）
    models = os.path.join(args.out, "models")
    run([PY, os.path.join(ROOT, "surrogate", "train_surrogate.py"),
         "--manifest", os.path.join(reg, "manifest.json"), "--empirical",
         "--cd-file", os.path.join(reg, "cd_empirical.csv"), "--out", models,
         "--trend", "linear", "--bounds-profile", "certified", "--min-arm-t", "4",
         "--cv-folds", "3", "--cv-repeats", "3", "--nugget", "0.01",
         "--local-u-min", "20"], timeout=7200)
    run([PY, os.path.join(ROOT, "surrogate", "train_corner_expert.py"),
         "--manifest", os.path.join(reg, "manifest.json"), "--boxes", args.boxes,
         "--out", os.path.join(models, "models"), "--min-box", "8"], timeout=1800)
    rep = json.load(open(os.path.join(models, "models", "corner_report.json"), encoding="utf-8"))
    print(json.dumps({"ok": True, "out": args.out, "registry": reg,
                      "adopted": rep.get("meta", {}).get("adopted", []),
                      "report": rep.get("report", [])}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
