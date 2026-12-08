# -*- coding: utf-8 -*-
"""把多个仿真批次合并成一个统一 registry（训练用）。

用法：
  python surrogate/registry.py --batch <run1> <run2> ... --out <registry>
每个 batch 需有 manifest.json + fea_results.csv + cd_empirical.csv。
"""
import argparse
import csv
import json
import os


def load_one(run_dir, prefix):
    man = json.load(open(os.path.join(run_dir, "manifest.json"), encoding="utf-8-sig"))
    cases = []
    for c in man.get("cases", []):
        if not c.get("ok"):
            continue
        cases.append({"case": f"{prefix}_{c['case']}", "ok": True,
                      "design": dict(c["design"]),
                      "source": os.path.abspath(run_dir)})
    fea_path = os.path.join(run_dir, "fea_results.csv")
    rows = list(csv.DictReader(open(fea_path, encoding="utf-8-sig")))
    for r in rows:
        r["case"] = f"{prefix}_{r['case']}"
    cd_path = os.path.join(run_dir, "cd_empirical.csv")
    crows = []
    if os.path.exists(cd_path):
        crows = list(csv.DictReader(open(cd_path, encoding="utf-8-sig")))
        for r in crows:
            r["case"] = f"{prefix}_{r['case']}"
    return cases, rows, crows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    all_cases, all_fea, all_cd = [], [], []
    for i, b in enumerate(args.batch):
        c, f, d = load_one(os.path.abspath(b), f"b{i}")
        all_cases += c; all_fea += f; all_cd += d
        print(f"[registry] {b}: {len(c)} cases, {len(f)} fea, {len(d)} cd")

    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({"run_dir": os.path.abspath(args.out), "cases": all_cases},
                  fh, ensure_ascii=False, indent=2)
    if all_fea:
        fields = list(all_fea[0].keys())
        for r in all_fea[1:]:
            for k in r:
                if k not in fields:
                    fields.append(k)
        with open(os.path.join(args.out, "fea_results.csv"), "w", newline="",
                  encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader(); w.writerows(all_fea)
    if all_cd:
        fields = list(all_cd[0].keys())
        for r in all_cd[1:]:
            for k in r:
                if k not in fields:
                    fields.append(k)
        with open(os.path.join(args.out, "cd_empirical.csv"), "w", newline="",
                  encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader(); w.writerows(all_cd)
    print(f"[registry] 总 {len(all_cases)} cases -> {args.out}")


if __name__ == "__main__":
    main()
