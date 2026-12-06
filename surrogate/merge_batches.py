# -*- coding: utf-8 -*-
"""合并两个仿真批次（原 120 + 加点 30）为训练用 manifest / fea / cd。"""
import argparse
import csv
import json
import os


def load_batch(run_dir, prefix):
    man = json.load(open(os.path.join(run_dir, "manifest.json"), encoding="utf-8-sig"))
    cases = []
    for c in man.get("cases", []):
        if not c.get("ok"):
            continue
        cases.append({"case": f"{prefix}_{c['case']}", "ok": True,
                      "design": dict(c["design"])})
    return cases


def merge_csv(src, dst, prefix, fields):
    rows = []
    for r in csv.DictReader(open(src, encoding="utf-8-sig")):
        r = dict(r)
        r["case"] = f"{prefix}_{r['case']}"
        rows.append(r)
    with open(dst, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--infill", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    b_cases = load_batch(args.base, "orig")
    i_cases = load_batch(args.infill, "infill")
    cases = b_cases + i_cases
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"run_dir": os.path.abspath(args.out), "cases": cases},
                  f, ensure_ascii=False, indent=2)

    base_fea = os.path.join(args.base, "fea_results.csv")
    infill_fea = os.path.join(args.infill, "fea_results.csv")
    fields = list(csv.DictReader(open(base_fea, encoding="utf-8-sig")).fieldnames)
    n1 = merge_csv(base_fea, os.path.join(args.out, "fea_results.csv"), "orig", fields)
    n2 = merge_csv(infill_fea, os.path.join(args.out, "fea_results.csv.tmp"), "infill", fields)
    # 追加 infill
    with open(os.path.join(args.out, "fea_results.csv"), "a", newline="", encoding="utf-8-sig") as f:
        with open(os.path.join(args.out, "fea_results.csv.tmp"), encoding="utf-8-sig") as g:
            lines = g.readlines()
        f.writelines(lines[1:])
    os.remove(os.path.join(args.out, "fea_results.csv.tmp"))

    base_cd = os.path.join(args.base, "cd_empirical.csv")
    infill_cd = os.path.join(args.infill, "cd_empirical.csv")
    cdfields = list(csv.DictReader(open(base_cd, encoding="utf-8-sig")).fieldnames)
    merge_csv(base_cd, os.path.join(args.out, "cd_empirical.csv"), "orig", cdfields)
    merge_csv(infill_cd, os.path.join(args.out, "cd_empirical.csv.tmp"), "infill", cdfields)
    with open(os.path.join(args.out, "cd_empirical.csv"), "a", newline="", encoding="utf-8-sig") as f:
        with open(os.path.join(args.out, "cd_empirical.csv.tmp"), encoding="utf-8-sig") as g:
            lines = g.readlines()
        f.writelines(lines[1:])
    os.remove(os.path.join(args.out, "cd_empirical.csv.tmp"))

    print(f"[merge] {len(cases)} 例（base {n1} + infill {n2}）-> {args.out}")


if __name__ == "__main__":
    main()
