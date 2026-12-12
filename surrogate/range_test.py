# -*- coding: utf-8 -*-
"""硬边界候选评估：训练 OOF + holdout 诊断。"""
import csv, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
from train_surrogate import load_rows, FEATURES
from kriging import Kriging
from features import vector
from hybrid_u import load_hybrid

D = "out/c_workflow/registry"
rows, _ = load_rows(f"{D}/manifest.json", f"{D}/fea_results.csv",
                    f"{D}/cd_empirical.csv", ["L", "D"], empirical=False)
data = [r for r in rows if r.get("u_avg_mm") is not None]
X = np.array([vector(r, FEATURES["u_avg_mm"]) for r in data])
y = np.array([r["u_avg_mm"] for r in data])
rng = np.random.default_rng(0); idx = rng.permutation(len(y)); oof = np.empty(len(y))
for te in np.array_split(idx, 5):
    tr = np.setdiff1d(np.arange(len(y)), te)
    m = Kriging(nugget=0.01, n_restart=4, seed=0, log_y=True, trend="linear")
    m.fit(X[tr], y[tr]); oof[te] = m.predict(X[te])
ape = np.abs((oof - y) / y) * 100
h_design = list(csv.DictReader(open("data/holdout_final/test_designs.csv", encoding="utf-8-sig")))
h_fea = {r["case"]: r for r in csv.DictReader(open("data/holdout_final/test_fea.csv", encoding="utf-8-sig"))}
hm = load_hybrid("out/c_workflow/surrogate/models")
hx, hy = [], []
for i, d in enumerate(h_design):
    a = h_fea.get(f"case_{i:04d}")
    if a and str(a.get("ok", "")).lower() == "true":
        hx.append({k: float(d[k]) for k in ("wheelbase","a_ratio","c_ratio","n","arm_t","arm_w")}); hy.append(float(a["u_avg_mm"]))
hp = np.array([float(hm.predict(np.array([vector(d, hm.features)]))[0]) for d in hx])
ha = np.abs((hp - np.array(hy)) / np.array(hy)) * 100

CASES = {
    "ALL": lambda r: True,
    "arm_t>=3.5": lambda r: r["arm_t"] >= 3.5,
    "arm_t>=4.0": lambda r: r["arm_t"] >= 4.0,
    "arm_t>=4.5": lambda r: r["arm_t"] >= 4.5,
    "arm_t>=5.0": lambda r: r["arm_t"] >= 5.0,
    "arm_t>=4.0 & <=17": lambda r: 4.0 <= r["arm_t"] <= 17.0,
    "arm_t>=4.5 & <=16": lambda r: 4.5 <= r["arm_t"] <= 16.0,
    "arm_t>=4.0 & arm_w>=16": lambda r: r["arm_t"] >= 4.0 and r["arm_w"] >= 16.0,
    "arm_t>=4.5 & arm_w>=16": lambda r: r["arm_t"] >= 4.5 and r["arm_w"] >= 16.0,
    "arm_t 4-10": lambda r: 4.0 <= r["arm_t"] <= 10.0,
    "arm_t 4-6": lambda r: 4.0 <= r["arm_t"] <= 6.0,
    "arm_t 10-18": lambda r: 10.0 <= r["arm_t"] <= 18.0,
    "arm_t 4-6 or 10-18": lambda r: (4.0 <= r["arm_t"] <= 6.0) or (10.0 <= r["arm_t"] <= 18.0),
}
out = []
for name, fn in CASES.items():
    ti = [i for i, r in enumerate(data) if fn(r)]
    hi = [i for i, r in enumerate(hx) if fn(r)]
    oa = ape[ti] if ti else np.array([])
    hh = ha[hi] if hi else np.array([])
    rec = {"name": name, "n_train": len(ti), "n_hold": len(hi),
           "train_MedAPE": round(float(np.median(oa)), 2) if len(oa) else None,
           "train_P90": round(float(np.percentile(oa, 90)), 2) if len(oa) else None,
           "train_max": round(float(oa.max()), 2) if len(oa) else None,
           "hold_MedAPE": round(float(np.median(hh)), 2) if len(hh) else None,
           "hold_P90": round(float(np.percentile(hh, 90)), 2) if len(hh) else None,
           "hold_max": round(float(hh.max()), 2) if len(hh) else None}
    out.append(rec); print(rec, flush=True)
json.dump(out, open("out/range_test.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
