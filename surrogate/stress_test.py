# -*- coding: utf-8 -*-
"""应力代理试验：sigma_max 的 CV 与 holdout 误差。"""
import argparse, csv, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
from train_surrogate import load_rows, FEATURES
from kriging import Kriging
from features import vector

FEATS = FEATURES["u_avg_mm"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="out/certified_c/runs/20261212-163345-01")
    ap.add_argument("--holdout", default="data/holdout_certified")
    ap.add_argument("--out", default="out/certified_c/stress_test.json")
    ap.add_argument("--target", default="sigma_max_mpa",
                    choices=["sigma_max_mpa", "sigma_avg_mpa", "sigma_root_mpa"])
    args = ap.parse_args()
    rows, _ = load_rows(f"{args.run}/manifest.json", f"{args.run}/fea_results.csv",
                        f"{args.run}/cd_empirical.csv", ["L", "D"], empirical=False)
    fs = {r["case"]: r for r in csv.DictReader(open(f"{args.run}/fea_results.csv", encoding="utf-8-sig"))}
    data = []
    for r in rows:
        a = fs.get(r["case"])
        if a and str(a.get("ok", "")).lower() == "true" and a.get(args.target):
            r[args.target] = float(a[args.target]); data.append(r)
    X = np.array([vector(r, FEATS) for r in data]); ys = np.array([r[args.target] for r in data]); yu = np.array([r["u_avg_mm"] for r in data])
    rng = np.random.default_rng(0); folds=[]
    for _ in range(2):
        idx=rng.permutation(len(data))
        for te in np.array_split(idx,5): folds.append((np.setdiff1d(np.arange(len(data)),te),te))
    def cv(y):
        pred=np.empty(len(y))
        for tr,te in folds:
            m=Kriging(nugget=0.01,n_restart=5,seed=0,log_y=True,trend="linear"); m.fit(X[tr],y[tr]); pred[te]=m.predict(X[te])
        ape=np.abs((pred-y)/y)*100
        return {"MedAPE":round(float(np.median(ape)),3),"P90":round(float(np.percentile(ape,90)),3),"max":round(float(ape.max()),3)}
    # holdout
    hd=list(csv.DictReader(open(f"{args.holdout}/test_designs.csv",encoding="utf-8-sig")))
    hf={r["case"]:r for r in csv.DictReader(open(f"{args.holdout}/test_fea.csv",encoding="utf-8-sig"))}
    H=[]; ht=[]
    for i,d in enumerate(hd):
        a=hf.get(f"case_{i:04d}")
        if a and str(a.get("ok","")).lower()=="true" and a.get(args.target):
            H.append(vector(d,FEATS)); ht.append(float(a[args.target]))
    H=np.array(H); ht=np.array(ht)
    m=Kriging(nugget=0.01,n_restart=6,seed=0,log_y=True,trend="linear"); m.fit(X,ys); hp=m.predict(H)
    hape=np.abs((hp-ht)/ht)*100
    rep={"n":len(data),"stress_cv":cv(ys),"u_cv":cv(yu),
         "holdout_n":len(ht),"stress_hold":{ "MedAPE":round(float(np.median(hape)),2),
         "P90":round(float(np.percentile(hape,90)),2),"max":round(float(hape.max()),2)}}
    json.dump(rep,open(args.out,"w",encoding="utf-8"),ensure_ascii=False,indent=2)
    print(json.dumps(rep,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
