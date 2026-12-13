# -*- coding: utf-8 -*-
"""趋势项对比：constant / linear / quadratic（同一 CV + holdout）。"""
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
    ap.add_argument("--out", default="out/certified_c/trend_test.json")
    args = ap.parse_args()
    rows,_=load_rows(f"{args.run}/manifest.json",f"{args.run}/fea_results.csv",
                     f"{args.run}/cd_empirical.csv",["L","D"],empirical=False)
    data=[r for r in rows if r.get("u_avg_mm") is not None]
    X=np.array([vector(r,FEATS) for r in data]); y=np.array([r["u_avg_mm"] for r in data])
    rng=np.random.default_rng(0); folds=[]
    for _ in range(2):
        idx=rng.permutation(len(y))
        for te in np.array_split(idx,5): folds.append((np.setdiff1d(np.arange(len(y)),te),te))
    hd=list(csv.DictReader(open(f"{args.holdout}/test_designs.csv",encoding="utf-8-sig")))
    hf={r["case"]:r for r in csv.DictReader(open(f"{args.holdout}/test_fea.csv",encoding="utf-8-sig"))}
    H=[]; hy=[]
    for i,d in enumerate(hd):
        a=hf.get(f"case_{i:04d}")
        if a and a["ok"].lower()=="true":
            H.append(vector(d,FEATS)); hy.append(float(a["u_avg_mm"]))
    H=np.array(H); hy=np.array(hy)
    res=[]
    for trend in ("constant","linear","quadratic"):
        pred=np.empty(len(y))
        for tr,te in folds:
            m=Kriging(nugget=0.01,n_restart=5,seed=0,log_y=True,trend=trend); m.fit(X[tr],y[tr]); pred[te]=m.predict(X[te])
        ape=np.abs((pred-y)/y)*100
        m=Kriging(nugget=0.01,n_restart=6,seed=0,log_y=True,trend=trend); m.fit(X,y); hp=m.predict(H)
        hape=np.abs((hp-hy)/hy)*100
        rec={"trend":trend,
             "cv_MedAPE":round(float(np.median(ape)),2),"cv_P90":round(float(np.percentile(ape,90)),2),"cv_max":round(float(ape.max()),2),
             "hold_MedAPE":round(float(np.median(hape)),2),"hold_P90":round(float(np.percentile(hape,90)),2),"hold_max":round(float(hape.max()),2)}
        res.append(rec); print(rec,flush=True)
    json.dump(res,open(args.out,"w",encoding="utf-8"),ensure_ascii=False,indent=2)

if __name__=="__main__": main()
