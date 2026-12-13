# -*- coding: utf-8 -*-
"""blend_r_k 几何变量试点：有/无该变量的 CV 对比。"""
import sys, os, json
import numpy as np
sys.path.insert(0,'.'); sys.path.insert(0,'surrogate')
from train_surrogate import load_rows
from features import add_features
from kriging import Kriging

D='out/blend_pilot/run'
import json
man=json.load(open(f'{D}/manifest.json',encoding='utf-8'))
bmap={c['case']:c['design'].get('blend_r_k',0.08) for c in man['cases']}
rows,_=load_rows(f'{D}/manifest.json',f'{D}/fea_results.csv',f'{D}/cd_empirical.csv',[],empirical=False)
for r in rows: r['blend_r_k']=bmap.get(r.get('case'),0.08)
rows=[add_features(r) for r in rows if r.get('u_avg_mm') is not None]
y=np.array([r['u_avg_mm'] for r in rows])
base=['wheelbase','arm_t','arm_w','compliance']
feats={'no_blend':base,'with_blend':base+['blend_r_k']}
rng=np.random.default_rng(0); idx=rng.permutation(len(y)); folds=np.array_split(idx,5)
out={}
for k,fs in feats.items():
 X=np.array([[r[f] for f in fs] for r in rows])
 pred=np.empty(len(y))
 for te in folds:
  tr=np.setdiff1d(np.arange(len(y)),te)
  m=Kriging(nugget=0.01,n_restart=5,seed=0,log_y=True,trend='linear'); m.fit(X[tr],y[tr]); pred[te]=m.predict(X[te])
 ape=np.abs((pred-y)/y)*100
 out[k]={'MedAPE':round(float(np.median(ape)),2),'P90':round(float(np.percentile(ape,90)),2),'max':round(float(ape.max()),2)}
print(json.dumps(out,ensure_ascii=False,indent=2))
json.dump(out,open('out/blend_pilot/result.json','w'),ensure_ascii=False,indent=2)
