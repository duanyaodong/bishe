# -*- coding: utf-8 -*-
"""配对锥度实验：8D baseline vs 9D taper。"""
import sys, json
import numpy as np
sys.path.insert(0,'.'); sys.path.insert(0,'surrogate')
from train_surrogate import load_rows
from features import add_features, vector
from kriging import Kriging
BASE=['wheelbase','arm_t','arm_w','compliance']

def load_run(d):
    man=json.load(open(f'{d}/manifest.json',encoding='utf-8'))
    tmap={c['case']:c['design'].get('arm_taper_w',1.0) for c in man['cases']}
    rows,_=load_rows(f'{d}/manifest.json',f'{d}/fea_results.csv',f'{d}/cd_empirical.csv',[],empirical=False)
    for r in rows: r['arm_taper_w']=tmap.get(r.get('case'),1.0)
    rows=[add_features(r) for r in rows if r.get('u_avg_mm') is not None]
    return rows

def metrics(p,t):
    a=np.abs((np.asarray(p)-np.asarray(t))/np.asarray(t))*100
    return {'MedAPE':round(float(np.median(a)),2),'P90':round(float(np.percentile(a,90)),2),'max':round(float(a.max()),2)}
trb=load_run('out/taper_pairs/train_base'); trt=load_run('out/taper_pairs/train_taper')
teb=load_run('out/taper_pairs/test_base'); tet=load_run('out/taper_pairs/test_taper')
out={}
for name,tr,te,fs in [('8D_base',trb,teb,BASE),('9D_taper',trt,tet,BASE+['arm_taper_w'])]:
 X=np.array([vector(r,fs) for r in tr]); y=np.array([r['u_avg_mm'] for r in tr])
 H=np.array([vector(r,fs) for r in te]); hy=np.array([r['u_avg_mm'] for r in te])
 rng=np.random.default_rng(0); folds=[]
 for _ in range(2):
  idx=rng.permutation(len(y))
  for tei in np.array_split(idx,5): folds.append((np.setdiff1d(np.arange(len(y)),tei),tei))
 pred=np.empty(len(y))
 for tri,tei in folds:
  m=Kriging(nugget=0.01,n_restart=5,seed=0,log_y=True,trend='linear'); m.fit(X[tri],y[tri]); pred[tei]=m.predict(X[tei])
 m=Kriging(nugget=0.01,n_restart=6,seed=0,log_y=True,trend='linear'); m.fit(X,y); hp=m.predict(H)
 out[name]={'n_train':len(y),'n_test':len(hy),'cv':metrics(pred,y),'hold':metrics(hp,hy)}
 print(name,out[name],flush=True)
json.dump(out,open('out/taper_pairs/result.json','w'),ensure_ascii=False,indent=2)
