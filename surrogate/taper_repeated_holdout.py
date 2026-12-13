# -*- coding: utf-8 -*-
"""240 对锥度：5 次独立 holdout，8D vs 9D。"""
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

def key(r): return tuple(round(float(r[k]),5) for k in ['L','D','wheelbase','a_ratio','c_ratio','n','arm_t','arm_w'])
def metrics(p,t):
    a=np.abs((np.asarray(p)-np.asarray(t))/np.asarray(t))*100
    return float(np.median(a)),float(np.percentile(a,90)),float(a.max())

base={key(r):r for d in ['train_base','test_base','add_base'] for r in load_run(f'out/taper_pairs/{d}')}
taper={key(r):r for d in ['train_taper','test_taper','add_taper'] for r in load_run(f'out/taper_pairs/{d}')}
keys=sorted(set(base)&set(taper))
print('paired',len(keys),'base',len(base),'taper',len(taper))
B=[base[k] for k in keys]; T=[taper[k] for k in keys]
Xb=np.array([vector(r,BASE) for r in B]); Xt=np.array([vector(r,BASE+['arm_taper_w']) for r in T])
yb=np.array([r['u_avg_mm'] for r in B]); yt=np.array([r['u_avg_mm'] for r in T])
res={}
for seed in range(5):
    rng=np.random.default_rng(seed); idx=rng.permutation(len(keys)); nte=max(8,int(round(.2*len(keys))))
    te=idx[:nte]; tr=idx[nte:]
    rec={}
    for name,X,y in [('8D',Xb,yb),('9D',Xt,yt)]:
        m=Kriging(nugget=0.01,n_restart=6,seed=0,log_y=True,trend='linear'); m.fit(X[tr],y[tr])
        rec[name]=metrics(m.predict(X[te]),y[te])
    res[str(seed)]={'n_test':len(te),'8D':rec['8D'],'9D':rec['9D']}
    print(seed,res[str(seed)],flush=True)
for name in ('8D','9D'):
    arr=np.array([res[s][name] for s in res])
    print(name,'mean',arr.mean(0).round(2),'std',arr.std(0).round(2))
print('wins P90',sum(res[s]['9D'][1]<res[s]['8D'][1] for s in res),
      'wins max',sum(res[s]['9D'][2]<res[s]['8D'][2] for s in res))
json.dump(res,open('out/taper_pairs/repeated_holdout.json','w'),ensure_ascii=False,indent=2)
