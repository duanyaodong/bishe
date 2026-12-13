# -*- coding: utf-8 -*-
"""u 代理训练结果图：446 条，5 折 OOF。"""
import sys, os, json, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
for _fp in ('C:/Windows/Fonts/msyh.ttc','C:/Windows/Fonts/simhei.ttf'):
    try:
        font_manager.fontManager.addfont(_fp)
    except Exception:
        pass
sys.path.insert(0,'.'); sys.path.insert(0,'surrogate')
from train_surrogate import load_rows, FEATURES
from features import vector
from kriging import Kriging

D='out/corner_stage3/registry'
rows,_,_=load_rows(f'{D}/manifest.json',f'{D}/fea_results.csv',f'{D}/cd_empirical.csv',['L','D'],empirical=False)
rows=[r for r in rows if r.get('u_avg_mm') is not None]
feats=[f for f in FEATURES['u_avg_mm'] if f not in ('L','D')]
X=np.array([vector(r,feats) for r in rows]); y=np.array([r['u_avg_mm'] for r in rows])
rng=np.random.default_rng(0); idx=rng.permutation(len(y)); folds=np.array_split(idx,5)
pred=np.empty(len(y))
for te in folds:
    tr=np.setdiff1d(np.arange(len(y)),te)
    m=Kriging(nugget=0.01,n_restart=6,seed=0,log_y=True,trend='linear')
    m.fit(X[tr],y[tr]); pred[te]=m.predict(X[te])
ape=np.abs((pred-y)/y)*100
rel=(pred-y)/y*100
r2=1-np.sum((pred-y)**2)/np.sum((y-y.mean())**2)
metrics={'n':len(y),'R2':float(r2),'MedAPE':float(np.median(ape)),
         'P90':float(np.percentile(ape,90)),'max':float(ape.max()),
         'n_gt15':int((ape>15).sum())}
print(metrics)
with open('docs/figures/u_training_oof.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=['arm_t','u_true','u_pred','rel_err_pct','ape_pct']); w.writeheader()
    for i,r in enumerate(rows):
        w.writerow({'arm_t':r['arm_t'],'u_true':y[i],'u_pred':pred[i],
                    'rel_err_pct':rel[i],'ape_pct':ape[i]})

plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':9,'axes.labelsize':10,'axes.titlesize':10,
                     'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,
                     'axes.linewidth':0.8,'savefig.bbox':'tight','figure.dpi':150})
fig,ax=plt.subplots(2,2,figsize=(8.2,6.6))
# parity
ax[0,0].scatter(y,pred,s=14,alpha=.65,c='#1f77b4',edgecolors='none')
lim=[min(y.min(),pred.min())*.8,max(y.max(),pred.max())*1.2]
ax[0,0].plot(lim,lim,'k--',lw=.9)
ax[0,0].set_xscale('log'); ax[0,0].set_yscale('log')
ax[0,0].set_xlabel('FEA 平均位移 $u_{avg}$ (mm)'); ax[0,0].set_ylabel('OOF 预测 $u_{avg}$ (mm)')
ax[0,0].set_title('(a) 5 折 OOF 预测-真实对比')
ax[0,0].text(.03,.95,f'样本数 n={len(y)}\n$R^2$={r2:.3f}\n中位APE={np.median(ape):.2f}%\nP90={np.percentile(ape,90):.2f}%',
             transform=ax[0,0].transAxes,va='top',fontsize=8)
# rel error vs true
ax[0,1].scatter(y,rel,s=14,alpha=.6,c='#2ca02c',edgecolors='none')
ax[0,1].axhline(0,color='k',lw=.7); ax[0,1].axhline(15,color='r',ls='--',lw=.8); ax[0,1].axhline(-15,color='r',ls='--',lw=.8)
ax[0,1].set_xscale('log'); ax[0,1].set_xlabel('FEA 平均位移 $u_{avg}$ (mm)'); ax[0,1].set_ylabel('相对误差 (%)')
ax[0,1].set_title('(b) 带符号相对误差')
# histogram
ax[1,0].hist(ape,bins=np.arange(0,35,2.5),color='#4c72b0',edgecolor='white')
ax[1,0].axvline(15,color='r',ls='--',lw=.8); ax[1,0].set_xlabel('绝对百分比误差 (%)'); ax[1,0].set_ylabel('样本数')
ax[1,0].set_title('(c) OOF 绝对误差分布')
# by arm_t
ax[1,1].scatter([float(r['arm_t']) for r in rows],ape,s=14,alpha=.6,c='#9467bd',edgecolors='none')
ax[1,1].axhline(15,color='r',ls='--',lw=.8)
ax[1,1].set_xlim(3.4,18.6); ax[1,1].set_xticks([4,6,8,10,12,14,16,18])
ax[1,1].set_xlabel('臂厚 $arm_t$ (mm)'); ax[1,1].set_ylabel('绝对百分比误差 (%)')
ax[1,1].set_title('(d) 误差随臂厚变化')
plt.tight_layout(); plt.savefig('docs/figures/fig_u_training.png',dpi=300); plt.close(fig)
json.dump(metrics,open('docs/figures/u_training_metrics.json','w'),indent=2)
