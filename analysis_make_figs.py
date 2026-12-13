# -*- coding: utf-8 -*-
import csv, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator
sys.path.insert(0,'.'); sys.path.insert(0,'surrogate')
from hybrid_u import load_hybrid
from features import vector

OUT='docs/figures'; os.makedirs(OUT,exist_ok=True)
MODEL='out/corner_stage3/surrogate/models'
# ---------- surrogate points ----------
def load_hold(path):
    ds=list(csv.DictReader(open(f'{path}/test_designs.csv',encoding='utf-8-sig')))
    fs={r['case']:r for r in csv.DictReader(open(f'{path}/test_fea.csv',encoding='utf-8-sig'))}
    out=[]
    for i,d in enumerate(ds):
        a=fs.get(f'case_{i:04d}')
        if a and a['ok'].lower()=='true':
            out.append(dict(d, u_true=float(a['u_avg_mm'])))
    return out
m=load_hybrid(MODEL)
def preds(rows):
    for r in rows:
        r['u_pred']=float(m.predict(np.array([vector(r,m.features)]))[0])
        r['ape']=abs(r['u_pred']-r['u_true'])/r['u_true']*100
    return rows
normal=preds(load_hold('data/holdout_certified')); tail=preds(load_hold('out/full_grid/holdout'))
with open(f'{OUT}/surrogate_points.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=['group','arm_t','wheelbase','arm_w','u_true','u_pred','ape']); w.writeheader()
    for g,rs in [('normal',normal),('tail',tail)]:
        for r in rs: w.writerow({'group':g,**{k:r[k] for k in ['arm_t','wheelbase','arm_w','u_true','u_pred','ape']}})
# ---------- FEA repeatability ----------
fea_cases=['0009','0013','0014','0024','0037','0039','0041']
fea_diff=[1.24,6.59,1.83,0.39,0.05,1.94,0.10]
# ---------- Pareto ----------
runs=[]
for s in range(5):
    rs=list(csv.DictReader(open(f'out/five_runs/run_{s}/pareto_front.csv',encoding='utf-8-sig')))
    for r in rs:
        for k in ('mass_total_g','u_avg_mm','Cd'): r[k]=float(r[k])
    ev=json.load(open(f'out/five_runs/run_{s}/eval.json'))
    kn=json.load(open(f'out/five_runs/run_{s}/pareto_front.json'))['knee']
    runs.append(dict(rows=rs,eval=ev,knee=kn))
json.dump([{'eval':{k:r['eval'].get(k) for k in ['HV','IGD','spacing','boundary_ratio','feasibility_rate']},
            'knee':{k:float(r['knee'][k]) for k in ['mass_total_g','u_avg_mm','Cd']}} for r in runs],
          open(f'{OUT}/runs_metrics.json','w'),ensure_ascii=False,indent=2)

# ---------- style ----------
plt.rcParams.update({'font.size':9,'axes.labelsize':10,'axes.titlesize':10,
                     'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,
                     'axes.linewidth':0.8,'savefig.bbox':'tight','figure.dpi':150})
colors=['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd']

# Figure 1: FEA settings + repeatability
fig,ax=plt.subplots(1,2,figsize=(8.2,3.4),gridspec_kw={'width_ratios':[1.25,1]})
ax[0].bar(range(len(fea_cases)),fea_diff,color='#4c72b0',width=.65)
ax[0].set_xticks(range(len(fea_cases))); ax[0].set_xticklabels(fea_cases,rotation=0)
ax[0].set_ylabel('u_avg difference after KREFINE (%)')
ax[0].set_xlabel('worst holdout case'); ax[0].axhline(0,color='k',lw=.8)
ax[0].set_title('(a) Mesh refinement sensitivity')
for i,v in enumerate(fea_diff): ax[0].text(i,v+0.15,f'{v:.2f}',ha='center',fontsize=7)
ax[0].set_ylim(0,7.6)
ax[1].axis('off')
text=('FEA settings\n\n'
      'Element: SOLID187 (10-node tetra)\n'
      'Smart mesh size: 1\n'
      'Fixed inner radius: 50 mm\n'
      'Main runs: KREFINE level 0\n'
      'Check runs: KREFINE level 1\n'
      'Same-mesh repeatability: 0.00%\n'
      'KREFINE u_avg: median 1.24%, max 6.59%\n'
      'Mesh check: 7/8 success (1 Jacobian fail)')
ax[1].text(0.02,0.95,text,va='top',ha='left',fontsize=8.2,family='monospace')
ax[1].set_title('(b) FEA configuration and checks',loc='left')
plt.tight_layout(); plt.savefig(f'{OUT}/fig1_fea_settings.png',dpi=300); plt.close(fig)

# Figure 2: surrogate
fig,ax=plt.subplots(2,2,figsize=(8.2,6.4))
for g,rs,c,mk in [('Normal holdout',normal,'#1f77b4','o'),('Independent tail',tail,'#d62728','s')]:
    tr=np.array([r['u_true'] for r in rs]); pr=np.array([r['u_pred'] for r in rs])
    ax[0,0].scatter(tr,pr,s=22,c=c,marker=mk,alpha=.8,label=g)
lim=[min(r['u_true'] for r in normal+tail)*0.8,max(r['u_true'] for r in normal+tail)*1.2]
ax[0,0].plot(lim,lim,'k--',lw=.8)
ax[0,0].set_xscale('log'); ax[0,0].set_yscale('log'); ax[0,0].set_xlabel('FEA $u_{avg}$ (mm)')
ax[0,0].set_ylabel('Predicted $u_{avg}$ (mm)'); ax[0,0].legend(frameon=False,loc='upper left')
ax[0,0].set_title('(a) Predicted vs. FEA displacement')
# box by group
data=[np.array([r['ape'] for r in normal]),np.array([r['ape'] for r in tail])]
bp=ax[0,1].boxplot(data,tick_labels=['Normal','Tail'],patch_artist=True,widths=.5)
for p,c in zip(bp['boxes'],['#9ecae1','#fc9272']): p.set_facecolor(c)
ax[0,1].axhline(15,color='r',ls='--',lw=.8); ax[0,1].set_ylabel('Absolute percentage error (%)')
ax[0,1].set_title('(b) Error distribution')
# error vs arm_t
for g,rs,c,mk in [('Normal',normal,'#1f77b4','o'),('Tail',tail,'#d62728','s')]:
    ax[1,0].scatter([float(r['arm_t']) for r in rs],[r['ape'] for r in rs],c=c,marker=mk,s=20,alpha=.8,label=g)
ax[1,0].axhline(15,color='r',ls='--',lw=.8); ax[1,0].set_xlabel('$arm_t$ (mm)')
ax[1,0].set_ylabel('APE (%)'); ax[1,0].set_xlim(3.4,18.6); ax[1,0].set_xticks([4,6,8,10,12,14,16,18]); ax[1,0].legend(frameon=False); ax[1,0].set_title('(c) Error vs. arm thickness')
# grouped bars metrics
labels=['CV','Holdout','Tail']
med=[5.99,6.12,2.34]; p90=[14.72,16.72,6.78]; mx=[None,29.04,7.78]
x=np.arange(3); w=.26
ax[1,1].bar(x-w,med,w,label='MedAPE',color='#4c72b0')
ax[1,1].bar(x,p90,w,label='P90',color='#55a868')
ax[1,1].bar(x+w,[v if v is not None else 0 for v in mx],w,label='max',color='#c44e52')
for i,v in enumerate(mx):
    if v is not None: ax[1,1].text(i+w,v+0.4,f'{v:.1f}',ha='center',fontsize=7)
ax[1,1].set_xticks(x); ax[1,1].set_xticklabels(labels); ax[1,1].set_ylabel('Error (%)')
ax[1,1].legend(frameon=False,ncol=3,loc='upper left'); ax[1,1].set_title('(d) Surrogate error metrics')
plt.tight_layout(); plt.savefig(f'{OUT}/fig2_surrogate.png',dpi=300); plt.close(fig)

# Figure 3: optimization
fig=plt.figure(figsize=(9.4,7.4),constrained_layout=True)
ax=fig.add_subplot(2,2,1,projection='3d')
for s,r in enumerate(runs):
    rs=r['rows']; ax.scatter([x['mass_total_g'] for x in rs],[x['u_avg_mm'] for x in rs],[x['Cd'] for x in rs],s=8,alpha=.45,color=colors[s],label=f'Run {s}')
ax.set_xlabel('Mass (g)'); ax.set_ylabel('$u_{avg}$ (mm)'); ax.set_zlabel('$C_d$')
ax.set_title('(a) Pareto fronts, 5 runs'); ax.legend(frameon=False,fontsize=6,loc='upper left')
ax=fig.add_subplot(2,2,2)
for s,r in enumerate(runs):
    rs=r['rows']; ax.scatter([x['mass_total_g'] for x in rs],[x['u_avg_mm'] for x in rs],s=10,alpha=.55,color=colors[s])
    kn=r['knee']; ax.scatter(kn['mass_total_g'],kn['u_avg_mm'],s=90,c=colors[s],edgecolor='k',zorder=5,marker='*')
ax.set_xlabel('Mass (g)'); ax.set_ylabel('$u_{avg}$ (mm)'); ax.set_title('(b) Mass–displacement projection (★ knee)')
ax=fig.add_subplot(2,2,3)
hv=np.array([r['eval']['HV'] for r in runs]); igd=np.array([r['eval']['IGD'] for r in runs])
ax.bar(range(5),hv,color='#4c72b0',width=.6)
ax.set_ylabel('HV'); ax.set_xlabel('Run'); ax.set_xticks(range(5)); ax.set_ylim(0.80,1.02)
for i,(h,g) in enumerate(zip(hv,igd)):
    ax.text(i,h+0.005,f'HV {h:.3f}\nIGD {g:.3f}',ha='center',va='bottom',fontsize=7,clip_on=False)
ax.set_title('(c) Hypervolume (bars) and IGD (labels)')
ax=fig.add_subplot(2,2,4)
km=np.array([r['knee']['mass_total_g'] for r in runs]); ku=np.array([r['knee']['u_avg_mm']*1000 for r in runs])
ax.scatter(range(5),km,c='#4c72b0',s=55,label='mass')
ax.set_xticks(range(5)); ax.set_xlabel('Run'); ax.set_ylabel('Knee mass (g)',color='#4c72b0')
ax2=ax.twinx(); ax2.scatter(range(5),ku,c='#c44e52',s=55,marker='^',label='u')
ax2.set_ylabel('Knee $u_{avg}$ (×10$^{-3}$ mm)',color='#c44e52')
ax.set_title('(d) Knee variation across runs')
h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels(); ax.legend(h1+h2,l1+l2,frameon=False,loc='upper right')
plt.savefig(f'{OUT}/fig3_pareto.png',dpi=300); plt.close(fig)
print('figs',os.listdir(OUT))
