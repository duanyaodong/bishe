# -*- coding: utf-8 -*-
"""同一固定测试集上比较 GP / SVR / KernelRidge / MLP / RF / sklearn GP-Matern."""
import csv, json, os, sys
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "surrogate"))
from train_surrogate import load_rows, FEATURES
from kriging import Kriging
from features import vector

D = "out/chat/full_workflow/registry_supp"
rows, _ = load_rows(f"{D}/manifest.json", f"{D}/fea_results.csv",
                    f"{D}/cd_empirical.csv", ["L", "D"], empirical=False)
data = [r for r in rows if r.get("u_avg_mm") is not None]
y = np.array([r["u_avg_mm"] for r in data])
arm = np.array([r["arm_t"] for r in data])
X = np.array([vector(r, FEATURES["u_avg_mm"]) for r in data])
BANDS = [(3, 4), (4, 4.5), (4.5, 6), (6, 10), (10, 18), (18, 99)]
rng = np.random.default_rng(0); test=[]
for lo,hi in BANDS:
    idx=np.where((arm>=lo)&(arm<hi))[0]; rng.shuffle(idx)
    if len(idx): test.extend(idx[:max(1,int(round(0.2*len(idx))))])
test=np.array(sorted(set(test))); tr=np.setdiff1d(np.arange(len(y)),test)
Xs=StandardScaler().fit(X[tr]); Xtr=Xs.transform(X[tr]); Xte=Xs.transform(X[test])
ylog=np.log(y)
models={
 "GP-ours": None,
 "SVR": SVR(C=10.0, epsilon=0.02, gamma="scale"),
 "KernelRidge": KernelRidge(kernel="rbf", alpha=0.01, gamma=0.1),
 "MLP": MLPRegressor(hidden_layer_sizes=(64,32), max_iter=3000,
                     early_stopping=True, random_state=0),
 "RandomForest": RandomForestRegressor(n_estimators=600, min_samples_leaf=2,
                                       random_state=0, n_jobs=-1),
 "GP-sklearn-Matern32": GaussianProcessRegressor(
     ConstantKernel(1.0)*Matern(length_scale=np.ones(X.shape[1]), nu=1.5)
     + WhiteKernel(1e-3), normalize_y=True, random_state=0),
}
out=[]
for name,m in models.items():
    if name=="GP-ours":
        z=Kriging(nugget=0.01,n_restart=6,seed=0,log_y=True,trend="linear"); z.fit(X[tr],y[tr]); p=z.predict(X[test])
    else:
        m.fit(Xtr,ylog[tr]); p=np.exp(m.predict(Xte))
    ape=np.abs((p-y[test])/y[test])*100
    rec={"model":name,"MedAPE":round(float(np.median(ape)),2),"MAPE":round(float(ape.mean()),2),
         "P90":round(float(np.percentile(ape,90)),2),"max":round(float(ape.max()),2),
         "n_gt15":int((ape>15).sum())}
    out.append(rec); print(rec,flush=True)
json.dump({"n_train":len(tr),"n_test":len(test),"results":out},
          open("out/model_compare_sklearn.json","w",encoding="utf-8"),ensure_ascii=False,indent=2)
