# -*- coding: utf-8 -*-
"""各向异性 Matérn 5/2 Kriging（numpy + scipy 自实现，无 sklearn/smt 依赖）。

- 输入按设计边界归一化到 [0,1]（不随样本 min/max 漂移）
- 常数趋势 + 各向异性长度尺度 + nugget
- 极大似然 + L-BFGS-B + 多起点
- 解析 LOO（一次拟合即可）
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


def matern52(r):
    s = np.sqrt(5.0) * r
    return (1.0 + s + 5.0 * r * r / 3.0) * np.exp(-s)


def _corr(A, B, theta):
    """A:(m,d), B:(n,d) 已归一化；返回 (m,n) 相关矩阵。"""
    d = A.shape[1]
    D = np.zeros((A.shape[0], B.shape[0]))
    for k in range(d):
        D += ((A[:, k][:, None] - B[:, k][None, :]) / theta[k]) ** 2
    return matern52(np.sqrt(np.maximum(D, 0.0)))


def metrics(y, yhat):
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    mask = np.abs(y) > 1e-12
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
    mape = float(np.mean(np.abs((y[mask] - yhat[mask]) / y[mask])) * 100.0) if mask.any() else float("nan")
    return {"R2": r2, "RMSE": rmse, "MAPE": mape}


class Kriging:
    def __init__(self, nugget=1e-8, n_restart=8, seed=0, log_y=False):
        self.nugget = float(nugget)
        self.n_restart = int(n_restart)
        self.seed = int(seed)
        self.log_y = bool(log_y)
        self.fitted = False

    # ---------------------------------------------------------------- fit
    def fit(self, X, y, bounds=None):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        if X.ndim != 2:
            raise ValueError("X 必须是 (n,d)")
        if len(X) != len(y):
            raise ValueError("X/y 长度不一致")
        n, d = X.shape
        if n < 3:
            raise ValueError("样本太少（至少 3 个）")
        if bounds is None:
            lo, hi = X.min(0), X.max(0)
        else:
            lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
        span = hi - lo
        span[span < 1e-12] = 1.0
        self.xlo, self.xspan = lo, span
        Xs = (X - lo) / span

        self.log_used = bool(self.log_y and np.all(y > 0))
        if self.log_used:
            z = np.log(y)
        else:
            z = y.copy()
        self.ym, self.ys = float(z.mean()), float(z.std(ddof=1))
        if self.ys < 1e-12:
            self.ys = 1.0
        z = (z - self.ym) / self.ys

        eye = np.eye(n)

        def nll(log_theta):
            theta = np.exp(log_theta)
            K = _corr(Xs, Xs, theta) + self.nugget * eye
            try:
                cf = cho_factor(K, lower=True)
            except Exception:
                return 1e10
            L = cf[0]
            one = np.ones(n)
            Ki1 = cho_solve(cf, one)
            Kiz = cho_solve(cf, z)
            mu = float((one @ Kiz) / (one @ Ki1))
            r = z - mu
            s2 = max(float(r @ cho_solve(cf, r)) / n, 1e-14)
            logdet = 2.0 * float(np.sum(np.log(np.abs(np.diag(L)))))
            return 0.5 * (n * np.log(s2) + logdet)

        rng = np.random.default_rng(self.seed)
        bounds_opt = [(-3.0, 3.0)] * d
        best = None
        for i in range(max(1, self.n_restart)):
            x0 = np.zeros(d) if i == 0 else rng.uniform(-1.5, 1.5, d)
            res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds_opt)
            if best is None or res.fun < best.fun:
                best = res

        self.theta = np.exp(best.x)
        K = _corr(Xs, Xs, self.theta) + self.nugget * eye
        self.cf = cho_factor(K, lower=True)
        one = np.ones(n)
        Ki1 = cho_solve(self.cf, one)
        Kiz = cho_solve(self.cf, z)
        self.mu = float((one @ Kiz) / (one @ Ki1))
        r = z - self.mu
        self.s2 = max(float(r @ cho_solve(self.cf, r)) / n, 1e-14)
        self.Xs = Xs
        self.z = z
        self.n = n
        self.d = d
        self.fitted = True
        return self

    # ------------------------------------------------------------ predict
    def _inverse_y(self, z):
        y = z * self.ys + self.ym
        return np.exp(y) if getattr(self, "log_used", False) else y

    def predict(self, X, return_std=False):
        if not self.fitted:
            raise RuntimeError("模型未训练")
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X[None, :]
        Xs = (X - self.xlo) / self.xspan
        ks = _corr(Xs, self.Xs, self.theta)
        Kinv = cho_solve(self.cf, np.eye(self.n))
        mean_z = self.mu + ks @ (Kinv @ (self.z - self.mu))
        mean = self._inverse_y(mean_z)
        if not return_std:
            return mean
        var_z = self.s2 * np.maximum(1.0 - np.sum((ks @ Kinv) * ks, axis=1), 0.0)
        return mean, np.sqrt(var_z) * self.ys

    # --------------------------------------------------------------- loo
    def loo_predict(self):
        Kinv = cho_solve(self.cf, np.eye(self.n))
        alpha = Kinv @ (self.z - self.mu)
        e = alpha / np.diag(Kinv)
        zloo = self.z - e
        return self._inverse_y(zloo)

    def save(self, path):
        np.savez(path,
                 features=np.array(getattr(self, "features", []), dtype=object),
                 xlo=self.xlo, xspan=self.xspan, theta=self.theta,
                 mu=np.array([self.mu]), s2=np.array([self.s2]),
                 nugget=np.array([self.nugget]),
                 log_y=np.array([int(self.log_y)]),
                 log_used=np.array([int(getattr(self, "log_used", False))]),
                 ym=np.array([self.ym]), ys=np.array([self.ys]),
                 Xs=self.Xs, z=self.z)

    @classmethod
    def load(cls, path, features=None):
        d = np.load(path, allow_pickle=True)
        obj = cls(nugget=float(d["nugget"][0]), log_y=bool(int(d["log_y"][0])))
        obj.log_used = bool(int(d["log_used"][0])) if "log_used" in d else False
        obj.xlo, obj.xspan = d["xlo"], d["xspan"]
        obj.theta = d["theta"]
        obj.mu = float(d["mu"][0])
        obj.s2 = float(d["s2"][0])
        obj.ym = float(d["ym"][0])
        obj.ys = float(d["ys"][0])
        obj.Xs, obj.z = d["Xs"], d["z"]
        obj.n, obj.d = obj.Xs.shape
        obj.cf = cho_factor(_corr(obj.Xs, obj.Xs, obj.theta) + obj.nugget * np.eye(obj.n), lower=True)
        obj.fitted = True
        if features is not None:
            obj.features = list(features)
        elif "features" in d:
            obj.features = list(d["features"])
        return obj
