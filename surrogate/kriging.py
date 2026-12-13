# -*- coding: utf-8 -*-
"""各向异性 Matérn 5/2 Kriging（numpy + scipy 自实现）。

- 趋势项：常数（ordinary）或线性（universal），trend="constant"|"linear"
- 输入按设计边界归一化到 [0,1]
- 各向异性长度尺度 + nugget；极大似然 + L-BFGS-B + 多起点
- 解析 LOO；npz 保存/加载
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


def matern52(r):
    s = np.sqrt(5.0) * r
    return (1.0 + s + 5.0 * r * r / 3.0) * np.exp(-s)


def _corr(A, B, theta):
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
    if mask.any():
        ape = np.abs((y[mask] - yhat[mask]) / y[mask]) * 100.0
        mape = float(np.mean(ape))
        medape = float(np.median(ape))
        p90ape = float(np.percentile(ape, 90))
    else:
        mape = medape = p90ape = float("nan")
    mae = float(np.mean(np.abs(y - yhat)))
    return {"R2": r2, "RMSE": rmse, "MAE": mae, "MAPE": mape,
            "MedAPE": medape, "P90APE": p90ape}


class Kriging:
    def __init__(self, nugget=1e-8, n_restart=8, seed=0, log_y=False,
                 trend="constant"):
        if trend not in ("constant", "linear", "quadratic"):
            raise ValueError("trend 只能是 constant / linear / quadratic")
        self.nugget = float(nugget)
        self.n_restart = int(n_restart)
        self.seed = int(seed)
        self.log_y = bool(log_y)
        self.trend = trend
        self.fitted = False

    def _trend_matrix(self, Xs):
        n, d = Xs.shape
        if self.trend == "constant":
            return np.ones((n, 1))
        cols = [np.ones(n)] + [Xs[:, i] for i in range(d)]
        if self.trend == "quadratic":
            for i in range(d):
                for j in range(i, d):
                    cols.append(Xs[:, i] * Xs[:, j])
        return np.column_stack(cols)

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
        lo, hi = (X.min(0), X.max(0)) if bounds is None else (
            np.asarray(bounds[0], float), np.asarray(bounds[1], float))
        span = hi - lo
        span[span < 1e-12] = 1.0
        self.xlo, self.xspan = lo, span
        Xs = (X - lo) / span

        self.y_std = float(np.std(y, ddof=1)) if len(y) > 1 else 1.0
        if self.y_std < 1e-12:
            self.y_std = 1.0
        self.log_used = bool(self.log_y and np.all(y > 0))
        z = np.log(y) if self.log_used else y.copy()
        self.ym, self.ys = float(z.mean()), float(z.std(ddof=1))
        if self.ys < 1e-12:
            self.ys = 1.0
        z = (z - self.ym) / self.ys
        F = self._trend_matrix(Xs)
        eye = np.eye(n)

        def profile(log_theta):
            theta = np.exp(log_theta)
            K = _corr(Xs, Xs, theta) + self.nugget * eye
            try:
                cf = cho_factor(K, lower=True)
            except Exception:
                return None
            KinvF = cho_solve(cf, F)
            A = F.T @ KinvF
            b = F.T @ cho_solve(cf, z)
            beta = np.linalg.lstsq(A, b, rcond=None)[0]
            r = z - F @ beta
            s2 = max(float(r @ cho_solve(cf, r)) / n, 1e-14)
            L = cf[0]
            logdet = 2.0 * float(np.sum(np.log(np.abs(np.diag(L)))))
            return 0.5 * (n * np.log(s2) + logdet), beta, s2

        def nll(log_theta):
            out = profile(log_theta)
            return 1e10 if out is None else out[0]

        rng = np.random.default_rng(self.seed)
        best = None
        for i in range(max(1, self.n_restart)):
            x0 = np.zeros(d) if i == 0 else rng.uniform(-1.5, 1.5, d)
            res = minimize(nll, x0, method="L-BFGS-B",
                           bounds=[(-3.0, 3.0)] * d)
            if best is None or res.fun < best.fun:
                best = res

        self.theta = np.exp(best.x)
        K = _corr(Xs, Xs, self.theta) + self.nugget * eye
        self.cf = cho_factor(K, lower=True)
        KinvF = cho_solve(self.cf, F)
        A = F.T @ KinvF
        b = F.T @ cho_solve(self.cf, z)
        self.beta = np.linalg.lstsq(A, b, rcond=None)[0]
        r = z - F @ self.beta
        self.s2 = max(float(r @ cho_solve(self.cf, r)) / n, 1e-14)
        self.F = F
        self.Xs = Xs
        self.z = z
        self.n, self.d = n, d
        self.Kinv = cho_solve(self.cf, np.eye(n))
        self.fitted = True
        return self

    def _inverse_y(self, z):
        return np.exp(z) if getattr(self, "log_used", False) else z * 1.0

    def predict(self, X, return_std=False):
        if not self.fitted:
            raise RuntimeError("模型未训练")
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X[None, :]
        Xs = (X - self.xlo) / self.xspan
        ks = _corr(Xs, self.Xs, self.theta)
        f = self._trend_matrix(Xs)
        mean_z = f @ self.beta + ks @ (self.Kinv @ (self.z - self.F @ self.beta))
        mean = self._inverse_y(mean_z) * self.ys + (0 if getattr(self, "log_used", False) else self.ym)
        # 注意：_inverse_y 只做反变换的指数/log 部分；下面统一处理
        if getattr(self, "log_used", False):
            mean = np.exp(mean_z * self.ys + self.ym)
        else:
            mean = mean_z * self.ys + self.ym
        if not return_std:
            return mean
        var_z = self.s2 * np.maximum(1.0 - np.sum((ks @ self.Kinv) * ks, axis=1), 0.0)
        std = np.sqrt(var_z) * self.ys
        if getattr(self, "log_used", False):
            std = std * mean   # delta 法：log 标准差 -> 原量纲标准差
        return mean, std

    def loo_predict(self):
        alpha = self.Kinv @ (self.z - self.F @ self.beta)
        e = alpha / np.diag(self.Kinv)
        zloo = self.z - e
        if getattr(self, "log_used", False):
            return np.exp(zloo * self.ys + self.ym)
        return zloo * self.ys + self.ym

    def save(self, path):
        np.savez(path,
                 features=np.array(getattr(self, "features", []), dtype=object),
                 xlo=self.xlo, xspan=self.xspan, theta=self.theta,
                 beta=self.beta, s2=np.array([self.s2]), nugget=np.array([self.nugget]),
                 trend=np.array([self.trend]),
                 log_y=np.array([int(self.log_y)]),
                 log_used=np.array([int(getattr(self, "log_used", False))]),
                 ym=np.array([self.ym]), ys=np.array([self.ys]),
                 y_std=np.array([getattr(self, "y_std", 1.0)]),
                 Xs=self.Xs, z=self.z)

    @classmethod
    def load(cls, path, features=None):
        d = np.load(path, allow_pickle=True)
        obj = cls(nugget=float(d["nugget"][0]), log_y=bool(int(d["log_y"][0])),
                  trend=str(d["trend"][0]) if "trend" in d else "constant")
        obj.log_used = bool(int(d["log_used"][0])) if "log_used" in d else False
        obj.xlo, obj.xspan = d["xlo"], d["xspan"]
        obj.theta = d["theta"]
        obj.beta = d["beta"]
        obj.s2 = float(d["s2"][0])
        obj.y_std = float(d["y_std"][0]) if "y_std" in d else 1.0
        obj.ym = float(d["ym"][0])
        obj.ys = float(d["ys"][0])
        obj.Xs, obj.z = d["Xs"], d["z"]
        obj.n, obj.d = obj.Xs.shape
        obj.F = obj._trend_matrix(obj.Xs)
        obj.cf = cho_factor(_corr(obj.Xs, obj.Xs, obj.theta) + obj.nugget * np.eye(obj.n), lower=True)
        obj.Kinv = cho_solve(obj.cf, np.eye(obj.n))
        obj.fitted = True
        if features is not None:
            obj.features = list(features)
        elif "features" in d:
            obj.features = list(d["features"])
        return obj
