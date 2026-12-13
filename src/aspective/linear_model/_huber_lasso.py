"""Huber regression with an adaptive lasso penalty (Lambert-Lacroix & Zwald, EJS 2011)."""

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.model_selection import check_cv
from sklearn.utils._param_validation import Interval
from sklearn.utils.validation import check_is_fitted, validate_data


def _huber(u, M):
    a = np.abs(u)
    return np.where(a <= M, u**2, 2 * M * a - M**2)


def _scale(r, M, s):
    """Concomitant scale: the s solving n = sum_i min((r_i / s)^2, M^2)."""
    n = len(r)
    a = np.abs(r)
    if not np.any(a > 0):
        return max(s, 1e-12)
    lo, hi = 1e-12, max(a.max() / M, 1e-12) * 2 + 1e-12
    lo = min(lo, hi / 2)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if np.minimum((a / mid) ** 2, M**2).sum() > n:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _fit(X, y, scale_cols, lam, M, max_iter, tol, init=None):
    """Minimize n s + sum s H_M(r/s) + lam ||b / scale_cols||_1 by majorization.

    Each step is a weighted lasso with Huber's weights min(1, M s / |r|)
    followed by the closed-form update of the concomitant scale. ``init``,
    a previous ``(b, c, s)`` in the scaled coordinates, warm-starts the
    iterations along a path of penalties.
    """
    Xs = X * scale_cols
    if init is not None:
        b, c, s = init
    else:
        model = LinearRegression().fit(Xs, y) if lam == 0 else None
        b = model.coef_ if model is not None else np.zeros(X.shape[1])
        c = model.intercept_ if model is not None else float(np.median(y))
        s = max(float(np.median(np.abs(y - c - Xs @ b))) / 0.6745, 1e-12)
    lasso = Lasso(warm_start=True)
    lasso.coef_ = np.array(b, dtype=np.float64)
    it = 0
    for it in range(1, max_iter + 1):
        r = y - c - Xs @ b
        w = np.minimum(1.0, M * s / np.maximum(np.abs(r), 1e-300))
        W = w.sum()
        if lam == 0:
            fit = LinearRegression().fit(Xs, y, sample_weight=w)
        else:
            # sum w r^2 / s + lam ||b||_1  =  (2W/s) [ 1/(2W) sum w r^2 + (lam s / 2W) ||b||_1 ].
            fit = lasso.set_params(alpha=lam * s / (2 * W)).fit(Xs, y, sample_weight=w)
        new_b, new_c = fit.coef_.copy(), float(fit.intercept_)
        new_s = _scale(y - new_c - Xs @ new_b, M, s)
        done = (
            np.max(np.abs(new_b - b), initial=0.0) <= tol * max(1.0, np.max(np.abs(b), initial=0.0))
            and abs(new_s - s) <= tol * s
        )
        b, c, s = new_b, new_c, new_s
        if done:
            break
    return b * scale_cols, c, s, max(it, 1)


class HuberAdaptiveLassoCV(RegressorMixin, BaseEstimator):
    """Huber regression with an adaptive lasso penalty, chosen by cross-validation.

    The lasso uses squared loss, so a few outlying responses can pull the
    fit and the selection. Lambert-Lacroix and Zwald combine Huber's
    criterion with a concomitant scale, which is jointly convex in the
    coefficients and the scale, with the adaptive lasso penalty::

        n s + sum_i s H_M((y_i - a - x_i b) / s) + lam sum_j |b_j| / |b0_j|

    where ``H_M`` is quadratic up to ``M = 1.345`` and linear beyond, and
    ``b0`` the unpenalized Huber estimate. It is robust to heavy-tailed
    noise and outliers in the response, and selects variables with the
    adaptive lasso's oracle property. Here ``lam`` is chosen by K-fold
    cross-validation of Huber's loss, and the problem is solved by
    iteratively reweighted lasso fits. Features should be standardized.

    Prefer it to the lasso when the noise is heavy-tailed or the response
    has outliers.

    Parameters
    ----------
    M : float, default=1.345
        Huber's threshold, in units of the scale.
    n_lambdas : int, default=30
    cv : int or cross-validation generator, default=5
    max_iter : int, default=50
    tol : float, default=1e-4

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    scale_ : float
    lambda_ : float
    n_iter_ : int
        Reweighting iterations of the final fit.

    References
    ----------
    S. Lambert-Lacroix and L. Zwald. Robust regression through the Huber's
    criterion and adaptive lasso penalty. Electronic Journal of
    Statistics, 5:1015-1053, 2011.
    """

    _parameter_constraints = {
        "M": [Interval(Real, 0, None, closed="neither")],
        "n_lambdas": [Interval(Integral, 2, None, closed="left")],
        "cv": ["cv_object"],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="left")],
    }

    def __init__(self, M=1.345, n_lambdas=30, cv=5, max_iter=50, tol=1e-4):
        self.M = M
        self.n_lambdas = n_lambdas
        self.cv = cv
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        n, p = X.shape
        ones = np.ones(p)
        b0, c0, s0, _ = _fit(X, y, ones, 0.0, self.M, self.max_iter, self.tol)
        weights = np.abs(b0)  # column scale = 1 / adaptive weight
        keep = weights > 1e-12
        coef = np.zeros(p)
        if not keep.any():
            self.coef_, self.intercept_, self.scale_, self.lambda_ = coef, c0, s0, np.inf
            self.n_iter_ = 1
            return self
        Xk, wk = X[:, keep], weights[keep]
        r0 = y - np.median(y)
        u = np.clip(r0 / s0, -self.M, self.M)
        lam_max = float(np.max(np.abs(2 * (Xk * wk).T @ (u - u.mean())))) + 1e-12
        lambdas = lam_max * np.logspace(0, -3, self.n_lambdas)
        folds = list(check_cv(self.cv).split(X, y))
        loss = np.zeros(len(lambdas))
        for train, test in folds:
            state = None  # warm start from the previous, larger penalty
            for li, lam in enumerate(lambdas):
                b, c, s, _ = _fit(
                    Xk[train], y[train], wk, lam, self.M, self.max_iter, self.tol, state
                )
                state = (b / wk, c, s)
                loss[li] += _huber((y[test] - c - Xk[test] @ b) / s0, self.M).sum()
        li = int(np.argmin(loss))
        b, c, s, self.n_iter_ = _fit(Xk, y, wk, lambdas[li], self.M, self.max_iter, self.tol)
        coef[keep] = b
        self.coef_, self.intercept_, self.scale_, self.lambda_ = (
            coef,
            float(c),
            float(s),
            float(lambdas[li]),
        )
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return X @ self.coef_ + self.intercept_
