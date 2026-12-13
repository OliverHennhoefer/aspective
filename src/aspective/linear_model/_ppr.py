"""Projection pursuit regression (Friedman & Stuetzle, JASA 1981)."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import SplineTransformer
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.validation import check_is_fitted, validate_data

_LAMBDAS = np.geomspace(1e-4, 1e4, 17)


class _Smoother:
    """Cubic P-spline smoother of r on z with its penalty chosen by GCV."""

    def __init__(self, z, r, n_knots):
        n_unique = len(np.unique(z))
        self.spline = SplineTransformer(
            n_knots=int(min(n_knots, max(n_unique, 2))),
            degree=3,
            knots="uniform",
            extrapolation="linear",
        ).fit(z[:, None])
        B = self.spline.transform(z[:, None])
        k = B.shape[1]
        D = np.diff(np.eye(k), n=2, axis=0)
        P = D.T @ D
        G = B.T @ B
        G = G + 1e-8 * max(np.trace(G) / k, 1e-12) * np.eye(k)
        scale = np.trace(G) / max(np.trace(P), 1e-300)
        L = np.linalg.cholesky(G)
        Linv = np.linalg.inv(L)
        lam, U = np.linalg.eigh(Linv @ P @ Linv.T * scale)
        lam = np.clip(lam, 0, None)
        W = Linv.T @ U
        zc = W.T @ (B.T @ r)
        BW = B @ W
        col_norm = np.einsum("ij,ij->j", BW, BW)
        n = len(r)
        best = (np.inf, None)
        for a in _LAMBDAS:
            shrink = 1.0 / (1.0 + a * lam)
            fitted = BW @ (shrink * zc)
            edf = shrink @ col_norm
            gcv = n * float(np.sum((r - fitted) ** 2)) / max(n - edf, 1e-12) ** 2
            if gcv < best[0]:
                best = (gcv, shrink)
        self.coef = W @ (best[1] * zc)
        span = np.ptp(z)
        self.h = 1e-4 * (span if span > 0 else 1.0)

    def __call__(self, z):
        return self.spline.transform(z[:, None]) @ self.coef

    def derivative(self, z):
        return (self(z + self.h) - self(z - self.h)) / (2 * self.h)


class ProjectionPursuitRegressor(RegressorMixin, BaseEstimator):
    """Projection pursuit regression: a sum of smooth ridge functions.

    The model is ``f(x) = mean(y) + sum_m g_m(a_m . x)``: each term is a
    smooth function of a projection of the features. Projections let it
    capture interactions an additive model misses (``x1 x2`` is a sum of
    two ridge functions), while each term stays one-dimensional. Terms are
    added one at a time to the residuals: the direction ``a_m`` is found by
    Gauss-Newton steps on the residual sum of squares, alternating with a
    smoother fit of ``g_m``, and after each new term all terms are refitted
    by backfitting, as in Friedman and Stuetzle. Here the smoother is a
    cubic P-spline with its penalty chosen by GCV, and features are
    standardized internally.

    Prefer it to an additive model when features interact, and to a
    neural network when you want few, inspectable terms.

    Parameters
    ----------
    n_terms : int, default=2
    n_knots : int, default=20
        Knots of each smoother.
    max_iter : int, default=10
        Gauss-Newton steps per direction search.
    n_backfit : int, default=3
        Backfitting passes after each new term.
    random_state : int, RandomState instance or None, default=None
        Used only to restart a direction search that degenerates.

    Attributes
    ----------
    directions_ : ndarray of shape (n_terms, n_features)
        Directions on the standardized features.
    n_iter_ : int
        Gauss-Newton steps taken in all direction searches, plus one.

    References
    ----------
    J. H. Friedman and W. Stuetzle. Projection Pursuit Regression. Journal
    of the American Statistical Association, 76(376):817-823, 1981.
    """

    _parameter_constraints = {
        "n_terms": [Interval(Integral, 1, None, closed="left")],
        "n_knots": [Interval(Integral, 4, None, closed="left")],
        "max_iter": [Interval(Integral, 0, None, closed="left")],
        "n_backfit": [Interval(Integral, 0, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(self, n_terms=2, n_knots=20, max_iter=10, n_backfit=3, random_state=None):
        self.n_terms = n_terms
        self.n_knots = n_knots
        self.max_iter = max_iter
        self.n_backfit = n_backfit
        self.random_state = random_state

    def _fit_term(self, Z, r, a, rng):
        if a is None:
            a, *_ = np.linalg.lstsq(Z, r, rcond=None)
            if not np.any(a):
                a = rng.normal(size=Z.shape[1])
        a = a / np.linalg.norm(a)
        g = _Smoother(Z @ a, r, self.n_knots)
        rss = float(np.sum((r - g(Z @ a)) ** 2))
        for _ in range(self.max_iter):
            self.n_iter_ += 1
            z = Z @ a
            d = g.derivative(z)
            d = np.where(np.abs(d) < 1e-8, 1e-8, d)
            target = z + (r - g(z)) / d
            sw = np.abs(d)
            step, *_ = np.linalg.lstsq(Z * sw[:, None], target * sw, rcond=None)
            if not np.all(np.isfinite(step)) or not np.any(step):
                break
            improved = False
            for t in (1.0, 0.5, 0.25, 0.125):
                cand = (1 - t) * a + t * step / np.linalg.norm(step)
                if not np.any(cand):
                    continue
                cand /= np.linalg.norm(cand)
                g_new = _Smoother(Z @ cand, r, self.n_knots)
                new_rss = float(np.sum((r - g_new(Z @ cand)) ** 2))
                if new_rss < rss * (1 - 1e-6):
                    a, g, rss, improved = cand, g_new, new_rss, True
                    break
            if not improved:
                break
        return a, g

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        rng = check_random_state(self.random_state)
        self._mean = X.mean(axis=0)
        sd = X.std(axis=0)
        self._scale = np.where(sd > 1e-12, sd, 1.0)
        Z = (X - self._mean) / self._scale
        self._y_mean = float(y.mean())
        r = y - self._y_mean
        dirs, funcs, fits = [], [], []
        self.n_iter_ = 1
        if not np.any(Z):
            self.directions_, self._funcs = np.zeros((0, X.shape[1])), []
            return self
        for _ in range(self.n_terms):
            a, g = self._fit_term(Z, r, None, rng)
            dirs.append(a)
            funcs.append(g)
            fits.append(g(Z @ a))
            r = r - fits[-1]
            for _ in range(self.n_backfit):
                for m in range(len(dirs)):
                    partial = r + fits[m]
                    dirs[m], funcs[m] = self._fit_term(Z, partial, dirs[m], rng)
                    fits[m] = funcs[m](Z @ dirs[m])
                    r = partial - fits[m]
        self.directions_ = np.array(dirs)
        self._funcs = funcs
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        Z = (X - self._mean) / self._scale
        out = np.full(len(X), self._y_mean)
        for a, g in zip(self.directions_, self._funcs, strict=True):
            out += g(Z @ a)
        return out
