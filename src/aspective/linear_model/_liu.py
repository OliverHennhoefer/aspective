"""The Liu estimator (Liu, Communications in Statistics 1993)."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class LiuRegressor(RegressorMixin, BaseEstimator):
    """Liu's biased estimator: a shrinkage linear in its parameter.

    Ridge regression shrinks least squares by ``(Z'Z + k I)^-1 Z'y``, and
    its coefficients depend on ``k`` nonlinearly. Liu proposed

        beta_d = (Z'Z + I)^-1 (Z'y + d beta_OLS),   0 < d < 1,

    which shrinks every canonical coefficient by ``(lam_i + d) / (lam_i + 1)``,
    linear in ``d``: ``d = 1`` is least squares and smaller ``d`` shrinks
    more, most of all in poorly determined directions. Its mean squared
    error is then quadratic in ``d``, with the minimizer in closed form::

        d = sum (alpha_i^2 - sigma^2) / (lam_i + 1)^2
            / sum (sigma^2 + lam_i alpha_i^2) / (lam_i (lam_i + 1)^2)

    estimated here from the least-squares fit, as in the paper, and clipped
    to [0, 1], the range in which the estimator is defined. The
    features are centred and scaled to unit length, so ``Z'Z`` is their
    correlation matrix; components with a numerically zero eigenvalue get
    no coefficient. ``coef_`` is reported on the original scale.

    Prefer it to cross-validated ridge regression for a deterministic,
    closed-form shrinkage of strongly correlated features.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    d_ : float
        The estimated shrinkage parameter.

    References
    ----------
    K. Liu. A new class of biased estimate in linear regression.
    Communications in Statistics - Theory and Methods, 22(2):393-402, 1993.
    """

    def fit(self, X, y):
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        n, p = X.shape
        x_mean, y_mean = X.mean(axis=0), y.mean()
        scale = np.sqrt(((X - x_mean) ** 2).sum(axis=0))
        scale = np.where(scale > 0, scale, 1.0)
        Z = (X - x_mean) / scale
        yc = y - y_mean
        lam, Q = np.linalg.eigh(Z.T @ Z)
        keep = lam > max(lam.max(initial=0.0), 0.0) * 1e-10 * max(n, p)
        g = Q.T @ (Z.T @ yc)
        lam_k = lam[keep]
        alpha = g[keep] / lam_k
        r = int(keep.sum())
        rss = float(np.sum((yc - Z @ (Q[:, keep] @ alpha)) ** 2))
        sigma2 = rss / max(n - r - 1, 1)
        if r:
            num = np.sum((alpha**2 - sigma2) / (lam_k + 1) ** 2)
            den = np.sum((sigma2 + lam_k * alpha**2) / (lam_k * (lam_k + 1) ** 2))
            d = float(np.clip(num / den, 0.0, 1.0)) if den > 0 else 1.0
        else:
            d = 1.0
        coef_z = Q[:, keep] @ (alpha * (lam_k + d) / (lam_k + 1))
        self.d_ = d
        self.coef_ = coef_z / scale
        self.intercept_ = float(y_mean - x_mean @ self.coef_)
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return X @ self.coef_ + self.intercept_
