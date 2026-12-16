"""Ridge regression with closed-form penalties: Lawless & Wang (1976) and Kibria (2003)."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class _ClosedFormRidge(RegressorMixin, BaseEstimator):
    """Ridge regression on unit-length scaled features with a penalty from least squares.

    The features are centred and scaled to unit length, so ``Z'Z`` is the
    correlation matrix, as in the papers. Least squares is solved in the
    canonical form ``Z'Z = Q diag(lam) Q'``, ``alpha = Q' beta``; components
    with a numerically zero eigenvalue get no coefficient (the minimum-norm
    solution), and the residual variance uses ``max(n - r - 1, 1)`` degrees
    of freedom with ``r`` the rank.
    """

    def _penalty(self, lam, alpha, sigma2):
        raise NotImplementedError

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
        alpha = np.zeros(p)
        alpha[keep] = g[keep] / lam[keep]
        r = int(keep.sum())
        rss = float(np.sum((yc - Z @ (Q @ alpha)) ** 2))
        sigma2 = rss / max(n - r - 1, 1)
        k = float(self._penalty(lam[keep], alpha[keep], sigma2)) if r else np.inf
        if np.isinf(k):
            coef_z = np.zeros(p)
        else:
            shrunk = np.zeros(p)
            shrunk[keep] = g[keep] / (lam[keep] + k)
            coef_z = Q @ shrunk
        self.alpha_ = k
        self.coef_ = coef_z / scale
        self.intercept_ = float(y_mean - x_mean @ self.coef_)
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return X @ self.coef_ + self.intercept_


class LawlessWangRidgeRegressor(_ClosedFormRidge):
    """Ridge regression with the Lawless-Wang penalty.

    Hoerl, Kennard and Baldwin estimate the ridge penalty from least squares
    as ``p * sigma^2 / ||beta||^2``. Lawless and Wang weight each canonical
    coefficient by its eigenvalue instead::

        k = p * sigma^2 / (beta' Z'Z beta) = p * sigma^2 / sum_i lam_i alpha_i^2

    which is the squared length of the fitted values rather than of the
    coefficients, so poorly determined directions (small ``lam_i``, large
    noisy ``alpha_i``) no longer drive the penalty towards zero. The
    features are scaled to unit length, so ``Z'Z`` is their correlation
    matrix, as in the paper; ``coef_`` is reported on the original scale.

    Prefer it to cross-validated ridge regression when you want a
    deterministic penalty without a grid and the features are strongly
    correlated.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    alpha_ : float
        The penalty ``k`` on the unit-length scaled features.

    References
    ----------
    J. F. Lawless and P. Wang. A simulation study of ridge and other
    regression estimators. Communications in Statistics - Theory and
    Methods, 5(4):307-323, 1976.
    """

    def _penalty(self, lam, alpha, sigma2):
        fit2 = float(lam @ alpha**2)
        return len(lam) * sigma2 / fit2 if fit2 > 0 else np.inf


class KibriaRidgeRegressor(_ClosedFormRidge):
    """Ridge regression with Kibria's geometric-mean penalty.

    In the canonical form the mean squared error of ridge regression is
    minimized by a separate penalty ``sigma^2 / alpha_i^2`` for each
    component. Hoerl, Kennard and Baldwin combine them by the harmonic
    mean; Kibria proposed the geometric mean::

        k = sigma^2 / (prod_i alpha_i^2) ** (1 / p)

    which did well in his simulations against the harmonic-mean and other
    closed-form rules, most of all with many predictors and large error
    variance. The features are
    scaled to unit length, so ``Z'Z`` is their correlation matrix;
    ``coef_`` is reported on the original scale.

    Prefer it to cross-validated ridge regression when you want a
    deterministic penalty without a grid, especially with few samples.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    alpha_ : float
        The penalty ``k`` on the unit-length scaled features.

    References
    ----------
    B. M. G. Kibria. Performance of some new ridge regression estimators.
    Communications in Statistics - Simulation and Computation,
    32(2):419-435, 2003.
    """

    def _penalty(self, lam, alpha, sigma2):
        if np.any(alpha == 0):
            return np.inf
        return sigma2 / np.exp(np.mean(np.log(alpha**2)))
