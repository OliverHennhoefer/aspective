"""Closed-form relatives of ridge regression: the jackknifed ridge (Singh, Chaubey &
Dwivedi 1986), the iterative Hoerl-Kennard ridge (1976) and the almost unbiased Liu
estimator (Akdeniz & Kaçıranlar 1995)."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class _CanonicalShrinkage(RegressorMixin, BaseEstimator):
    """Shrinks the canonical least-squares coefficients by a per-component factor.

    The features are centred and scaled to unit length, so ``Z'Z`` is their
    correlation matrix; ``Z'Z = Q diag(lam) Q'`` and ``alpha = Q' beta_OLS``.
    Components with a numerically zero eigenvalue get no coefficient, and the
    residual variance uses ``max(n - r - 1, 1)`` degrees of freedom, ``r`` the
    rank. Subclasses return the shrinkage factors in ``_factors``.
    """

    def _factors(self, lam, alpha, sigma2):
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
        lam_k, Q_k = lam[keep], Q[:, keep]
        alpha = (Q_k.T @ (Z.T @ yc)) / lam_k
        r = int(keep.sum())
        rss = float(np.sum((yc - Z @ (Q_k @ alpha)) ** 2))
        sigma2 = rss / max(n - r - 1, 1)
        factors = self._factors(lam_k, alpha, sigma2) if r else np.ones(0)
        self.coef_ = (Q_k @ (alpha * factors)) / scale
        self.intercept_ = float(y_mean - x_mean @ self.coef_)
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return X @ self.coef_ + self.intercept_


def _hkb(lam, alpha, sigma2):
    norm2 = float(alpha @ alpha)
    return len(lam) * sigma2 / norm2 if norm2 > 0 else np.inf


class JackknifedRidgeRegressor(_CanonicalShrinkage):
    """The jackknifed ridge estimator, a ridge with most of its bias removed.

    Ridge regression lowers variance at the cost of bias. Singh, Chaubey and
    Dwivedi applied the jackknife to the ridge estimator, which removes the
    first-order bias and gives, in canonical form,

        alpha_JR = (1 - k^2 / (lam_i + k)^2) alpha_OLS,

    a milder shrinkage than ridge's ``lam_i / (lam_i + k)``: well-determined
    components are nearly untouched and only the weakest are shrunk much.
    The penalty ``k`` is the Hoerl-Kennard-Baldwin value
    ``p sigma^2 / ||alpha_OLS||^2``, as in the paper's simulations.

    Prefer it to ridge regression when bias matters more than variance,
    with moderately collinear features.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    alpha_ : float
        The penalty ``k`` on the unit-length scaled features.

    References
    ----------
    B. Singh, Y. P. Chaubey and T. D. Dwivedi. An almost unbiased ridge
    estimator. Sankhyā: The Indian Journal of Statistics, Series B,
    48(3):342-346, 1986.
    """

    def _factors(self, lam, alpha, sigma2):
        k = _hkb(lam, alpha, sigma2)
        self.alpha_ = float(k)
        if np.isinf(k):
            return np.zeros_like(lam)
        return 1.0 - k**2 / (lam + k) ** 2


class IterativeHKBRidgeRegressor(_CanonicalShrinkage):
    """Ridge regression with the Hoerl-Kennard penalty iterated to a fixed point.

    Hoerl, Kennard and Baldwin estimate the ridge penalty from least squares
    as ``k = p sigma^2 / ||beta_OLS||^2``. Least-squares coefficients are
    too long under collinearity, which makes this ``k`` too small. Hoerl and
    Kennard proposed iterating: compute the ridge coefficients with the
    current ``k``, put them into the same formula for a new ``k``, and repeat
    until ``k`` converges. ``sigma^2`` stays the least-squares residual
    variance. Iteration stops at a relative change below ``1e-6`` or after
    100 steps.

    Prefer it to cross-validated ridge regression for a deterministic
    penalty under strong collinearity.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    alpha_ : float
        The final penalty ``k`` on the unit-length scaled features.
    n_iter_ : int

    References
    ----------
    A. E. Hoerl and R. W. Kennard. Ridge regression: iterative estimation of
    the biasing parameter. Communications in Statistics - Theory and
    Methods, 5(1):77-88, 1976.
    """

    def _factors(self, lam, alpha, sigma2):
        k = _hkb(lam, alpha, sigma2)
        self.n_iter_ = 0
        while np.isfinite(k) and self.n_iter_ < 100:
            beta = alpha * lam / (lam + k)
            k_new = _hkb(lam, beta, sigma2)
            self.n_iter_ += 1
            done = abs(k_new - k) <= 1e-6 * max(k, 1e-300)
            k = k_new
            if done:
                break
        self.alpha_ = float(k)
        return np.zeros_like(lam) if np.isinf(k) else lam / (lam + k)


class AlmostUnbiasedLiuRegressor(_CanonicalShrinkage):
    """The almost unbiased Liu estimator.

    Liu's estimator shrinks each canonical coefficient by
    ``(lam_i + d) / (lam_i + 1)``. Akdeniz and Kaçıranlar removed most of its
    bias, as the jackknife does for ridge, giving

        alpha_AUL = (1 - (1 - d)^2 / (lam_i + 1)^2) alpha_OLS,

    and chose ``d`` to minimize its mean squared error::

        d = 1 - sqrt( sum sigma^2 / (lam_i (lam_i + 1)^2)
                      / sum (sigma^2 + lam_i alpha_i^2) / (lam_i (lam_i + 1)^4) )

    estimated from the least-squares fit and clipped to [0, 1], the range in
    which the estimator is defined, as for :class:`LiuRegressor`.

    Prefer it to cross-validated ridge regression for a closed-form, nearly
    unbiased shrinkage of collinear features.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    d_ : float

    References
    ----------
    F. Akdeniz and S. Kaçıranlar. On the almost unbiased generalized Liu
    estimator and unbiased estimation of the bias and MSE. Communications in
    Statistics - Theory and Methods, 24(7):1789-1797, 1995.
    """

    def _factors(self, lam, alpha, sigma2):
        num = np.sum(sigma2 / (lam * (lam + 1) ** 2))
        den = np.sum((sigma2 + lam * alpha**2) / (lam * (lam + 1) ** 4))
        d = float(np.clip(1.0 - np.sqrt(num / den), 0.0, 1.0)) if den > 0 else 1.0
        self.d_ = d
        return 1.0 - (1.0 - d) ** 2 / (lam + 1) ** 2
