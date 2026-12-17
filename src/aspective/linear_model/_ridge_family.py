"""Ridge regression and Liu estimators with closed-form shrinkage.

Every estimator here works in the canonical form of least squares: the
features are centred and scaled to unit length, so ``Z'Z`` is their
correlation matrix, ``Z'Z = Q diag(lam) Q'`` and ``alpha = Q' beta_OLS``.
Each one shrinks ``alpha`` by a per-component factor computed in closed form
from the least-squares fit. Components with a numerically zero eigenvalue
get no coefficient (the minimum-norm solution), and the residual variance
uses ``max(n - r - 1, 1)`` degrees of freedom, ``r`` the rank.
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class _CanonicalShrinkage(RegressorMixin, BaseEstimator):
    """Least squares in canonical form, shrunk by ``_factors(lam, alpha, sigma2)``."""

    def __init__(self):
        pass

    def _factors(self, lam, alpha, sigma2):
        raise NotImplementedError

    def fit(self, X, y):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Target values.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        n, p = X.shape
        x_mean, y_mean = X.mean(axis=0), y.mean()
        scale = np.sqrt(((X - x_mean) ** 2).sum(axis=0))
        scale = np.where(scale > 0, scale, 1.0)
        Z = (X - x_mean) / scale
        yc = y - y_mean
        lam, Q = np.linalg.eigh(Z.T @ Z)
        keep = lam > max(lam.max(initial=0.0), 0.0) * 1e-10 * max(n, p)
        lam, Q = lam[keep], Q[:, keep]
        alpha = (Q.T @ (Z.T @ yc)) / lam
        rss = float(np.sum((yc - Z @ (Q @ alpha)) ** 2))
        sigma2 = rss / max(n - len(lam) - 1, 1)
        factors = self._factors(lam, alpha, sigma2) if len(lam) else np.ones(0)
        self.coef_ = (Q @ (alpha * factors)) / scale
        self.intercept_ = float(y_mean - x_mean @ self.coef_)
        return self

    def predict(self, X):
        """Predict using the linear model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted values.
        """
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return X @ self.coef_ + self.intercept_


def _hkb(lam, alpha, sigma2):
    """The Hoerl-Kennard-Baldwin penalty ``p sigma^2 / ||alpha||^2``."""
    norm2 = float(alpha @ alpha)
    return len(lam) * sigma2 / norm2 if norm2 > 0 else np.inf


def _ridge(lam, k):
    return np.zeros_like(lam) if np.isinf(k) else lam / (lam + k)


class HKBRidge(_CanonicalShrinkage):
    """Ridge regression with the penalty in closed form from least squares.

    Hoerl and Kennard showed that some ridge penalty ``k > 0`` always has
    lower mean squared error than least squares. Hoerl, Kennard and Baldwin
    proposed estimating it from the least-squares fit itself::

        k = p * sigma^2 / ||beta_OLS||^2

    the harmonic mean of the optimal penalties for each coefficient in the
    canonical (orthogonal) form, with ``sigma^2`` the residual variance on
    ``n - p - 1`` degrees of freedom. The penalty needs no search and is
    applied to the centred features scaled to unit length, as in the paper;
    ``coef_`` is reported on the original scale.

    Prefer it to cross-validated ridge regression when you want a
    deterministic penalty without a grid, especially with few samples.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Coefficients of the features, on their original scale.
    intercept_ : float
        Independent term of the linear model.
    alpha_ : float
        The penalty ``k`` on the unit-length scaled features.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.linear_model.RidgeCV : The vanilla model it is benchmarked against.

    References
    ----------
    A. E. Hoerl, R. W. Kennard and K. F. Baldwin. Ridge regression: some
    simulations. Communications in Statistics, 4(2):105-123, 1975.

    Examples
    --------
    >>> from aspective.linear_model import HKBRidge
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = HKBRidge().fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([203.8,  70.1])
    >>> round(reg.score(X, y), 2)
    0.52
    """

    def _factors(self, lam, alpha, sigma2):
        self.alpha_ = float(_hkb(lam, alpha, sigma2))
        return _ridge(lam, self.alpha_)


class IterativeHKBRidge(_CanonicalShrinkage):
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
        Coefficients of the features, on their original scale.
    intercept_ : float
        Independent term of the linear model.
    alpha_ : float
        The final penalty ``k`` on the unit-length scaled features.
    n_iter_ : int
        Number of iterations run.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.linear_model.RidgeCV : The vanilla model it is benchmarked against.

    References
    ----------
    A. E. Hoerl and R. W. Kennard. Ridge regression: iterative estimation of
    the biasing parameter. Communications in Statistics - Theory and
    Methods, 5(1):77-88, 1976.

    Examples
    --------
    >>> from aspective.linear_model import IterativeHKBRidge
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = IterativeHKBRidge().fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([202.3,  71.4])
    >>> round(reg.score(X, y), 2)
    0.51
    """

    def _factors(self, lam, alpha, sigma2):
        k = _hkb(lam, alpha, sigma2)
        self.n_iter_ = 0
        while np.isfinite(k) and self.n_iter_ < 100:
            k_new = _hkb(lam, alpha * _ridge(lam, k), sigma2)
            self.n_iter_ += 1
            done = abs(k_new - k) <= 1e-6 * max(k, 1e-300)
            k = k_new
            if done:
                break
        self.alpha_ = float(k)
        return _ridge(lam, k)


class LawlessWangRidge(_CanonicalShrinkage):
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
        Coefficients of the features, on their original scale.
    intercept_ : float
        Independent term of the linear model.
    alpha_ : float
        The penalty ``k`` on the unit-length scaled features.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.linear_model.RidgeCV : The vanilla model it is benchmarked against.

    References
    ----------
    J. F. Lawless and P. Wang. A simulation study of ridge and other
    regression estimators. Communications in Statistics - Theory and
    Methods, 5(4):307-323, 1976.

    Examples
    --------
    >>> from aspective.linear_model import LawlessWangRidge
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = LawlessWangRidge().fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([203.3,  70.5])
    >>> round(reg.score(X, y), 2)
    0.52
    """

    def _factors(self, lam, alpha, sigma2):
        fit2 = float(lam @ alpha**2)
        self.alpha_ = len(lam) * sigma2 / fit2 if fit2 > 0 else np.inf
        return _ridge(lam, self.alpha_)


class KibriaRidge(_CanonicalShrinkage):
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
        Coefficients of the features, on their original scale.
    intercept_ : float
        Independent term of the linear model.
    alpha_ : float
        The penalty ``k`` on the unit-length scaled features.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.linear_model.RidgeCV : The vanilla model it is benchmarked against.

    References
    ----------
    B. M. G. Kibria. Performance of some new ridge regression estimators.
    Communications in Statistics - Simulation and Computation,
    32(2):419-435, 2003.

    Examples
    --------
    >>> from aspective.linear_model import KibriaRidge
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = KibriaRidge().fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([200.3,  73. ])
    >>> round(reg.score(X, y), 2)
    0.51
    """

    def _factors(self, lam, alpha, sigma2):
        self.alpha_ = (
            np.inf if np.any(alpha == 0) else float(sigma2 / np.exp(np.mean(np.log(alpha**2))))
        )
        return _ridge(lam, self.alpha_)


class JackknifedRidge(_CanonicalShrinkage):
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
        Coefficients of the features, on their original scale.
    intercept_ : float
        Independent term of the linear model.
    alpha_ : float
        The penalty ``k`` on the unit-length scaled features.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.linear_model.RidgeCV : The vanilla model it is benchmarked against.

    References
    ----------
    B. Singh, Y. P. Chaubey and T. D. Dwivedi. An almost unbiased ridge
    estimator. Sankhyā: The Indian Journal of Statistics, Series B,
    48(3):342-346, 1986.

    Examples
    --------
    >>> from aspective.linear_model import JackknifedRidge
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = JackknifedRidge().fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([205.1,  69. ])
    >>> round(reg.score(X, y), 2)
    0.52
    """

    def _factors(self, lam, alpha, sigma2):
        k = self.alpha_ = float(_hkb(lam, alpha, sigma2))
        return np.zeros_like(lam) if np.isinf(k) else 1.0 - k**2 / (lam + k) ** 2


class LiuRegressor(_CanonicalShrinkage):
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
        Coefficients of the features, on their original scale.
    intercept_ : float
        Independent term of the linear model.
    d_ : float
        The estimated shrinkage parameter.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.linear_model.RidgeCV : The vanilla model it is benchmarked against.

    References
    ----------
    K. Liu. A new class of biased estimate in linear regression.
    Communications in Statistics - Theory and Methods, 22(2):393-402, 1993.

    Examples
    --------
    >>> from aspective.linear_model import LiuRegressor
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = LiuRegressor().fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([200.6,  73.5])
    >>> round(reg.score(X, y), 2)
    0.51
    """

    def _factors(self, lam, alpha, sigma2):
        num = np.sum((alpha**2 - sigma2) / (lam + 1) ** 2)
        den = np.sum((sigma2 + lam * alpha**2) / (lam * (lam + 1) ** 2))
        self.d_ = float(np.clip(num / den, 0.0, 1.0)) if den > 0 else 1.0
        return (lam + self.d_) / (lam + 1)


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
    which the estimator is defined, as for [`LiuRegressor`][aspective.linear_model.LiuRegressor].

    Prefer it to cross-validated ridge regression for a closed-form, nearly
    unbiased shrinkage of collinear features.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Coefficients of the features, on their original scale.
    intercept_ : float
        Independent term of the linear model.
    d_ : float
        The estimated shrinkage parameter.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.linear_model.RidgeCV : The vanilla model it is benchmarked against.

    References
    ----------
    F. Akdeniz and S. Kaçıranlar. On the almost unbiased generalized Liu
    estimator and unbiased estimation of the bias and MSE. Communications in
    Statistics - Theory and Methods, 24(7):1789-1797, 1995.

    Examples
    --------
    >>> from aspective.linear_model import AlmostUnbiasedLiuRegressor
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = AlmostUnbiasedLiuRegressor().fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([203.1,  70.1])
    >>> round(reg.score(X, y), 2)
    0.52
    """

    def _factors(self, lam, alpha, sigma2):
        num = np.sum(sigma2 / (lam * (lam + 1) ** 2))
        den = np.sum((sigma2 + lam * alpha**2) / (lam * (lam + 1) ** 4))
        self.d_ = float(np.clip(1.0 - np.sqrt(num / den), 0.0, 1.0)) if den > 0 else 1.0
        return 1.0 - (1.0 - self.d_) ** 2 / (lam + 1) ** 2
