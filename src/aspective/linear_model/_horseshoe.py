"""Horseshoe regression (Carvalho, Polson & Scott, Biometrika 2010)."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.validation import check_is_fitted, validate_data


def _inv_gamma(rng, shape, scale):
    return scale / rng.gamma(shape, 1.0, size=np.shape(scale))


class HorseshoeRegressor(RegressorMixin, BaseEstimator):
    """Bayesian linear regression with the horseshoe prior, by Gibbs sampling.

    The lasso shrinks every coefficient by the same amount, so large
    effects are biased toward zero while small noise effects are not
    removed completely. The horseshoe prior ``beta_j ~ N(0, lambda_j^2
    tau^2 sigma^2)`` with half-Cauchy local scales ``lambda_j`` and global
    scale ``tau`` has an infinite spike at zero and heavy tails: noise
    coefficients are shrunk almost to zero and large ones are left nearly
    untouched, without a penalty to tune. The posterior is sampled with
    Makalic and Schmidt's Gibbs sampler, which writes each half-Cauchy as an
    inverse-gamma mixture so every conditional is standard; predictions use
    the posterior mean of the coefficients.

    Prefer it to the lasso when a few large effects sit among many
    negligible ones and no penalty should be tuned.

    Parameters
    ----------
    n_samples : int, default=1000
        Gibbs draws kept for the posterior mean.
    n_burnin : int, default=500
        Number of initial Gibbs draws discarded as burn-in.
    random_state : int, RandomState instance or None, default=None
        Seed or random number generator for reproducible results.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Posterior mean of the coefficients.
    intercept_ : float
        Independent term of the linear model.
    sigma_ : float
        Posterior mean of the noise standard deviation.
    tau_ : float
        Posterior mean of the global scale.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.linear_model.LassoCV : The vanilla model it is benchmarked against.

    References
    ----------
    C. M. Carvalho, N. G. Polson and J. G. Scott. The horseshoe estimator
    for sparse signals. Biometrika, 97(2):465-480, 2010.
    E. Makalic and D. F. Schmidt. A Simple Sampler for the Horseshoe
    Estimator. IEEE Signal Processing Letters, 23(1):179-182, 2016.

    Examples
    --------
    >>> from aspective.linear_model import HorseshoeRegressor
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = HorseshoeRegressor(random_state=0).fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([205.1,  71.3])
    >>> round(reg.score(X, y), 2)
    0.51
    """

    _parameter_constraints = {
        "n_samples": [Interval(Integral, 1, None, closed="left")],
        "n_burnin": [Interval(Integral, 0, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(self, n_samples=1000, n_burnin=500, random_state=None):
        self.n_samples = n_samples
        self.n_burnin = n_burnin
        self.random_state = random_state

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        rng = check_random_state(self.random_state)
        n, p = X.shape
        x_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - x_mean, y - y_mean
        XtX, Xty = Xc.T @ Xc, Xc.T @ yc
        lam2, nu = np.ones(p), np.ones(p)
        tau2, xi = 1.0, 1.0
        sigma2 = max(float(yc.var()), 1e-12)
        beta = np.zeros(p)
        sum_beta, sum_sigma, sum_tau = np.zeros(p), 0.0, 0.0
        for it in range(self.n_burnin + self.n_samples):
            # beta | rest ~ N(A^-1 X'y, sigma^2 A^-1), A = X'X + diag(1 / (tau^2 lambda^2)).
            A = XtX + np.diag(1.0 / (tau2 * lam2))
            L = np.linalg.cholesky(A + 1e-10 * np.eye(p))
            mean = np.linalg.solve(L.T, np.linalg.solve(L, Xty))
            beta = mean + np.sqrt(sigma2) * np.linalg.solve(L.T, rng.standard_normal(p))
            resid = yc - Xc @ beta
            shrink = beta**2 / (tau2 * lam2)
            sigma2 = float(_inv_gamma(rng, (n + p) / 2, (resid @ resid + shrink.sum()) / 2))
            lam2 = _inv_gamma(rng, 1.0, 1.0 / nu + beta**2 / (2 * tau2 * sigma2))
            tau2 = float(
                _inv_gamma(rng, (p + 1) / 2, 1.0 / xi + (beta**2 / lam2).sum() / (2 * sigma2))
            )
            nu = _inv_gamma(rng, 1.0, 1.0 + 1.0 / lam2)
            xi = float(_inv_gamma(rng, 1.0, 1.0 + 1.0 / tau2))
            if it >= self.n_burnin:
                sum_beta += beta
                sum_sigma += np.sqrt(sigma2)
                sum_tau += np.sqrt(tau2)
        self.coef_ = sum_beta / self.n_samples
        self.intercept_ = float(y_mean - x_mean @ self.coef_)
        self.sigma_ = sum_sigma / self.n_samples
        self.tau_ = sum_tau / self.n_samples
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return X @ self.coef_ + self.intercept_
