"""The Bayesian lasso (Park & Casella, JASA 2008)."""

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.validation import check_is_fitted, validate_data


class BayesianLasso(RegressorMixin, BaseEstimator):
    """Bayesian linear regression with Laplace priors, by Gibbs sampling.

    The lasso estimate is the posterior mode under independent Laplace
    priors on the coefficients. Park and Casella sample the full posterior
    instead, writing each Laplace prior as a scale mixture of normals,
    ``beta_j | tau_j^2, sigma^2 ~ N(0, sigma^2 tau_j^2)`` with exponential
    ``tau_j^2``, so every conditional is standard (normal, inverse gamma,
    inverse Gaussian). The penalty ``lambda`` gets a gamma hyperprior on
    ``lambda^2`` and is sampled too, so nothing is tuned by
    cross-validation. Predictions use the posterior mean of the
    coefficients, which, unlike the lasso, shrinks without setting any to
    exactly zero and is less biased for large effects.

    Inputs should be on a common scale (for example standardized), because
    the prior shrinks every coefficient by the same ``lambda``.

    Parameters
    ----------
    n_samples : int, default=1000
        Gibbs draws kept for the posterior mean.
    n_burnin : int, default=500
        Number of initial Gibbs draws discarded as burn-in.
    lambda_shape : float, default=1.0
        Shape ``r`` of the Gamma(r, delta) hyperprior on ``lambda^2``.
    lambda_rate : float, default=1.78
        Rate ``delta`` of the hyperprior; the defaults are the paper's.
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
    lambda_ : float
        Posterior mean of the penalty.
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
    T. Park and G. Casella. The Bayesian Lasso. Journal of the American
    Statistical Association, 103(482):681-686, 2008.

    Examples
    --------
    >>> from aspective.linear_model import BayesianLasso
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = BayesianLasso(random_state=0).fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([203.8,  71.5])
    >>> round(reg.score(X, y), 2)
    0.51
    """

    _parameter_constraints = {
        "n_samples": [Interval(Integral, 1, None, closed="left")],
        "n_burnin": [Interval(Integral, 0, None, closed="left")],
        "lambda_shape": [Interval(Real, 0, None, closed="neither")],
        "lambda_rate": [Interval(Real, 0, None, closed="neither")],
        "random_state": ["random_state"],
    }

    def __init__(
        self, n_samples=1000, n_burnin=500, lambda_shape=1.0, lambda_rate=1.78, random_state=None
    ):
        self.n_samples = n_samples
        self.n_burnin = n_burnin
        self.lambda_shape = lambda_shape
        self.lambda_rate = lambda_rate
        self.random_state = random_state

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        rng = check_random_state(self.random_state)
        n, p = X.shape
        x_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - x_mean, y - y_mean
        XtX, Xty = Xc.T @ Xc, Xc.T @ yc
        sigma2 = max(float(yc.var()), 1e-12)
        inv_tau2 = np.ones(p)
        lam2 = 1.0
        beta = np.zeros(p)
        sum_beta, sum_sigma, sum_lam = np.zeros(p), 0.0, 0.0
        for it in range(self.n_burnin + self.n_samples):
            # beta | rest ~ N(A^-1 X'y, sigma^2 A^-1), A = X'X + diag(1 / tau^2).
            A = XtX + np.diag(inv_tau2)
            L = np.linalg.cholesky(A + 1e-10 * np.eye(p))
            mean = np.linalg.solve(L.T, np.linalg.solve(L, Xty))
            beta = mean + np.sqrt(sigma2) * np.linalg.solve(L.T, rng.standard_normal(p))
            resid = yc - Xc @ beta
            rate = (resid @ resid + (beta**2 * inv_tau2).sum()) / 2
            sigma2 = float(max(rate, 1e-300) / rng.gamma((n - 1 + p) / 2, 1.0))
            # 1 / tau_j^2 | rest ~ InverseGaussian(sqrt(lambda^2 sigma^2 / beta_j^2), lambda^2).
            mu = np.sqrt(lam2 * sigma2 / np.maximum(beta**2, 1e-300))
            inv_tau2 = np.maximum(rng.wald(np.minimum(mu, 1e150), lam2), 1e-300)
            lam2 = float(
                rng.gamma(p + self.lambda_shape, 1.0)
                / ((1.0 / inv_tau2).sum() / 2 + self.lambda_rate)
            )
            if it >= self.n_burnin:
                sum_beta += beta
                sum_sigma += np.sqrt(sigma2)
                sum_lam += np.sqrt(lam2)
        self.coef_ = sum_beta / self.n_samples
        self.intercept_ = float(y_mean - x_mean @ self.coef_)
        self.sigma_ = sum_sigma / self.n_samples
        self.lambda_ = sum_lam / self.n_samples
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return X @ self.coef_ + self.intercept_
