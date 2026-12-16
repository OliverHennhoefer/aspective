"""Ridge regression with the Hoerl-Kennard-Baldwin penalty (Communications in Statistics 1975)."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class HKBRidgeRegressor(RegressorMixin, BaseEstimator):
    """Ridge regression with the penalty in closed form from least squares.

    Hoerl and Kennard showed that some ridge penalty ``k > 0`` always has
    lower mean squared error than least squares. Hoerl, Kennard and Baldwin
    proposed estimating it from the least-squares fit itself::

        k = p * sigma^2 / ||beta_OLS||^2

    the harmonic mean of the optimal penalties for each coefficient in the
    canonical (orthogonal) form, with ``sigma^2`` the residual variance on
    ``n - p - 1`` degrees of freedom. The penalty needs no search and is
    applied to the standardized features, as in the paper; ``coef_`` is
    reported on the original scale. When ``n <= p + 1`` least squares has no
    residual degrees of freedom and the minimum-norm solution with the
    residual variance of a 1-degree-of-freedom fit is used instead.

    Prefer it to cross-validated ridge regression when you want a
    deterministic penalty without a grid, especially with few samples.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    alpha_ : float
        The penalty ``k`` on the standardized features.

    References
    ----------
    A. E. Hoerl, R. W. Kennard and K. F. Baldwin. Ridge regression: some
    simulations. Communications in Statistics, 4(2):105-123, 1975.
    """

    def fit(self, X, y):
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        n, p = X.shape
        x_mean, y_mean = X.mean(axis=0), y.mean()
        sd = X.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        Z = (X - x_mean) / sd
        yc = y - y_mean
        beta_ols, *_ = np.linalg.lstsq(Z, yc, rcond=None)
        rss = float(np.sum((yc - Z @ beta_ols) ** 2))
        dof = max(n - p - 1, 1)
        sigma2 = rss / dof
        norm2 = float(beta_ols @ beta_ols)
        k = p * sigma2 / norm2 if norm2 > 0 else np.inf
        if np.isfinite(k):
            beta = np.linalg.solve(Z.T @ Z + k * np.eye(p), Z.T @ yc)
        else:
            beta = np.zeros(p)
        self.alpha_ = float(k)
        self.coef_ = beta / sd
        self.intercept_ = float(y_mean - x_mean @ self.coef_)
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return X @ self.coef_ + self.intercept_
