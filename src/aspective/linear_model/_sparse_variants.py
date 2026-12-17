"""Penalized linear regression variants.

Adaptive elastic net (Zou & Zhang 2009) and non-negative garrote
(Breiman 1995).
"""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import (
    ElasticNetCV,
    Lasso,
    LassoCV,
    LinearRegression,
    lasso_path,
)
from sklearn.model_selection import check_cv
from sklearn.utils._param_validation import Interval
from sklearn.utils.validation import check_is_fitted, validate_data


class _LinearPredictMixin:
    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return X @ self.coef_ + self.intercept_


class AdaptiveElasticNetCV(_LinearPredictMixin, RegressorMixin, BaseEstimator):
    """Adaptive elastic net with its penalties chosen by cross-validation.

    The adaptive lasso has the oracle property but its initial estimate and
    its selection suffer when features are strongly correlated; the elastic
    net copes with correlation but is not an oracle. The adaptive elastic
    net combines them: an elastic net fit gives weights ``w_j =
    |beta_enet_j|^-gamma``, and the final fit minimizes::

        1/(2n) ||y - X b||^2 + lam1 sum_j w_j |b_j| + lam2/2 ||b||^2

    with the elastic net's ``lam2``, then rescales the solution by ``(1 +
    lam2)`` to undo the double shrinkage, as in the paper. Zou and Zhang
    proved it has the oracle property when the number of features grows
    with the sample size.

    The elastic net (``l1_ratio`` and its penalty), ``gamma`` and ``lam1``
    are chosen by K-fold cross-validation, one after the other.

    Prefer it to the adaptive lasso when features are strongly correlated.

    Parameters
    ----------
    l1_ratios : sequence of float, default=(0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0)
        Candidates for the initial elastic net.
    gammas : sequence of float, default=(0.5, 1.0, 2.0)
        Candidate exponents of the adaptive weights.
    n_alphas : int, default=100
        Number of penalties on the path.
    cv : int or cross-validation generator, default=5
        Number of cross-validation folds.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Coefficients of the features, on their original scale.
    intercept_ : float
        Independent term of the linear model.
    lam1_, lam2_, gamma_ : float
        The chosen L1 penalty, L2 penalty and weight exponent.
    weights_ : ndarray of shape (n_features,)
        Adaptive L1 weight of each feature.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.linear_model.ElasticNetCV : The vanilla model it is benchmarked against.

    References
    ----------
    H. Zou and H. H. Zhang. On the adaptive elastic-net with a diverging
    number of parameters. The Annals of Statistics, 37(4):1733-1751, 2009.

    Examples
    --------
    >>> from aspective.linear_model import AdaptiveElasticNetCV
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = AdaptiveElasticNetCV().fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([210. ,  70.4])
    >>> round(reg.score(X, y), 2)
    0.52
    """

    _parameter_constraints = {
        "l1_ratios": ["array-like"],
        "gammas": ["array-like"],
        "n_alphas": [Interval(Integral, 2, None, closed="left")],
        "cv": ["cv_object"],
    }

    def __init__(
        self,
        l1_ratios=(0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0),
        gammas=(0.5, 1.0, 2.0),
        n_alphas=100,
        cv=5,
    ):
        self.l1_ratios = l1_ratios
        self.gammas = gammas
        self.n_alphas = n_alphas
        self.cv = cv

    @staticmethod
    def _augmented(Xc, yc, lam2, scale):
        """Rows that turn the ridge term into least squares, on rescaled columns."""
        n, p = Xc.shape
        Xa = np.vstack([Xc, np.sqrt(n * lam2) * np.eye(p)]) / scale
        ya = np.concatenate([yc, np.zeros(p)])
        return Xa, ya

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        n, p = X.shape
        folds = list(check_cv(self.cv).split(X, y))
        enet = ElasticNetCV(
            l1_ratio=list(self.l1_ratios), alphas=self.n_alphas, cv=folds, max_iter=10_000
        )
        enet.fit(X, y)
        self.lam2_ = float(enet.alpha_ * (1.0 - enet.l1_ratio_))
        init = enet.coef_
        x_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - x_mean, y - y_mean
        best = None
        for gamma in self.gammas:
            with np.errstate(divide="ignore"):
                w = np.abs(init) ** -float(gamma)
            keep = np.isfinite(w)
            if not keep.any():
                continue
            scale = w[keep]
            Xa, ya = self._augmented(Xc[:, keep], yc, self.lam2_, scale)
            alphas, _, _ = lasso_path(Xa, ya, n_alphas=self.n_alphas)
            err = np.zeros(len(alphas))
            for train, test in folds:
                xm, ym = X[train].mean(axis=0), y[train].mean()
                Xt, yt = self._augmented(
                    X[train][:, keep] - xm[keep], y[train] - ym, self.lam2_, scale
                )
                _, coefs, _ = lasso_path(Xt, yt, alphas=alphas)
                b = coefs / scale[:, None] * (1.0 + self.lam2_)  # (k, n_alphas)
                pred = (X[test][:, keep] - xm[keep]) @ b + ym
                err += ((pred - y[test][:, None]) ** 2).mean(axis=0)
            k = int(np.argmin(err))
            if best is None or err[k] < best[0]:
                best = (err[k], float(gamma), float(alphas[k]), w, keep)
        coef = np.zeros(p)
        if best is None:
            self.gamma_, self.lam1_, self.weights_ = (
                float(self.gammas[0]),
                np.inf,
                np.full(p, np.inf),
            )
        else:
            _, self.gamma_, alpha, self.weights_, keep = best
            scale = self.weights_[keep]
            Xa, ya = self._augmented(Xc[:, keep], yc, self.lam2_, scale)
            inner = Lasso(alpha=alpha, fit_intercept=False, max_iter=10_000).fit(Xa, ya).coef_
            coef[keep] = inner / scale * (1.0 + self.lam2_)
            self.lam1_ = alpha * (n + keep.sum()) / n
        self.coef_ = coef
        self.intercept_ = float(y_mean - x_mean @ coef)
        return self


class NonNegativeGarroteCV(_LinearPredictMixin, RegressorMixin, BaseEstimator):
    """Breiman's non-negative garrote with its budget chosen by cross-validation.

    Subset selection is unstable and ridge regression keeps every feature.
    The garrote starts from the least-squares coefficients and shrinks each
    by its own factor ``c_j >= 0``, minimizing ``||y - sum_j c_j b_j x_j||^2``
    subject to ``sum_j c_j <= s``. Small budgets set many factors to zero,
    so it selects like subset selection but continuously, and large
    coefficients are shrunk less than by the lasso. Breiman found it more
    accurate than subset selection and ridge regression. It is solved as a
    non-negative lasso on the features ``b_j x_j``, with the penalty chosen
    by K-fold cross-validation.

    Prefer it to the lasso when least squares is reliable (many more
    samples than features) and large effects should not be shrunk.

    Parameters
    ----------
    n_alphas : int, default=100
        Number of penalties on the path.
    cv : int or cross-validation generator, default=5
        Number of cross-validation folds.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Coefficients of the features, on their original scale.
    intercept_ : float
        Independent term of the linear model.
    shrinkage_ : ndarray of shape (n_features,)
        The factors ``c_j``.
    alpha_ : float
        The chosen penalty.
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
    L. Breiman. Better Subset Regression Using the Nonnegative Garrote.
    Technometrics, 37(4):373-384, 1995.

    Examples
    --------
    >>> from aspective.linear_model import NonNegativeGarroteCV
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = NonNegativeGarroteCV().fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([208.8,  73.2])
    >>> round(reg.score(X, y), 2)
    0.52
    """

    _parameter_constraints = {
        "n_alphas": [Interval(Integral, 2, None, closed="left")],
        "cv": ["cv_object"],
    }

    def __init__(self, n_alphas=100, cv=5):
        self.n_alphas = n_alphas
        self.cv = cv

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        ols = LinearRegression().fit(X, y).coef_
        Z = X * ols
        model = LassoCV(alphas=self.n_alphas, cv=self.cv, positive=True, max_iter=10_000).fit(Z, y)
        self.shrinkage_ = model.coef_
        self.alpha_ = float(model.alpha_)
        self.coef_ = model.coef_ * ols
        self.intercept_ = float(model.intercept_)
        return self
