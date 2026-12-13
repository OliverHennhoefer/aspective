"""Penalized linear regression variants.

Adaptive elastic net (Zou & Zhang 2009), scaled lasso (Sun & Zhang 2012),
LAD-lasso (Wang, Li & Jiang 2007), non-negative garrote (Breiman 1995) and
the spike-and-slab lasso (Rockova & George 2018).
"""

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import (
    ElasticNetCV,
    Lasso,
    LassoCV,
    LinearRegression,
    QuantileRegressor,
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
    n_alphas : int, default=100
    cv : int or cross-validation generator, default=5

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    lam1_, lam2_, gamma_ : float
    weights_ : ndarray of shape (n_features,)

    References
    ----------
    H. Zou and H. H. Zhang. On the adaptive elastic-net with a diverging
    number of parameters. The Annals of Statistics, 37(4):1733-1751, 2009.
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


class ScaledLasso(_LinearPredictMixin, RegressorMixin, BaseEstimator):
    """Scaled lasso: the lasso with the noise level estimated jointly.

    The lasso's best penalty is proportional to the unknown noise level
    ``sigma``. The scaled lasso minimizes ``||y - X b||^2 / (2 n sigma) +
    sigma / 2 + lam0 ||b||_1`` over ``b`` and ``sigma`` together, by
    alternating a lasso fit with penalty ``sigma lam0`` and ``sigma = ||y -
    X b|| / sqrt(n)``. With the universal ``lam0 = sqrt(2 log(p) / n)`` it
    needs no tuning and no cross-validation, and Sun and Zhang proved
    oracle inequalities for both ``b`` and ``sigma``. Features should be
    standardized.

    Prefer it to LassoCV when you need a noise estimate, or when
    cross-validation is too slow or the samples are too few to split.

    Parameters
    ----------
    lam0 : float or None, default=None
        Penalty level; None uses ``sqrt(2 log(max(p, 2)) / n)``.
    max_iter : int, default=100
    tol : float, default=1e-6

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    sigma_ : float
        Estimated noise standard deviation.
    n_iter_ : int

    References
    ----------
    T. Sun and C.-H. Zhang. Scaled sparse linear regression. Biometrika,
    99(4):879-898, 2012.
    """

    _parameter_constraints = {
        "lam0": [Interval(Real, 0, None, closed="left"), None],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="left")],
    }

    def __init__(self, lam0=None, max_iter=100, tol=1e-6):
        self.lam0 = lam0
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        n, p = X.shape
        lam0 = np.sqrt(2 * np.log(max(p, 2)) / n) if self.lam0 is None else self.lam0
        sigma = max(float(np.std(y)), 1e-12)
        model = Lasso(alpha=max(sigma * lam0, 1e-12), max_iter=10_000, warm_start=True)
        self.n_iter_ = 0
        for it in range(1, self.max_iter + 1):
            model.set_params(alpha=max(sigma * lam0, 1e-12))
            model.fit(X, y)
            new_sigma = max(float(np.sqrt(np.mean((y - model.predict(X)) ** 2))), 1e-12)
            self.n_iter_ = it
            done = abs(new_sigma - sigma) <= self.tol * sigma
            sigma = new_sigma
            if done:
                break
        self.sigma_ = sigma
        self.coef_ = model.coef_.copy()
        self.intercept_ = float(model.intercept_)
        return self


class LADLasso(_LinearPredictMixin, RegressorMixin, BaseEstimator):
    """LAD-lasso: least absolute deviation regression with adaptive L1 penalties.

    Least squares and the lasso break down under heavy-tailed noise or
    outliers in the response. The LAD-lasso minimizes ``sum_i |y_i - x_i b|
    + n sum_j lam_j |b_j|``, robust like median regression and sparse like
    the lasso. Following the paper, each feature's penalty is ``lam_j =
    log(n) / (n |b_LAD_j|)`` from the unpenalized LAD fit, a BIC-type choice
    that makes the selection consistent without tuning. It is solved as a
    linear program.

    Prefer it to the lasso when the noise is heavy-tailed or the response
    has outliers.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    penalties_ : ndarray of shape (n_features,)

    References
    ----------
    H. Wang, G. Li and G. Jiang. Robust Regression Shrinkage and Consistent
    Variable Selection Through the LAD-Lasso. Journal of Business &
    Economic Statistics, 25(3):347-355, 2007.
    """

    def fit(self, X, y):
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        n, p = X.shape
        lad = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(X, y)
        with np.errstate(divide="ignore"):
            lam = np.log(n) / (n * np.abs(lad.coef_))
        keep = np.isfinite(lam)
        coef = np.zeros(p)
        if keep.any():
            # sum|r| + n sum lam_j |b_j| = 2n [ (1/n) sum pinball_0.5(r) + 0.5 sum |lam_j b_j| ].
            inner = QuantileRegressor(quantile=0.5, alpha=0.5, solver="highs").fit(
                X[:, keep] / lam[keep], y
            )
            coef[keep] = inner.coef_ / lam[keep]
            intercept = inner.intercept_
        else:
            intercept = np.median(y)
        self.penalties_ = lam
        self.coef_ = coef
        self.intercept_ = float(intercept)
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
    cv : int or cross-validation generator, default=5

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    shrinkage_ : ndarray of shape (n_features,)
        The factors ``c_j``.
    alpha_ : float

    References
    ----------
    L. Breiman. Better Subset Regression Using the Nonnegative Garrote.
    Technometrics, 37(4):373-384, 1995.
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


def _ssl_pstar(beta, theta, lam0, lam1):
    """Posterior probability that ``beta`` came from the slab."""
    a = np.abs(beta)
    with np.errstate(over="ignore"):
        ratio = (1 - theta) / theta * lam0 / lam1 * np.exp(-(lam0 - lam1) * a)
    return 1.0 / (1.0 + ratio)


class SpikeSlabLasso(_LinearPredictMixin, RegressorMixin, BaseEstimator):
    """Spike-and-slab lasso: a mixture of two Laplace priors, fitted by coordinate ascent.

    The lasso's single Laplace prior must shrink large effects to remove
    small ones. The spike-and-slab lasso puts on each coefficient a mixture
    of a sharp Laplace spike (rate ``lam0``) and a diffuse Laplace slab
    (rate ``lam1``), with the mixing weight ``theta`` learned under a
    ``Beta(a, b)`` prior. The posterior mode is found by coordinate ascent
    with a self-adaptive penalty: coefficients the data say are large get
    the slab's small penalty, the rest the spike's large one, so large
    effects are left almost unshrunk while noise is set exactly to zero.
    As in the paper, the mode is followed along a ladder of spike rates
    from ``lam1`` to ``lam0``, each fit warm-starting the next. The noise
    variance is re-estimated after every sweep, as in Moran, Rockova and
    George (2019). Features are standardized internally.

    Prefer it to the lasso when there are few large effects among many
    features and you want them unshrunk, without cross-validation.

    Parameters
    ----------
    lam0 : float or None, default=None
        Largest spike rate; None uses ``n``, the end of the R package's
        default ladder.
    lam1 : float, default=1.0
        Slab rate.
    n_ladder : int, default=100
    a, b : float or None, default=1.0 and None
        Beta prior on ``theta``; None for ``b`` uses ``n_features``.
    max_iter : int, default=500
        Sweeps per rung.
    tol : float, default=1e-6

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    theta_ : float
    sigma_ : float
    n_iter_ : int
        Coordinate sweeps over the whole ladder.

    References
    ----------
    V. Rockova and E. I. George. The Spike-and-Slab LASSO. Journal of the
    American Statistical Association, 113(521):431-444, 2018.

    G. E. Moran, V. Rockova and E. I. George. Variance Prior Forms for
    High-Dimensional Bayesian Variable Selection. Bayesian Analysis,
    14(4):1091-1119, 2019.
    """

    _parameter_constraints = {
        "lam0": [Interval(Real, 0, None, closed="neither"), None],
        "lam1": [Interval(Real, 0, None, closed="neither")],
        "n_ladder": [Interval(Integral, 1, None, closed="left")],
        "a": [Interval(Real, 0, None, closed="neither")],
        "b": [Interval(Real, 0, None, closed="neither"), None],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="left")],
    }

    def __init__(self, lam0=None, lam1=1.0, n_ladder=100, a=1.0, b=None, max_iter=500, tol=1e-6):
        self.lam0 = lam0
        self.lam1 = lam1
        self.n_ladder = n_ladder
        self.a = a
        self.b = b
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        n, p = X.shape
        x_mean, y_mean = X.mean(axis=0), y.mean()
        x_sd = X.std(axis=0)
        usable = x_sd > 1e-12
        Z = np.where(usable, (X - x_mean) / np.where(usable, x_sd, 1.0), 0.0)  # ||z_j||^2 = n
        r = y - y_mean
        lam1 = self.lam1
        lam0_max = float(n) if self.lam0 is None else self.lam0
        ladder = np.linspace(lam1, max(lam0_max, lam1), self.n_ladder)
        a, b = self.a, (float(p) if self.b is None else self.b)
        beta = np.zeros(p)
        theta = 0.5
        sigma2 = max(float(r @ r) / n, 1e-12)
        self.n_iter_ = 0
        for lam0 in ladder:
            for _ in range(self.max_iter):
                self.n_iter_ += 1
                old = beta.copy()
                for j in np.flatnonzero(usable):
                    zj = Z[:, j] @ r + n * beta[j]
                    ps0 = _ssl_pstar(0.0, theta, lam0, lam1)
                    lam_star0 = lam1 * ps0 + lam0 * (1 - ps0)
                    g0 = (lam_star0 - lam1) ** 2 + 2 * n / sigma2 * np.log(ps0)
                    if g0 > 0:
                        delta = np.sqrt(2 * n * sigma2 * np.log(1 / ps0)) + sigma2 * lam1
                    else:
                        delta = sigma2 * lam_star0
                    if abs(zj) > delta:
                        ps = _ssl_pstar(beta[j], theta, lam0, lam1)
                        lam_star = lam1 * ps + lam0 * (1 - ps)
                        new = np.sign(zj) * max(abs(zj) - sigma2 * lam_star, 0.0) / n
                    else:
                        new = 0.0
                    if new != beta[j]:
                        r -= Z[:, j] * (new - beta[j])
                        beta[j] = new
                q = np.count_nonzero(beta)
                theta = (a + q) / (a + b + p)
                if q < n - 1:
                    sigma2 = max(float(r @ r) / (n + 2), 1e-12)
                if np.max(np.abs(beta - old)) <= self.tol * max(1.0, np.max(np.abs(beta))):
                    break
        coef = np.where(usable, beta / np.where(usable, x_sd, 1.0), 0.0)
        self.coef_ = coef
        self.intercept_ = float(y_mean - x_mean @ coef)
        self.theta_ = float(theta)
        self.sigma_ = float(np.sqrt(sigma2))
        return self
