"""Twin L2 boosting (Buehlmann & Hothorn 2010) and componentwise P-spline boosting
(Schmid & Hothorn 2008)."""

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import check_cv
from sklearn.preprocessing import SplineTransformer
from sklearn.utils._param_validation import Interval
from sklearn.utils.validation import check_is_fitted, validate_data

from ._l2boost import _boost_path


def _twin_path(X, y, init, n_steps, learning_rate, X_eval=None):
    """Componentwise L2 boosting selecting ``argmax <U, x_j>^2 b_init_j^2 / ||x_j||^2``."""
    x_mean, y_mean = X.mean(axis=0), y.mean()
    Xc, yc = X - x_mean, y - y_mean
    norms = np.einsum("ij,ij->j", Xc, Xc)
    usable = (norms > 1e-12 * max(norms.max(initial=0.0), 1.0)) & (init != 0)
    safe = np.where(usable, norms, 1.0)
    gram = Xc.T @ Xc
    corr = Xc.T @ yc
    w = init**2 * norms  # init on the scale of unit-norm columns, as in the paper
    coef = np.zeros(X.shape[1])
    preds = None
    if X_eval is not None:
        Xe = X_eval - x_mean
        preds = np.empty((n_steps + 1, len(X_eval)))
        preds[0] = y_mean
    for m in range(n_steps):
        gain = np.where(usable, corr**2 / safe * w, -1.0)
        j = int(np.argmax(gain))
        if gain[j] <= 0:
            if preds is not None:
                preds[m + 1 :] = preds[m]
            break
        step = learning_rate * corr[j] / norms[j]
        coef[j] += step
        corr -= step * gram[:, j]
        if preds is not None:
            preds[m + 1] = preds[m] + step * Xe[:, j]
    return coef, y_mean - x_mean @ coef, preds


def _cv_steps(path_fn, X, y, max_iter, folds):
    errors = np.zeros(max_iter + 1)
    for train, test in folds:
        preds = path_fn(train, X[test])
        errors += np.mean((preds - y[test]) ** 2, axis=1)
    errors /= len(folds)
    return int(np.argmin(errors)), errors


class TwinBoostRegressor(RegressorMixin, BaseEstimator):
    """Twin boosting with componentwise linear least squares.

    Componentwise L2 boosting selects, like the lasso, too many variables:
    once a noise variable fits the residuals best it enters. Twin boosting
    runs boosting twice. The first run, stopped by cross-validation, gives
    initial coefficients; the second run selects at each step the feature
    maximizing ``<U, x_j>^2 * b_init_j^2`` (columns at unit norm), so
    features the first run found important are favoured and features it
    never chose cannot enter. In the orthonormal case it is the adaptive
    lasso. Both numbers of steps are chosen by K-fold cross-validation, one
    after the other, as in the paper.

    Prefer it to L2 boosting when you want a sparser model with less
    shrinkage of the selected effects.

    Parameters
    ----------
    max_iter : int, default=2000
        Largest number of steps in each run.
    learning_rate : float, default=0.1
        Shrinkage applied to each boosting step.
    cv : int or cross-validation generator, default=5
        Number of cross-validation folds.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Coefficients of the features, on their original scale.
    intercept_ : float
        Independent term of the linear model.
    n_iter_init_, n_iter_ : int
        Steps of the first and second run.
    support_ : ndarray of int
        Indices of the features selected by either boosting pass.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    aspective.linear_model.L2BoostRegressor : The vanilla model it is benchmarked against.

    References
    ----------
    P. Buehlmann and T. Hothorn. Twin Boosting: improved feature selection
    and prediction. Statistics and Computing, 20(2):119-138, 2010.

    Examples
    --------
    >>> from aspective.linear_model import TwinBoostRegressor
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = TwinBoostRegressor().fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([207.7,  72.1])
    >>> round(reg.score(X, y), 2)
    0.51
    """

    _parameter_constraints = {
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "learning_rate": [Interval(Real, 0, 1, closed="right")],
        "cv": ["cv_object"],
    }

    def __init__(self, max_iter=2000, learning_rate=0.1, cv=5):
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.cv = cv

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        folds = list(check_cv(self.cv).split(X, y))
        nu, M = self.learning_rate, self.max_iter

        def first(train, X_eval):
            return _boost_path(X[train], y[train], M, nu, X_eval=X_eval)[2]

        self.n_iter_init_, _ = _cv_steps(first, X, y, M, folds)
        m1 = self.n_iter_init_

        def second(train, X_eval):
            init = _boost_path(X[train], y[train], m1, nu)[0]
            return _twin_path(X[train], y[train], init, M, nu, X_eval=X_eval)[2]

        self.n_iter_, self.cv_mse_ = _cv_steps(second, X, y, M, folds)
        init = _boost_path(X, y, m1, nu)[0]
        coef, intercept, _ = _twin_path(X, y, init, self.n_iter_, nu)
        self.coef_ = coef
        self.intercept_ = float(intercept)
        self.support_ = np.flatnonzero(coef)
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return X @ self.coef_ + self.intercept_


def _df_lambda(BtB, P, df):
    """Penalty giving the smoother ``B (B'B + lam P)^-1 B'`` trace ``df``."""
    k = BtB.shape[0]
    G = BtB + 1e-8 * max(np.trace(BtB) / k, 1e-12) * np.eye(k)
    L = np.linalg.cholesky(G)
    Linv = np.linalg.inv(L)
    ev = np.clip(np.linalg.eigvalsh(Linv @ P @ Linv.T), 0, None)
    if df >= len(ev):
        return 0.0
    lo, hi = 1e-10, 1e10
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if np.sum(1.0 / (1.0 + mid * ev)) > df:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


class PSplineBoostRegressor(RegressorMixin, BaseEstimator):
    """Componentwise boosting with P-spline base learners (boosted additive model).

    Each base learner is a penalized cubic B-spline (P-spline) in one
    feature, with its smoothing fixed so it has ``df`` degrees of freedom.
    At every step all base learners are fitted to the current residuals and
    only the best one is added, shrunk by ``learning_rate``. Stopping early
    both selects features and chooses how wiggly each function is: a
    function that keeps being selected accumulates flexibility. Schmid and
    Hothorn showed this fits additive models as well as a GAM with
    smoothing parameters chosen per feature, and works with more features
    than samples. The number of steps is chosen by K-fold cross-validation.

    This is ``gamboost`` with ``bbs`` base learners in the R package mboost.
    Prefer it to a GAM when there are many features, some irrelevant.

    Parameters
    ----------
    n_knots : int, default=20
        Interior knots per feature (mboost's default).
    df : float, default=4.0
        Degrees of freedom of each base learner (mboost's default).
    max_iter : int, default=1000
        Maximum number of iterations.
    learning_rate : float, default=0.1
        Shrinkage applied to each boosting step.
    cv : int or cross-validation generator, default=5
        Number of cross-validation folds.

    Attributes
    ----------
    n_iter_ : int
        Number of iterations run.
    selected_ : ndarray of int
        Feature chosen at each step.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    aspective.linear_model.PSplineGAMRegressor : The vanilla model it is benchmarked against.

    References
    ----------
    M. Schmid and T. Hothorn. Boosting additive models using component-wise
    P-Splines. Computational Statistics & Data Analysis, 53(2):298-311, 2008.

    Examples
    --------
    >>> from aspective.linear_model import PSplineBoostRegressor
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = PSplineBoostRegressor().fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([201.7,  78. ])
    >>> round(reg.score(X, y), 2)
    0.54
    """

    _parameter_constraints = {
        "n_knots": [Interval(Integral, 2, None, closed="left")],
        "df": [Interval(Real, 1, None, closed="left")],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "learning_rate": [Interval(Real, 0, 1, closed="right")],
        "cv": ["cv_object"],
    }

    def __init__(self, n_knots=20, df=4.0, max_iter=1000, learning_rate=0.1, cv=5):
        self.n_knots = n_knots
        self.df = df
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.cv = cv

    def _learners(self, X):
        """Per feature: spline transformer, column means and the hat-map coefficients."""
        learners = []
        for j in range(X.shape[1]):
            x = X[:, [j]]
            if np.ptp(x) <= 1e-12:
                learners.append(None)
                continue
            n_unique = len(np.unique(x))
            spline = SplineTransformer(
                n_knots=min(self.n_knots + 2, max(n_unique, 2)),
                degree=3,
                knots="uniform",
                extrapolation="constant",
            ).fit(x)
            B = spline.transform(x)
            center = B.mean(axis=0)
            B = B - center
            k = B.shape[1]
            D = np.diff(np.eye(k), n=2, axis=0)
            P = D.T @ D
            BtB = B.T @ B
            lam = _df_lambda(BtB, P, self.df)
            A = np.linalg.solve(
                BtB + lam * P + 1e-8 * max(np.trace(BtB) / k, 1e-12) * np.eye(k), B.T
            )
            learners.append((spline, center, A, B))
        return learners

    def _path(self, X, y, n_steps, X_eval=None):
        learners = self._learners(X)
        y_mean = y.mean()
        r = y - y_mean
        coefs = [None if lr is None else np.zeros(lr[2].shape[0]) for lr in learners]
        selected = []
        preds = None
        if X_eval is not None:
            B_eval = [
                None if lr is None else lr[0].transform(X_eval[:, [j]]) - lr[1]
                for j, lr in enumerate(learners)
            ]
            preds = np.empty((n_steps + 1, len(X_eval)))
            preds[0] = y_mean
        # All base learners at once, padded to the largest basis: coefficients
        # a_j = A_j r and RSS_j = r'r - 2 (B_j' r) . a_j + a_j' B_j'B_j a_j.
        active = [j for j, lr in enumerate(learners) if lr is not None]
        k_max = max((learners[j][2].shape[0] for j in active), default=0)
        A_all = np.zeros((len(active), k_max, len(r)))
        Bt_all = np.zeros((len(active), k_max, len(r)))
        G_all = np.zeros((len(active), k_max, k_max))
        for i, j in enumerate(active):
            A, B = learners[j][2], learners[j][3]
            k = A.shape[0]
            A_all[i, :k], Bt_all[i, :k], G_all[i, :k, :k] = A, B.T, B.T @ B
        A_all = A_all.reshape(len(active) * k_max, -1)
        Bt_all = Bt_all.reshape(len(active) * k_max, -1)
        for m in range(n_steps):
            best_j = -1
            if active:
                a = (A_all @ r).reshape(len(active), k_max)
                bt = (Bt_all @ r).reshape(len(active), k_max)
                rss = (
                    r @ r
                    - 2 * np.einsum("ik,ik->i", bt, a)
                    + np.einsum("ik,ikl,il->i", a, G_all, a)
                )
                i = int(np.argmin(rss))
                best_j = active[i]
                best_a = a[i, : learners[best_j][2].shape[0]]
            if best_j < 0:
                if preds is not None:
                    preds[m + 1 :] = preds[m]
                break
            step = self.learning_rate * best_a
            coefs[best_j] += step
            r -= learners[best_j][3] @ step
            selected.append(best_j)
            if preds is not None:
                preds[m + 1] = preds[m] + B_eval[best_j] @ step
        return learners, coefs, y_mean, selected, preds

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        folds = list(check_cv(self.cv).split(X, y))

        def path(train, X_eval):
            return self._path(X[train], y[train], self.max_iter, X_eval=X_eval)[4]

        self.n_iter_, self.cv_mse_ = _cv_steps(path, X, y, self.max_iter, folds)
        self._learners_, self._coefs, self._y_mean, selected, _ = self._path(X, y, self.n_iter_)
        self.selected_ = np.array(selected, dtype=np.intp)
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        out = np.full(len(X), self._y_mean)
        for j, (lr, c) in enumerate(zip(self._learners_, self._coefs, strict=True)):
            if lr is not None and np.any(c):
                out += (lr[0].transform(X[:, [j]]) - lr[1]) @ c
        return out
