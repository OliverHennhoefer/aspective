"""The Dantzig selector (Candès & Tao, Annals of Statistics 2007)."""

from numbers import Integral

import numpy as np
from scipy.optimize import linprog
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import KFold
from sklearn.utils._param_validation import Interval
from sklearn.utils.validation import check_is_fitted, validate_data


def _dantzig(G, c, lam):
    """argmin ||b||_1 subject to ||c - G b||_inf <= lam, as a linear program in (b+, b-)."""
    p = len(c)
    A = np.block([[G, -G], [-G, G]])
    b = np.r_[lam + c, lam - c]
    res = linprog(np.ones(2 * p), A_ub=A, b_ub=b, bounds=(0, None), method="highs")
    if res.status != 0:
        return None
    return res.x[:p] - res.x[p:]


def _centre(X, y):
    xm, ym = X.mean(axis=0), y.mean()
    Xc, yc = X - xm, y - ym
    return Xc, yc, xm, ym


class DantzigSelectorCV(RegressorMixin, BaseEstimator):
    """Linear regression by the Dantzig selector, with the bound chosen by cross-validation.

    The lasso penalizes the residual sum of squares by the l1 norm. The
    Dantzig selector instead finds the coefficients of smallest l1 norm
    whose residual is nearly uncorrelated with every feature::

        min ||beta||_1  subject to  ||X'(y - X beta)||_inf <= lambda

    a linear program. Candès and Tao showed it recovers sparse coefficients
    with nearly ideal error even when there are more features than samples.
    Its solution path is close to the lasso's but not the same, and it can
    differ where features are correlated. The bound ``lambda`` is chosen from
    a geometric grid below ``||X'y||_inf`` by K-fold cross-validated squared
    error, and the model is refit on all data.

    Inputs should be on a common scale (for example standardized), because
    the constraint treats all features alike.

    Parameters
    ----------
    n_lambdas : int, default=20
        Size of the grid, which spans ``||X'y||_inf`` down to a thousandth of it.
    cv : int, default=5
        Number of folds.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Coefficients of the features, on their original scale.
    intercept_ : float
        Independent term of the linear model.
    lambda_ : float
        Selected bound, on the scale of ``X'y`` for the full data.
    lambdas_ : ndarray of shape (n_lambdas,)
        Grid, as fractions of ``||X'y||_inf``.
    cv_errors_ : ndarray of shape (n_lambdas,)
        Mean cross-validated squared error of each grid point.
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
    E. Candès and T. Tao. The Dantzig selector: Statistical estimation when
    p is much larger than n. The Annals of Statistics, 35(6):2313-2351, 2007.

    Examples
    --------
    >>> from aspective.linear_model import DantzigSelectorCV
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = DantzigSelectorCV().fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([204.1,  70.5])
    >>> round(reg.score(X, y), 2)
    0.51
    """

    _parameter_constraints = {
        "n_lambdas": [Interval(Integral, 1, None, closed="left")],
        "cv": [Interval(Integral, 2, None, closed="left")],
    }

    def __init__(self, n_lambdas=20, cv=5):
        self.n_lambdas = n_lambdas
        self.cv = cv

    def _path_fit(self, X, y, fracs):
        Xc, yc, xm, ym = _centre(X, y)
        G, c = Xc.T @ Xc, Xc.T @ yc
        top = np.abs(c).max()
        coefs = []
        for f in fracs:
            beta = _dantzig(G, c, f * top) if top > 0 else np.zeros(len(c))
            coefs.append(np.zeros(len(c)) if beta is None else beta)
        return np.array(coefs), xm, ym, top

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        n = len(y)
        fracs = np.logspace(0, -3, self.n_lambdas)
        n_folds = min(self.cv, n)
        errors = np.zeros(len(fracs))
        if n_folds >= 2:
            for train, test in KFold(n_folds, shuffle=True, random_state=0).split(X):
                coefs, xm, ym, _ = self._path_fit(X[train], y[train], fracs)
                pred = (X[test] - xm) @ coefs.T + ym
                errors += ((pred - y[test][:, None]) ** 2).mean(axis=0)
            errors /= n_folds
        best = int(np.argmin(errors))
        coefs, xm, ym, top = self._path_fit(X, y, fracs[best : best + 1])
        self.coef_ = coefs[0]
        self.intercept_ = float(ym - xm @ self.coef_)
        self.lambda_ = float(fracs[best] * top)
        self.lambdas_ = fracs
        self.cv_errors_ = errors
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return X @ self.coef_ + self.intercept_
