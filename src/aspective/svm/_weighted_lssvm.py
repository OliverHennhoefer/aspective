"""Weighted LS-SVM regression (Suykens, De Brabanter, Lukas & Vandewalle, Neurocomputing 2002)."""

from numbers import Integral, Real

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.validation import check_is_fitted, validate_data

from .._utils import _grid


def _hampel(r, c1, c2):
    a = np.abs(r)
    return np.where(a <= c1, 1.0, np.where(a <= c2, (c2 - a) / (c2 - c1), 1e-4))


class WeightedLSSVR(RegressorMixin, BaseEstimator):
    """Weighted LS-SVM regression: one robust reweighting of an LS-SVM fit.

    LS-SVM regression is kernel ridge regression with an unpenalized bias:
    a squared loss on every residual, so a few outliers can pull the fit far
    off. Suykens et al. robustify it in one step. They fit the unweighted
    LS-SVM, take its residuals ``e_k = alpha_k / C``, estimate their scale
    robustly as ``s = 1.483 MAD(e)``, and refit with each squared residual
    weighted by Hampel's weight of ``e_k / s``: 1 up to ``c1 = 2.5``,
    falling linearly to 0 at ``c2 = 3``, and ``1e-4`` beyond. The
    regularization of the unweighted fit is chosen from ``Cs`` by exact
    leave-one-out mean squared error from one eigendecomposition of the
    kernel matrix, and reused for the weighted fit; the target is
    standardized internally.

    Prefer it to SVR or kernel ridge regression when the targets contain
    outliers; the n x n kernel matrix must fit in memory.

    Parameters
    ----------
    gamma : {"scale"} or float, default="scale"
        RBF kernel width; "scale" is ``1 / (n_features * X.var())``.
    Cs : int or array-like of float, default=11
        Candidate regularization values, or how many to space log-uniformly
        from 0.01 to 1000. The best by leave-one-out error is used.
    c1, c2 : float, default=2.5, 3.0
        Hampel weight cut-offs, in robust standard deviations.

    Attributes
    ----------
    C_ : float
        The chosen regularization parameter.
    weights_ : ndarray of shape (n_samples,)
        Hampel weight of each training sample.
    dual_coef_ : ndarray of shape (n_samples,)
        Coefficients of the kernel expansion of the weighted fit.
    intercept_ : float
        Independent term of the linear model.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.svm.SVR : The vanilla model it is benchmarked against.

    References
    ----------
    J. A. K. Suykens, J. De Brabanter, L. Lukas and J. Vandewalle. Weighted
    least squares support vector machines: robustness and sparse
    approximation. Neurocomputing, 48(1-4):85-105, 2002.

    Examples
    --------
    >>> from aspective.svm import WeightedLSSVR
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = WeightedLSSVR().fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([213.9,  80.3])
    >>> round(reg.score(X, y), 2)
    0.58
    """

    _parameter_constraints = {
        "gamma": [StrOptions({"scale"}), Interval(Real, 0, None, closed="neither")],
        "Cs": [Interval(Integral, 1, None, closed="left"), "array-like"],
        "c1": [Interval(Real, 0, None, closed="neither")],
        "c2": [Interval(Real, 0, None, closed="neither")],
    }

    def __init__(self, gamma="scale", Cs=11, c1=2.5, c2=3.0):
        self.gamma = gamma
        self.Cs = Cs
        self.c1 = c1
        self.c2 = c2

    def fit(self, X, y):
        self._validate_params()
        if self.c2 <= self.c1:
            raise ValueError("c2 must be larger than c1.")
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        n = len(X)
        self._y_mean = y.mean()
        y_std = y.std()
        self._y_scale = y_std if y_std > 0 else 1.0
        t = (y - self._y_mean) / self._y_scale
        if self.gamma == "scale":
            var = X.var()
            self._gamma = 1.0 / (X.shape[1] * var) if var > 0 else 1.0
        else:
            self._gamma = float(self.gamma)
        K = rbf_kernel(X, gamma=self._gamma)
        lam, Q = eigh(K, driver="evd", check_finite=False)
        lam = np.maximum(lam, 0.0)
        Qt1, Qtt, Q2 = Q.sum(axis=0), Q.T @ t, np.square(Q)
        Cs = _grid(self.Cs, -2, 3)
        D = 1.0 / (lam[:, None] + 1.0 / Cs[None, :])
        D_Qt1 = D * Qt1[:, None]
        D_Qtt = D * Qtt[:, None]
        A1 = Q @ D_Qt1
        AT = Q @ D_Qtt
        s_all = Qt1 @ D_Qt1
        b_all = (Qt1 @ D_Qtt) / s_all
        alpha_all = AT - A1 * b_all[None, :]
        diag_all = Q2 @ D - A1**2 / s_all[None, :]
        press_all = np.mean((alpha_all / diag_all) ** 2, axis=0)
        best_i = int(np.argmin(press_all))
        C = float(Cs[best_i])
        alpha, b = alpha_all[:, best_i], float(b_all[best_i])
        e = alpha / C
        mad = np.median(np.abs(e - np.median(e)))
        scale = 1.483 * mad
        v = _hampel(e / scale, self.c1, self.c2) if scale > 0 else np.ones(n)
        if np.any(v < 1.0):
            # In-place Cholesky with Schur complement for the unpenalized bias.
            K.flat[:: n + 1] += 1.0 / (C * v)
            cf = cho_factor(K, lower=True, overwrite_a=True, check_finite=False)
            m1t = cho_solve(cf, np.column_stack([np.ones(n), t]), check_finite=False)
            b = float(m1t[:, 1].sum() / m1t[:, 0].sum())
            alpha = m1t[:, 1] - b * m1t[:, 0]
        self.C_, self.weights_ = C, v
        self.intercept_, self.dual_coef_ = b, alpha
        self._X = X
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        f = rbf_kernel(X, self._X, gamma=self._gamma) @ self.dual_coef_ + self.intercept_
        return f * self._y_scale + self._y_mean
