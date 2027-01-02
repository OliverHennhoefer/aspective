"""Least-squares support vector machines (Suykens & Vandewalle, Neural Processing Letters 1999)."""

from numbers import Integral, Real

import numpy as np
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from .._utils import _grid


class LSSVC(ClassifierMixin, BaseEstimator):
    """Least-squares SVM with the regularization chosen by exact leave-one-out.

    The SVM's hinge loss makes training a quadratic program and leaves C to
    be tuned by repeated refits. The LS-SVM replaces it with a squared error
    on the targets +1/-1 and equality constraints, so training solves one
    linear system ``[[0, 1'], [1, K + I / C]] [b; alpha] = [0; y]``. One
    eigendecomposition of the kernel matrix then gives the solution for
    every C, and the leave-one-out residuals in closed form (Cawley and
    Talbot), so C is chosen from ``Cs`` by exact leave-one-out error at
    the cost of a single fit. More than two classes are handled one versus
    rest, sharing the decomposition.

    Prefer it to an RBF SVM with C tuned by cross-validation on small and
    medium data sets, where the n x n kernel matrix fits in memory: the
    model selection is exact rather than a 3-fold estimate. Every training
    point is a support vector, so prediction costs O(n) per query.

    Parameters
    ----------
    gamma : {"scale"} or float, default="scale"
        RBF kernel width; "scale" is ``1 / (n_features * X.var())``, as in
        ``sklearn.svm.SVC``.
    Cs : int or array-like of float, default=11
        Candidate regularization values, or how many to space log-uniformly
        from 0.01 to 1000. The best by leave-one-out error is used.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    C_ : float
        Value chosen by leave-one-out error.
    loo_errors_ : ndarray of shape (len(Cs),)
        Leave-one-out error rate of each ``C``.
    dual_coef_ : ndarray of shape (n_samples, n_outputs)
        Coefficients of the kernel expansion.
    intercept_ : ndarray of shape (n_outputs,)
        Independent term of the linear model.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.svm.SVC : The vanilla model it is benchmarked against.

    References
    ----------
    J. A. K. Suykens and J. Vandewalle. Least Squares Support Vector Machine
    Classifiers. Neural Processing Letters, 9(3):293-300, 1999.
    G. C. Cawley and N. L. C. Talbot. Fast exact leave-one-out
    cross-validation of sparse least-squares support vector machines.
    Neural Networks, 17(10):1467-1475, 2004.

    Examples
    --------
    >>> from aspective.svm import LSSVC
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = LSSVC().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.99
    """

    _parameter_constraints = {
        "gamma": [StrOptions({"scale"}), Interval(Real, 0, None, closed="neither")],
        "Cs": [Interval(Integral, 1, None, closed="left"), "array-like"],
    }

    def __init__(self, gamma="scale", Cs=11):
        self.gamma = gamma
        self.Cs = Cs

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n, m = len(X), len(self.classes_)
        if self.gamma == "scale":
            var = X.var()
            self._gamma = 1.0 / (X.shape[1] * var) if var > 0 else 1.0
        else:
            self._gamma = float(self.gamma)
        # For binary classification the two one-vs-rest columns are negatives of each other.
        if m == 2:
            Y_solve = np.where(y_idx == 1, 1.0, -1.0)[:, None]
        else:
            Y_solve = -np.ones((n, m))
            Y_solve[np.arange(n), y_idx] = 1.0
        K = rbf_kernel(X, gamma=self._gamma)
        lam, Q = eigh(K, driver="evd", overwrite_a=True, check_finite=False)
        lam = np.maximum(lam, 0.0)
        Qt1, QtY, Q2 = Q.sum(axis=0), Q.T @ Y_solve, np.square(Q)
        best = None
        errors = []
        for C in _grid(self.Cs, -2, 3):
            d = 1.0 / (lam + 1.0 / C)
            d_qt1 = d * Qt1
            a1 = Q @ d_qt1  # A^-1 1
            aY = Q @ (d[:, None] * QtY)  # A^-1 Y
            s = Qt1 @ d_qt1
            b = (d_qt1 @ QtY) / s
            alpha = aY - a1[:, None] * b
            diag = Q2 @ d - a1**2 / s
            loo = Y_solve - alpha / diag[:, None]
            pred = (loo[:, 0] > 0).astype(int) if m == 2 else self._decide(loo)
            wrong = np.mean(pred != y_idx)
            sq = np.mean((Y_solve - loo) ** 2)
            errors.append(wrong)
            if best is None or (wrong, sq) < best[0]:
                best = ((wrong, sq), C, alpha, b)
        _, self.C_, alpha, b = best
        if m == 2:
            alpha = np.column_stack([-alpha[:, 0], alpha[:, 0]])
            b = np.array([-b[0], b[0]])
        self.dual_coef_, self.intercept_ = alpha, b
        self.loo_errors_ = np.array(errors)
        self._X = X
        return self

    @staticmethod
    def _decide(F):
        return (F[:, 0] < 0).astype(int) if F.shape[1] == 1 else np.argmax(F, axis=1)

    def decision_function(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        F = rbf_kernel(X, self._X, gamma=self._gamma) @ self.dual_coef_ + self.intercept_
        return F[:, 1] if F.shape[1] == 2 else F

    def predict(self, X):
        F = self.decision_function(X)
        if F.ndim == 1:
            return (
                self.classes_[(F > 0).astype(int)]
                if len(self.classes_) == 2
                else self.classes_[:1].repeat(len(F))
            )
        return self.classes_[np.argmax(F, axis=1)]
