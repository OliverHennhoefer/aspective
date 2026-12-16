"""Proximal support vector machines (Fung & Mangasarian, KDD 2001)."""

from numbers import Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


class ProximalSVC(ClassifierMixin, BaseEstimator):
    """Linear proximal SVM: two parallel planes fitted in closed form.

    A linear SVM places a separating plane with the widest margin between
    the classes and needs an iterative solver. The proximal SVM instead
    places two parallel planes ``x'w = gamma +- 1`` around which the points
    of each class cluster, as far apart as possible: it minimizes
    ``nu / 2 ||D(Aw - e gamma) - e||^2 + (||w||^2 + gamma^2) / 2``. Equality
    constraints make this regularized least squares, so training is one
    ``(p + 1) x (p + 1)`` linear system::

        [w; gamma] = (I / nu + E'E)^-1 E'De,   E = [A, -e]

    and points are classified by the sign of ``x'w - gamma``. Training is
    linear in the number of samples. More than two classes are handled one
    versus rest, sharing ``E'E``.

    Prefer it to a linear SVM on large data sets with few features, where
    its training is a single small linear solve.

    Parameters
    ----------
    nu : float, default=1.0
        Weight of the fit against the regularization.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    coef_ : ndarray of shape (n_outputs, n_features)
    intercept_ : ndarray of shape (n_outputs,)

    References
    ----------
    G. Fung and O. L. Mangasarian. Proximal Support Vector Machine
    Classifiers. In Proceedings of the 7th ACM SIGKDD International
    Conference on Knowledge Discovery and Data Mining, 77-86, 2001.
    """

    _parameter_constraints = {"nu": [Interval(Real, 0, None, closed="neither")]}

    def __init__(self, nu=1.0):
        self.nu = nu

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        m = len(self.classes_)
        n, p = X.shape
        E = np.hstack([X, -np.ones((n, 1))])
        if m <= 2:
            D = (2.0 * y_idx - 1.0)[:, None]
        else:
            D = -np.ones((n, m))
            D[np.arange(n), y_idx] = 1.0
        H = np.eye(p + 1) / self.nu + E.T @ E
        sol = np.linalg.solve(H, E.T @ D)
        self.coef_ = sol[:p].T
        self.intercept_ = -sol[p]
        return self

    def decision_function(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        F = X @ self.coef_.T + self.intercept_
        return F[:, 0] if F.shape[1] == 1 else F

    def predict(self, X):
        F = self.decision_function(X)
        if F.ndim == 1:
            return self.classes_[(F > 0).astype(int) if len(self.classes_) == 2 else 0 * (F > 0)]
        return self.classes_[np.argmax(F, axis=1)]
