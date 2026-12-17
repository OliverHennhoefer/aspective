"""Fuzzy support vector machines (Lin & Wang, IEEE Transactions on Neural Networks 2002)."""

from numbers import Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


class FuzzySVC(ClassifierMixin, BaseEstimator):
    """SVM in which each sample's penalty is scaled by its class membership.

    An SVM charges every training point the same penalty ``C`` for violating
    the margin, so outliers and mislabelled points pull the boundary as hard
    as typical ones. The fuzzy SVM gives each point a membership ``s_i`` in
    its class and minimizes ``||w||^2 / 2 + C sum_i s_i xi_i``, so points
    with low membership may be misclassified cheaply. Lin and Wang's
    membership falls linearly with the distance to the class mean::

        s_i = 1 - ||x_i - mean_c|| / (r_c + delta)

    with ``r_c`` the largest such distance in the class and ``delta`` a
    small constant that keeps every membership positive. The problem is the
    SVM dual with per-sample bounds ``0 <= alpha_i <= s_i C``, solved here by
    :class:`sklearn.svm.SVC` with ``sample_weight = s_i``.

    Prefer it to an SVM when the training data contain outliers or label
    noise far from the class centres.

    Parameters
    ----------
    C : float, default=1.0
        Regularization parameter of the SVM.
    gamma : {"scale", "auto"} or float, default="scale"
        RBF kernel width, as in :class:`sklearn.svm.SVC`.
    delta : float, default=1e-3
        Added to each class radius, relative to the radius.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    memberships_ : ndarray of shape (n_samples,)
        Fuzzy membership of each training sample, its weight in the SVM.
    svc_ : sklearn.svm.SVC
        The SVM fitted with the memberships as sample weights.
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
    C.-F. Lin and S.-D. Wang. Fuzzy Support Vector Machines. IEEE
    Transactions on Neural Networks, 13(2):464-471, 2002.

    Examples
    --------
    >>> from aspective.svm import FuzzySVC
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = FuzzySVC().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.97
    """

    _parameter_constraints = {
        "C": [Interval(Real, 0, None, closed="neither")],
        "gamma": [StrOptions({"scale", "auto"}), Interval(Real, 0, None, closed="neither")],
        "delta": [Interval(Real, 0, None, closed="neither")],
    }

    def __init__(self, C=1.0, gamma="scale", delta=1e-3):
        self.C = C
        self.gamma = gamma
        self.delta = delta

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        s = np.ones(len(X))
        for c in range(len(self.classes_)):
            mask = y_idx == c
            d = np.linalg.norm(X[mask] - X[mask].mean(axis=0), axis=1)
            r = d.max()
            if r > 0:
                s[mask] = 1.0 - d / (r * (1.0 + self.delta))
        self.memberships_ = s
        self.svc_ = SVC(C=self.C, gamma=self.gamma).fit(X, y_idx, sample_weight=s)
        return self

    def decision_function(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return self.svc_.decision_function(X)

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return self.classes_[self.svc_.predict(X)]
