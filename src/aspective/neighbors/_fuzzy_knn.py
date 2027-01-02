"""Fuzzy k-nearest neighbours (Keller, Gray & Givens, IEEE TSMC 1985)."""

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.neighbors import NearestNeighbors
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


class FuzzyKNNClassifier(ClassifierMixin, BaseEstimator):
    """Fuzzy k-nearest-neighbour classifier.

    Crisp k-NN counts the votes of the k nearest training samples, each
    labelled fully in its class. Fuzzy k-NN softens both sides. Each training
    sample first gets a class membership from its own ``n_init_neighbors``
    nearest neighbours: ``0.51 + 0.49 * n_c / K`` for its labelled class and
    ``0.49 * n_c / K`` for every other class ``c``, so a sample surrounded by
    another class counts less for its own. A new point's membership in each
    class is then the average of its k neighbours' memberships, weighted by
    ``1 / d ** (2 / (m - 1))``, and it is assigned to the class of highest
    membership. The memberships are returned by ``predict_proba``.

    Prefer it to k-NN when the classes overlap or some labels are noisy, and
    when you want graded memberships rather than vote fractions.

    Distances are Euclidean on the features as given; standardize them first
    if their scales differ.

    Parameters
    ----------
    n_neighbors : int, default=5
        Neighbours of a new point.
    n_init_neighbors : int, default=3
        Neighbours that set each training sample's memberships (3 in the
        paper's best setting).
    m : float, default=2.0
        Fuzzifier: the distance weights are ``1 / d ** (2 / (m - 1))``.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    memberships_ : ndarray of shape (n_samples, n_classes)
        Class memberships of the training samples.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.neighbors.KNeighborsClassifier : The vanilla model it is benchmarked against.

    References
    ----------
    J. M. Keller, M. R. Gray and J. A. Givens. A Fuzzy K-Nearest Neighbor
    Algorithm. IEEE Transactions on Systems, Man, and Cybernetics,
    15(4):580-585, 1985.

    Examples
    --------
    >>> from aspective.neighbors import FuzzyKNNClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = FuzzyKNNClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    _parameter_constraints = {
        "n_neighbors": [Interval(Integral, 1, None, closed="left")],
        "n_init_neighbors": [Interval(Integral, 1, None, closed="left")],
        "m": [Interval(Real, 1, None, closed="neither")],
    }

    def __init__(self, n_neighbors=5, n_init_neighbors=3, m=2.0):
        self.n_neighbors = n_neighbors
        self.n_init_neighbors = n_init_neighbors
        self.m = m

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n, n_classes = len(y), len(self.classes_)
        onehot = np.eye(n_classes)[y_idx]
        self._nn = NearestNeighbors().fit(X)
        k_init = min(self.n_init_neighbors, n - 1)
        if k_init >= 1:
            # Each sample's own neighbours, itself excluded.
            idx = self._nn.kneighbors(n_neighbors=k_init, return_distance=False)
            share = onehot[idx].mean(axis=1)
            self.memberships_ = 0.49 * share + 0.51 * onehot
        else:
            self.memberships_ = onehot
        self._X = X
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        k = min(self.n_neighbors, len(self._X))
        dist, idx = self._nn.kneighbors(X, n_neighbors=k)
        exact = dist < 1e-100
        # A point that coincides with training samples takes their memberships.
        hit = exact.any(axis=1)
        weights = np.empty_like(dist)
        if hit.any():
            weights[hit] = exact[hit]
        if (~hit).any():
            d = dist[~hit]
            # Scale each row by its nearest distance to avoid overflow/underflow as m -> 1+.
            weights[~hit] = (d.min(axis=1, keepdims=True) / d) ** (2.0 / (self.m - 1))
        weights /= weights.sum(axis=1, keepdims=True)
        return np.einsum("nk,nkc->nc", weights, self.memberships_[idx])

    def predict(self, X):
        check_is_fitted(self)
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
