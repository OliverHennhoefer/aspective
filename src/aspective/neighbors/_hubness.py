"""Hubness-based fuzzy k-NN (Tomašev, Radovanović, Mladenić & Ivanović, IJMLC 2014)."""

from numbers import Integral, Real

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.utils._param_validation import Interval

from ._knn_variants import _KNNBase


class HubnessFuzzyKNNClassifier(_KNNBase):
    """Hubness-based fuzzy k-nearest-neighbour classifier (h-FNN).

    In many dimensions a few training points, hubs, turn up among the
    nearest neighbours of very many others, and a hub whose neighbours
    mostly belong to other classes spreads errors with every vote. h-FNN
    learns from the training set how each point behaves as a neighbour:
    its class membership ``u_c(x_i)`` is the share of the times it occurs
    among the k nearest neighbours of a class-c point, Laplace-smoothed with
    ``alpha``. Points that occur ``threshold`` times or fewer have too
    little evidence, and take the average membership of the points of
    their own class instead (the paper's global estimate). A query sums the
    memberships of its k nearest neighbours.

    Prefer it to k-NN with many features, where hubs form.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of nearest neighbours.
    threshold : int, default=1
        Points occurring at most this often use their class's average
        membership.
    alpha : float, default=1.0
        Laplace smoothing of the occurrence counts.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    memberships_ : ndarray of shape (n_samples, n_classes)
        Class memberships of each training sample, from its reverse neighbours.
    occurrences_ : ndarray of shape (n_samples,)
        How often each training point is among the others' k nearest
        neighbours.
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
    N. Tomašev, M. Radovanović, D. Mladenić and M. Ivanović. Hubness-based
    fuzzy measures for high-dimensional k-nearest neighbor classification.
    International Journal of Machine Learning and Cybernetics, 5(3):445-458,
    2014.

    Examples
    --------
    >>> from aspective.neighbors import HubnessFuzzyKNNClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = HubnessFuzzyKNNClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.97
    """

    _parameter_constraints = {
        **_KNNBase._parameter_constraints,
        "threshold": [Interval(Integral, 0, None, closed="left")],
        "alpha": [Interval(Real, 0, None, closed="neither")],
    }

    def __init__(self, n_neighbors=5, threshold=1, alpha=1.0):
        self.n_neighbors = n_neighbors
        self.threshold = threshold
        self.alpha = alpha

    def fit(self, X, y):
        X = self._fit_common(X, y)
        n, m = len(X), len(self.classes_)
        self._nn = NearestNeighbors().fit(X)
        counts = np.zeros((n, m))
        k = min(self.n_neighbors, n - 1)
        if k >= 1:
            idx = self._nn.kneighbors(X, n_neighbors=k + 1, return_distance=False)
            own = idx == np.arange(n)[:, None]
            drop = np.where(own.any(axis=1), np.argmax(own, axis=1), k)
            keep = np.ones_like(idx, dtype=bool)
            keep[np.arange(n), drop] = False
            idx = idx[keep].reshape(n, k)
            np.add.at(counts, (idx.ravel(), np.repeat(self._y, k)), 1.0)
        occ = counts.sum(axis=1)
        u = (counts + self.alpha) / (occ[:, None] + m * self.alpha)
        rare = occ <= self.threshold
        for c in range(m):
            members = self._y == c
            source = members & ~rare
            fallback = u[source].mean(axis=0) if source.any() else np.eye(m)[c]
            u[members & rare] = fallback
        self.memberships_, self.occurrences_ = u, occ
        return self

    def predict_proba(self, X):
        X = self._check(X)
        k = min(self.n_neighbors, len(self._X))
        idx = self._nn.kneighbors(X, n_neighbors=k, return_distance=False)
        p = self.memberships_[idx].sum(axis=1)
        return p / p.sum(axis=1, keepdims=True)
