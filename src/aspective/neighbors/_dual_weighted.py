"""Dual distance-weighted k-nearest neighbours (Gou, Luo & Xiong, CSEEE 2011)."""

import numpy as np
from sklearn.neighbors import NearestNeighbors

from ._knn_variants import _KNNBase


class DualWeightedKNNClassifier(_KNNBase):
    """k-NN with Gou's dual distance weights.

    Majority voting lets the farthest of the k neighbours count as much as
    the nearest, so results depend strongly on k. Dudani weights the i-th
    nearest neighbour by ``(d_k - d_i) / (d_k - d_1)``; the dual weighted
    rule multiplies this by a second factor::

        w_i = (d_k - d_i) / (d_k - d_1) * (d_k + d_1) / (d_k + d_i)

    which lowers the weights of all but the nearest neighbour further, so
    larger neighbourhoods hurt less. All weights are 1 when ``d_k = d_1``.

    Prefer it to k-NN when k is large or not tuned.

    ``predict_proba`` is the share of the weighted vote of each class.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of nearest neighbours.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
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
    J. Gou, M. Luo and T. Xiong. Improving K-Nearest Neighbor Rule with Dual
    Weighted Voting for Pattern Classification. In Computer Science for
    Environmental Engineering and EcoInformatics, Communications in Computer
    and Information Science 159, 118-123, Springer, 2011.

    Examples
    --------
    >>> from aspective.neighbors import DualWeightedKNNClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = DualWeightedKNNClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    def fit(self, X, y):
        X = self._fit_common(X, y)
        self._nn = NearestNeighbors().fit(X)
        self._k = min(self.n_neighbors, len(X))
        return self

    def predict_proba(self, X):
        X = self._check(X)
        d, idx = self._nn.kneighbors(X, n_neighbors=self._k)
        d1, dk = d[:, :1], d[:, -1:]
        span = dk - d1
        with np.errstate(divide="ignore", invalid="ignore"):
            w = (dk - d) / span * (dk + d1) / (dk + d)
        w = np.where(span > 0, w, 1.0)
        w[:, 0] = 1.0  # the nearest neighbour always has weight 1
        votes = np.zeros((len(X), len(self.classes_)))
        np.add.at(votes, (np.arange(len(X))[:, None], self._y[idx]), w)
        return votes / votes.sum(axis=1, keepdims=True)
