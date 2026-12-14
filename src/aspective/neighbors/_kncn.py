"""k-nearest centroid neighbours (Sánchez, Pla & Ferri, Pattern Recognition Letters 1997)."""

import numpy as np
from sklearn.neighbors import NearestNeighbors

from ._knn_variants import _KNNBase


class KNCNClassifier(_KNNBase):
    """k-nearest centroid neighbours classifier (KNCN).

    k-NN takes the k training points nearest to the query, which often all
    lie on one side of it. KNCN chooses neighbours that also surround the
    query: the first is the nearest point, and each next one is the point
    that brings the centroid of the neighbours chosen so far nearest to the
    query. The query takes the majority class of these k centroid
    neighbours. With ``n_neighbors=1`` it is the 1-NN rule.

    Prefer it to k-NN with small training sets or classes that interleave,
    where the neighbours' spread around the query matters.

    Parameters
    ----------
    n_neighbors : int, default=5

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)

    References
    ----------
    J. S. Sánchez, F. Pla and F. J. Ferri. On the use of neighbourhood-based
    non-parametric classifiers. Pattern Recognition Letters, 18(11-13):
    1179-1186, 1997.
    """

    def fit(self, X, y):
        X = self._fit_common(X, y)
        self._nn = NearestNeighbors().fit(X)
        return self

    def predict_proba(self, X):
        X = self._check(X)
        k = min(self.n_neighbors, len(self._X))
        n = len(X)
        rows = np.arange(n)
        chosen = np.empty((n, k), dtype=np.intp)
        total = np.zeros_like(X)
        for j in range(1, k + 1):
            # The centroid (total + x_i) / j is nearest to x where x_i is nearest to j x - total.
            _, idx = self._nn.kneighbors(j * X - total, n_neighbors=j)
            taken = (idx[:, :, None] == chosen[:, None, : j - 1]).any(axis=2)
            pick = idx[rows, np.argmax(~taken, axis=1)]
            chosen[:, j - 1] = pick
            total += self._X[pick]
        votes = np.zeros((n, len(self.classes_)))
        np.add.at(votes, (np.repeat(rows, k), self._y[chosen].ravel()), 1.0)
        return votes / k
