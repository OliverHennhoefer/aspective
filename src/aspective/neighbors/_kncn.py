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
    J. S. Sánchez, F. Pla and F. J. Ferri. On the use of neighbourhood-based
    non-parametric classifiers. Pattern Recognition Letters, 18(11-13):
    1179-1186, 1997.

    Examples
    --------
    >>> from aspective.neighbors import KNCNClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = KNCNClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.97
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
