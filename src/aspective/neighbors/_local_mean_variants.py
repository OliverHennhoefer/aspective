"""Local mean-based pseudo nearest neighbours (Gou et al., Knowledge-Based Systems 2014)
and local mean k-harmonic nearest centroid neighbours (Mehta et al., Information 2018)."""

import numpy as np

from ._knn_variants import _PerClassBase
from ._lmkncn import _centroid_neighbours


def _local_mean_distances(X, neighbours):
    """Distances from each row of X to the means of its first 1, 2, ..., k neighbours."""
    k = neighbours.shape[1]
    means = np.cumsum(neighbours, axis=1) / np.arange(1, k + 1)[None, :, None]
    return np.linalg.norm(X[:, None, :] - means, axis=2)


class LMPNNClassifier(_PerClassBase):
    """Local mean-based pseudo nearest neighbour classifier (LMPNN).

    The pseudo nearest neighbour rule scores each class by a weighted sum of
    the distances to its k nearest samples, with weights ``1 / j``. LMPNN
    replaces the samples by local means: in each class it takes the query's
    k nearest samples, forms the means of the first 1, 2, ..., k of them, and
    scores the class by::

        d(x, c) = sum_j (1 / j) ||x - m_j(c)||

    The query goes to the class with the smallest score. Local means damp
    single outliers among the neighbours, and the weights let the nearest
    means count most. With ``n_neighbors=1`` it is the 1-NN rule.

    Prefer it to k-NN with small training sets or outliers among the
    neighbours.

    ``predict_proba`` is a soft-min of the class scores, which preserves the
    ranking of the classes; it is not calibrated.

    Parameters
    ----------
    n_neighbors : int, default=5
        Neighbours per class.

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
    J. Gou, Y. Zhan, Y. Rao, X. Shen, X. Wang and W. He. Improved pseudo
    nearest neighbor classification. Knowledge-Based Systems, 70:361-375,
    2014.

    Examples
    --------
    >>> from aspective.neighbors import LMPNNClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = LMPNNClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    def _class_scores(self, X):
        out = np.empty((len(X), len(self.classes_)))
        for c, (members, nn, k) in enumerate(self._class_nn):
            idx = nn.kneighbors(X, n_neighbors=k, return_distance=False)
            d = _local_mean_distances(X, members[idx])
            out[:, c] = d @ (1.0 / np.arange(1, k + 1))
        return out


class LMKHNCNClassifier(_PerClassBase):
    """Local mean k-harmonic nearest centroid neighbour classifier (LMKHNCN).

    LMKNCN chooses in each class the query's k nearest centroid neighbours,
    which surround the query, and compares the query with their mean. The
    harmonic variant uses every neighbourhood size at once: it forms the
    means of the first 1, 2, ..., k centroid neighbours and scores the class
    by the harmonic mean of the query's distances to them::

        score(c) = k / sum_j 1 / ||x - m_j(c)||

    The query goes to the class with the smallest score; the harmonic mean
    is dominated by the nearest local means, so the result depends less on
    k. With ``n_neighbors=1`` it is the 1-NN rule.

    Prefer it to k-NN with small training sets, interleaved classes, or an
    uncertain k.

    ``predict_proba`` is a soft-min of the class scores, which preserves the
    ranking of the classes; it is not calibrated.

    Parameters
    ----------
    n_neighbors : int, default=5
        Neighbours per class.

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
    S. Mehta, X. Shen, J. Gou and D. Niu. A New Nearest Centroid Neighbor
    Classifier Based on K Local Means Using Harmonic Mean Distance.
    Information, 9(9):234, 2018.

    Examples
    --------
    >>> from aspective.neighbors import LMKHNCNClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = LMKHNCNClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    def _class_scores(self, X):
        out = np.empty((len(X), len(self.classes_)))
        for c, (members, nn, k) in enumerate(self._class_nn):
            chosen = _centroid_neighbours(members, nn, X, k)
            d = _local_mean_distances(X, members[chosen])
            with np.errstate(divide="ignore"):
                out[:, c] = np.where((d == 0).any(axis=1), 0.0, k / (1.0 / d).sum(axis=1))
        return out
