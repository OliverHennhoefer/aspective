"""Nearest-neighbour outlier detectors: RBDA.

All score a training point against the other training points (a point is not
its own neighbour) and a new point against the whole training set.
"""

from numbers import Integral

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.validation import check_is_fitted, validate_data

from ._base import BaseDetector

_TINY = 1e-12


def _check_positive_int(value, name):
    if not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


class _NeighborDetector(BaseDetector):
    def _fit_neighbors(self, X, k):
        """k nearest neighbours of every training point, itself excluded."""
        if len(X) < 2:
            raise ValueError(f"{type(self).__name__} needs at least 2 samples.")
        k = min(k, len(X) - 1)
        self._X = X
        self._nn = NearestNeighbors().fit(X)
        dist, idx = self._nn.kneighbors(X, n_neighbors=k + 1)
        own = idx == np.arange(len(X))[:, None]
        # Drop the point itself, or one of its exact duplicates, which is equivalent.
        drop = np.where(own.any(axis=1), np.argmax(own, axis=1), k)
        keep = np.ones_like(idx, dtype=bool)
        keep[np.arange(len(X)), drop] = False
        return dist[keep].reshape(len(X), k), idx[keep].reshape(len(X), k), k

    def _validate(self, X, reset):
        return validate_data(self, X, reset=reset, dtype=[np.float64, np.float32])


class RBDADetector(_NeighborDetector):
    """Rank-based detection: how far down its neighbours' lists a point ranks.

    Density-based detectors compare distances, which mislead where clusters
    of different density meet. RBDA uses ranks: for each of x's k nearest
    neighbours ``p``, it asks where x ranks among ``p``'s neighbours, and
    averages these ranks. A point inside a cluster ranks high for its
    neighbours; an outlier's neighbours have many closer points, so it
    ranks low, however dense or sparse the cluster.

    Ranks are counted among each training point's ``max_rank`` nearest
    neighbours; a point farther away than all of them ranks ``max_rank + 1``.

    Follows PyOD's detector API: ``decision_function`` returns higher scores
    for more anomalous points.

    Parameters
    ----------
    n_neighbors : int, default=20
        Number of nearest neighbours.
    max_rank : int, default=1000
        Ranks beyond this are clipped to ``max_rank + 1``.
    contamination : float in (0, 0.5], default=0.1
        Expected proportion of outliers; sets ``threshold_``.

    Attributes
    ----------
    decision_scores_ : ndarray of shape (n_samples,)
        Outlier scores of the training data; higher is more anomalous.
    threshold_ : float
        Score above which a sample is labelled an outlier.
    labels_ : ndarray of shape (n_samples,)
        Labels of the training data: 0 for inliers, 1 for outliers.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.neighbors.LocalOutlierFactor : The vanilla model it is benchmarked against.

    References
    ----------
    H. Huang, K. Mehrotra and C. K. Mohan. Rank-based outlier detection.
    Journal of Statistical Computation and Simulation, 83(3):518-531, 2013.

    Examples
    --------
    >>> from aspective.anomaly import RBDADetector
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = np.r_[rng.normal(size=(200, 2)), [[6.0, 6.0], [-6.0, 5.0]]]
    >>> detector = RBDADetector(contamination=0.01).fit(X)
    >>> detector.predict([[0.0, 0.0], [6.0, 6.0]])
    array([0, 1])
    """

    def __init__(self, n_neighbors=20, max_rank=1000, contamination=0.1):
        super().__init__(contamination=contamination)
        self.n_neighbors = n_neighbors
        self.max_rank = max_rank

    def fit(self, X, y=None):
        X = self._validate(X, reset=True)
        _check_positive_int(self.n_neighbors, "n_neighbors")
        _check_positive_int(self.max_rank, "max_rank")
        self._set_n_classes(y)
        m = max(self.max_rank, self.n_neighbors)
        dist, idx, m = self._fit_neighbors(X, m)
        self._sorted = dist  # each training point's distances to its m nearest, ascending
        self.n_neighbors_ = k = min(self.n_neighbors, m)
        # Rank of training point i in the list of its neighbour p: position of i in p's list.
        n = len(X)
        ranks = np.empty((n, k))
        for j in range(k):
            p = idx[:, j]
            d_ip = dist[:, j]
            ranks[:, j] = self._rank(p, d_ip)
        self.decision_scores_ = ranks.mean(axis=1)
        self._process_decision_scores()
        return self

    def _rank(self, p, d):
        # 1 + number of p's neighbours strictly closer than d (ties count once).
        lists = self._sorted[p]
        return 1 + np.sum(lists < d[:, None] - 1e-12, axis=1)

    def decision_function(self, X):
        check_is_fitted(self, "_sorted")
        X = self._validate(X, reset=False)
        dist, idx = self._nn.kneighbors(X, n_neighbors=self.n_neighbors_)
        ranks = np.column_stack(
            [self._rank(idx[:, j], dist[:, j]) for j in range(self.n_neighbors_)]
        )
        return ranks.mean(axis=1)
