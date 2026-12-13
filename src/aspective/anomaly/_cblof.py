"""Cluster-based local outlier factor (He, Xu & Deng, Pattern Recognition Letters 2003)."""

from numbers import Integral, Real

import numpy as np
from sklearn.cluster import KMeans
from sklearn.utils.validation import check_is_fitted, validate_data

from ._base import BaseDetector


class CBLOFDetector(BaseDetector):
    """Cluster-based local outlier factor (CBLOF).

    LOF judges each point by its own few neighbours. CBLOF judges it by the
    cluster structure of the whole data: the data are clustered, clusters
    are split into large and small ones, and a point's score is the size of
    its cluster times its distance to that cluster's centre if the cluster
    is large, or to the nearest large cluster's centre if it is small. The
    split puts clusters, largest first, in the large group until they hold
    ``alpha`` of the data or the next cluster is ``beta`` times smaller.
    Small clusters of outliers, which LOF can see as dense, are measured
    from the large clusters. Clusters come from k-means, as in PyOD, where
    the paper used the Squeezer algorithm for categorical data.

    The size weighting is the paper's. Amer and Goldstein (2012) found it
    can rank small outlying clusters below points of large ones, and PyOD
    turns it off by default; ``use_weights=False`` scores by distance alone.

    Prefer it to LOF when outliers form small groups of their own.

    Follows PyOD's detector API: ``decision_function`` returns higher scores
    for more anomalous points.

    Parameters
    ----------
    n_clusters : int, default=8
    alpha : float in (0.5, 1), default=0.9
    beta : float > 1, default=5
    use_weights : bool, default=True
        Multiply distances by cluster size, as in the paper.
    random_state : int, RandomState instance or None, default=None
    contamination : float in (0, 0.5], default=0.1

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
    cluster_sizes_ : ndarray of shape (n_clusters,)
    large_clusters_ : ndarray of int
    decision_scores_ : ndarray of shape (n_samples,)
    threshold_ : float
    labels_ : ndarray of shape (n_samples,)

    References
    ----------
    Z. He, X. Xu and S. Deng. Discovering cluster-based local outliers.
    Pattern Recognition Letters, 24(9-10):1641-1650, 2003.
    """

    def __init__(
        self,
        n_clusters=8,
        alpha=0.9,
        beta=5.0,
        use_weights=True,
        random_state=None,
        contamination=0.1,
    ):
        super().__init__(contamination=contamination)
        self.use_weights = use_weights
        self.n_clusters = n_clusters
        self.alpha = alpha
        self.beta = beta
        self.random_state = random_state

    def fit(self, X, y=None):
        X = validate_data(self, X, dtype=[np.float64, np.float32])
        if not isinstance(self.n_clusters, Integral) or self.n_clusters < 1:
            raise ValueError("n_clusters must be a positive integer.")
        if not (isinstance(self.alpha, Real) and 0.5 < self.alpha < 1):
            raise ValueError("alpha must be in (0.5, 1).")
        if not (isinstance(self.beta, Real) and self.beta > 1):
            raise ValueError("beta must be greater than 1.")
        self._set_n_classes(y)
        k = min(self.n_clusters, len(X))
        km = KMeans(n_clusters=k, n_init=10, random_state=self.random_state).fit(X)
        sizes = np.bincount(km.labels_, minlength=k).astype(float)
        order = np.argsort(-sizes, kind="stable")
        sorted_sizes = sizes[order]
        cum = np.cumsum(sorted_sizes)
        b = k
        for i in range(k - 1):
            if cum[i] >= self.alpha * len(X) or sorted_sizes[i] >= self.beta * max(
                sorted_sizes[i + 1], 1e-12
            ):
                b = i + 1
                break
        self.cluster_centers_ = km.cluster_centers_
        self.cluster_sizes_ = sizes
        self.large_clusters_ = np.sort(order[:b])
        self._kmeans = km
        self.decision_scores_ = self._score(X, km.labels_)
        self._process_decision_scores()
        return self

    def _score(self, X, labels):
        d = np.sqrt(((X[:, None, :] - self.cluster_centers_[None, :, :]) ** 2).sum(axis=2))
        large = np.zeros(len(self.cluster_centers_), dtype=bool)
        large[self.large_clusters_] = True
        own = d[np.arange(len(X)), labels]
        nearest_large = d[:, large].min(axis=1)
        dist = np.where(large[labels], own, nearest_large)
        return self.cluster_sizes_[labels] * dist if self.use_weights else dist

    def decision_function(self, X):
        check_is_fitted(self, "decision_scores_")
        X = validate_data(self, X, reset=False, dtype=[np.float64, np.float32])
        return self._score(X, self._kmeans.predict(X))
