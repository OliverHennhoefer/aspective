"""Distance to the k-th nearest neighbour (Ramaswamy, Rastogi & Shim, SIGMOD 2000)."""

from sklearn.utils.validation import check_is_fitted

from ._neighbors import _check_positive_int, _NeighborDetector


class KNNDistanceDetector(_NeighborDetector):
    """Outlier score: the distance to the k-th nearest neighbour.

    LOF divides a point's neighbourhood distance by its neighbours' own, so
    a point in a sparse but uniform region scores as normal, and the ratio
    is noisy when neighbourhoods are small. Ramaswamy, Rastogi and Shim
    rank points by the plain distance to their k-th nearest neighbour,
    ``D^k``: a global measure of isolation, with no ratio to estimate. It is
    simple, has one parameter and is a strong baseline in benchmark studies
    of unsupervised outlier detection.

    Prefer it to LOF when outliers are globally far from the data rather
    than locally sparse relative to a dense cluster.

    Follows PyOD's detector API: ``decision_function`` returns higher scores
    for more anomalous points.

    Parameters
    ----------
    n_neighbors : int, default=5
    contamination : float in (0, 0.5], default=0.1

    Attributes
    ----------
    decision_scores_ : ndarray of shape (n_samples,)
    threshold_ : float
    labels_ : ndarray of shape (n_samples,)

    References
    ----------
    S. Ramaswamy, R. Rastogi and K. Shim. Efficient algorithms for mining
    outliers from large data sets. In SIGMOD, pages 427-438, 2000.
    """

    def __init__(self, n_neighbors=5, contamination=0.1):
        super().__init__(contamination=contamination)
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        X = self._validate(X, reset=True)
        _check_positive_int(self.n_neighbors, "n_neighbors")
        self._set_n_classes(y)
        dist, _, self.n_neighbors_ = self._fit_neighbors(X, self.n_neighbors)
        self.decision_scores_ = dist[:, -1]
        self._process_decision_scores()
        return self

    def decision_function(self, X):
        check_is_fitted(self, "decision_scores_")
        X = self._validate(X, reset=False)
        dist, _ = self._nn.kneighbors(X, n_neighbors=self.n_neighbors_)
        return dist[:, -1]
