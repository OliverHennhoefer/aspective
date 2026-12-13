"""Connectivity-based outlier factor (Tang, Chen, Fu & Cheung, PAKDD 2002)."""

import numpy as np
from sklearn.utils.validation import check_is_fitted

from ._neighbors import _TINY, _check_positive_int, _NeighborDetector


def _chaining_distance(points):
    """Average chaining distance of ``points[0]`` to the other rows.

    The set-based nearest path (SBN path) starts at ``points[0]`` and keeps
    adding the point nearest to the set built so far; ``costs[i]`` is the
    length of the i-th edge. Earlier edges weigh more.
    """
    m = len(points)  # k + 1
    k = m - 1
    d = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=2))
    in_set = np.zeros(m, dtype=bool)
    in_set[0] = True
    nearest = d[0].copy()  # distance of each point to the set
    nearest[0] = np.inf
    costs = np.empty(k)
    for i in range(k):
        j = int(np.argmin(nearest))
        costs[i] = nearest[j]
        in_set[j] = True
        nearest = np.minimum(nearest, d[j])
        nearest[in_set] = np.inf
    weights = 2.0 * (k - np.arange(k)) / (k * (k + 1))
    return float(weights @ costs)


class COFDetector(_NeighborDetector):
    """Connectivity-based outlier factor.

    LOF measures density by average distances, so a point on a sparse line
    or curve of points, a pattern of low density but not an outlier, can
    look as isolated as a real outlier. COF measures how well a point is
    connected instead: from the point, it walks to its k nearest neighbours
    along the set-based nearest path (always stepping to the point nearest
    to those already reached) and averages the step lengths, earlier steps
    weighing more. COF is this average chaining distance divided by the mean
    of its neighbours' own; about 1 inside a cluster or along a chain, and
    larger for points that are poorly connected to them.

    Prefer it to LOF when normal data lie along low-dimensional structures
    such as lines, curves or thin clusters.

    Follows PyOD's detector API: ``decision_function`` returns higher scores
    for more anomalous points.

    Parameters
    ----------
    n_neighbors : int, default=20
    contamination : float in (0, 0.5], default=0.1

    Attributes
    ----------
    decision_scores_ : ndarray of shape (n_samples,)
    threshold_ : float
    labels_ : ndarray of shape (n_samples,)

    References
    ----------
    J. Tang, Z. Chen, A. W. Fu and D. W. Cheung. Enhancing effectiveness of
    outlier detections for low density patterns. In PAKDD, pages 535-548,
    2002.
    """

    def __init__(self, n_neighbors=20, contamination=0.1):
        super().__init__(contamination=contamination)
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        X = self._validate(X, reset=True)
        _check_positive_int(self.n_neighbors, "n_neighbors")
        self._set_n_classes(y)
        _, idx, self.n_neighbors_ = self._fit_neighbors(X, self.n_neighbors)
        self._ac = np.array([_chaining_distance(X[np.r_[i, idx[i]]]) for i in range(len(X))])
        self.decision_scores_ = self._ac / np.maximum(self._ac[idx].mean(axis=1), _TINY)
        self._process_decision_scores()
        return self

    def decision_function(self, X):
        check_is_fitted(self, "_ac")
        X = self._validate(X, reset=False)
        _, idx = self._nn.kneighbors(X, n_neighbors=self.n_neighbors_)
        ac = np.array(
            [_chaining_distance(np.vstack([x, self._X[i]])) for x, i in zip(X, idx, strict=True)]
        )
        return ac / np.maximum(self._ac[idx].mean(axis=1), _TINY)
