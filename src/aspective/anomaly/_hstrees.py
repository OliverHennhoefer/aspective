"""Half-space trees (Tan, Ting & Liu, IJCAI 2011)."""

from numbers import Integral, Real

import numpy as np
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from ._base import BaseDetector


def _build(X_ref, lo, hi, depth, max_depth, size_limit, rng, tree):
    """Append a node of mass ``len(X_ref)`` over the work range [lo, hi) and its children."""
    node = len(tree["mass"])
    tree["mass"].append(len(X_ref))
    tree["depth"].append(depth)
    tree["dim"].append(-1)
    tree["split"].append(0.0)
    tree["left"].append(-1)
    tree["right"].append(-1)
    if depth >= max_depth or len(X_ref) < size_limit:
        return node
    q = rng.randint(len(lo))
    mid = (lo[q] + hi[q]) / 2
    go_left = X_ref[:, q] < mid
    hi_left, lo_right = hi.copy(), lo.copy()
    hi_left[q] = lo_right[q] = mid
    tree["dim"][node], tree["split"][node] = q, mid
    tree["left"][node] = _build(
        X_ref[go_left], lo, hi_left, depth + 1, max_depth, size_limit, rng, tree
    )
    tree["right"][node] = _build(
        X_ref[~go_left], lo_right, hi, depth + 1, max_depth, size_limit, rng, tree
    )
    return node


class HalfSpaceTreesDetector(BaseDetector):
    """Anomaly detection by the mass of random half-space cells.

    A half-space tree halves its work space at the midpoint of a randomly
    chosen dimension at every node, without looking at the data, so the
    trees are fixed before any point arrives. Each node records its mass,
    the number of reference points that fall in it. A point descends a tree
    until it reaches a node whose mass is below ``size_limit`` (or the
    maximum depth) and scores ``mass * 2 ** depth`` there; the scores are
    summed over the trees, and points in sparse cells, which have low
    scores, are anomalies. The work space of each tree is the data range
    widened around a random point, so the trees differ. The paper uses the
    trees on a stream, with the mass recorded in the latest window of 250
    points; here the window is a random sample of 250 training points.

    Prefer it to Isolation Forest when the model must be built before the
    data are seen, or updated cheaply as the reference window changes.

    Follows PyOD's detector API: ``decision_function`` returns higher scores
    for more anomalous points, and ``predict`` returns 0 for inliers and 1 for
    outliers.

    Parameters
    ----------
    n_estimators : int, default=25
    max_depth : int, default=15
    window_size : int, default=250
        Size of the reference sample, capped at n.
    size_limit : float, default=0.1
        Smallest mass at which a point stops, as a fraction of the window.
    contamination : float in (0, 0.5], default=0.1
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    decision_scores_ : ndarray of shape (n_samples,)
    threshold_ : float
    labels_ : ndarray of shape (n_samples,)

    References
    ----------
    S. C. Tan, K. M. Ting and T. F. Liu. Fast Anomaly Detection for
    Streaming Data. In Proceedings of the 22nd International Joint
    Conference on Artificial Intelligence (IJCAI), 1511-1516, 2011.
    """

    def __init__(
        self,
        n_estimators=25,
        max_depth=15,
        window_size=250,
        size_limit=0.1,
        contamination=0.1,
        random_state=None,
    ):
        super().__init__(contamination=contamination)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.window_size = window_size
        self.size_limit = size_limit
        self.random_state = random_state

    def fit(self, X, y=None):
        X = validate_data(self, X, dtype=[np.float64, np.float32])
        for name in ("n_estimators", "max_depth", "window_size"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if not isinstance(self.size_limit, Real) or not 0 < self.size_limit < 1:
            raise ValueError("size_limit must be in (0, 1).")
        self._set_n_classes(y)
        rng = check_random_state(self.random_state)
        n = len(X)
        window = X[rng.choice(n, min(self.window_size, n), replace=False)]
        limit = self.size_limit * len(window)
        x_min, x_max = X.min(axis=0), X.max(axis=0)
        self.trees_ = []
        for _ in range(self.n_estimators):
            s = rng.uniform(x_min, x_max)
            half = 2 * np.maximum(s - x_min, x_max - s)
            half = np.where(half > 0, half, 1.0)
            tree = {k: [] for k in ("mass", "depth", "dim", "split", "left", "right")}
            _build(window, s - half, s + half, 0, self.max_depth, limit, rng, tree)
            self.trees_.append({k: np.asarray(v) for k, v in tree.items()})
        self.decision_scores_ = self._score(X)
        self._process_decision_scores()
        return self

    def _score(self, X):
        total = np.zeros(len(X))
        rows = np.arange(len(X))
        for t in self.trees_:
            node = np.zeros(len(X), dtype=np.intp)
            active = rows[t["left"][node] >= 0]
            while len(active):
                nd = node[active]
                left = X[active, t["dim"][nd]] < t["split"][nd]
                node[active] = np.where(left, t["left"][nd], t["right"][nd])
                active = active[t["left"][node[active]] >= 0]
            total += t["mass"][node] * 2.0 ** t["depth"][node]
        return -total

    def decision_function(self, X):
        check_is_fitted(self, "trees_")
        X = validate_data(self, X, reset=False, dtype=[np.float64, np.float32])
        return self._score(X)
