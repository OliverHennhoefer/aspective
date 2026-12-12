"""PIDForest (Gopalan, Sharan & Wieder, NeurIPS 2019)."""

from numbers import Integral, Real

import numpy as np
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from ._base import BaseDetector


def _best_partition(lengths, counts, k):
    """Split a run of elementary intervals into at most ``k`` contiguous groups.

    Maximizes ``sum(L_g ** 2 / C_g)`` over the groups, with ``L_g`` and ``C_g``
    their total length and count, by exact dynamic programming (the paper's
    Appendix A objective). Returns the objective and the indices of the
    elementary intervals that start a new group.
    """
    r = len(lengths)
    k = min(k, r)
    cl = np.r_[0.0, np.cumsum(lengths)]
    cc = np.r_[0.0, np.cumsum(counts)]
    # cost[s, e]: one group made of elementary intervals s .. e-1.
    dl = cl[None, :] - cl[:, None]
    dc = cc[None, :] - cc[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        cost = np.where(dc > 0, dl**2 / dc, -np.inf)
    cost[np.tril_indices(r + 1)] = -np.inf
    best = cost[0].copy()  # one group covering 0 .. e-1
    choice = []
    for _ in range(1, k):
        total = best[:, None] + cost
        arg = np.argmax(total, axis=0)
        best = total[arg, np.arange(r + 1)]
        choice.append(arg)
    # Backtrack from the full run.
    starts, e = [], r
    for arg in reversed(choice):
        s = int(arg[e])
        if s <= 0:
            break
        starts.append(s)
        e = s
    return best[r], sorted(starts)


class _PIDTree:
    """One partial identification tree, stored as flat arrays."""

    def __init__(self, Z, k, max_depth, rng):
        d = Z.shape[1]
        self.k = k
        dims, bps, widths, children, values = [], [], [], [], []

        def new_node():
            dims.append(-1)
            bps.append(np.full(k - 1, np.inf))
            widths.append(np.ones(k))
            children.append(-1)
            values.append(0.0)
            return len(dims) - 1

        root = new_node()
        # Stack of (node, row indices, lower and upper box corners, log volume, depth).
        stack = [(root, np.arange(len(Z)), np.zeros(d), np.ones(d), 0.0, 0)]
        while stack:
            node, rows, lo, hi, log_vol, depth = stack.pop()
            values[node] = log_vol - np.log(len(rows))
            if depth >= max_depth or len(rows) <= 1:
                continue
            split = self._choose_split(Z[rows], lo, hi, rng)
            if split is None:
                continue
            j, edges = split  # edges: lo_j, breakpoints..., hi_j
            dims[node] = j
            bps[node][: len(edges) - 2] = edges[1:-1]
            widths[node][: len(edges) - 1] = np.diff(edges)
            first = len(dims)
            for _ in range(len(edges) - 1):
                new_node()
            children[node] = first
            side = np.searchsorted(edges[1:-1], Z[rows, j], side="right")
            width = hi[j] - lo[j]
            for i in range(len(edges) - 1):
                child_lo, child_hi = lo.copy(), hi.copy()
                child_lo[j], child_hi[j] = edges[i], edges[i + 1]
                child_log_vol = log_vol - np.log(width) + np.log(edges[i + 1] - edges[i])
                stack.append(
                    (first + i, rows[side == i], child_lo, child_hi, child_log_vol, depth + 1)
                )

        self.dims = np.array(dims)
        self.bps = np.array(bps)
        self.widths = np.array(widths)
        self.children = np.array(children)
        self.values = np.array(values)

    def _choose_split(self, Zn, lo, hi, rng):
        """The coordinate and k-interval partition with the largest variance of sparsity.

        For a node with c points, splitting coordinate j (box width w_j) into
        intervals of length L_i holding c_i points gives a variance of the
        children's sparsity, relative to the node's squared sparsity, of
        (c / w_j ** 2) * sum(L_i ** 2 / c_i) - 1, so coordinates compare on it.
        """
        c = len(Zn)
        best = (1.0 + 1e-12, None)
        for j in rng.permutation(Zn.shape[1]):
            values, counts = np.unique(Zn[:, j], return_counts=True)
            if len(values) < 2:
                continue
            edges = np.r_[lo[j], (values[:-1] + values[1:]) / 2, hi[j]]
            lengths = np.diff(edges)
            objective, starts = _best_partition(lengths, counts, self.k)
            score = c * objective / (hi[j] - lo[j]) ** 2
            if score > best[0]:
                best = (score, (j, edges[[0, *starts, len(values)]]))
        return best[1]

    def log_sparsity(self, Z, excess):
        """Log sparsity of the leaf of each row of ``Z`` (scaled and clipped to [0, 1]).

        A point outside the training range by ``excess`` (in scaled units) in
        some coordinates lands in a leaf whose box touches that edge; the box
        is widened to contain the point, which raises its volume.
        """
        node = np.zeros(len(Z), dtype=int)
        rows = np.arange(len(Z))
        outside = excess.any(axis=1)
        length = np.ones((int(outside.sum()), Z.shape[1]))  # box side lengths of those points
        slot = np.cumsum(outside) - 1
        while True:
            internal = self.dims[node] >= 0
            if not internal.any():
                break
            r, nd = rows[internal], node[internal]
            j = self.dims[nd]
            side = (Z[r, j][:, None] >= self.bps[nd]).sum(axis=1)
            out = outside[r]
            length[slot[r[out]], j[out]] = self.widths[nd[out], side[out]]
            node[internal] = self.children[nd] + side
        score = self.values[node]
        if outside.any():
            score[outside] += np.log1p(excess[outside] / length).sum(axis=1)
        return score


class PIDForestDetector(BaseDetector):
    """Partial identification forest (PIDForest).

    Isolation Forest calls a point anomalous when few random cuts isolate
    it. Gopalan, Sharan and Wieder instead score a point by the sparsest
    box around it: its PIDScore is the largest ratio of volume to number of
    data points over all axis-aligned boxes that contain it. PIDForest
    approximates this with trees that, unlike Isolation Forest, choose their
    cuts: each node splits the coordinate and ``k`` intervals that make the
    sparsity (volume per point) of its children vary the most, so the
    leaves separate dense regions from empty ones. A point's score in a
    tree is the sparsity of its leaf, and the forest returns the 75th
    percentile over trees, a robust maximum. Because cuts follow the data
    rather than chance, irrelevant noise features hurt it less: the paper
    found it as good as or better than Isolation Forest on most of its
    benchmarks, and much better when noise dimensions were added.

    Inputs are scaled to ``[0, 1]`` by the training range. A test point
    outside that range falls in a leaf at its edge, whose box is widened to
    contain the point, so its score grows with its distance from the
    training data. ``decision_function`` returns the
    logarithm of the score (higher means more anomalous), and follows
    PyOD's detector API.

    Prefer it over Isolation Forest when many features are irrelevant to
    what makes a point unusual, or when you want each anomaly explained by
    a box of uncommon feature ranges.

    Parameters
    ----------
    n_estimators : int, default=50
        Number of trees, the paper's 50.
    max_samples : int, default=100
        Points sampled per tree, the paper's 100, capped at n.
    max_depth : int, default=10
        Maximum depth of a tree, the paper's 10.
    k : int, default=3
        Intervals per split. The paper found 3 to 6 equally good.
    percentile : float, default=75
        Percentile of the per-tree scores that the forest returns.
    contamination : float in (0, 0.5], default=0.1
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    decision_scores_ : ndarray of shape (n_samples,)
    threshold_ : float
    labels_ : ndarray of shape (n_samples,)
    estimators_ : list of trees

    References
    ----------
    P. Gopalan, V. Sharan and U. Wieder. PIDForest: Anomaly Detection via
    Partial Identification. Advances in Neural Information Processing
    Systems 32 (NeurIPS), 2019.
    """

    def __init__(
        self,
        n_estimators=50,
        max_samples=100,
        max_depth=10,
        k=3,
        percentile=75.0,
        contamination=0.1,
        random_state=None,
    ):
        super().__init__(contamination=contamination)
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_depth = max_depth
        self.k = k
        self.percentile = percentile
        self.random_state = random_state

    def _scale(self, X):
        Z = (X - self._min) / self._width
        clipped = np.clip(Z, 0.0, 1.0)
        return clipped, np.abs(Z - clipped)

    def fit(self, X, y=None):
        X = validate_data(self, X, dtype=np.float64)
        for name, low in (("n_estimators", 1), ("max_samples", 1), ("max_depth", 0), ("k", 2)):
            value = getattr(self, name)
            if not isinstance(value, Integral) or value < low:
                raise ValueError(f"{name} must be an integer of at least {low}.")
        if not isinstance(self.percentile, Real) or not 0 <= self.percentile <= 100:
            raise ValueError("percentile must be in [0, 100].")
        self._set_n_classes(y)
        rng = check_random_state(self.random_state)
        n = X.shape[0]
        self._min = X.min(axis=0)
        width = X.max(axis=0) - self._min
        self._width = np.where(width > 0, width, 1.0)
        Z, _ = self._scale(X)
        m = min(self.max_samples, n)
        self.estimators_ = [
            _PIDTree(Z[rng.choice(n, m, replace=False)], self.k, self.max_depth, rng)
            for _ in range(self.n_estimators)
        ]
        self.decision_scores_ = self.decision_function(X)
        self._process_decision_scores()
        return self

    def decision_function(self, X):
        check_is_fitted(self, "estimators_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        Z, excess = self._scale(X)
        scores = np.array([tree.log_sparsity(Z, excess) for tree in self.estimators_])
        return np.percentile(scores, self.percentile, axis=0)
