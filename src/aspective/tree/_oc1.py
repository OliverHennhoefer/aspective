"""OC1 oblique decision trees (Murthy, Kasif & Salzberg, JAIR 1994)."""

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from ._array_tree import best_threshold_split, classification_stats, grow, select_by_holdout


def _gini_partition(Y, left):
    l_counts = Y[left].sum(axis=0)
    r_counts = Y[~left].sum(axis=0)
    n_l, n_r = l_counts.sum(), r_counts.sum()
    if n_l == 0 or n_r == 0:
        return np.inf
    return n_l - (l_counts**2).sum() / n_l + n_r - (r_counts**2).sum() / n_r


def _line_search(V, r, Y):
    """Best step ``s`` for the partition ``V + s r <= 0`` by Gini impurity.

    Rows with ``r > 0`` go left when ``s <= -V/r``, rows with ``r < 0`` when
    ``s >= -V/r``; rows with ``r = 0`` stay where they are. Returns
    ``(impurity, step)``.
    """
    fixed = r == 0
    fixed_left = Y[fixed & (V <= 0)].sum(axis=0)
    move = np.flatnonzero(~fixed)
    if not len(move):
        return np.inf, 0.0
    U = -V[move] / r[move]
    order = np.argsort(U, kind="stable")
    U = U[order]
    Ym = Y[move][order]
    pos = (r[move][order] > 0)[:, None]
    neg_cum = np.vstack(
        [np.zeros(Y.shape[1]), np.cumsum(Ym * ~pos, axis=0)]
    )  # r<0 rows at or below i
    pos_cum = np.vstack([np.zeros(Y.shape[1]), np.cumsum(Ym * pos, axis=0)])
    pos_total = pos_cum[-1]
    # Candidate i in 0..m: the step lies above the first i values of U.
    candidates = np.concatenate([[0], np.flatnonzero(U[1:] > U[:-1]) + 1, [len(U)]])
    left = fixed_left + neg_cum[candidates] + (pos_total - pos_cum[candidates])
    total = Y.sum(axis=0)
    right = total - left
    n_l, n_r = left.sum(axis=1), right.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        imp = n_l - (left**2).sum(axis=1) / n_l + n_r - (right**2).sum(axis=1) / n_r
    imp[(n_l == 0) | (n_r == 0)] = np.inf
    k = int(np.argmin(imp))
    i = candidates[k]
    if i == 0:
        step = U[0] - 1.0
    elif i == len(U):
        step = U[-1] + 1.0
    else:
        step = 0.5 * (U[i - 1] + U[i])
    return float(imp[k]), float(step)


class _OC1Splitter:
    def __init__(self, X, Y, n_restarts, n_jumps, max_cycles, rng):
        self.X, self.Y = X, Y
        self.n_restarts, self.n_jumps, self.max_cycles = n_restarts, n_jumps, max_cycles
        self.rng = rng

    def _perturb(self, Xa, Y, a, imp):
        """Coefficient perturbation and random jumps until neither improves."""
        rng = self.rng
        d1 = Xa.shape[1]
        while True:
            p_stag = 1.0
            for _ in range(self.max_cycles):
                improved = False
                for m in range(d1):
                    V = Xa @ a
                    new_imp, step = _line_search(V, Xa[:, m], Y)
                    if new_imp < imp - 1e-12:
                        a[m] += step
                        imp = new_imp
                        improved = True
                        p_stag = 1.0
                    elif new_imp <= imp + 1e-12 and step != 0 and rng.random_sample() < p_stag:
                        a[m] += step  # a move that keeps the impurity, taken ever more rarely
                        p_stag *= 0.5
                if not improved:
                    break
            jumped = False
            for _ in range(self.n_jumps):
                R = rng.uniform(-1, 1, size=d1)
                new_imp, step = _line_search(Xa @ a, Xa @ R, Y)
                if new_imp < imp - 1e-12:
                    a = a + step * R
                    imp = new_imp
                    jumped = True
                    break
            if not jumped:
                return a, imp

    def __call__(self, rows):
        X, Y = self.X[rows], self.Y[rows]
        n, d = X.shape
        Xa = np.hstack([X, np.ones((n, 1))])
        # Start from the best axis-parallel split.
        best_imp, best = np.inf, None
        for j in range(d):
            imp, t = best_threshold_split(X[:, j], Y)
            if imp < best_imp:
                a = np.zeros(d + 1)
                a[j], a[d] = 1.0, -t
                best_imp, best = imp, a
        if best is None:
            return None
        starts = [best.copy()]
        for _ in range(self.n_restarts):
            w = self.rng.uniform(-1, 1, size=d)
            imp, t = best_threshold_split(X @ w, Y)
            if t is not None:
                starts.append(np.append(w, -t))
        for a in starts:
            imp = _gini_partition(Y, Xa @ a <= 0)
            a, imp = self._perturb(Xa, Y, a.copy(), imp)
            if imp < best_imp - 1e-12:
                best_imp, best = imp, a
        return best[:d], -best[d]


class OC1Classifier(ClassifierMixin, BaseEstimator):
    """OC1: oblique decision tree grown by randomized hill climbing.

    An axis-parallel tree needs a staircase of splits to follow a boundary
    that is a linear combination of features. OC1 splits on hyperplanes
    ``sum_j a_j x_j + a_0 <= 0``. At each node it starts from the best
    axis-parallel split and from ``n_restarts`` random hyperplanes, and
    improves each by deterministic hill climbing: it perturbs one
    coefficient at a time to its best value (found exactly by sorting), and
    when that is stuck it tries up to ``n_jumps`` moves in random
    directions. The tree is grown to purity on 90% of the training data and
    pruned by cost complexity on the other 10%, as in the paper. Features
    are standardized internally. Splits are chosen by Gini impurity.

    Prefer it to CART when classes are separated by oblique boundaries; the
    tree is often much smaller.

    Parameters
    ----------
    n_restarts : int, default=20
        Random starting hyperplanes per node (20 in the paper).
    n_jumps : int, default=5
        Random jumps tried when coefficient perturbation is stuck (5 in the
        paper).
    max_cycles : int, default=20
        Most passes over the coefficients per hill climb.
    prune_fraction : float, default=0.1
        Share of the training data held out to choose the pruned subtree;
        0 grows the tree to purity without pruning.
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    tree_ : object
        The fitted tree.
    n_leaves_ : int

    References
    ----------
    S. K. Murthy, S. Kasif and S. Salzberg. A System for Induction of
    Oblique Decision Trees. Journal of Artificial Intelligence Research,
    2:1-32, 1994.
    """

    _parameter_constraints = {
        "n_restarts": [Interval(Integral, 0, None, closed="left")],
        "n_jumps": [Interval(Integral, 0, None, closed="left")],
        "max_cycles": [Interval(Integral, 1, None, closed="left")],
        "prune_fraction": [Interval(Real, 0, 1, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(
        self, n_restarts=20, n_jumps=5, max_cycles=20, prune_fraction=0.1, random_state=None
    ):
        self.n_restarts = n_restarts
        self.n_jumps = n_jumps
        self.max_cycles = max_cycles
        self.prune_fraction = prune_fraction
        self.random_state = random_state

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        rng = check_random_state(self.random_state)
        self._mean = X.mean(axis=0)
        scale = X.std(axis=0)
        self._scale = np.where(scale > 1e-12, scale, 1.0)
        Z = (X - self._mean) / self._scale
        Y = np.eye(len(self.classes_))[y_idx]
        n = len(X)
        n_hold = int(round(self.prune_fraction * n))
        if n_hold >= 1 and n - n_hold >= 2:
            perm = rng.permutation(n)
            hold, grow_rows = perm[:n_hold], perm[n_hold:]
        else:
            hold, grow_rows = np.array([], dtype=np.intp), np.arange(n)
        Zg, Yg = Z[grow_rows], Y[grow_rows]
        splitter = _OC1Splitter(Zg, Yg, self.n_restarts, self.n_jumps, self.max_cycles, rng)
        tree = grow(Zg, Yg, splitter, classification_stats(Yg))
        if len(hold):

            def errors(values, y_true):
                return float((np.argmax(values, axis=1) != y_true).sum())

            tree.is_leaf = select_by_holdout(tree, Z[hold], y_idx[hold], errors)
        self.tree_ = tree
        self.n_leaves_ = int(_reachable_leaves(tree))
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        leaves = self.tree_.apply((X - self._mean) / self._scale)
        counts = self.tree_.value[leaves]
        return counts / counts.sum(axis=1, keepdims=True)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


def _reachable_leaves(tree):
    below = np.zeros(tree.node_count, dtype=bool)
    for d in range(1, int(tree.depth.max()) + 1):
        nodes = np.flatnonzero(tree.depth == d)
        parents = tree.parent[nodes]
        below[nodes] = below[parents] | tree.is_leaf[parents]
    return (tree.is_leaf & ~below).sum()
