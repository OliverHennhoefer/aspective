"""Distributional random forests (Ćevid, Michel, Näf, Bühlmann & Meinshausen, JMLR 2022)."""

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.validation import check_is_fitted, validate_data

_LEAF = -1


def _grow_tree(X, z, split_rows, mtry, min_node_size, alpha, n_features_rff, bandwidth, rng):
    """One tree whose splits maximize the MMD between the children's targets.

    The Gaussian-kernel MMD is approximated with ``n_features_rff`` random
    Fourier features, drawn afresh at every node; a split's score is
    ``n_L n_R / n^2 * ||mean phi(left) - mean phi(right)||^2``.
    """
    p = X.shape[1]
    feature, threshold, left, right = [], [], [], []
    stack = [(split_rows, -1, 0)]
    while stack:
        idx, parent, side = stack.pop()
        node = len(feature)
        feature.append(_LEAF)
        threshold.append(0.0)
        left.append(_LEAF)
        right.append(_LEAF)
        if parent >= 0:
            (left if side == 0 else right)[parent] = node
        n = len(idx)
        if n <= min_node_size:
            continue
        min_child = max(1, int(np.ceil(alpha * n)))
        omega = rng.normal(scale=1.0 / bandwidth, size=n_features_rff)
        zn = z[idx]
        phi = np.hstack([np.cos(np.outer(zn, omega)), np.sin(np.outer(zn, omega))])
        cand = rng.choice(p, size=min(mtry, p), replace=False)
        best = (0.0, None, None)
        total = phi.sum(axis=0)
        n_left = np.arange(1, n)
        for j in cand:
            x = X[idx, j]
            order = np.argsort(x, kind="stable")
            xs = x[order]
            ok = (xs[1:] > xs[:-1]) & (n_left >= min_child) & (n - n_left >= min_child)
            if not ok.any():
                continue
            cum = np.cumsum(phi[order], axis=0)[:-1]
            diff = cum / n_left[:, None] - (total - cum) / (n - n_left)[:, None]
            score = n_left * (n - n_left) / n**2 * np.sum(diff**2, axis=1)
            score = np.where(ok, score, -np.inf)
            i = int(np.argmax(score))
            if score[i] > best[0]:
                best = (score[i], j, (xs[i] + xs[i + 1]) / 2)
        if best[1] is None:
            continue
        _, j, t = best
        feature[node], threshold[node] = int(j), float(t)
        go_left = X[idx, j] <= t
        stack.append((idx[~go_left], node, 1))
        stack.append((idx[go_left], node, 0))
    return np.array(feature), np.array(threshold), np.array(left), np.array(right)


def _apply(tree, X):
    feature, threshold, left, right = tree[:4]
    node = np.zeros(len(X), dtype=np.intp)
    active = np.flatnonzero(feature[node] != _LEAF)
    while len(active):
        f = feature[node[active]]
        go_left = X[active, f] <= threshold[node[active]]
        node[active] = np.where(go_left, left[node[active]], right[node[active]])
        active = active[feature[node[active]] != _LEAF]
    return node


class DistributionalRandomForestRegressor(RegressorMixin, BaseEstimator):
    """Distributional random forest: forest weights that estimate the whole conditional distribution.

    A random forest splits to separate the children's means, so its leaves
    are homogeneous in the mean only. A distributional random forest splits
    to separate the children's whole distributions, with a two-sample test
    statistic, the maximum mean discrepancy (MMD) under a Gaussian kernel
    approximated by random Fourier features. The forest then gives every
    training sample a weight for a new point ``x``: the average over trees
    of 1 / (leaf size) if the sample shares the leaf of ``x``. These
    weights estimate the conditional distribution of ``y`` given ``x``, so
    any functional of it can be read off. Trees are honest, as in the
    paper's ``drf`` package: each is grown on half of a subsample and its
    leaves are filled with the other half.

    ``predict(X)`` returns the weighted mean; ``predict(X, return_std=True)``
    also returns the weighted standard deviation, and ``predict_quantiles``
    weighted quantiles.

    Prefer it to a random forest when the spread or shape of the target,
    not just its mean, changes with the features, and you need predictive
    intervals or a predictive distribution.

    Parameters
    ----------
    n_estimators : int, default=500
        Number of trees.
    max_features : int or None, default=None
        Candidate features per node; None uses ``min(ceil(sqrt(p)) + 20, p)``,
        the default of ``drf``.
    sample_fraction : float, default=0.5
        Fraction of the rows each tree draws, without replacement.
    honesty_fraction : float, default=0.5
        Fraction of a tree's rows used to grow it; the rest fill its leaves.
    min_node_size : int, default=15
        Nodes of this size or smaller are not split.
    alpha : float, default=0.05
        Smallest fraction of a node's rows in each child.
    n_fourier_features : int, default=10
        Random Fourier features per node for the MMD.
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    estimators_ : list of tuple
        The trees as flat node arrays.
    bandwidth_ : float
        Kernel bandwidth on the standardized target (median heuristic).

    References
    ----------
    D. Ćevid, L. Michel, J. Näf, P. Bühlmann and N. Meinshausen.
    Distributional Random Forests: Heterogeneity Adjustment and Multivariate
    Distributional Regression. Journal of Machine Learning Research,
    23(333):1-79, 2022.
    """

    _parameter_constraints = {
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "max_features": [Interval(Integral, 1, None, closed="left"), None],
        "sample_fraction": [Interval(Real, 0, 1, closed="right")],
        "honesty_fraction": [Interval(Real, 0, 1, closed="neither")],
        "min_node_size": [Interval(Integral, 1, None, closed="left")],
        "alpha": [Interval(Real, 0, 0.5, closed="left")],
        "n_fourier_features": [Interval(Integral, 1, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        n_estimators=500,
        max_features=None,
        sample_fraction=0.5,
        honesty_fraction=0.5,
        min_node_size=15,
        alpha=0.05,
        n_fourier_features=10,
        random_state=None,
    ):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.sample_fraction = sample_fraction
        self.honesty_fraction = honesty_fraction
        self.min_node_size = min_node_size
        self.alpha = alpha
        self.n_fourier_features = n_fourier_features
        self.random_state = random_state

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        n, p = X.shape
        mtry = self.max_features or min(int(np.ceil(np.sqrt(p))) + 20, p)
        rng = check_random_state(self.random_state)
        scale = y.std() or 1.0
        z = (y - y.mean()) / scale
        sample = z if n <= 2000 else z[rng.choice(n, 2000, replace=False)]
        dists = np.abs(sample[:, None] - sample[None, :])[np.triu_indices(len(sample), 1)]
        positive = dists[dists > 0]
        self.bandwidth_ = float(np.median(positive)) if len(positive) else 1.0

        size = max(2, int(round(self.sample_fraction * n))) if n >= 2 else n
        self._y = y.astype(float)
        self.estimators_ = []
        for _ in range(self.n_estimators):
            rows = rng.choice(n, size=min(size, n), replace=False)
            n_grow = max(1, int(round(self.honesty_fraction * len(rows))))
            grow, fill = rows[:n_grow], rows[n_grow:]
            if len(fill) == 0:
                fill = grow
            tree = _grow_tree(
                X,
                z,
                grow,
                mtry,
                self.min_node_size,
                self.alpha,
                self.n_fourier_features,
                self.bandwidth_,
                rng,
            )
            self.estimators_.append(tree + (np.sort(fill), _apply(tree, X[np.sort(fill)])))
        return self

    def _leaf_moments(self, X):
        """Per-query average over trees of the leaf means of y and y^2."""
        m1 = np.zeros(len(X))
        m2 = np.zeros(len(X))
        used = np.zeros(len(X))
        for tree in self.estimators_:
            fill, fill_leaf = tree[4], tree[5]
            n_nodes = len(tree[0])
            size = np.bincount(fill_leaf, minlength=n_nodes)
            s1 = np.bincount(fill_leaf, weights=self._y[fill], minlength=n_nodes)
            s2 = np.bincount(fill_leaf, weights=self._y[fill] ** 2, minlength=n_nodes)
            leaf = _apply(tree, X)
            ok = size[leaf] > 0  # leaves without honest samples are skipped
            denom = np.maximum(size[leaf], 1)
            m1 += np.where(ok, s1[leaf] / denom, 0.0)
            m2 += np.where(ok, s2[leaf] / denom, 0.0)
            used += ok
        empty = used == 0
        m1[empty] = self._y.mean() * self.n_estimators
        m2[empty] = np.mean(self._y**2) * self.n_estimators
        used[empty] = self.n_estimators
        return m1 / used, m2 / used

    def weights(self, X):
        """Forest weights of the training samples, shape (n_queries, n_train)."""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        n_train = len(self._y)
        W = np.zeros((len(X), n_train))
        used = np.zeros(len(X))
        for tree in self.estimators_:
            fill, fill_leaf = tree[4], tree[5]
            leaf = _apply(tree, X)
            size = np.bincount(fill_leaf, minlength=len(tree[0]))
            ok = size[leaf] > 0
            used += ok
            for q in np.flatnonzero(ok):
                members = fill[fill_leaf == leaf[q]]
                W[q, members] += 1.0 / len(members)
        empty = used == 0
        used[empty] = 1
        W /= used[:, None]
        W[empty] = 1.0 / n_train
        return W

    def predict(self, X, return_std=False):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        mean, second = self._leaf_moments(X)
        if not return_std:
            return mean
        return mean, np.sqrt(np.maximum(second - mean**2, 0))

    def predict_quantiles(self, X, quantiles):
        """Weighted quantiles of the training targets, shape (n_queries, len(quantiles))."""
        W = self.weights(X)
        order = np.argsort(self._y, kind="stable")
        cdf = np.cumsum(W[:, order], axis=1)
        q = np.atleast_1d(np.asarray(quantiles, dtype=float))
        idx = np.array([[np.searchsorted(row, qq * row[-1]) for qq in q] for row in cdf])
        return self._y[order][np.minimum(idx, len(order) - 1)]
