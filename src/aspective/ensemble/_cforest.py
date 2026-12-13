"""Conditional inference forests (Hothorn, Hornik & Zeileis, JCGS 2006)."""

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

_LEAF = -1


def _quadratic_stats(G, H, Vinv):
    """Permutation-test quadratic statistics for the columns of ``G``.

    ``G`` holds one transformation of the covariate per column (n, m) and
    ``H`` the influence function of the response (n, q). Under the
    permutation null the linear statistic ``T = G' H`` has mean
    ``sum(g) mean(h)`` and covariance ``s_g V(h)`` with
    ``s_g = (n sum(g^2) - sum(g)^2) / (n - 1)`` (Strasser & Weber 1999).
    Returns ``(T - mu)' V(h)^+ (T - mu) / s_g`` per column, -1 where ``s_g``
    is 0.
    """
    n = len(H)
    sg = G.sum(axis=0)
    sgg = (G * G).sum(axis=0)
    s = (n * sgg - sg**2) / (n - 1)
    D = G.T @ H - np.outer(sg, H.mean(axis=0))
    c = np.einsum("mq,qr,mr->m", D, Vinv, D)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(s > 1e-12 * np.maximum(sgg, 1), c / s, -1.0)


def _influence_cov_pinv(H):
    n = len(H)
    D = H - H.mean(axis=0)
    V = D.T @ D / n
    return np.linalg.pinv(V, hermitian=True), V


def _grow_tree(X, H, rows, mtry, min_samples_split, min_samples_leaf, max_depth, rng):
    """One conditional inference tree on ``rows``; returns flat node arrays.

    Each node tests the global null of independence between the response
    and each of ``mtry`` random features with the asymptotic quadratic
    permutation test, splits the feature with the largest statistic (all
    tests share the degrees of freedom, so this is the smallest p-value; the
    forest uses no stopping criterion on it), and places the binary split
    at the threshold with the largest two-sample statistic.
    """
    p = X.shape[1]
    feature, threshold, left, right = [], [], [], []
    value, count = [], []
    stack = [(rows, -1, 0, 0)]  # (rows, parent, side, depth)
    while stack:
        idx, parent, side, depth = stack.pop()
        node = len(feature)
        feature.append(_LEAF)
        threshold.append(0.0)
        left.append(_LEAF)
        right.append(_LEAF)
        value.append(H[idx].sum(axis=0))
        count.append(len(idx))
        if parent >= 0:
            (left if side == 0 else right)[parent] = node
        n = len(idx)
        if n < min_samples_split or n < 2 * min_samples_leaf:
            continue
        if max_depth is not None and depth >= max_depth:
            continue
        Hn = H[idx]
        Vinv, V = _influence_cov_pinv(Hn)
        if np.trace(V) <= 1e-12:
            continue
        cand = rng.choice(p, size=min(mtry, p), replace=False)
        Xn = X[np.ix_(idx, cand)]
        c = _quadratic_stats(Xn, Hn, Vinv)
        split = None
        # Try features from the most to the least significant until one has a
        # valid split point (constant or too unbalanced features have none).
        for k in np.argsort(-c, kind="stable"):
            if c[k] < 0:
                break
            x = Xn[:, k]
            order = np.argsort(x, kind="stable")
            xs = x[order]
            cum = np.cumsum(Hn[order], axis=0)[:-1]
            n_left = np.arange(1, n)
            ok = (
                (xs[1:] > xs[:-1]) & (n_left >= min_samples_leaf) & (n - n_left >= min_samples_leaf)
            )
            if not ok.any():
                continue
            D = cum - np.outer(n_left, Hn.mean(axis=0))
            s = (n * n_left - n_left**2) / (n - 1)
            stat = np.einsum("mq,qr,mr->m", D, Vinv, D) / s
            stat = np.where(ok, stat, -np.inf)
            i = int(np.argmax(stat))
            split = (cand[k], (xs[i] + xs[i + 1]) / 2)
            break
        if split is None:
            continue
        j, t = split
        feature[node], threshold[node] = int(j), float(t)
        go_left = X[idx, j] <= t
        stack.append((idx[~go_left], node, 1, depth + 1))
        stack.append((idx[go_left], node, 0, depth + 1))
    return (
        np.array(feature),
        np.array(threshold),
        np.array(left),
        np.array(right),
        np.array(value),
        np.array(count, dtype=float),
    )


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


class _BaseConditionalInferenceForest(BaseEstimator):
    _parameter_constraints = {
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "max_features": [
            StrOptions({"sqrt"}),
            Interval(Integral, 1, None, closed="left"),
            Interval(Real, 0, 1, closed="right"),
        ],
        "sample_fraction": [Interval(Real, 0, 1, closed="right")],
        "min_samples_split": [Interval(Integral, 2, None, closed="left")],
        "min_samples_leaf": [Interval(Integral, 1, None, closed="left")],
        "max_depth": [Interval(Integral, 1, None, closed="left"), None],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        n_estimators=500,
        max_features="sqrt",
        sample_fraction=0.632,
        min_samples_split=20,
        min_samples_leaf=7,
        max_depth=None,
        random_state=None,
    ):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.sample_fraction = sample_fraction
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.random_state = random_state

    def _fit_forest(self, X, H):
        n, p = X.shape
        if self.max_features == "sqrt":
            mtry = int(np.ceil(np.sqrt(p)))
        elif isinstance(self.max_features, Integral):
            mtry = self.max_features
        else:
            mtry = max(1, int(round(self.max_features * p)))
        rng = check_random_state(self.random_state)
        size = max(1, int(round(self.sample_fraction * n)))
        self.estimators_ = []
        for _ in range(self.n_estimators):
            rows = np.sort(rng.choice(n, size=size, replace=False))
            self.estimators_.append(
                _grow_tree(
                    X,
                    H,
                    rows,
                    mtry,
                    self.min_samples_split,
                    self.min_samples_leaf,
                    self.max_depth,
                    rng,
                )
            )

    def _weighted_mean(self, X):
        """Mean of the response under the forest's nearest-neighbour weights.

        A training sample's weight is the number of trees in which it was
        drawn and shares the leaf of ``x``; summing leaf sums and leaf counts
        over the trees gives the weighted mean directly.
        """
        total = 0.0
        weight = 0.0
        for tree in self.estimators_:
            leaf = _apply(tree, X)
            total = total + tree[4][leaf]
            weight = weight + tree[5][leaf]
        return total / weight[:, None]


class ConditionalInferenceForestClassifier(ClassifierMixin, _BaseConditionalInferenceForest):
    """Random forest of conditional inference trees (cforest).

    CART and the random forest pick split variables by exhaustive search
    for the best impurity reduction, which favours variables with many
    possible split points or many categories. Conditional inference trees
    separate variable selection from splitting: at each node they test the
    null hypothesis of independence between the response and each candidate
    feature with a permutation test (the asymptotic quadratic form of a
    linear statistic) and split the most significant feature at its best
    two-sample split. Selection is unbiased, so the forest's variable
    importances are too. Trees are grown on subsamples of 63.2% of the rows
    drawn without replacement, with ``ceil(sqrt(p))`` candidate features per
    node, no p-value stopping, nodes of at least 20 and leaves of at least 7
    samples: the defaults of ``cforest`` in the R package ``party``.
    Predictions average the response over the training samples that share
    leaves with ``x``, weighted by how many trees they share.

    Prefer it to a random forest when features differ in their number of
    distinct values, for example a mix of binary and continuous features,
    and you will read the model's variable importances.

    Parameters
    ----------
    n_estimators : int, default=500
        Number of trees.
    max_features : "sqrt", int or float, default="sqrt"
        Candidate features per node: ``ceil(sqrt(n_features))``, a count or a
        fraction.
    sample_fraction : float, default=0.632
        Fraction of the rows each tree is grown on, drawn without
        replacement.
    min_samples_split : int, default=20
        Nodes with fewer samples are not split.
    min_samples_leaf : int, default=7
        Smallest number of samples in a leaf.
    max_depth : int or None, default=None
        Depth limit of the trees.
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    estimators_ : list of tuple
        The trees as flat node arrays.

    References
    ----------
    T. Hothorn, K. Hornik and A. Zeileis. Unbiased Recursive Partitioning: A
    Conditional Inference Framework. Journal of Computational and Graphical
    Statistics, 15(3):651-674, 2006.

    C. Strobl, A.-L. Boulesteix, A. Zeileis and T. Hothorn. Bias in Random
    Forest Variable Importance Measures. BMC Bioinformatics, 8:25, 2007.
    """

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        H = np.eye(len(self.classes_))[y_idx]
        self._fit_forest(X, H)
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return self._weighted_mean(X)

    def predict(self, X):
        check_is_fitted(self)
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class ConditionalInferenceForestRegressor(RegressorMixin, _BaseConditionalInferenceForest):
    """Random forest of conditional inference trees (cforest) for regression.

    The regression counterpart of
    :class:`ConditionalInferenceForestClassifier`: each node tests every
    candidate feature for association with the target by an asymptotic
    permutation test, splits the most significant one at its best two-sample
    split, and predictions average the target over the training samples
    that share leaves with ``x``. Defaults follow ``cforest`` in the R
    package ``party``.

    Prefer it to a random forest when features differ in their number of
    distinct values and you will read the model's variable importances.

    Parameters
    ----------
    n_estimators : int, default=500
    max_features : "sqrt", int or float, default="sqrt"
    sample_fraction : float, default=0.632
    min_samples_split : int, default=20
    min_samples_leaf : int, default=7
    max_depth : int or None, default=None
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    estimators_ : list of tuple
        The trees as flat node arrays.

    References
    ----------
    T. Hothorn, K. Hornik and A. Zeileis. Unbiased Recursive Partitioning: A
    Conditional Inference Framework. Journal of Computational and Graphical
    Statistics, 15(3):651-674, 2006.
    """

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        self._fit_forest(X, y.reshape(-1, 1).astype(float))
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return self._weighted_mean(X)[:, 0]
