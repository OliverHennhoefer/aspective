"""Binary decision trees that split by a distance between the two class distributions.

Shared by the Hellinger distance tree, Friedman's Kolmogorov-Smirnov tree and
the DKM tree: all grow unpruned trees with Laplace-smoothed leaves and differ
only in the split criterion, a function of the class counts left of each
candidate cut and in the node, to be maximized.
"""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets, type_of_target
from sklearn.utils.validation import check_is_fitted, validate_data


def _best_split(X, y, criterion):
    """Feature, threshold and criterion value of the best binary split of a node."""
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    order = np.argsort(X, axis=0, kind="stable")
    Xs = np.take_along_axis(X, order, axis=0)
    pos_left = np.cumsum(y[order], axis=0)[:-1]
    neg_left = np.arange(1, len(y))[:, None] - pos_left
    dist = criterion(pos_left, neg_left, n_pos, n_neg)
    # Only cut between distinct values.
    dist = np.where(Xs[1:] > Xs[:-1], dist, -1.0)
    row, feature = np.unravel_index(np.argmax(dist), dist.shape)
    best = dist[row, feature]
    threshold = Xs[row, feature] / 2 + Xs[row + 1, feature] / 2  # no overflow near the float max
    if threshold == Xs[row + 1, feature]:  # adjacent floats
        threshold = Xs[row, feature]
    return int(feature), float(threshold), float(best)


class _DistributionSplitTree(ClassifierMixin, BaseEstimator):
    """Unpruned binary tree with Laplace leaves; subclasses set ``_criterion``."""

    _parameter_constraints = {
        "min_samples_split": [Interval(Integral, 2, None, closed="left")],
        "max_depth": [Interval(Integral, 1, None, closed="left"), None],
    }

    def __init__(self, min_samples_split=2, max_depth=None):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        if type_of_target(y) != "binary":
            raise ValueError(
                "Only binary classification is supported. The type of the target "
                f"is {type_of_target(y)}. Wrap the model in OneVsRestClassifier for more classes."
            )
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        y_idx = y_idx.astype(float)
        feature, threshold, left, right, value = [], [], [], [], []
        stack = [(np.arange(len(X)), 0, -1, False)]
        max_depth = np.inf if self.max_depth is None else self.max_depth
        while stack:
            idx, depth, parent, is_right = stack.pop()
            node = len(value)
            if parent >= 0:
                (right if is_right else left)[parent] = node
            yn = y_idx[idx]
            n_pos = yn.sum()
            value.append((n_pos + 1.0) / (len(idx) + 2.0))
            feature.append(-1)
            threshold.append(0.0)
            left.append(-1)
            right.append(-1)
            if len(idx) < self.min_samples_split or depth >= max_depth or n_pos in (0, len(idx)):
                continue
            f, t, d = _best_split(X[idx], yn, self._criterion)
            if d <= 0:
                continue
            go_left = X[idx, f] <= t
            feature[node], threshold[node] = f, t
            stack.append((idx[~go_left], depth + 1, node, True))
            stack.append((idx[go_left], depth + 1, node, False))
        self._feature = np.array(feature, dtype=np.intp)
        self._threshold = np.array(threshold)
        self._left = np.array(left, dtype=np.intp)
        self._right = np.array(right, dtype=np.intp)
        self._value = np.array(value)
        self.node_count_ = len(value)
        return self

    def _leaf_values(self, X):
        node = np.zeros(len(X), dtype=np.intp)
        active = np.flatnonzero(self._left[node] >= 0)
        while len(active):
            nd = node[active]
            go_left = X[active, self._feature[nd]] <= self._threshold[nd]
            node[active] = np.where(go_left, self._left[nd], self._right[nd])
            active = active[self._left[node[active]] >= 0]
        return self._value[node]

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        p = self._leaf_values(X)
        return np.column_stack([1.0 - p, p])

    def decision_function(self, X):
        return self.predict_proba(X)[:, 1] - 0.5

    def predict(self, X):
        p = self.predict_proba(X)[:, 1]
        return self.classes_[(p > 0.5).astype(int)]
