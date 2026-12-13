"""Alternating decision trees (Freund & Mason, ICML 1999)."""

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets, type_of_target
from sklearn.utils.validation import check_is_fitted, validate_data


class AlternatingDecisionTreeClassifier(ClassifierMixin, BaseEstimator):
    """Alternating decision tree: boosting that grows one readable tree.

    Boosted decision trees classify well but are hard to read, since the
    vote sums hundreds of trees. An alternating decision tree is a single
    tree of two kinds of nodes: prediction nodes hold a real-valued score and
    splitter nodes test one feature. A sample follows every splitter under
    each prediction node it reaches, and its score is the sum of the
    prediction nodes it reaches; the sign is the class. Each boosting round
    adds one splitter, with its two prediction nodes, under any prediction
    node already in the tree, choosing the node and the threshold that
    minimize the boosting bound

        Z = 2 (sqrt(W+(p, c) W-(p, c)) + sqrt(W+(p, not c) W-(p, not c))) + W(not p)

    where ``W+`` and ``W-`` are the weights of positive and negative
    training samples. The new prediction values are half the smoothed log
    ratio ``ln((W+ + 1) / (W- + 1))`` and the samples are reweighted by
    ``exp(-y r(x))``, as in AdaBoost. Decision trees, boosted stumps and
    voted trees are special cases.

    Prefer it to boosted trees when the model should be read or explained,
    and to a single decision tree when you want the accuracy of boosting and
    a margin-like score. It is binary, like the paper's algorithm; wrap it in
    :class:`~sklearn.multiclass.OneVsRestClassifier` for more classes.

    Parameters
    ----------
    n_estimators : int, default=10
        Boosting rounds, one splitter node each.
    smoothing : float, default=1.0
        Added to both weights in the log ratio of a prediction value.

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
    root_value_ : float
        Score of the root prediction node.
    rules_ : list of tuple
        One ``(parent, feature, threshold, value_le, value_gt)`` per round:
        the prediction node the splitter hangs under (0 is the root, round
        ``t`` adds nodes ``2t + 1`` for ``x[feature] <= threshold`` and
        ``2t + 2`` otherwise) and the two new prediction values.

    References
    ----------
    Y. Freund and L. Mason. The Alternating Decision Tree Learning Algorithm.
    In Proceedings of the Sixteenth International Conference on Machine
    Learning (ICML), 124-133, 1999.
    """

    _parameter_constraints = {
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "smoothing": [Interval(Real, 0, None, closed="neither")],
    }

    def __init__(self, n_estimators=10, smoothing=1.0):
        self.n_estimators = n_estimators
        self.smoothing = smoothing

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
        if len(self.classes_) != 2:
            raise ValueError(f"Need samples of 2 classes, got {len(self.classes_)} class.")
        n, p = X.shape
        target = 2.0 * y_idx - 1.0
        positive = target > 0
        eps = self.smoothing

        w = np.ones(n)
        self.root_value_ = 0.5 * np.log((w[positive].sum() + eps) / (w[~positive].sum() + eps))
        w *= np.exp(-target * self.root_value_)

        order = np.argsort(X, axis=0, kind="stable")
        masks = [np.ones(n, dtype=bool)]  # rows reaching each prediction node
        self.rules_ = []
        for _ in range(self.n_estimators):
            best = None  # (Z, node, feature, threshold)
            w_pos = np.where(positive, w, 0.0)
            w_neg = np.where(positive, 0.0, w)
            total = w.sum()
            for node, mask in enumerate(masks):
                outside = total - w[mask].sum()
                if best is not None and outside >= best[0]:
                    continue
                for j in range(p):
                    rows = order[mask[order[:, j]], j]
                    if len(rows) < 2:
                        continue
                    xs = X[rows, j]
                    gap = xs[1:] > xs[:-1]
                    if not gap.any():
                        continue
                    lp = np.cumsum(w_pos[rows])
                    ln = np.cumsum(w_neg[rows])
                    rp, rn = lp[-1] - lp[:-1], ln[-1] - ln[:-1]
                    lp, ln = lp[:-1], ln[:-1]
                    z = 2 * (np.sqrt(lp * ln) + np.sqrt(rp * rn)) + outside
                    z = np.where(gap, z, np.inf)
                    i = int(np.argmin(z))
                    if best is None or z[i] < best[0]:
                        best = (z[i], node, j, (xs[i] + xs[i + 1]) / 2)
            if best is None:
                break
            _, node, j, threshold = best
            left = masks[node] & (X[:, j] <= threshold)
            right = masks[node] & ~(X[:, j] <= threshold)
            values = []
            for side in (left, right):
                a = 0.5 * np.log(
                    (w[side & positive].sum() + eps) / (w[side & ~positive].sum() + eps)
                )
                w[side] *= np.exp(-target[side] * a)
                values.append(a)
            masks.extend([left, right])
            self.rules_.append((node, j, float(threshold), values[0], values[1]))
        return self

    def decision_function(self, X):
        """Sum of the prediction nodes reached; positive values favour ``classes_[1]``."""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        reach = [np.ones(len(X), dtype=bool)]
        score = np.full(len(X), self.root_value_)
        for node, j, threshold, value_le, value_gt in self.rules_:
            le = X[:, j] <= threshold
            left, right = reach[node] & le, reach[node] & ~le
            score += value_le * left + value_gt * right
            reach.extend([left, right])
        return score

    def predict_proba(self, X):
        """The score estimates half the log-odds, as in AdaBoost."""
        p1 = 1 / (1 + np.exp(-2 * self.decision_function(X)))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        F = self.decision_function(X)
        return self.classes_[(F > 0).astype(int)]
