"""NBTree, a naive Bayes / decision tree hybrid (Kohavi, KDD 1996)."""

from numbers import Integral, Real

import numpy as np
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from ._discrete import _DiscreteEncoderMixin


def _nb_log_tables(flat, y, n_values, n_classes, card_of_value, alpha):
    """Laplace-smoothed log P(value | class) and log P(class) from counts."""
    counts = np.bincount(
        flat.ravel() * n_classes + np.repeat(y, flat.shape[1]), minlength=n_values * n_classes
    ).reshape(n_values, n_classes)
    class_counts = np.bincount(y, minlength=n_classes).astype(float)
    log_cond = np.log(counts + alpha) - np.log(
        class_counts[None, :] + alpha * card_of_value[:, None]
    )
    log_prior = np.log(class_counts + alpha) - np.log(len(y) + alpha * n_classes)
    return log_cond, log_prior


def _nb_cv_correct(flat, y, folds, n_folds, n_values, n_classes, card_of_value, alpha):
    """Number of rows naive Bayes classifies correctly in k-fold CV.

    Counts are taken once for the node and once per fold, so a fold's model
    is the node's counts minus the fold's: no refitting.
    """
    n, p = flat.shape
    keys = flat * n_classes + y[:, None]
    total = np.bincount(keys.ravel(), minlength=n_values * n_classes).reshape(n_values, n_classes)
    total_class = np.bincount(y, minlength=n_classes)
    correct = 0
    for f in range(n_folds):
        held = folds == f
        if not held.any():
            continue
        fold = np.bincount(keys[held].ravel(), minlength=n_values * n_classes).reshape(
            n_values, n_classes
        )
        counts = total - fold
        class_counts = (total_class - np.bincount(y[held], minlength=n_classes)).astype(float)
        n_train = n - held.sum()
        log_cond = np.log(counts + alpha) - np.log(
            class_counts[None, :] + alpha * card_of_value[:, None]
        )
        log_prior = np.log(class_counts + alpha) - np.log(n_train + alpha * n_classes)
        scores = log_prior + log_cond[flat[held]].sum(axis=1)
        correct += int(np.sum(np.argmax(scores, axis=1) == y[held]))
    return correct


def _entropy_threshold(x, y, n_classes, min_leaf):
    """The threshold on ``x`` with the lowest weighted class entropy, or None."""
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    n = len(xs)
    onehot = np.zeros((n, n_classes))
    onehot[np.arange(n), ys] = 1.0
    left = np.cumsum(onehot, axis=0)[:-1]  # left[i] = class counts of xs[: i + 1]
    right = left[-1] + onehot[-1] - left
    n_left = np.arange(1, n)
    valid = (xs[1:] > xs[:-1]) & (n_left >= min_leaf) & (n - n_left >= min_leaf)
    if not valid.any():
        return None

    def ent(c, m):
        p = c / m[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            return -np.sum(np.where(p > 0, p * np.log(p), 0.0), axis=1)

    cost = n_left * ent(left, n_left) + (n - n_left) * ent(right, n - n_left)
    cost = np.where(valid, cost, np.inf)
    i = int(np.argmin(cost))
    return (xs[i] + xs[i + 1]) / 2


def _class_entropy(counts):
    n = counts.sum()
    p = counts[counts > 0] / n
    return -np.sum(p * np.log2(p))


def _mdl_cuts(x, y, n_classes):
    """Fayyad & Irani's recursive entropy discretization with the MDL stopping rule."""
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    onehot = np.zeros((len(xs), n_classes))
    onehot[np.arange(len(xs)), ys] = 1.0
    cum = np.vstack([np.zeros(n_classes), np.cumsum(onehot, axis=0)])
    cuts = []
    stack = [(0, len(xs))]
    while stack:
        lo, hi = stack.pop()
        n = hi - lo
        if n < 2:
            continue
        boundary = np.flatnonzero(xs[lo + 1 : hi] > xs[lo : hi - 1]) + lo + 1
        if len(boundary) == 0:
            continue
        total = cum[hi] - cum[lo]
        left = cum[boundary] - cum[lo]
        right = total - left
        n_left = left.sum(axis=1)
        n_right = n - n_left
        with np.errstate(divide="ignore", invalid="ignore"):
            pl = left / n_left[:, None]
            pr = right / n_right[:, None]
            el = -np.sum(np.where(pl > 0, pl * np.log2(pl), 0.0), axis=1)
            er = -np.sum(np.where(pr > 0, pr * np.log2(pr), 0.0), axis=1)
        cost = (n_left * el + n_right * er) / n
        i = int(np.argmin(cost))
        ent = _class_entropy(total)
        gain = ent - cost[i]
        k = np.count_nonzero(total)
        k1 = np.count_nonzero(left[i])
        k2 = np.count_nonzero(right[i])
        delta = np.log2(3.0**k - 2) - (k * ent - k1 * el[i] - k2 * er[i])
        if gain <= (np.log2(n - 1) + delta) / n:
            continue
        b = boundary[i]
        cuts.append((xs[b - 1] + xs[b]) / 2)
        stack.append((lo, b))
        stack.append((b, hi))
    return np.sort(np.array(cuts))


class NBTreeClassifier(_DiscreteEncoderMixin, ClassifierMixin, BaseEstimator):
    """NBTree: a decision tree with a naive Bayes classifier in every leaf.

    Naive Bayes is accurate when its independence assumption roughly holds and
    scales well, but its accuracy stops growing with more data; a decision
    tree keeps improving with more data but fragments it. NBTree grows a tree
    only where splitting helps naive Bayes: at each node, every attribute is
    split at the threshold of lowest class entropy, and the split's utility is
    the 5-fold cross-validated accuracy of naive Bayes in the children. The
    best split is kept if it cuts the node's own cross-validated naive Bayes
    error by more than 5% (relative) and the node holds at least 30 samples;
    otherwise the node becomes a naive Bayes leaf.

    Prefer it to naive Bayes when the data are large or the features interact
    differently in different regions, and to a single tree when you want class
    probabilities that use every feature in each leaf.

    Naive Bayes works on discretized features. As in the paper, they are cut
    once, on the whole training set, by Fayyad and Irani's entropy-based
    discretization with the MDL stopping rule; the leaves count these bins
    with Laplace smoothing. Splits use the raw feature values.

    Parameters
    ----------
    n_bins : "mdl", int or None, default="mdl"
        How naive Bayes discretizes features: "mdl" for Fayyad and Irani's
        supervised entropy discretization (the paper's), an int for that many
        quantile bins, or None to treat every distinct value as a category.
    min_samples_split : int, default=30
        Nodes with fewer samples become leaves (30 in the paper).
    min_relative_gain : float, default=0.05
        Smallest relative reduction in cross-validated error that justifies a
        split (5% in the paper).
    n_folds : int, default=5
        Folds of the cross-validation that scores naive Bayes at each node.
    alpha : float, default=1.0
        Laplace smoothing of the leaf models.
    random_state : int, RandomState instance or None, default=None
        Seeds the cross-validation folds.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    n_leaves_ : int
        Number of naive Bayes leaves.
    max_depth_ : int
        Depth of the deepest leaf (0 for a single naive Bayes).
    cut_points_ : list of ndarray
        With ``n_bins="mdl"``, the discretization's cut points per feature.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.naive_bayes.CategoricalNB : The vanilla model it is benchmarked against.
    sklearn.tree.DecisionTreeClassifier : The vanilla model it is benchmarked against.

    References
    ----------
    R. Kohavi. Scaling Up the Accuracy of Naive-Bayes Classifiers: a
    Decision-Tree Hybrid. In Proceedings of the Second International
    Conference on Knowledge Discovery and Data Mining (KDD), 202-207, 1996.

    Examples
    --------
    >>> from aspective.naive_bayes import NBTreeClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = NBTreeClassifier(random_state=0).fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.95
    """

    _parameter_constraints = {
        "n_bins": [StrOptions({"mdl"}), Interval(Integral, 2, None, closed="left"), None],
        "min_samples_split": [Interval(Integral, 2, None, closed="left")],
        "min_relative_gain": [Interval(Real, 0, 1, closed="left")],
        "n_folds": [Interval(Integral, 2, None, closed="left")],
        "alpha": [Interval(Real, 0, None, closed="neither")],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        n_bins="mdl",
        min_samples_split=30,
        min_relative_gain=0.05,
        n_folds=5,
        alpha=1.0,
        random_state=None,
    ):
        self.n_bins = n_bins
        self.min_samples_split = min_samples_split
        self.min_relative_gain = min_relative_gain
        self.n_folds = n_folds
        self.alpha = alpha
        self.random_state = random_state

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)
        codes = self._codes(X, y_idx, fit=True)
        n, p = codes.shape
        card = np.array([len(c) + 1 for c in self._categories])
        self._offsets = np.concatenate([[0], np.cumsum(card)[:-1]])
        self._n_values = int(card.sum())
        self._card_of_value = np.repeat(card, card).astype(float)
        flat = codes + self._offsets
        rng = check_random_state(self.random_state)
        folds = rng.randint(self.n_folds, size=n)

        # Nodes: [feature, threshold, left, right, leaf]; leaves hold NB tables.
        self._nodes = []
        self._leaves = []
        depth_of = {}
        stack = [(np.arange(n), None, 0)]  # (rows, (parent, side), depth)
        while stack:
            rows, parent, depth = stack.pop()
            node = len(self._nodes)
            self._nodes.append([-1, 0.0, -1, -1, -1])
            if parent is not None:
                self._nodes[parent[0]][2 + parent[1]] = node
            split = self._best_split(X[rows], flat[rows], y_idx[rows], folds[rows], n_classes)
            if split is None:
                self._nodes[node][4] = len(self._leaves)
                self._leaves.append(
                    _nb_log_tables(
                        flat[rows],
                        y_idx[rows],
                        self._n_values,
                        n_classes,
                        self._card_of_value,
                        self.alpha,
                    )
                )
                depth_of[node] = depth
                continue
            feature, threshold = split
            self._nodes[node][0], self._nodes[node][1] = feature, threshold
            go_left = X[rows, feature] <= threshold
            stack.append((rows[~go_left], (node, 1), depth + 1))
            stack.append((rows[go_left], (node, 0), depth + 1))

        self.n_leaves_ = len(self._leaves)
        self.max_depth_ = max(depth_of.values())
        return self

    def _codes(self, X, y_idx=None, fit=False):
        if self.n_bins != "mdl":
            return self._encode(X, fit=fit)
        if fit:
            n_classes = len(self.classes_)
            self.cut_points_ = [_mdl_cuts(X[:, j], y_idx, n_classes) for j in range(X.shape[1])]
            # One code per interval; the unseen-value slot stays empty.
            self._categories = [np.arange(len(c) + 1) for c in self.cut_points_]
        return np.column_stack(
            [np.searchsorted(c, X[:, j], side="left") for j, c in enumerate(self.cut_points_)]
        ).astype(np.intp)

    def _best_split(self, X, flat, y, folds, n_classes):
        n = len(y)
        if n < self.min_samples_split or np.all(y == y[0]):
            return None
        args = (self.n_folds, self._n_values, n_classes, self._card_of_value, self.alpha)
        node_error = n - _nb_cv_correct(flat, y, folds, *args)
        if node_error == 0:
            return None
        best = None
        for j in range(X.shape[1]):
            threshold = _entropy_threshold(X[:, j], y, n_classes, min_leaf=2)
            if threshold is None:
                continue
            left = X[:, j] <= threshold
            correct = _nb_cv_correct(flat[left], y[left], folds[left], *args)
            correct += _nb_cv_correct(flat[~left], y[~left], folds[~left], *args)
            if best is None or correct > best[0]:
                best = (correct, j, threshold)
        if best is None:
            return None
        split_error = n - best[0]
        if (node_error - split_error) / node_error <= self.min_relative_gain:
            return None
        return best[1], best[2]

    def _leaf_index(self, X):
        out = np.empty(len(X), dtype=np.intp)
        stack = [(0, np.arange(len(X)))]
        while stack:
            node, rows = stack.pop()
            feature, threshold, left, right, leaf = self._nodes[node]
            if leaf >= 0:
                out[rows] = leaf
                continue
            go_left = X[rows, feature] <= threshold
            stack.append((left, rows[go_left]))
            stack.append((right, rows[~go_left]))
        return out

    def _joint_log_likelihood(self, X):
        flat = self._codes(X) + self._offsets
        leaves = self._leaf_index(X)
        jll = np.empty((len(X), len(self.classes_)))
        for leaf in np.unique(leaves):
            rows = leaves == leaf
            log_cond, log_prior = self._leaves[leaf]
            jll[rows] = log_prior + log_cond[flat[rows]].sum(axis=1)
        return jll

    def predict_log_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        jll = self._joint_log_likelihood(X)
        return jll - logsumexp(jll, axis=1, keepdims=True)

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return self.classes_[np.argmax(self._joint_log_likelihood(X), axis=1)]
