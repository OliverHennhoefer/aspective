"""Logistic model trees (Landwehr, Hall & Frank, Machine Learning 2005)."""

from numbers import Integral

import numpy as np
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

Z_MAX = 3.0  # cap on LogitBoost's working response, as in Weka's SimpleLogistic


def _logitboost_step(X, Y, F):
    """One LogitBoost iteration with simple linear regression base learners.

    For each class, fits the working response by weighted least squares on
    the single attribute (with intercept) that reduces the weighted squared
    error most. Returns the per-class (attribute, slope, intercept) and the
    update of ``F``.
    """
    n, J = Y.shape
    P = softmax(F, axis=1)
    W = np.clip(P * (1 - P), 1e-10, None)
    Z = np.clip((Y - P) / W, -Z_MAX, Z_MAX)
    models = []
    fx = np.empty((n, J))
    for j in range(J):
        w, z = W[:, j], Z[:, j]
        sw = w.sum()
        xm = (w @ X) / sw
        zm = (w @ z) / sw
        Xc = X - xm
        sxx = w @ (Xc**2)
        sxz = (w * (z - zm)) @ Xc
        with np.errstate(divide="ignore", invalid="ignore"):
            reduction = np.where(sxx > 1e-12, sxz**2 / sxx, 0.0)
        a = int(np.argmax(reduction))
        slope = sxz[a] / sxx[a] if sxx[a] > 1e-12 else 0.0
        intercept = zm - slope * xm[a]
        models.append((a, slope, intercept))
        fx[:, j] = intercept + slope * X[:, a]
    if J > 1:
        fx = (J - 1) / J * (fx - fx.mean(axis=1, keepdims=True))
    return models, fx


def _apply(models, X, J):
    fx = np.column_stack([intercept + slope * X[:, a] for a, slope, intercept in models])
    if J > 1:
        fx = (J - 1) / J * (fx - fx.mean(axis=1, keepdims=True))
    return fx


def _boost(X, Y, F, n_iter):
    """Run ``n_iter`` LogitBoost iterations from ``F``; return the models and the new F."""
    models = []
    for _ in range(n_iter):
        step, fx = _logitboost_step(X, Y, F)
        models.append(step)
        F = F + fx
    return models, F


def _cv_iterations(X, y_idx, J, max_iter, stall, n_folds, rng):
    """Number of LogitBoost iterations with the fewest cross-validated errors."""
    errors = np.zeros(max_iter + 1)
    folds = StratifiedKFold(n_folds, shuffle=True, random_state=rng.randint(2**31 - 1))
    counts = np.bincount(y_idx, minlength=J)
    if counts[counts > 0].min() < n_folds:
        folds = None
    splits = (
        folds.split(X, y_idx) if folds is not None else [(np.arange(len(X)), np.arange(len(X)))]
    )
    for train, test in splits:
        Y = np.eye(J)[y_idx[train]]
        F, Ft = np.zeros((len(train), J)), np.zeros((len(test), J))
        best, since = np.inf, 0
        errors[0] += np.sum(Ft.argmax(axis=1) != y_idx[test])
        for m in range(1, max_iter + 1):
            step, fx = _logitboost_step(X[train], Y, F)
            F = F + fx
            Ft = Ft + _apply(step, X[test], J)
            e = np.sum(Ft.argmax(axis=1) != y_idx[test])
            errors[m] += e
            if e < best:
                best, since = e, 0
            else:
                since += 1
            if since >= stall:
                errors[m + 1 :] += e
                break
    return int(np.argmin(errors))


class _Node:
    __slots__ = (
        "models",
        "feature",
        "threshold",
        "left",
        "right",
        "errors",
        "n_leaves",
        "subtree_errors",
    )

    def __init__(self, models):
        self.models = models
        self.feature = -1
        self.threshold = 0.0
        self.left = self.right = None


def _entropy(counts):
    total = counts.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(total > 0, counts / total, 0)
        return -np.sum(np.where(p > 0, p * np.log2(p), 0), axis=-1)


def _c45_split(X, y_idx, J, min_leaf):
    """C4.5's binary split of a numeric attribute: the best gain ratio among
    attributes whose information gain is at least the average gain."""
    n = len(y_idx)
    parent = _entropy(np.bincount(y_idx, minlength=J).astype(float))
    candidates = []
    for f in range(X.shape[1]):
        order = np.argsort(X[:, f], kind="stable")
        xs, ys = X[order, f], y_idx[order]
        cum = np.cumsum(np.eye(J)[ys], axis=0)
        cut = np.nonzero(xs[1:] > xs[:-1])[0]  # split after position i
        cut = cut[(cut + 1 >= min_leaf) & (n - cut - 1 >= min_leaf)]
        if len(cut) == 0:
            continue
        left = cum[cut]
        right = cum[-1] - left
        nl = cut + 1.0
        nr = n - nl
        info = (nl * _entropy(left) + nr * _entropy(right)) / n
        gain = parent - info
        # C4.5 charges numeric splits log2(number of thresholds) / n.
        gain = gain - np.log2(len(cut)) / n
        k = int(np.argmax(gain))
        if gain[k] <= 0:
            continue
        split_info = -(nl[k] / n) * np.log2(nl[k] / n) - (nr[k] / n) * np.log2(nr[k] / n)
        threshold = (xs[cut[k]] + xs[cut[k] + 1]) / 2
        candidates.append((f, threshold, gain[k], gain[k] / split_info))
    if not candidates:
        return None
    mean_gain = np.mean([c[2] for c in candidates])
    eligible = [c for c in candidates if c[2] >= mean_gain - 1e-12]
    f, threshold, _, _ = max(eligible, key=lambda c: c[3])
    return f, threshold


def _grow(X, y_idx, J, F, n_iter, min_split, min_leaf, depth, max_depth):
    Y = np.eye(J)[y_idx]
    models, F = _boost(X, Y, F, n_iter)
    node = _Node(models)
    node.errors = float(np.sum(F.argmax(axis=1) != y_idx))
    if len(y_idx) < min_split or len(np.unique(y_idx)) < 2 or depth >= max_depth:
        return node
    split = _c45_split(X, y_idx, J, min_leaf)
    if split is None:
        return node
    node.feature, node.threshold = split
    go_left = X[:, node.feature] <= node.threshold
    node.left = _grow(
        X[go_left], y_idx[go_left], J, F[go_left], n_iter, min_split, min_leaf, depth + 1, max_depth
    )
    node.right = _grow(
        X[~go_left],
        y_idx[~go_left],
        J,
        F[~go_left],
        n_iter,
        min_split,
        min_leaf,
        depth + 1,
        max_depth,
    )
    return node


def _is_leaf(node):
    return node.left is None


def _subtree_stats(node):
    if _is_leaf(node):
        node.n_leaves, node.subtree_errors = 1, node.errors
    else:
        _subtree_stats(node.left)
        _subtree_stats(node.right)
        node.n_leaves = node.left.n_leaves + node.right.n_leaves
        node.subtree_errors = node.left.subtree_errors + node.right.subtree_errors
    return node


def _weakest_links(root):
    """CART's cost-complexity pruning sequence: the alphas at which the tree shrinks."""
    alphas = [0.0]
    tree = _copy(root)
    while not _is_leaf(tree):
        _subtree_stats(tree)
        best, link = np.inf, []

        def visit(node):
            nonlocal best, link
            if _is_leaf(node):
                return
            g = (node.errors - node.subtree_errors) / (node.n_leaves - 1)
            if g < best - 1e-12:
                best, link = g, [node]
            elif abs(g - best) <= 1e-12:
                link.append(node)
            visit(node.left)
            visit(node.right)

        visit(tree)
        for node in link:
            node.left = node.right = None
        alphas.append(max(best, alphas[-1]))
    return alphas


def _copy(node):
    new = _Node(node.models)
    new.feature, new.threshold, new.errors = node.feature, node.threshold, node.errors
    if not _is_leaf(node):
        new.left, new.right = _copy(node.left), _copy(node.right)
    return new


def _prune(node, alpha):
    """Prune ``node`` (in place) to the smallest subtree that is optimal at ``alpha``."""
    if _is_leaf(node):
        return node.errors, 1
    el, ll = _prune(node.left, alpha)
    er, lr = _prune(node.right, alpha)
    if node.errors + alpha <= el + er + alpha * (ll + lr) + 1e-12:
        node.left = node.right = None
        return node.errors, 1
    return el + er, ll + lr


def _decision(node, X, J, F):
    F = F + _apply_all(node.models, X, J)
    if _is_leaf(node):
        return F
    out = np.empty_like(F)
    go_left = X[:, node.feature] <= node.threshold
    if go_left.any():
        out[go_left] = _decision(node.left, X[go_left], J, F[go_left])
    if (~go_left).any():
        out[~go_left] = _decision(node.right, X[~go_left], J, F[~go_left])
    return out


def _apply_all(models, X, J):
    F = np.zeros((len(X), J))
    for step in models:
        F += _apply(step, X, J)
    return F


class LogisticModelTreeClassifier(ClassifierMixin, BaseEstimator):
    """Logistic model tree (LMT).

    A classification tree predicts a constant class in each leaf, and a
    logistic regression fits one linear boundary everywhere. A logistic
    model tree combines them: it is a decision tree with a logistic
    regression in every leaf. The logistic models are built by LogitBoost
    with simple linear regression on one attribute per step, which also
    selects attributes. Boosting starts at the root and continues down the
    tree, each child refining its parent's model on its own subset, so a
    leaf's model draws on the data of all its ancestors. The tree is grown
    with C4.5's splitting criterion and pruned by CART's cost-complexity
    pruning with the complexity chosen by cross-validation. Landwehr, Hall
    and Frank found it more accurate than C4.5, CART and logistic
    regression on 36 UCI datasets, and competitive with boosted trees,
    while still giving one readable tree.

    The number of LogitBoost iterations is chosen by cross-validation at
    the root and reused at every node, the paper's fast heuristic.

    Prefer it over a tree or a logistic regression when the classes are
    separated by different linear boundaries in different regions, or
    when a single tree is too coarse and a logistic regression too rigid.

    Parameters
    ----------
    max_iter : int, default=500
        Upper bound on the LogitBoost iterations tried at the root.
    stall : int, default=50
        Stops the search for the number of iterations after this many
        iterations without fewer cross-validated errors, as in Weka.
    min_samples_split : int, default=15
        Nodes with fewer samples are not split, the paper's 15.
    min_samples_leaf : int, default=2
        Smallest child of a split, C4.5's default.
    max_depth : int or None, default=None
        Maximum depth of the tree; None grows it until the leaves are pure or too small to split.
    cv : int, default=5
        Folds for the number of iterations and for the pruning complexity.
    random_state : int, RandomState instance or None, default=None
        Draws the cross-validation folds.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    n_iter_ : int
        LogitBoost iterations at each node.
    ccp_alpha_ : float
        Pruning complexity chosen by cross-validation.
    n_leaves_ : int
        Number of leaves in the fitted tree.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.tree.DecisionTreeClassifier : The vanilla model it is benchmarked against.
    sklearn.linear_model.LogisticRegression : The vanilla model it is benchmarked against.

    References
    ----------
    N. Landwehr, M. Hall and E. Frank. Logistic Model Trees. Machine
    Learning, 59(1-2):161-205, 2005.

    Examples
    --------
    >>> from aspective.tree import LogisticModelTreeClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = LogisticModelTreeClassifier(random_state=0).fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    _parameter_constraints = {
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "stall": [Interval(Integral, 1, None, closed="left")],
        "min_samples_split": [Interval(Integral, 2, None, closed="left")],
        "min_samples_leaf": [Interval(Integral, 1, None, closed="left")],
        "max_depth": [Interval(Integral, 0, None, closed="left"), None],
        "cv": [Interval(Integral, 2, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        max_iter=500,
        stall=50,
        min_samples_split=15,
        min_samples_leaf=2,
        max_depth=None,
        cv=5,
        random_state=None,
    ):
        self.max_iter = max_iter
        self.stall = stall
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.cv = cv
        self.random_state = random_state

    def _grow(self, X, y_idx):
        max_depth = np.inf if self.max_depth is None else self.max_depth
        F = np.zeros((len(X), self._J))
        return _grow(
            X,
            y_idx,
            self._J,
            F,
            self.n_iter_,
            self.min_samples_split,
            self.min_samples_leaf,
            0,
            max_depth,
        )

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self._J = J = len(self.classes_)
        rng = check_random_state(self.random_state)
        self.n_iter_ = _cv_iterations(X, y_idx, J, self.max_iter, self.stall, self.cv, rng)
        tree = self._grow(X, y_idx)
        alphas = _weakest_links(tree)

        # Choose the complexity by cross-validation, at the geometric means of
        # consecutive alphas of the full tree's pruning sequence, as in CART.
        betas = [np.sqrt(a * b) for a, b in zip(alphas[:-1], alphas[1:], strict=True)] + [
            alphas[-1] + 1.0
        ]
        counts = np.bincount(y_idx, minlength=J)
        if len(alphas) > 1 and counts.min() >= self.cv:
            errors = np.zeros(len(betas))
            folds = StratifiedKFold(self.cv, shuffle=True, random_state=rng.randint(2**31 - 1))
            for train, test in folds.split(X, y_idx):
                fold_tree = self._grow(X[train], y_idx[train])
                for b, beta in enumerate(betas):
                    pruned = _copy(fold_tree)
                    _prune(pruned, beta)
                    pred = _decision(pruned, X[test], J, np.zeros((len(test), J))).argmax(axis=1)
                    errors[b] += np.sum(pred != y_idx[test])
            self.ccp_alpha_ = float(betas[int(np.argmin(errors))])
        else:
            self.ccp_alpha_ = 0.0
        _prune(tree, self.ccp_alpha_)
        self.tree_ = _subtree_stats(tree)
        self.n_leaves_ = tree.n_leaves
        return self

    def decision_function(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        F = _decision(self.tree_, X, self._J, np.zeros((len(X), self._J)))
        return F[:, 1] - F[:, 0] if self._J == 2 else F

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return softmax(_decision(self.tree_, X, self._J, np.zeros((len(X), self._J))), axis=1)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
