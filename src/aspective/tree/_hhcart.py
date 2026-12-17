"""HHCART oblique decision trees (Wickramarachchi et al., CSDA 2016)."""

from numbers import Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from ._array_tree import (
    _reachable_leaves,
    best_threshold_split,
    classification_stats,
    grow,
    select_by_holdout,
)


class _HouseholderSplitter:
    def __init__(self, X, y_idx, Y, eigenvectors, tau):
        self.X, self.y_idx, self.Y = X, y_idx, Y
        self.eigenvectors, self.tau = eigenvectors, tau

    def _best_axis(self, Z, Y):
        best = (np.inf, None, None)
        for j in range(Z.shape[1]):
            imp, t = best_threshold_split(Z[:, j], Y)
            if imp < best[0]:
                best = (imp, j, t)
        return best

    def __call__(self, rows):
        X, Y, y = self.X[rows], self.Y[rows], self.y_idx[rows]
        p = X.shape[1]
        imp, j, t = self._best_axis(X, Y)
        best = (imp, None if j is None else np.eye(p)[j], t)
        e1 = np.eye(p)[0]
        for c in np.unique(y):
            Xc = X[y == c]
            if len(Xc) < 2 or np.all(Xc == Xc[0]):
                continue
            vals, vecs = np.linalg.eigh(np.cov(Xc, rowvar=False).reshape(p, p))
            order = np.argsort(-vals)
            if self.eigenvectors == "dominant":
                order = order[:1]
            for k in order:
                if vals[k] <= 1e-12:
                    continue
                d = vecs[:, k]
                if np.min(np.linalg.norm(np.abs(d)[None, :] - np.eye(p), axis=1)) < self.tau:
                    continue  # already near an axis: the axis-parallel search covers it
                u = e1 - d
                norm = np.linalg.norm(u)
                if norm < 1e-12:
                    continue
                u /= norm
                H = np.eye(p) - 2.0 * np.outer(u, u)
                imp, j, t = self._best_axis(X @ H, Y)
                if imp < best[0]:
                    best = (imp, H[:, j], t)
        if best[1] is None:
            return None
        return best[1], best[2]


class HHCARTClassifier(ClassifierMixin, BaseEstimator):
    """HHCART: oblique decision tree through Householder reflections.

    At each node HHCART computes, for every class, the eigenvectors of that
    class's covariance matrix at the node. For an eigenvector ``d`` it
    reflects the data with the Householder matrix ``H = I - 2 u u'``, ``u =
    (e_1 - d) / ||e_1 - d||``, which maps ``d`` onto the first axis, and
    searches all axis-parallel splits of the reflected data; each is an
    oblique split of the original data. The best split over all reflections
    and the original axes is kept. The split is found by sorting, as in
    CART, with no random search. The tree is grown to purity on 90% of the
    training data and pruned by cost complexity on the other 10% with the
    0-SE rule, as in the paper. Features are standardized internally and
    splits are chosen by Gini impurity.

    Prefer it to CART when class boundaries are oblique and follow the
    orientation of the classes.

    Parameters
    ----------
    eigenvectors : {"dominant", "all"}, default="dominant"
        HHCART(D) reflects along each class's dominant eigenvector, HHCART(A)
        along all of them (slower by about a factor ``n_features``).
    tau : float, default=0.05
        Eigenvectors within this distance of an axis are not reflected.
    prune_fraction : float, default=0.1
        Fraction of the data held out to prune the tree.
    random_state : int, RandomState instance or None, default=None
        Draws the pruning holdout.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    tree_ : object
        The fitted oblique tree.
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

    References
    ----------
    D. C. Wickramarachchi, B. L. Robertson, M. Reale, C. J. Price and J.
    Brown. HHCART: An oblique decision tree. Computational Statistics &
    Data Analysis, 96:12-23, 2016.

    Examples
    --------
    >>> from aspective.tree import HHCARTClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = HHCARTClassifier(random_state=0).fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.99
    """

    _parameter_constraints = {
        "eigenvectors": [StrOptions({"dominant", "all"})],
        "tau": [Interval(Real, 0, None, closed="left")],
        "prune_fraction": [Interval(Real, 0, 1, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(self, eigenvectors="dominant", tau=0.05, prune_fraction=0.1, random_state=None):
        self.eigenvectors = eigenvectors
        self.tau = tau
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
            hold, rows = perm[:n_hold], perm[n_hold:]
        else:
            hold, rows = np.array([], dtype=np.intp), np.arange(n)
        splitter = _HouseholderSplitter(Z[rows], y_idx[rows], Y[rows], self.eigenvectors, self.tau)
        tree = grow(Z[rows], Y[rows], splitter, classification_stats(Y[rows]))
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
        counts = self.tree_.value[self.tree_.apply((X - self._mean) / self._scale)]
        return counts / counts.sum(axis=1, keepdims=True)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
