"""Forest-RC: random forests with random linear-combination splits (Breiman, Machine Learning 2001)."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from ..tree._array_tree import best_threshold_split, classification_stats, grow


class _CombinationSplitter:
    def __init__(self, X, Y, n_combined, n_candidates, rng):
        self.X, self.Y = X, Y
        self.n_combined, self.n_candidates, self.rng = n_combined, n_candidates, rng

    def __call__(self, rows):
        X, Y = self.X[rows], self.Y[rows]
        p = X.shape[1]
        L = min(self.n_combined, p)
        best = (np.inf, None, None)
        for _ in range(self.n_candidates):
            feats = self.rng.choice(p, size=L, replace=False)
            w = np.zeros(p)
            w[feats] = self.rng.uniform(-1, 1, size=L)
            imp, t = best_threshold_split(X @ w, Y)
            if imp < best[0]:
                best = (imp, w, t)
        if best[1] is None:
            return None
        return best[1], best[2]


def _grow_forest(Z, y_idx, n_classes, n_estimators, n_combined, n_candidates, rng):
    n = len(Z)
    Y = np.eye(n_classes)[y_idx]
    trees, oob = [], np.zeros((n, n_classes))
    for _ in range(n_estimators):
        boot = rng.randint(0, n, size=n)
        splitter = _CombinationSplitter(Z[boot], Y[boot], n_combined, n_candidates, rng)
        tree = grow(Z[boot], Y[boot], splitter, classification_stats(Y[boot]))
        trees.append(tree)
        out = np.setdiff1d(np.arange(n), boot)
        if len(out):
            counts = tree.value[tree.apply(Z[out])]
            oob[out] += counts / counts.sum(axis=1, keepdims=True)
    seen = oob.sum(axis=1) > 0
    error = float(np.mean(np.argmax(oob[seen], axis=1) != y_idx[seen])) if seen.any() else 1.0
    return trees, error


class ForestRCClassifier(ClassifierMixin, BaseEstimator):
    """Forest-RC: a random forest that splits on random linear combinations.

    In the paper that introduced random forests, Breiman proposed two
    forests. Forest-RI, the one in every library, splits each node on the
    best of a few randomly chosen features. Forest-RC instead creates, at
    each node, ``n_candidates`` new features, each a combination of
    ``n_combined`` = 3 random features with coefficients drawn uniformly
    from [-1, 1], and splits on the best of them. The splits are oblique,
    and the trees are less correlated when there are few features. As in
    the paper, the number of candidate combinations is chosen between 2 and
    8 by the forest's out-of-bag error. Trees are grown on bootstrap
    samples to purity, features are standardized internally and splits are
    chosen by Gini impurity.

    Prefer it to a random forest when there are few features, or when class
    boundaries are oblique.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of ensemble members.
    n_combined : int, default=3
        Features in each linear combination (``L`` in the paper).
    n_candidates : sequence of int, default=(2, 8)
        Candidate values of ``F``, the number of combinations tried per
        node; the one with the smallest out-of-bag error is kept.
    random_state : int, RandomState instance or None, default=None
        Seed or random number generator for reproducible results.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    estimators_ : list
        The fitted oblique trees.
    n_candidates_ : int
        The chosen ``F``.
    oob_error_ : float
        Out-of-bag error of the kept forest.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.ensemble.RandomForestClassifier : The vanilla model it is benchmarked against.

    References
    ----------
    L. Breiman. Random Forests. Machine Learning, 45(1):5-32, 2001.

    Examples
    --------
    >>> from aspective.ensemble import ForestRCClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = ForestRCClassifier(random_state=0).fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    _parameter_constraints = {
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "n_combined": [Interval(Integral, 1, None, closed="left")],
        "n_candidates": ["array-like"],
        "random_state": ["random_state"],
    }

    def __init__(self, n_estimators=100, n_combined=3, n_candidates=(2, 8), random_state=None):
        self.n_estimators = n_estimators
        self.n_combined = n_combined
        self.n_candidates = n_candidates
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
        best = None
        for F in self.n_candidates:
            trees, error = _grow_forest(
                Z, y_idx, len(self.classes_), self.n_estimators, self.n_combined, int(F), rng
            )
            if best is None or error < best[0]:
                best = (error, int(F), trees)
        self.oob_error_, self.n_candidates_, self.estimators_ = best
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        Z = (X - self._mean) / self._scale
        proba = np.zeros((len(X), len(self.classes_)))
        for tree in self.estimators_:
            counts = tree.value[tree.apply(Z)]
            proba += counts / counts.sum(axis=1, keepdims=True)
        return proba / len(self.estimators_)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
