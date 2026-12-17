"""Oblique random forests with ridge splits (Menze et al., ECML PKDD 2011)."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from ..tree._array_tree import best_threshold_split, classification_stats, grow

_LAMBDAS = np.logspace(-3, 3, 13)


def _ridge_gcv(Xc, t):
    """Ridge coefficients for centred ``Xc`` and ``t``, penalty chosen by GCV."""
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    Ut = U.T @ t
    n = len(t)
    resid0 = t @ t - Ut @ Ut  # part of t outside the column space
    best, best_beta = np.inf, None
    for lam in _LAMBDAS * n:
        f = s**2 / (s**2 + lam)
        rss = resid0 + (((1 - f) * Ut) ** 2).sum()
        dof = f.sum()
        gcv = rss / max(n - dof, 1e-12) ** 2
        if gcv < best:
            best = gcv
            best_beta = Vt.T @ (f / np.where(s > 0, s, 1.0) * Ut)
    return best_beta


class _RidgeSplitter:
    def __init__(self, X, y_idx, Y, mtry, rng):
        self.X, self.y_idx, self.Y, self.mtry, self.rng = X, y_idx, Y, mtry, rng

    def __call__(self, rows):
        X, Y = self.X[rows], self.Y[rows]
        present = np.flatnonzero(Y.sum(axis=0) > 0)
        p = X.shape[1]
        for _ in range(3):
            feats = self.rng.choice(p, size=self.mtry, replace=False)
            Xs = X[:, feats]
            Xc = Xs - Xs.mean(axis=0)
            if not np.any(Xc):
                continue
            target_class = present[-1] if len(present) == 2 else self.rng.choice(present)
            t = np.where(self.y_idx[rows] == target_class, 1.0, -1.0)
            beta = _ridge_gcv(Xc, t - t.mean())
            if not np.any(beta):
                continue
            imp, thr = best_threshold_split(Xs @ beta, Y)
            if thr is None:
                continue
            w = np.zeros(p)
            w[feats] = beta
            return w, thr
        return None


class ObliqueRandomForestClassifier(ClassifierMixin, BaseEstimator):
    """Oblique random forest with ridge regression splits (oRF-ridge).

    A random forest splits each node on one of ``mtry`` random features.
    Menze et al. split instead on a linear combination of the ``mtry``
    features, found by ridge regression of the class (coded +1/-1) on them
    at that node with the penalty chosen by generalized cross-validation,
    and cut at the threshold of least Gini impurity. On data with
    correlated features, such as spectra, oblique splits separate the
    classes with far fewer cuts. Trees are grown on bootstrap samples to
    purity and vote by averaging their leaf class frequencies. With more
    than two classes each node regresses one present class, picked at
    random, against the rest.

    Prefer it to a random forest when features are numeric and correlated,
    so that class boundaries are oblique.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of ensemble members.
    max_features : "sqrt" or int, default="sqrt"
        Features per split (``mtry``).
    random_state : int, RandomState instance or None, default=None
        Seed or random number generator for reproducible results.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    estimators_ : list
        The fitted trees.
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
    B. H. Menze, B. M. Kelm, D. N. Splitthoff, U. Koethe and F. A.
    Hamprecht. On Oblique Random Forests. In Machine Learning and Knowledge
    Discovery in Databases (ECML PKDD), LNCS 6912, 453-469, 2011.

    Examples
    --------
    >>> from aspective.ensemble import ObliqueRandomForestClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = ObliqueRandomForestClassifier(random_state=0).fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    _parameter_constraints = {
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "max_features": [StrOptions({"sqrt"}), Interval(Integral, 1, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(self, n_estimators=100, max_features="sqrt", random_state=None):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        rng = check_random_state(self.random_state)
        n, p = X.shape
        self._mean = X.mean(axis=0)
        scale = X.std(axis=0)
        self._scale = np.where(scale > 1e-12, scale, 1.0)
        Z = (X - self._mean) / self._scale
        Y = np.eye(len(self.classes_))[y_idx]
        mtry = max(1, int(np.sqrt(p))) if self.max_features == "sqrt" else min(self.max_features, p)
        self.estimators_ = []
        for _ in range(self.n_estimators):
            boot = rng.randint(0, n, size=n)
            Zb, Yb = Z[boot], Y[boot]
            splitter = _RidgeSplitter(Zb, y_idx[boot], Yb, mtry, rng)
            self.estimators_.append(grow(Zb, Yb, splitter, classification_stats(Yb)))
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
