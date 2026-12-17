"""Bagging pruned by orientation ordering (Martínez-Muñoz & Suárez, ICML 2006)."""

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


class OrderedBaggingClassifier(ClassifierMixin, BaseEstimator):
    """Bagging that keeps only the trees chosen by orientation ordering.

    Bagging averages all of its trees in random order. Martínez-Muñoz and
    Suárez order the trees so that the first ones complement each other, and
    keep only the start of the ordering. Each tree gets a signature vector
    on the training data, ``c_i = +1`` where it classifies example ``i``
    correctly and ``-1`` otherwise. The reference direction is the
    projection of the all-ones vector onto the hyperplane orthogonal to the
    signature of the whole ensemble, and the trees are sorted by the angle
    between their signature and this reference. Trees with small angles
    correct the examples the ensemble gets wrong. Keeping the first 20%
    gave lower error than the full bagging ensemble in the paper, at a fifth
    of the prediction cost.

    Parameters
    ----------
    n_estimators : int, default=200
        Size of the bagging pool.
    keep_fraction : float in (0, 1], default=0.2
        Fraction of the pool kept after ordering.
    max_depth : int or None, default=None
        Depth of the trees; None grows them fully.
    random_state : int, RandomState instance or None, default=None
        Seed or random number generator for reproducible results.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    estimators_ : list of DecisionTreeClassifier
        The kept trees, in the selected order.
    order_ : ndarray of shape (n_estimators,)
        Indices of the pool's trees, in increasing angle.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.ensemble.BaggingClassifier : The vanilla model it is benchmarked against.

    References
    ----------
    G. Martínez-Muñoz and A. Suárez. Pruning in ordered bagging ensembles.
    In Proceedings of the 23rd International Conference on Machine Learning
    (ICML), pages 609-616, 2006.

    Examples
    --------
    >>> from aspective.ensemble import OrderedBaggingClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = OrderedBaggingClassifier(random_state=0).fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    _parameter_constraints = {
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "keep_fraction": [Interval(Real, 0, 1, closed="right")],
        "max_depth": [Interval(Integral, 1, None, closed="left"), None],
        "random_state": ["random_state"],
    }

    def __init__(self, n_estimators=200, keep_fraction=0.2, max_depth=None, random_state=None):
        self.n_estimators = n_estimators
        self.keep_fraction = keep_fraction
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        pool = BaggingClassifier(
            DecisionTreeClassifier(max_depth=self.max_depth),
            n_estimators=self.n_estimators,
            random_state=self.random_state,
        ).fit(X, y_idx)
        trees = pool.estimators_
        signatures = np.stack(
            [np.where(t.predict(X).astype(int) == y_idx, 1.0, -1.0) for t in trees]
        )
        ens = signatures.sum(axis=0)
        ones = np.ones(len(y_idx))
        denom = ens @ ens
        ref = ones - (ones @ ens) / denom * ens if denom > 0 else ones
        ref_norm = np.linalg.norm(ref)
        if ref_norm < 1e-12:  # every tree is perfect on the training data
            angles = np.zeros(len(trees))
        else:
            cos = signatures @ ref / (np.linalg.norm(signatures, axis=1) * ref_norm)
            angles = np.arccos(np.clip(cos, -1.0, 1.0))
        self.order_ = np.argsort(angles, kind="stable")
        n_keep = max(1, int(round(self.keep_fraction * len(trees))))
        self.estimators_ = [trees[i] for i in self.order_[:n_keep]]
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        votes = np.zeros((len(X), len(self.classes_)))
        rows = np.arange(len(X))
        for tree in self.estimators_:
            # Trees were fit on class indices; a bootstrap may miss a class.
            pred = tree.classes_[np.argmax(tree.predict_proba(X), axis=1)].astype(int)
            votes[rows, pred] += 1.0
        return votes / len(self.estimators_)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
