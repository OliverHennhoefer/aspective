"""Modest AdaBoost (Vezhnevets & Vezhnevets, GraphiCon 2005)."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets, type_of_target
from sklearn.utils.validation import check_is_fitted, validate_data


class ModestAdaBoostClassifier(ClassifierMixin, BaseEstimator):
    """Modest AdaBoost: Gentle AdaBoost that discounts what is already learned.

    Gentle AdaBoost fits each round's tree to the current weights alone, so
    late rounds chase the hardest, often noisy, points and the ensemble
    overfits. Modest AdaBoost keeps a second, inverted distribution
    ``1 - w`` (renormalized) that is large on the points the ensemble
    already classifies well. In each leaf of the round's regression tree,
    the output is ``P_w(+1) (1 - P_inv(+1)) - P_w(-1) (1 - P_inv(-1))``,
    the weighted shares of each class in the leaf under ``w``, each
    discounted by its share under the inverted weights. A leaf whose points
    are already well classified gets a small vote, so later rounds make
    modest corrections and the steps stay bounded in [-1, 1].

    Prefer it to AdaBoost when the labels are noisy and boosting overfits.
    It is binary, like the paper's algorithm; wrap it in
    :class:`~sklearn.multiclass.OneVsRestClassifier` for more classes.

    Parameters
    ----------
    n_estimators : int, default=100
        Boosting rounds, one regression tree each.
    max_depth : int, default=3
        Depth of the regression trees.
    random_state : int, RandomState instance or None, default=None
        Only used to break ties between equally good splits.

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
        Class labels seen during fit.
    estimators_ : list of DecisionTreeRegressor
        The fitted ensemble members.
    leaf_values_ : list of ndarray
        Output of each tree's nodes, indexed by node id.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.ensemble.AdaBoostClassifier : The vanilla model it is benchmarked against.

    References
    ----------
    A. Vezhnevets and V. Vezhnevets. 'Modest AdaBoost' - Teaching AdaBoost
    to Generalize Better. In GraphiCon, 2005.

    Examples
    --------
    >>> from aspective.ensemble import ModestAdaBoostClassifier
    >>> from sklearn.datasets import load_breast_cancer
    >>> X, y = load_breast_cancer(return_X_y=True)
    >>> clf = ModestAdaBoostClassifier(random_state=0).fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    _parameter_constraints = {
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "max_depth": [Interval(Integral, 1, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(self, n_estimators=100, max_depth=3, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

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
        rng = check_random_state(self.random_state)
        target = 2.0 * y_idx - 1.0
        pos = target > 0
        w = np.full(len(X), 1.0 / len(X))
        self.estimators_, self.leaf_values_ = [], []
        for _ in range(self.n_estimators):
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth, random_state=rng.randint(np.iinfo(np.int32).max)
            )
            tree.fit(X, target, sample_weight=w)
            leaf = tree.apply(X)
            inv = 1.0 - w
            inv /= inv.sum()
            n_nodes = tree.tree_.node_count

            def mass(weights, mask, leaf=leaf, n_nodes=n_nodes):
                return np.bincount(leaf[mask], weights=weights[mask], minlength=n_nodes)

            values = mass(w, pos) * (1 - mass(inv, pos)) - mass(w, ~pos) * (1 - mass(inv, ~pos))
            f = values[leaf]
            w = w * np.exp(-target * f)
            w /= w.sum()
            self.estimators_.append(tree)
            self.leaf_values_.append(values)
        return self

    def decision_function(self, X):
        """The additive model ``F``; positive values favour ``classes_[1]``."""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return np.sum(
            [v[t.apply(X)] for t, v in zip(self.estimators_, self.leaf_values_, strict=True)],
            axis=0,
        )

    def predict_proba(self, X):
        """A logistic squashing of ``F``; it ranks like ``F`` but is not calibrated."""
        p1 = 1 / (1 + np.exp(-2 * self.decision_function(X)))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        F = self.decision_function(X)
        return self.classes_[(F > 0).astype(int)]
