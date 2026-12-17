"""Gentle AdaBoost (Friedman, Hastie & Tibshirani, Annals of Statistics 2000)."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets, type_of_target
from sklearn.utils.validation import check_is_fitted, validate_data


class GentleAdaBoostClassifier(ClassifierMixin, BaseEstimator):
    """Gentle AdaBoost: AdaBoost by Newton steps on the exponential loss.

    Friedman, Hastie and Tibshirani showed that AdaBoost fits an additive
    model ``F`` by stagewise minimization of the exponential loss
    ``exp(-y F(x))``. Discrete AdaBoost takes each step with a classifier
    and a line search, Real AdaBoost with half the log-ratio of weighted
    class probabilities, which can be huge where a leaf is almost pure.
    Gentle AdaBoost takes adaptive Newton steps instead: every round it fits
    a regression tree by weighted least squares to the labels ``y`` in
    {-1, +1} with the current weights, adds the fit to ``F`` and reweights
    by ``exp(-y f(x))``. Each step is bounded by 1 in absolute value, so no
    single round can dominate. The paper found it as accurate as Discrete
    and Real AdaBoost or better, and numerically the most stable of them.

    Prefer it over :class:`sklearn.ensemble.AdaBoostClassifier` with the
    same trees when you want bounded, stable steps, for example with deep
    trees whose nearly pure leaves make Real AdaBoost's steps explode, or a
    score ``F`` that estimates half the log-odds. It is binary, like the
    paper's algorithm; wrap it in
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
    J. Friedman, T. Hastie and R. Tibshirani. Additive Logistic Regression:
    A Statistical View of Boosting. The Annals of Statistics,
    28(2):337-407, 2000 (Algorithm 4).

    Examples
    --------
    >>> from aspective.ensemble import GentleAdaBoostClassifier
    >>> from sklearn.datasets import load_breast_cancer
    >>> X, y = load_breast_cancer(return_X_y=True)
    >>> clf = GentleAdaBoostClassifier(random_state=0).fit(X, y)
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
        w = np.full(len(X), 1.0 / len(X))
        self.estimators_ = []
        for _ in range(self.n_estimators):
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth, random_state=rng.randint(np.iinfo(np.int32).max)
            )
            tree.fit(X, target, sample_weight=w)
            f = tree.predict(X)
            w = w * np.exp(-target * f)
            w /= w.sum()
            self.estimators_.append(tree)
        return self

    def decision_function(self, X):
        """The additive model ``F``; positive values favour ``classes_[1]``."""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return np.sum([tree.predict(X) for tree in self.estimators_], axis=0)

    def predict_proba(self, X):
        """``F`` is half the log-odds at the population minimizer of the exponential loss."""
        p1 = 1 / (1 + np.exp(-2 * self.decision_function(X)))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        F = self.decision_function(X)
        return self.classes_[(F > 0).astype(int)]
