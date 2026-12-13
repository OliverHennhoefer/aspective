"""Arc-gv (Breiman, Neural Computation 1999)."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import HasMethods, Interval
from sklearn.utils.multiclass import check_classification_targets, type_of_target
from sklearn.utils.validation import check_is_fitted, validate_data


class ArcGVClassifier(ClassifierMixin, BaseEstimator):
    """Arc-gv: boosting that raises the minimum margin.

    AdaBoost gives each new member the weight ``1/2 log((1 - q) / q)`` from
    its weighted error ``q``. Breiman's arc-gv subtracts ``1/2 log((1 - t) /
    t)``, where ``t = (1 - rho) / 2`` and ``rho`` is the current minimum
    normalized margin ``min_i y_i F(x_i) / sum alpha`` over the training set:
    a member that cannot beat the worst-classified sample gets less weight,
    and the procedure converges to the combination with the largest minimum
    margin, which AdaBoost does not. Sample weights are AdaBoost's,
    ``exp(-y_i F(x_i))``. It stops when a member would get a weight of zero
    or less. It is binary, like the paper's algorithm.

    Prefer it to AdaBoost when you want the maximum-margin combination; the
    paper used it to test whether larger margins mean lower test error.

    Parameters
    ----------
    estimator : classifier or None, default=None
        Base learner with ``sample_weight`` support; None uses a decision
        tree of depth 3.
    n_estimators : int, default=100
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
    estimators_ : list of classifiers
    estimator_weights_ : ndarray of shape (n_members,)
    min_margin_ : float
        Minimum normalized training margin of the final combination.

    References
    ----------
    L. Breiman. Prediction Games and Arcing Algorithms. Neural Computation,
    11(7):1493-1517, 1999.
    """

    _parameter_constraints = {
        "estimator": [HasMethods(["fit", "predict"]), None],
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(self, estimator=None, n_estimators=100, random_state=None):
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y)
        check_classification_targets(y)
        if type_of_target(y) != "binary":
            raise ValueError(
                "Only binary classification is supported. The type of the target "
                f"is {type_of_target(y)}. Wrap the model in OneVsRestClassifier for more classes."
            )
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n = len(X)
        rng = check_random_state(self.random_state)
        base = DecisionTreeClassifier(max_depth=3) if self.estimator is None else self.estimator
        sign = 2.0 * y_idx - 1.0
        F = np.zeros(n)
        self.estimators_, weights = [], []
        for _ in range(self.n_estimators):
            w = np.exp(-(sign * F - (sign * F).min()))
            w /= w.sum()
            est = clone(base)
            if "random_state" in est.get_params():
                est.set_params(random_state=rng.randint(np.iinfo(np.int32).max))
            est.fit(X, y_idx, sample_weight=w * n)
            h = 2.0 * est.predict(X) - 1.0
            q = float(w[h != sign].sum())
            if len(self.classes_) == 1 or q <= 0:
                self.estimators_.append(est)
                weights.append(10.0 + sum(weights))  # a perfect member decides alone
                break
            total = sum(weights)
            rho = float((sign * F).min() / total) if total > 0 else 0.0
            t = np.clip((1.0 - rho) / 2.0, 1e-12, 1 - 1e-12)
            alpha = 0.5 * np.log((1 - q) / q) - 0.5 * np.log((1 - t) / t)
            if alpha <= 0:
                if not self.estimators_:
                    self.estimators_.append(est)
                    weights.append(1.0)
                break
            self.estimators_.append(est)
            weights.append(alpha)
            F += alpha * h
        self.estimator_weights_ = np.array(weights)
        F = sum(
            a * (2.0 * e.predict(X) - 1.0) for e, a in zip(self.estimators_, weights, strict=True)
        )
        self.min_margin_ = float((sign * F).min() / self.estimator_weights_.sum())
        return self

    def decision_function(self, X):
        """Normalized weighted vote ``F(x) / sum alpha``; positive favours ``classes_[1]``."""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        F = np.zeros(len(X))
        for est, a in zip(self.estimators_, self.estimator_weights_, strict=True):
            F += a * (2.0 * est.predict(X) - 1.0)
        return F / self.estimator_weights_.sum()

    def predict_proba(self, X):
        p1 = (1.0 + self.decision_function(X)) / 2.0
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[(scores > 0).astype(int)]
