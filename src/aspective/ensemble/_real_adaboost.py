"""Real AdaBoost (Schapire & Singer, Machine Learning 1999), multiclass as SAMME.R (Zhu et al. 2009)."""

from numbers import Integral

import numpy as np
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

EPS = np.finfo(float).eps


def _scores(proba, K):
    """SAMME.R's real-valued vote: (K - 1) times the centred log probabilities."""
    log_p = np.log(np.clip(proba, EPS, None))
    return (K - 1) * (log_p - log_p.mean(axis=1, keepdims=True))


class RealAdaBoostClassifier(ClassifierMixin, BaseEstimator):
    """Real AdaBoost: boosting with confidence-rated predictions.

    Discrete AdaBoost lets each tree cast a hard vote for one class,
    weighted by its training error. Real AdaBoost lets each tree vote with
    its estimated class probabilities instead: a leaf that is almost pure
    votes strongly, a mixed leaf weakly. Schapire and Singer derived it as
    the confidence-rated generalization of AdaBoost, and Friedman, Hastie
    and Tibshirani showed it fits the same additive model to the
    exponential loss by stagewise half log-ratios; both found it converges
    faster and is more accurate than Discrete AdaBoost with the same trees.
    For more than two classes this is SAMME.R (Zhu, Zou, Rosset and Hastie),
    which reduces to Real AdaBoost for two classes: each round fits a tree
    to the weighted data, scores every class by ``(K - 1)`` times its
    centred log probability, and reweights each sample by
    ``exp(-(K - 1) / K * y^T log p(x))``.

    scikit-learn removed SAMME.R in version 1.6, so only the discrete
    SAMME is left there.

    Prefer it over :class:`sklearn.ensemble.AdaBoostClassifier` with the
    same trees in general; the trees' probabilities carry more information
    than their hard votes, especially for small trees and many classes.

    Parameters
    ----------
    n_estimators : int, default=100
        Boosting rounds, one classification tree each.
    max_depth : int, default=3
        Depth of the classification trees.
    random_state : int, RandomState instance or None, default=None
        Only used to break ties between equally good splits.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    estimators_ : list of DecisionTreeClassifier

    References
    ----------
    R. E. Schapire and Y. Singer. Improved Boosting Algorithms Using
    Confidence-rated Predictions. Machine Learning, 37(3):297-336, 1999.

    J. Zhu, H. Zou, S. Rosset and T. Hastie. Multi-class AdaBoost.
    Statistics and Its Interface, 2(3):349-360, 2009.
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

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        K = len(self.classes_)
        rng = check_random_state(self.random_state)
        self.estimators_ = []
        if K == 1:
            return self
        # Class coding of SAMME: 1 for the true class, -1 / (K - 1) for the others.
        Y = np.full((len(X), K), -1.0 / (K - 1))
        Y[np.arange(len(X)), y_idx] = 1.0
        w = np.full(len(X), 1.0 / len(X))
        for _ in range(self.n_estimators):
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth, random_state=rng.randint(np.iinfo(np.int32).max)
            )
            tree.fit(X, y_idx, sample_weight=w)
            proba = self._tree_proba(tree, X, K)
            log_p = np.log(np.clip(proba, EPS, None))
            w = w * np.exp(-(K - 1) / K * np.sum(Y * log_p, axis=1))
            w /= w.sum()
            self.estimators_.append(tree)
        return self

    @staticmethod
    def _tree_proba(tree, X, K):
        # A tree fitted on data that lacks a class gives that class probability 0.
        proba = np.zeros((len(X), K))
        proba[:, tree.classes_.astype(int)] = tree.predict_proba(X)
        return proba

    def decision_function(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        K = len(self.classes_)
        if K == 1:
            return np.zeros(len(X))
        F = np.zeros((len(X), K))
        for tree in self.estimators_:
            F += _scores(self._tree_proba(tree, X, K), K)
        return F[:, 1] - F[:, 0] if K == 2 else F

    def predict_proba(self, X):
        """Class probabilities from the additive scores, as scikit-learn's SAMME.R did."""
        check_is_fitted(self)
        K = len(self.classes_)
        F = self.decision_function(X)
        if K == 1:
            return np.ones((len(F), 1))
        if K == 2:
            F = np.column_stack([-F / 2, F / 2])
        return softmax(F / ((K - 1) * len(self.estimators_)), axis=1)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
