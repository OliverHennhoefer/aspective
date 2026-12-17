"""Cascade generalization (Gama & Brazdil, Machine Learning 2000)."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils._param_validation import HasMethods
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


class CascadeGeneralizationClassifier(ClassifierMixin, BaseEstimator):
    """A decision tree on the features extended with naive Bayes class probabilities.

    Stacking combines classifiers by a meta-learner on held-out predictions.
    Cascade generalization combines them in sequence instead: the first
    classifier is fitted to the data, its class probabilities are appended
    to every sample as new features, and the second classifier is fitted to
    the extended data. With naive Bayes first and a decision tree second,
    the tree can split on the naive Bayes posterior, an oblique summary of
    all features, wherever that beats a single feature, and fall back on
    single features where the independence assumption fails. Gama and
    Brazdil found this pair, C4.5 over naive Bayes, among the best cascades.

    Prefer it to a decision tree when many features each carry a little
    information about the class.

    Parameters
    ----------
    first : classifier with ``predict_proba`` or None, default=None
        Low-level classifier; None uses Gaussian naive Bayes.
    second : classifier with ``predict_proba`` or None, default=None
        High-level classifier; None uses a decision tree with at least 2
        samples per leaf, as C4.5.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    first_ : fitted first classifier
        The fitted first-level classifier.
    second_ : fitted second classifier
        The classifier fitted on the features extended by the first level's probabilities.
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
    J. Gama and P. Brazdil. Cascade Generalization. Machine Learning,
    41(3):315-343, 2000.

    Examples
    --------
    >>> from aspective.ensemble import CascadeGeneralizationClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = CascadeGeneralizationClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.98
    """

    _parameter_constraints = {
        "first": [HasMethods(["fit", "predict_proba"]), None],
        "second": [HasMethods(["fit", "predict_proba"]), None],
    }

    def __init__(self, first=None, second=None):
        self.first = first
        self.second = second

    def _extend(self, X):
        return np.hstack([X, self.first_.predict_proba(X)])

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        first = GaussianNB() if self.first is None else self.first
        second = (
            DecisionTreeClassifier(min_samples_leaf=2, random_state=0)
            if self.second is None
            else self.second
        )
        self.first_ = clone(first).fit(X, y_idx)
        self.second_ = clone(second).fit(self._extend(X), y_idx)
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        proba = np.zeros((len(X), len(self.classes_)))
        proba[:, self.second_.classes_] = self.second_.predict_proba(self._extend(X))
        return proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
