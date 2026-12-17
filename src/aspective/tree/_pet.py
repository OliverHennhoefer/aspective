"""Probability estimation trees: C4.4 (Provost & Domingos, Machine Learning 2003)."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


class ProbabilityEstimationTreeClassifier(ClassifierMixin, BaseEstimator):
    """An unpruned decision tree with Laplace-corrected leaf probabilities (C4.4).

    Trees built for accuracy make poor class-probability estimates: pruning
    merges leaves that differ in probability but not in their majority
    class, and the raw frequency of a small pure leaf is 0 or 1, so many
    test samples tie. Provost and Domingos's C4.4 grows the tree without
    pruning and smooths each leaf's probabilities by the Laplace correction
    ``(n_c + 1) / (n + K)``, so that leaves of different size and purity
    rank differently. They found it ranks much better by ROC AUC than
    pruned C4.5 with raw frequencies.

    Prefer it to a pruned tree when the tree's probabilities are used for
    ranking, as in ROC analysis or targeting.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    tree_ : sklearn.tree.DecisionTreeClassifier
        The fitted unpruned tree.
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
    F. Provost and P. Domingos. Tree Induction for Probability-Based
    Ranking. Machine Learning, 52(3):199-215, 2003.

    Examples
    --------
    >>> from aspective.tree import ProbabilityEstimationTreeClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = ProbabilityEstimationTreeClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        k = len(self.classes_)
        self.tree_ = DecisionTreeClassifier(random_state=0).fit(X, y_idx)
        t = self.tree_.tree_
        counts = np.zeros((t.node_count, k))
        counts[:, self.tree_.classes_] = t.value[:, 0, :] * t.n_node_samples[:, None]
        self._proba = (counts + 1.0) / (t.n_node_samples[:, None] + k)
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return self._proba[self.tree_.apply(X)]

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
