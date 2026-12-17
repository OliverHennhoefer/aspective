"""Decision tree-based attribute weighting for naive Bayes (Hall, Knowledge-Based Systems 2007)."""

from numbers import Integral, Real

import numpy as np
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


def _min_depths(tree, n_features):
    """Minimum depth (root = 1) at which each feature is tested; 0 where it is not."""
    t = tree.tree_
    depth = np.zeros(t.node_count, dtype=int)
    depth[0] = 1
    out = np.zeros(n_features, dtype=int)
    for node in range(t.node_count):  # nodes are numbered in preorder
        left, right = t.children_left[node], t.children_right[node]
        if left < 0:
            continue
        depth[left] = depth[right] = depth[node] + 1
        f = t.feature[node]
        if out[f] == 0 or depth[node] < out[f]:
            out[f] = depth[node]
    return out


class TreeWeightedNB(ClassifierMixin, BaseEstimator):
    """Gaussian naive Bayes with feature weights from bagged decision trees.

    Naive Bayes counts every feature fully, so redundant features are
    counted many times. Hall's filter weights each feature by how high in a
    decision tree it is tested: it grows ``n_trees`` unpruned trees on
    bootstrap samples of ``bag_fraction`` of the data, gives a feature
    ``1 / sqrt(d)`` in each tree where it is first tested at depth ``d``
    (root depth 1) and 0 where it is not tested, and averages over trees.
    Each class-conditional density is raised to its feature's weight::

        P(c | x) ~ P(c) prod_j p(x_j | c) ** w_j

    so features a tree needs only deep down, or never because another
    feature carries the same information, count less. The densities are
    Gaussian, as in the paper's naive Bayes for numeric features.

    Prefer it to Gaussian naive Bayes when features are redundant or many
    are irrelevant.

    Parameters
    ----------
    n_trees : int, default=10
        Number of bagged trees that measure feature depth.
    bag_fraction : float, default=0.5
        Fraction of the training data in each bag.
    var_smoothing : float, default=1e-9
        Share of the largest feature variance added to every variance, as in
        :class:`sklearn.naive_bayes.GaussianNB`.
    random_state : int, RandomState instance or None, default=None
        Seed or random number generator for reproducible results.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    weights_ : ndarray of shape (n_features,)
        Exponent of each feature's likelihood, from its minimum depth in the trees.
    theta_, var_ : ndarray of shape (n_classes, n_features)
        Mean and variance of each feature per class.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.naive_bayes.GaussianNB : The vanilla model it is benchmarked against.

    References
    ----------
    M. Hall. A decision tree-based attribute weighting filter for naive
    Bayes. Knowledge-Based Systems, 20(2):120-126, 2007.

    Examples
    --------
    >>> from aspective.naive_bayes import TreeWeightedNB
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = TreeWeightedNB(random_state=0).fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.96
    """

    _parameter_constraints = {
        "n_trees": [Interval(Integral, 1, None, closed="left")],
        "bag_fraction": [Interval(Real, 0, 1, closed="right")],
        "var_smoothing": [Interval(Real, 0, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(self, n_trees=10, bag_fraction=0.5, var_smoothing=1e-9, random_state=None):
        self.n_trees = n_trees
        self.bag_fraction = bag_fraction
        self.var_smoothing = var_smoothing
        self.random_state = random_state

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n, p = X.shape
        k = len(self.classes_)
        rng = check_random_state(self.random_state)
        size = max(1, int(round(self.bag_fraction * n)))
        weights = np.zeros(p)
        for _ in range(self.n_trees):
            idx = rng.randint(n, size=size)
            tree = DecisionTreeClassifier(random_state=rng.randint(np.iinfo(np.int32).max))
            tree.fit(X[idx], y_idx[idx])
            d = _min_depths(tree, p)
            weights += np.where(d > 0, 1.0 / np.sqrt(np.maximum(d, 1)), 0.0)
        self.weights_ = weights / self.n_trees
        eps = self.var_smoothing * max(X.var(axis=0).max(), 0.0)
        self.theta_ = np.array([X[y_idx == c].mean(axis=0) for c in range(k)])
        self.var_ = np.array([X[y_idx == c].var(axis=0) for c in range(k)]) + eps
        if eps == 0:
            self.var_ = np.maximum(self.var_, 1e-12)
        self.class_prior_ = np.bincount(y_idx, minlength=k) / n
        return self

    def _joint_log_likelihood(self, X):
        out = np.empty((len(X), len(self.classes_)))
        for c in range(len(self.classes_)):
            ll = -0.5 * (
                np.log(2 * np.pi * self.var_[c]) + (X - self.theta_[c]) ** 2 / self.var_[c]
            )
            out[:, c] = np.log(self.class_prior_[c]) + ll @ self.weights_
        return out

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        jll = self._joint_log_likelihood(X)
        return np.exp(jll - logsumexp(jll, axis=1, keepdims=True))

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
