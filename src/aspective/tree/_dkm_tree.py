"""Decision trees with the Dietterich-Kearns-Mansour split criterion (ICML 1996)."""

import numpy as np

from ._distribution_tree import _DistributionSplitTree


def _g(pos, total):
    q = np.divide(pos, total, out=np.zeros_like(pos, dtype=float), where=total > 0)
    return 2.0 * np.sqrt(q * (1.0 - q))


def _dkm_gain(pos_left, neg_left, n_pos, n_neg):
    n = n_pos + n_neg
    n_left = pos_left + neg_left
    n_right = n - n_left
    children = n_left * _g(pos_left, n_left) + n_right * _g(n_pos - pos_left, n_right)
    return n * _g(np.float64(n_pos), np.float64(n)) - children


class DKMTreeClassifier(_DistributionSplitTree):
    """Decision tree that splits by the impurity ``2 sqrt(q (1 - q))``.

    Kearns and Mansour analysed top-down tree growing as boosting and showed
    that the splitting function matters: with ``q`` the positive share of a
    node, entropy and the Gini index guarantee only a slow decrease of the
    training error, while ``G(q) = 2 sqrt(q (1 - q))`` guarantees a much
    faster one. Dietterich, Kearns and Mansour put ``G`` into C4.5 and found
    smaller trees with error no worse, and often lower, than with entropy.
    Each split here maximizes the decrease ``n G(q) - n_L G(q_L) - n_R
    G(q_R)``; the tree is grown to pure leaves, as in the paper's
    experiments, and leaves give Laplace-smoothed probabilities.

    Prefer it to an entropy or Gini tree for binary problems when a smaller
    tree is wanted at the same accuracy. It is binary, like the paper's
    criterion.

    Parameters
    ----------
    min_samples_split : int, default=2
        A node with fewer samples is a leaf.
    max_depth : int or None, default=None
        Maximum depth of the tree; None grows it until the leaves are pure or too small to split.

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
        Class labels seen during fit.
    node_count_ : int
        Number of nodes in the fitted tree.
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
    T. Dietterich, M. Kearns and Y. Mansour. Applying the Weak Learning
    Framework to Understand and Improve C4.5. In Proceedings of the 13th
    International Conference on Machine Learning (ICML), 96-104, 1996.

    Examples
    --------
    >>> from aspective.tree import DKMTreeClassifier
    >>> from sklearn.datasets import load_breast_cancer
    >>> X, y = load_breast_cancer(return_X_y=True)
    >>> clf = DKMTreeClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    _criterion = staticmethod(_dkm_gain)
