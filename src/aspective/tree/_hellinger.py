"""Hellinger distance decision trees (Cieslak, Hoens, Chawla & Kegelmeyer, DMKD 2012)."""

import numpy as np

from ._distribution_tree import _DistributionSplitTree


def _hellinger(pos_left, neg_left, n_pos, n_neg):
    tpr, fpr = pos_left / n_pos, neg_left / n_neg
    return np.sqrt(
        (np.sqrt(tpr) - np.sqrt(fpr)) ** 2 + (np.sqrt(1.0 - tpr) - np.sqrt(1.0 - fpr)) ** 2
    )


class HellingerTreeClassifier(_DistributionSplitTree):
    """Decision tree that splits on the Hellinger distance between the classes.

    Gini impurity and information gain weigh each branch by its share of the
    samples, so with a rare class they favour splits that isolate pieces of
    the majority class. The Hellinger distance tree instead compares the two
    class-conditional distributions over the branches::

        d = sqrt(sum_b (sqrt(n_b+ / n+) - sqrt(n_b- / n-))^2)

    which uses the within-class proportions only and so does not depend on
    the class priors. As in the paper the tree is grown unpruned and its
    leaves give Laplace-smoothed probabilities ``(n+ + 1) / (n + 2)``, which
    suits ranking by ROC AUC.

    Prefer it to CART for binary problems with imbalanced classes, when the
    positive class must be ranked well. It is binary, like the paper's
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
    aspective_bench.specs.LaplaceCART : The vanilla model it is benchmarked against.

    References
    ----------
    D. A. Cieslak, T. R. Hoens, N. V. Chawla and W. P. Kegelmeyer. Hellinger
    distance decision trees are robust and skew-insensitive. Data Mining
    and Knowledge Discovery, 24(1):136-158, 2012.

    Examples
    --------
    >>> from aspective.tree import HellingerTreeClassifier
    >>> from sklearn.datasets import load_breast_cancer
    >>> X, y = load_breast_cancer(return_X_y=True)
    >>> clf = HellingerTreeClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    _criterion = staticmethod(_hellinger)
