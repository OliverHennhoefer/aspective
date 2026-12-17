"""Kolmogorov-Smirnov decision trees (Friedman, IEEE Transactions on Computers 1977)."""

import numpy as np

from ._distribution_tree import _DistributionSplitTree


def _ks(pos_left, neg_left, n_pos, n_neg):
    return np.abs(pos_left / n_pos - neg_left / n_neg)


class KSTreeClassifier(_DistributionSplitTree):
    """Decision tree that splits where the class distributions differ most.

    Friedman's recursive partitioning rule cuts each node at the point of
    largest Kolmogorov-Smirnov distance between the two class-conditional
    distributions of a feature::

        D = max_t | F+(t) - F-(t) |

    with ``F+`` and ``F-`` the empirical distribution functions of the
    feature among the node's positive and negative samples. Like the
    Hellinger distance, the criterion uses within-class proportions only, so
    it does not depend on the class priors; Friedman showed the rule is
    consistent. The tree is grown unpruned and its leaves give
    Laplace-smoothed probabilities ``(n+ + 1) / (n + 2)``.

    Prefer it to CART for binary problems with imbalanced classes, when the
    positive class must be ranked well. It is binary, like the paper's rule.

    Parameters
    ----------
    min_samples_split : int, default=2
        A node with fewer samples is a leaf.
    max_depth : int or None, default=None

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
    node_count_ : int

    References
    ----------
    J. H. Friedman. A Recursive Partitioning Decision Rule for Nonparametric
    Classification. IEEE Transactions on Computers, C-26(4):404-408, 1977.
    """

    _criterion = staticmethod(_ks)
