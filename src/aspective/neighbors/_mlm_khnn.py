"""Multi-local means k-harmonic nearest neighbours (Pan, Wang & Ku, ESWA 2017)."""

import numpy as np

from ._knn_variants import _PerClassBase


class MLMKHNNClassifier(_PerClassBase):
    """Multi-local means k-harmonic nearest neighbour classifier (MLM-KHNN).

    The local mean rule averages each class's k nearest samples and picks
    the class whose mean is nearest, so its result depends on k. MLM-KHNN
    uses every neighbourhood size at once: in each class it takes the
    query's k nearest samples, forms the k local means of the first 1, 2,
    ..., k of them, and scores the class by the harmonic mean of the
    query's distances to these means::

        score(c) = k / sum_j 1 / ||x - m_j(c)||

    The query goes to the class with the smallest score. The harmonic mean
    is dominated by the nearest local means, so a few distant neighbours
    matter less and the rule is less sensitive to k. With
    ``n_neighbors=1`` it is the 1-NN rule.

    Prefer it to k-NN with small training sets, when the choice of k is
    uncertain, or outliers are present.

    ``predict_proba`` is a soft-min of the class scores, which preserves the
    ranking of the classes; it is not calibrated.

    Parameters
    ----------
    n_neighbors : int, default=5
        Neighbours per class.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)

    References
    ----------
    Z. Pan, Y. Wang and W. Ku. A new k-harmonic nearest neighbor classifier
    based on the multi-local means. Expert Systems with Applications,
    67:115-125, 2017.
    """

    def _class_scores(self, X):
        out = np.empty((len(X), len(self.classes_)))
        for c, (members, nn, k) in enumerate(self._class_nn):
            idx = nn.kneighbors(X, n_neighbors=k, return_distance=False)
            means = np.cumsum(members[idx], axis=1) / np.arange(1, k + 1)[None, :, None]
            d = np.linalg.norm(X[:, None, :] - means, axis=2)
            with np.errstate(divide="ignore"):
                out[:, c] = np.where((d == 0).any(axis=1), 0.0, k / (1.0 / d).sum(axis=1))
        return out
