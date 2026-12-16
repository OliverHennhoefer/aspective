"""Local mean-based k-nearest centroid neighbours (Gou et al., The Computer Journal 2012)."""

import numpy as np

from ._knn_variants import _PerClassBase


def _centroid_neighbours(members, nn, X, k):
    """Indices into ``members`` of the k nearest centroid neighbours of each row of X."""
    n = len(X)
    rows = np.arange(n)
    chosen = np.empty((n, k), dtype=np.intp)
    total = np.zeros_like(X)
    for j in range(1, k + 1):
        # The centroid (total + m) / j is nearest to x where m is nearest to j x - total.
        _, idx = nn.kneighbors(j * X - total, n_neighbors=j)
        taken = (idx[:, :, None] == chosen[:, None, : j - 1]).any(axis=2)
        pick = idx[rows, np.argmax(~taken, axis=1)]
        chosen[:, j - 1] = pick
        total += members[pick]
    return chosen


class LMKNCNClassifier(_PerClassBase):
    """Local mean-based k-nearest centroid neighbour classifier (LMKNCN).

    The local mean rule averages each class's k nearest samples and picks
    the class whose mean is nearest the query; the nearest centroid
    neighbour rule chooses neighbours that surround the query instead of the
    nearest ones. LMKNCN combines them: in each class it chooses the query's
    k nearest centroid neighbours (the first is the nearest sample, and each
    next one brings the centroid of those chosen nearest to the query), and
    assigns the query to the class whose centroid of these k neighbours is
    nearest. With ``n_neighbors=1`` it is the 1-NN rule.

    Prefer it to k-NN with small training sets or classes that interleave.

    ``predict_proba`` is a soft-min of the class distances, which preserves
    the ranking of the classes; it is not calibrated.

    Parameters
    ----------
    n_neighbors : int, default=5

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)

    References
    ----------
    J. Gou, Z. Yi, L. Du and T. Xiong. A local mean-based k-nearest centroid
    neighbor classifier. The Computer Journal, 55(9):1058-1071, 2012.
    """

    def _class_scores(self, X):
        out = np.empty((len(X), len(self.classes_)))
        for c, (members, nn, k) in enumerate(self._class_nn):
            chosen = _centroid_neighbours(members, nn, X, k)
            local_mean = members[chosen].mean(axis=1)
            out[:, c] = np.linalg.norm(X - local_mean, axis=1)
        return out
