"""Extended nearest neighbour classification (Tang & He, IEEE TPAMI 2015)."""

import numpy as np
from scipy.spatial.distance import cdist

from ._knn_variants import _KNNBase


class ENNClassifier(_KNNBase):
    """Extended nearest neighbour classifier (ENN).

    k-NN asks which classes the query's neighbours belong to. ENN also asks
    whose neighbour the query would become. For each class ``i`` the
    generalized class-wise statistic::

        T_i = 1 / (n_i k) * sum_{x in class i} sum_{r=1..k} [NN_r(x) is in class i]

    measures how coherent the class is: the share of its members' k nearest
    neighbours that belong to it. ENN adds the query to each class ``j`` in
    turn, recomputes every statistic (the query takes its place in the
    neighbour lists of training points it is close to, and gets its own k
    neighbours), and predicts the class ``j`` that maximizes ``sum_i T_i^j``,
    the total coherence. Training points whose neighbourhoods the query
    enters vote too, so the rule uses more of the data than the query's own
    neighbours.

    Prefer it to k-NN with imbalanced classes or classes of different
    density, where a point's own neighbours mislead.

    ``predict_proba`` is a softmax of the rescaled coherence totals, which
    preserves the ranking of the classes; it is not calibrated.

    Parameters
    ----------
    n_neighbors : int, default=5

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)

    References
    ----------
    B. Tang and H. He. ENN: Extended Nearest Neighbor Method for Pattern
    Recognition. IEEE Computational Intelligence Magazine, 10(3):52-60, 2015.
    """

    def _neighbour_counts(self, D, k):
        """Per-class counts among the k nearest columns of each row of D, ties shared.

        Returns the counts (rows, n_classes), the k-th distance of each row,
        and the class shares of the points tied at that distance, so that
        the result does not depend on the order of the training data.
        """
        n_classes = len(self.classes_)
        onehot = np.eye(n_classes)[self._y]
        dk = np.partition(D, k - 1, axis=1)[:, k - 1]
        closer = dk[:, None] > D
        tied = dk[:, None] == D
        n_closer = closer.sum(axis=1)
        n_tied = tied.sum(axis=1)
        tied_share = (tied.astype(float) @ onehot) / n_tied[:, None]
        counts = closer.astype(float) @ onehot + (k - n_closer)[:, None] * tied_share
        return counts, dk, tied_share

    def fit(self, X, y):
        X = self._fit_common(X, y)
        n, n_classes = len(X), len(self.classes_)
        k = min(self.n_neighbors, max(n - 1, 1))
        self._k = k
        self._counts = np.bincount(self._y, minlength=n_classes).astype(float)
        self._radius = np.full(n, np.inf)
        self._kth_same = np.zeros(n)
        same_count = np.zeros(n)
        if n > 1:
            chunk = max(1, int(2e7 // n))
            for s in range(0, n, chunk):
                D = cdist(X[s : s + chunk], X)
                rows = np.arange(len(D))
                D[rows, s + rows] = np.inf  # a point is not its own neighbour
                counts, dk, tied_share = self._neighbour_counts(D, k)
                own = self._y[s : s + chunk]
                same_count[s : s + chunk] = counts[rows, own]
                self._radius[s : s + chunk] = dk
                self._kth_same[s : s + chunk] = tied_share[rows, own]
        self._base = np.bincount(self._y, weights=same_count, minlength=n_classes)
        return self

    def _coherence(self, X):
        n_classes = len(self.classes_)
        k = self._k
        onehot = np.eye(n_classes)[self._y]  # (n_train, n_classes)
        kq = min(k, len(self._X))
        out = np.empty((len(X), n_classes))
        chunk = max(1, int(2e7 // max(len(self._X), 1)))
        for s in range(0, len(X), chunk):
            Xc = X[s : s + chunk]
            D = cdist(Xc, self._X)
            affected = (self._radius[None, :] > D).astype(float)
            A = affected @ onehot  # affected training points per class
            L = (
                affected * self._kth_same[None, :]
            ) @ onehot  # of those, losing a same-class neighbour
            own, _, _ = self._neighbour_counts(D, kq)
            kept = (self._base[None, :] - L) / (self._counts[None, :] * k)
            total = kept.sum(axis=1, keepdims=True)
            joined = (self._base[None, :] - L + A + own) / ((self._counts[None, :] + 1) * k)
            out[s : s + chunk] = total - kept + joined
        return out

    def predict_proba(self, X):
        X = self._check(X)
        scores = self._coherence(X)
        spread = np.maximum(
            scores.max(axis=1, keepdims=True) - scores.min(axis=1, keepdims=True), 1e-12
        )
        logits = (scores - scores.max(axis=1, keepdims=True)) / spread * 10.0
        p = np.exp(logits)
        return p / p.sum(axis=1, keepdims=True)
