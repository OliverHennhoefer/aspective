"""Nearest-neighbour outlier detectors: ODIN, LDF, simplified LOF, NOF and RBDA.

All score a training point against the other training points (a point is not
its own neighbour) and a new point against the whole training set.
"""

from numbers import Integral, Real

import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import pairwise_distances_chunked
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.validation import check_is_fitted, validate_data

from ._base import BaseDetector

_TINY = 1e-12


def _check_positive_int(value, name):
    if not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


class _NeighborDetector(BaseDetector):
    def _fit_neighbors(self, X, k):
        """k nearest neighbours of every training point, itself excluded."""
        if len(X) < 2:
            raise ValueError(f"{type(self).__name__} needs at least 2 samples.")
        k = min(k, len(X) - 1)
        self._X = X
        self._nn = NearestNeighbors().fit(X)
        dist, idx = self._nn.kneighbors(X, n_neighbors=k + 1)
        own = idx == np.arange(len(X))[:, None]
        # Drop the point itself, or one of its exact duplicates, which is equivalent.
        drop = np.where(own.any(axis=1), np.argmax(own, axis=1), k)
        keep = np.ones_like(idx, dtype=bool)
        keep[np.arange(len(X)), drop] = False
        return dist[keep].reshape(len(X), k), idx[keep].reshape(len(X), k), k

    def _validate(self, X, reset):
        return validate_data(self, X, reset=reset, dtype=[np.float64, np.float32])


class ODINDetector(_NeighborDetector):
    """ODIN: outliers are points few others count among their nearest neighbours.

    Distance-based detectors look at a point's own neighbourhood. ODIN looks
    the other way, at the k-nearest-neighbour graph: a point's in-degree is
    the number of points that have it among their k nearest neighbours. An
    outlier is far from everyone, so it is rarely anyone's neighbour; a
    point inside a cluster, dense or sparse, is a neighbour of many. The
    score is ``1 / (1 + in-degree)``. A new point's in-degree counts the
    training points whose k-distance reaches it.

    Follows PyOD's detector API: ``decision_function`` returns higher scores
    for more anomalous points.

    Parameters
    ----------
    n_neighbors : int, default=20
    contamination : float in (0, 0.5], default=0.1

    Attributes
    ----------
    decision_scores_ : ndarray of shape (n_samples,)
    threshold_ : float
    labels_ : ndarray of shape (n_samples,)

    References
    ----------
    V. Hautamäki, I. Kärkkäinen and P. Fränti. Outlier Detection Using
    k-Nearest Neighbour Graph. In Proceedings of the 17th International
    Conference on Pattern Recognition (ICPR), 430-433, 2004.
    """

    def __init__(self, n_neighbors=20, contamination=0.1):
        super().__init__(contamination=contamination)
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        X = self._validate(X, reset=True)
        _check_positive_int(self.n_neighbors, "n_neighbors")
        self._set_n_classes(y)
        dist, idx, _ = self._fit_neighbors(X, self.n_neighbors)
        self._kdist = dist[:, -1]
        indegree = np.bincount(idx.ravel(), minlength=len(X))
        self.decision_scores_ = 1.0 / (1.0 + indegree)
        self._process_decision_scores()
        return self

    def decision_function(self, X):
        check_is_fitted(self, "_kdist")
        X = self._validate(X, reset=False)
        indegree = np.concatenate(
            [
                (chunk <= self._kdist[None, :]).sum(axis=1)
                for chunk in pairwise_distances_chunked(X, self._X)
            ]
        )
        return 1.0 / (1.0 + indegree)


class LDFDetector(_NeighborDetector):
    """Local density factor: LOF with a kernel density estimate.

    LOF compares a point's density with that of its neighbours, using the
    inverse mean reachability distance as the density. LDF uses a variable-
    width Gaussian kernel density instead: the local density estimate of
    ``x`` averages, over its k nearest neighbours ``p``, a Gaussian kernel of
    the reachability distance ``max(d(x, p), kdist(p))`` with width
    ``h * kdist(p)``. The factor ``LDF(x) = m / (LDE(x) + c m)``, with ``m``
    the neighbours' mean LDE, is near ``1 / (1 + c)`` for inliers and
    bounded by ``1 / c``, so it does not explode where LOF's ratio would.

    Follows PyOD's detector API: ``decision_function`` returns higher scores
    for more anomalous points.

    Parameters
    ----------
    n_neighbors : int, default=20
    h : float, default=1.0
        Kernel width as a multiple of each neighbour's k-distance.
    c : float, default=0.1
        Scaling constant of the factor; the score is at most ``1 / c``.
    contamination : float in (0, 0.5], default=0.1

    Attributes
    ----------
    decision_scores_ : ndarray of shape (n_samples,)
    threshold_ : float
    labels_ : ndarray of shape (n_samples,)

    References
    ----------
    L. J. Latecki, A. Lazarevic and D. Pokrajac. Outlier Detection with
    Kernel Density Functions. In Machine Learning and Data Mining in Pattern
    Recognition (MLDM), LNCS 4571, 61-75, 2007.
    """

    def __init__(self, n_neighbors=20, h=1.0, c=0.1, contamination=0.1):
        super().__init__(contamination=contamination)
        self.n_neighbors = n_neighbors
        self.h = h
        self.c = c

    def _log_lde(self, dist, idx):
        width = self.h * self._kdist[idx]
        reach = np.maximum(dist, self._kdist[idx])
        d = self._X.shape[1]
        log_k = -0.5 * (reach / width) ** 2 - d * np.log(width) - 0.5 * d * np.log(2 * np.pi)
        return logsumexp(log_k, axis=1) - np.log(dist.shape[1])

    def _factor(self, log_lde, idx):
        log_m = logsumexp(self._train_log_lde[idx], axis=1) - np.log(idx.shape[1])
        return 1.0 / (np.exp(log_lde - log_m) + self.c)

    def fit(self, X, y=None):
        X = self._validate(X, reset=True)
        _check_positive_int(self.n_neighbors, "n_neighbors")
        for name in ("h", "c"):
            value = getattr(self, name)
            if not isinstance(value, Real) or value <= 0:
                raise ValueError(f"{name} must be positive.")
        self._set_n_classes(y)
        dist, idx, self.n_neighbors_ = self._fit_neighbors(X, self.n_neighbors)
        self._kdist = np.maximum(dist[:, -1], _TINY)
        self._train_log_lde = self._log_lde(dist, idx)
        self.decision_scores_ = self._factor(self._train_log_lde, idx)
        self._process_decision_scores()
        return self

    def decision_function(self, X):
        check_is_fitted(self, "_train_log_lde")
        X = self._validate(X, reset=False)
        dist, idx = self._nn.kneighbors(X, n_neighbors=self.n_neighbors_)
        return self._factor(self._log_lde(dist, idx), idx)


class SimplifiedLOFDetector(_NeighborDetector):
    """Simplified LOF: LOF with the k-distance as the density.

    LOF measures density by the inverse mean reachability distance, whose
    smoothing over the neighbours' k-distances blurs local contrast.
    Schubert, Zimek and Kriegel's simplified LOF uses ``1 / kdist(x)``
    directly, and scores ``x`` by the mean density of its k nearest
    neighbours divided by its own. In their large comparison it performed
    as well as LOF or better on many data sets, at lower cost.

    Follows PyOD's detector API: ``decision_function`` returns higher scores
    for more anomalous points (near 1 is normal).

    Parameters
    ----------
    n_neighbors : int, default=20
    contamination : float in (0, 0.5], default=0.1

    Attributes
    ----------
    decision_scores_ : ndarray of shape (n_samples,)
    threshold_ : float
    labels_ : ndarray of shape (n_samples,)

    References
    ----------
    E. Schubert, A. Zimek and H.-P. Kriegel. Local outlier detection
    reconsidered: a generalized view on locality with applications to
    spatial, video, and network outlier detection. Data Mining and
    Knowledge Discovery, 28(1):190-237, 2014.
    """

    def __init__(self, n_neighbors=20, contamination=0.1):
        super().__init__(contamination=contamination)
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        X = self._validate(X, reset=True)
        _check_positive_int(self.n_neighbors, "n_neighbors")
        self._set_n_classes(y)
        dist, idx, self.n_neighbors_ = self._fit_neighbors(X, self.n_neighbors)
        self._kdist = np.maximum(dist[:, -1], _TINY)
        self.decision_scores_ = self._score(self._kdist, idx)
        self._process_decision_scores()
        return self

    def _score(self, kdist, idx):
        return np.mean(1.0 / self._kdist[idx], axis=1) * kdist

    def decision_function(self, X):
        check_is_fitted(self, "_kdist")
        X = self._validate(X, reset=False)
        dist, idx = self._nn.kneighbors(X, n_neighbors=self.n_neighbors_)
        return self._score(np.maximum(dist[:, -1], _TINY), idx)


class NOFDetector(_NeighborDetector):
    """Natural outlier factor: a parameter-free LOF on natural neighbours.

    The neighbourhood size k of LOF-type detectors is hard to choose. NOF
    finds it from the data: k grows from 1 until every point has at least
    one reverse neighbour (a point that counts it among its k nearest) or
    the number of points without one stops changing. That k, the natural
    eigenvalue, is the neighbourhood size. A point's natural influence space
    is its k nearest neighbours together with its reverse neighbours, as in
    INFLO, and its score is the mean density of that space divided by its
    own density, with density ``1 / kdist``. Points without reverse
    neighbours at the final k are the natural outliers.

    Follows PyOD's detector API: ``decision_function`` returns higher scores
    for more anomalous points (near 1 is normal). A new point's influence
    space is its k nearest training points and the training points whose
    k-distance reaches it.

    Parameters
    ----------
    max_neighbors : int, default=100
        Upper bound of the search for the natural eigenvalue.
    contamination : float in (0, 0.5], default=0.1

    Attributes
    ----------
    n_neighbors_ : int
        The natural eigenvalue.
    decision_scores_ : ndarray of shape (n_samples,)
    threshold_ : float
    labels_ : ndarray of shape (n_samples,)

    References
    ----------
    J. Huang, Q. Zhu, L. Yang and J. Feng. A non-parameter outlier detection
    algorithm based on Natural Neighbor. Knowledge-Based Systems,
    92:71-77, 2016.
    """

    def __init__(self, max_neighbors=100, contamination=0.1):
        super().__init__(contamination=contamination)
        self.max_neighbors = max_neighbors

    def fit(self, X, y=None):
        X = self._validate(X, reset=True)
        _check_positive_int(self.max_neighbors, "max_neighbors")
        self._set_n_classes(y)
        dist, idx, k_max = self._fit_neighbors(X, self.max_neighbors)
        n = len(X)
        indegree = np.zeros(n, dtype=int)
        previous = -1
        k = k_max
        for r in range(1, k_max + 1):
            indegree += np.bincount(idx[:, r - 1], minlength=n)
            orphans = int(np.sum(indegree == 0))
            if orphans == 0 or orphans == previous:
                k = r
                break
            previous = orphans
        self.n_neighbors_ = k
        self._idx = idx[:, :k]
        self._kdist = np.maximum(dist[:, k - 1], _TINY)
        density = 1.0 / self._kdist
        # Influence space: k nearest plus reverse neighbours.
        total = density[self._idx].sum(axis=1)
        count = np.full(n, k, dtype=float)
        rows = np.repeat(np.arange(n), k)
        np.add.at(total, self._idx.ravel(), density[rows])
        np.add.at(count, self._idx.ravel(), 1.0)
        self.decision_scores_ = total / count / density
        self._process_decision_scores()
        return self

    def decision_function(self, X):
        check_is_fitted(self, "_kdist")
        X = self._validate(X, reset=False)
        dist, idx = self._nn.kneighbors(X, n_neighbors=self.n_neighbors_)
        density_train = 1.0 / self._kdist
        total = density_train[idx].sum(axis=1)
        count = np.full(len(X), self.n_neighbors_, dtype=float)
        start = 0
        for chunk in pairwise_distances_chunked(X, self._X):
            reverse = chunk <= self._kdist[None, :]
            total[start : start + len(chunk)] += reverse @ density_train
            count[start : start + len(chunk)] += reverse.sum(axis=1)
            start += len(chunk)
        own = 1.0 / np.maximum(dist[:, -1], _TINY)
        return total / count / own


class RBDADetector(_NeighborDetector):
    """Rank-based detection: how far down its neighbours' lists a point ranks.

    Density-based detectors compare distances, which mislead where clusters
    of different density meet. RBDA uses ranks: for each of x's k nearest
    neighbours ``p``, it asks where x ranks among ``p``'s neighbours, and
    averages these ranks. A point inside a cluster ranks high for its
    neighbours; an outlier's neighbours have many closer points, so it
    ranks low, however dense or sparse the cluster.

    Ranks are counted among each training point's ``max_rank`` nearest
    neighbours; a point farther away than all of them ranks ``max_rank + 1``.

    Follows PyOD's detector API: ``decision_function`` returns higher scores
    for more anomalous points.

    Parameters
    ----------
    n_neighbors : int, default=20
    max_rank : int, default=1000
        Ranks beyond this are clipped to ``max_rank + 1``.
    contamination : float in (0, 0.5], default=0.1

    Attributes
    ----------
    decision_scores_ : ndarray of shape (n_samples,)
    threshold_ : float
    labels_ : ndarray of shape (n_samples,)

    References
    ----------
    H. Huang, K. Mehrotra and C. K. Mohan. Rank-based outlier detection.
    Journal of Statistical Computation and Simulation, 83(3):518-531, 2013.
    """

    def __init__(self, n_neighbors=20, max_rank=1000, contamination=0.1):
        super().__init__(contamination=contamination)
        self.n_neighbors = n_neighbors
        self.max_rank = max_rank

    def fit(self, X, y=None):
        X = self._validate(X, reset=True)
        _check_positive_int(self.n_neighbors, "n_neighbors")
        _check_positive_int(self.max_rank, "max_rank")
        self._set_n_classes(y)
        m = max(self.max_rank, self.n_neighbors)
        dist, idx, m = self._fit_neighbors(X, m)
        self._sorted = dist  # each training point's distances to its m nearest, ascending
        self.n_neighbors_ = k = min(self.n_neighbors, m)
        # Rank of training point i in the list of its neighbour p: position of i in p's list.
        n = len(X)
        ranks = np.empty((n, k))
        for j in range(k):
            p = idx[:, j]
            d_ip = dist[:, j]
            ranks[:, j] = self._rank(p, d_ip)
        self.decision_scores_ = ranks.mean(axis=1)
        self._process_decision_scores()
        return self

    def _rank(self, p, d):
        # 1 + number of p's neighbours strictly closer than d (ties count once).
        lists = self._sorted[p]
        return 1 + np.sum(lists < d[:, None] - 1e-12, axis=1)

    def decision_function(self, X):
        check_is_fitted(self, "_sorted")
        X = self._validate(X, reset=False)
        dist, idx = self._nn.kneighbors(X, n_neighbors=self.n_neighbors_)
        ranks = np.column_stack(
            [self._rank(idx[:, j], dist[:, j]) for j in range(self.n_neighbors_)]
        )
        return ranks.mean(axis=1)
