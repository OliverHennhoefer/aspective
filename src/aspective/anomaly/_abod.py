"""Fast angle-based outlier detection (Kriegel, Schubert & Zimek, KDD 2008)."""

import numpy as np
from sklearn.utils.validation import check_is_fitted

from ._neighbors import _TINY, _check_positive_int, _NeighborDetector


def _abof(diffs, iu=None):
    """Angle-based outlier factor from the vectors to each neighbour, (m, k, p)."""
    if iu is None:
        iu = np.triu_indices(diffs.shape[1], 1)
    dots = diffs @ diffs.swapaxes(1, 2)  # (m, k, k)
    norms2 = np.maximum(np.diagonal(dots, axis1=1, axis2=2), _TINY)  # (m, k)
    inv_norms = 1.0 / np.sqrt(norms2)  # 1 / |AB|
    weights = inv_norms[:, iu[0]] * inv_norms[:, iu[1]]  # 1 / (|AB| |AC|)
    values = (dots[:, iu[0], iu[1]] * weights) * weights  # <AB, AC> / (|AB|^2 |AC|^2)
    w = weights / weights.sum(axis=1, keepdims=True)
    mean = (w * values).sum(axis=1)
    return (w * (values - mean[:, None]) ** 2).sum(axis=1)


class FastABODDetector(_NeighborDetector):
    """Fast angle-based outlier detection (FastABOD).

    Distances lose contrast in many dimensions, which weakens LOF and other
    distance-based detectors. ABOD looks at angles instead: from a point
    inside the data, the other points lie in all directions, so the angles
    between pairs of difference vectors vary widely; from an outlier they
    all lie in roughly one direction and the angles vary little. The score
    is the variance of the angles' cosines over pairs of the point's k
    nearest neighbours, each term divided by the squared lengths and
    weighted by the inverse lengths, so near neighbours count more. FastABOD
    restricts the pairs to the k nearest neighbours, which makes it
    quadratic in k instead of cubic in the number of samples.

    Prefer it to LOF on data with many features.

    Follows PyOD's detector API: ``decision_function`` returns higher scores
    for more anomalous points (the negated angle-based outlier factor).

    Parameters
    ----------
    n_neighbors : int, default=10
        Number of nearest neighbours.
    contamination : float in (0, 0.5], default=0.1
        Expected proportion of outliers; sets ``threshold_``.

    Attributes
    ----------
    decision_scores_ : ndarray of shape (n_samples,)
        Outlier scores of the training data; higher is more anomalous.
    threshold_ : float
        Score above which a sample is labelled an outlier.
    labels_ : ndarray of shape (n_samples,)
        Labels of the training data: 0 for inliers, 1 for outliers.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.neighbors.LocalOutlierFactor : The vanilla model it is benchmarked against.

    References
    ----------
    H.-P. Kriegel, M. Schubert and A. Zimek. Angle-based outlier detection
    in high-dimensional data. In KDD, pages 444-452, 2008.

    Examples
    --------
    >>> from aspective.anomaly import FastABODDetector
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = np.r_[rng.normal(size=(200, 2)), [[6.0, 6.0], [-6.0, 5.0]]]
    >>> detector = FastABODDetector(contamination=0.01).fit(X)
    >>> detector.predict([[0.0, 0.0], [6.0, 6.0]])
    array([0, 1])
    """

    def __init__(self, n_neighbors=10, contamination=0.1):
        super().__init__(contamination=contamination)
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        X = self._validate(X, reset=True)
        _check_positive_int(self.n_neighbors, "n_neighbors")
        if len(X) < 3:
            raise ValueError("FastABODDetector needs at least 3 samples.")
        self._set_n_classes(y)
        _, idx, self.n_neighbors_ = self._fit_neighbors(X, max(self.n_neighbors, 2))
        self.decision_scores_ = self._scores(X, idx)
        self._process_decision_scores()
        return self

    def _scores(self, X, idx, batch=512):
        out = np.empty(len(X))
        iu = np.triu_indices(idx.shape[1], 1)
        for s in range(0, len(X), batch):
            diffs = self._X[idx[s : s + batch]] - X[s : s + batch, None, :]
            out[s : s + batch] = -_abof(diffs, iu)
        return out

    def decision_function(self, X):
        check_is_fitted(self, "decision_scores_")
        X = self._validate(X, reset=False)
        _, idx = self._nn.kneighbors(X, n_neighbors=self.n_neighbors_)
        return self._scores(X, idx)
