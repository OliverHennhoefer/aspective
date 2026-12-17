"""Histogram-based outlier score (Goldstein & Dengel, KI 2012)."""

from numbers import Integral

import numpy as np
from sklearn.utils.validation import check_is_fitted, validate_data

from ._base import BaseDetector


class HBOSDetector(BaseDetector):
    """Histogram-based outlier score (HBOS).

    Neighbour-based detectors cost quadratic time and need a distance that
    suits all features at once. HBOS assumes the features independent, like
    naive Bayes: it builds one histogram per feature, scales each to a
    maximum height of 1, and scores a point by ``sum_j log(1 / h_j(x_j))``,
    so rare values in any feature add up. It is linear in the number of
    samples and features. Bins are static (equal width) and their number is
    ``sqrt(n_samples)`` by default, as the paper suggests. A value outside
    the training range, or in an empty bin, gets the height of a bin with
    half a sample.

    Prefer it to LOF for large data, or when outliers show as rare values
    of single features.

    Follows PyOD's detector API: ``decision_function`` returns higher scores
    for more anomalous points.

    Parameters
    ----------
    n_bins : int or "sqrt", default="sqrt"
        Number of quantile bins per continuous feature; None treats every feature as categorical.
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
    M. Goldstein and A. Dengel. Histogram-based Outlier Score (HBOS): A fast
    Unsupervised Anomaly Detection Algorithm. In KI-2012: Poster and Demo
    Track, pages 59-63, 2012.

    Examples
    --------
    >>> from aspective.anomaly import HBOSDetector
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = np.r_[rng.normal(size=(200, 2)), [[6.0, 6.0], [-6.0, 5.0]]]
    >>> detector = HBOSDetector(contamination=0.01).fit(X)
    >>> detector.predict([[0.0, 0.0], [6.0, 6.0]])
    array([0, 1])
    """

    def __init__(self, n_bins="sqrt", contamination=0.1):
        super().__init__(contamination=contamination)
        self.n_bins = n_bins

    def fit(self, X, y=None):
        X = validate_data(self, X, dtype=[np.float64, np.float32])
        self._set_n_classes(y)
        n = len(X)
        if self.n_bins == "sqrt":
            bins = max(int(round(np.sqrt(n))), 1)
        elif isinstance(self.n_bins, Integral) and self.n_bins >= 1:
            bins = int(self.n_bins)
        else:
            raise ValueError(f"n_bins must be 'sqrt' or a positive integer, got {self.n_bins!r}.")
        self._edges, self._log_heights, self._log_floor = [], [], []
        for j in range(X.shape[1]):
            counts, edges = np.histogram(X[:, j], bins=bins)
            counts = counts.astype(float)
            floor = 0.5  # half a sample, for empty bins and values outside the range
            heights = np.maximum(counts, floor) / max(counts.max(), floor)
            self._edges.append(edges)
            self._log_heights.append(np.log(heights))
            self._log_floor.append(np.log(floor / max(counts.max(), floor)))
        self.decision_scores_ = self._score(X)
        self._process_decision_scores()
        return self

    def _score(self, X):
        total = np.zeros(len(X))
        for j, (edges, logh) in enumerate(zip(self._edges, self._log_heights, strict=True)):
            x = X[:, j]
            idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(logh) - 1)
            inside = (x >= edges[0]) & (x <= edges[-1])
            total -= np.where(inside, logh[idx], self._log_floor[j])
        return total

    def decision_function(self, X):
        check_is_fitted(self, "decision_scores_")
        X = validate_data(self, X, reset=False, dtype=[np.float64, np.float32])
        return self._score(X)
