"""RS-Hash subspace outlier detection (Sathe & Aggarwal, ICDM 2016)."""

from numbers import Integral

import numpy as np
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from ._base import BaseDetector


class RSHashDetector(BaseDetector):
    """Outlier detection by randomized subspace grids.

    Each of ``n_estimators`` components draws a sample of the data, a random
    subspace and a random grid with random offsets, then counts how many
    sample points fall in each grid cell. A point whose cells are nearly
    empty across many subspaces is an outlier. The score of a component is
    ``log2(1 + count)``; scores are averaged over components. Training points
    that were part of a component's sample do not count themselves.

    The paper keeps the counts in a count-min sketch to bound memory; this
    implementation counts cells exactly, which gives the same scores without
    hash collisions.

    Follows PyOD's detector API: ``decision_function`` returns higher scores
    for more anomalous points, and ``predict`` returns 0 for inliers and 1 for
    outliers.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of ensemble components (``m`` in the paper).
    max_samples : int, default=1000
        Sample size per component (``s`` in the paper), capped at n.
    contamination : float in (0, 0.5], default=0.1
        Expected proportion of outliers; sets ``threshold_``.
    random_state : int, RandomState instance or None, default=None
        Seed or random number generator for reproducible results.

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
    sklearn.ensemble.IsolationForest : The vanilla model it is benchmarked against.

    References
    ----------
    S. Sathe and C. C. Aggarwal. Subspace Outlier Detection in Linear Time
    with Randomized Hashing. In Proceedings of the 16th IEEE International
    Conference on Data Mining (ICDM), 2016.

    Examples
    --------
    >>> from aspective.anomaly import RSHashDetector
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = np.r_[rng.normal(size=(200, 2)), [[6.0, 6.0], [-6.0, 5.0]]]
    >>> detector = RSHashDetector(contamination=0.01, random_state=0).fit(X)
    >>> detector.predict([[0.0, 0.0], [6.0, 6.0]])
    array([0, 1])
    """

    def __init__(self, n_estimators=100, max_samples=1000, contamination=0.1, random_state=None):
        super().__init__(contamination=contamination)
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state

    def _normalize(self, X):
        return (X - self._min) / self._range

    def _cell_keys(self, X, comp):
        dims, shift, width = comp["dims"], comp["shift"], comp["width"]
        return np.floor((X[:, dims] + shift) / width)

    def _component_scores(self, X, comp, exclude=None, codes=None):
        keys, counts = comp["keys"], comp["counts"]
        c = np.zeros(len(X), dtype=np.int64)
        if codes is not None:
            view, mask = codes, slice(None)
        elif "radix" in comp:
            grid = self._cell_keys(X, comp)
            mask = ((grid >= 0) & (grid < comp["radix"])).all(axis=1)
            view = grid[mask].astype(np.int64) @ comp["mult"] if mask.any() else ()
        else:
            cells = self._cell_keys(X, comp).astype(np.int64)
            view = np.ascontiguousarray(cells).view([("", cells.dtype)] * cells.shape[1]).ravel()
            mask = slice(None)
        if len(view):
            pos = np.minimum(np.searchsorted(keys, view), len(keys) - 1)
            c[mask] = np.where(keys[pos] == view, counts[pos], 0)
        if exclude is not None:
            c[exclude] -= 1
        return self._log2_lut[c]

    def fit(self, X, y=None):
        X = validate_data(self, X, dtype=[np.float64, np.float32])
        for name in ("n_estimators", "max_samples"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        self._set_n_classes(y)
        rng = check_random_state(self.random_state)
        n, d = X.shape
        self._min = X.min(axis=0)
        span = X.max(axis=0) - self._min
        self._range = np.where(span > 0, span, 1.0)
        Xn = self._normalize(X)

        s = min(self.max_samples, n)
        self._log2_lut = np.log2(1.0 + np.arange(s + 1))
        root = np.sqrt(s)
        low, high = (1 / root, 1 - 1 / root) if s > 4 else (0.25, 0.75)
        self.components_ = []
        train_scores = np.zeros(n)
        for _ in range(self.n_estimators):
            width = rng.uniform(low, high)
            base = max(2.0, 1 / width)
            log_s = np.log(s) / np.log(base)
            r_low = int(np.floor(1 + 0.5 * log_s))
            r_high = max(r_low, int(np.floor(log_s)))
            r = int(np.clip(rng.randint(r_low, r_high + 1), 1, d))
            dims = rng.choice(d, r, replace=False)
            shift = rng.uniform(0, width, r)
            sample = rng.choice(n, s, replace=False)
            comp = {"dims": dims, "shift": shift, "width": width}
            all_cells = self._cell_keys(Xn, comp).astype(np.int64)
            radix = int(np.floor(1.0 / width)) + 3
            if radix**r < (1 << 62):
                comp["radix"] = radix
                comp["mult"] = radix ** np.arange(r, dtype=np.int64)
                codes = all_cells @ comp["mult"]
            else:
                codes = np.ascontiguousarray(all_cells).view([("", all_cells.dtype)] * r).ravel()
            comp["keys"], comp["counts"] = np.unique(codes[sample], return_counts=True)
            self.components_.append(comp)
            train_scores += self._component_scores(Xn, comp, exclude=sample, codes=codes)

        self.decision_scores_ = -train_scores / self.n_estimators
        self._process_decision_scores()
        return self

    def decision_function(self, X):
        check_is_fitted(self, "components_")
        X = validate_data(self, X, reset=False, dtype=[np.float64, np.float32])
        Xn = self._normalize(X)
        return -sum(self._component_scores(Xn, comp) for comp in self.components_) / len(
            self.components_
        )
