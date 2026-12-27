"""Variants of the k-nearest-neighbour classifier."""

from numbers import Integral

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.neighbors import NearestNeighbors
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


class _KNNBase(ClassifierMixin, BaseEstimator):
    _parameter_constraints = {"n_neighbors": [Interval(Integral, 1, None, closed="left")]}

    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def _fit_common(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, self._y = np.unique(y, return_inverse=True)
        self._X = X
        return X

    def _check(self, X):
        check_is_fitted(self)
        return validate_data(self, X, reset=False, dtype=np.float64)

    def predict(self, X):
        check_is_fitted(self)
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class _PerClassBase(_KNNBase):
    """Classifiers that compare a query with each class's own nearest neighbours."""

    def fit(self, X, y):
        X = self._fit_common(X, y)
        self._class_nn = []
        for c in range(len(self.classes_)):
            members = X[self._y == c]
            self._class_nn.append(
                (members, NearestNeighbors().fit(members), min(self.n_neighbors, len(members)))
            )
        return self

    def _class_scores(self, X):
        raise NotImplementedError

    def predict_proba(self, X):
        X = self._check(X)
        d = self._class_scores(X)  # (n, n_classes) distances; smaller wins
        # A soft-min over classes, so the most probable class is the nearest one.
        scale = np.maximum(d.min(axis=1, keepdims=True), 1e-12)
        logits = -d / scale
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(axis=1, keepdims=True)


class LocalMeanKNNClassifier(_PerClassBase):
    """Local mean k-nearest-neighbour classifier.

    k-NN lets outliers among the k neighbours swing the vote, most of all
    when training data are few. The local mean rule takes the k nearest
    training samples of each class separately, averages them into a local
    mean vector per class, and assigns the query to the class whose local
    mean is nearest. With ``n_neighbors=1`` it is the 1-NN rule.

    Prefer it to k-NN with small training sets, many features or outliers
    in the training data.

    ``predict_proba`` is a soft-min of the class distances, which preserves
    the ranking of the classes; it is not calibrated.

    Parameters
    ----------
    n_neighbors : int, default=5
        Neighbours per class.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.neighbors.KNeighborsClassifier : The vanilla model it is benchmarked against.

    References
    ----------
    Y. Mitani and Y. Hamamoto. A local mean-based nonparametric classifier.
    Pattern Recognition Letters, 27(10):1151-1159, 2006.

    Examples
    --------
    >>> from aspective.neighbors import LocalMeanKNNClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = LocalMeanKNNClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.97
    """

    def _class_scores(self, X):
        out = np.empty((len(X), len(self.classes_)))
        for c, (members, nn, k) in enumerate(self._class_nn):
            idx = nn.kneighbors(X, n_neighbors=k, return_distance=False)
            out[:, c] = np.linalg.norm(X - members[idx].mean(axis=1), axis=1)
        return out


class PseudoNNClassifier(_PerClassBase):
    """Pseudo nearest neighbour classifier.

    For each class, the query's k nearest neighbours in that class are
    combined into one pseudo nearest neighbour whose distance is the
    weighted sum ``sum_i d_i / i`` of their distances, so the nearest counts
    most. The query goes to the class with the nearest pseudo neighbour.
    Every class contributes k neighbours, so a class that is rare among the
    k overall nearest neighbours is not outvoted by a common one.

    Prefer it to k-NN when classes are imbalanced or k-NN is sensitive to
    the choice of k.

    ``predict_proba`` is a soft-min of the pseudo distances, which preserves
    the ranking of the classes; it is not calibrated.

    Parameters
    ----------
    n_neighbors : int, default=5
        Neighbours per class.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.neighbors.KNeighborsClassifier : The vanilla model it is benchmarked against.

    References
    ----------
    Y. Zeng, Y. Yang and L. Zhao. Pseudo nearest neighbor rule for pattern
    classification. Expert Systems with Applications, 36(2):3587-3595, 2009.

    Examples
    --------
    >>> from aspective.neighbors import PseudoNNClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = PseudoNNClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    def _class_scores(self, X):
        out = np.empty((len(X), len(self.classes_)))
        for c, (_, nn, k) in enumerate(self._class_nn):
            dist, _ = nn.kneighbors(X, n_neighbors=k)
            out[:, c] = (dist / np.arange(1, k + 1)).sum(axis=1)
        return out


class DistanceWeightedKNNClassifier(_KNNBase):
    """Dudani's distance-weighted k-nearest-neighbour classifier.

    Each of the k nearest neighbours votes with weight
    ``(d_k - d_i) / (d_k - d_1)``: 1 for the nearest, falling linearly to 0
    for the k-th, and 1 for all when all distances tie. Nearer neighbours
    count more than in the majority vote, and less abruptly than with
    inverse-distance weights.

    Prefer it to k-NN when larger k are needed for stability but the
    nearest neighbours carry most of the information.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of nearest neighbours.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.neighbors.KNeighborsClassifier : The vanilla model it is benchmarked against.

    References
    ----------
    S. A. Dudani. The Distance-Weighted k-Nearest-Neighbor Rule. IEEE
    Transactions on Systems, Man, and Cybernetics, 6(4):325-327, 1976.

    Examples
    --------
    >>> from aspective.neighbors import DistanceWeightedKNNClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = DistanceWeightedKNNClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    def fit(self, X, y):
        X = self._fit_common(X, y)
        self._nn = NearestNeighbors().fit(X)
        return self

    def predict_proba(self, X):
        X = self._check(X)
        k = min(self.n_neighbors, len(self._X))
        dist, idx = self._nn.kneighbors(X, n_neighbors=k)
        span = dist[:, -1:] - dist[:, :1]
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(span > 0, (dist[:, -1:] - dist) / span, 1.0)
        votes = np.zeros((len(X), len(self.classes_)))
        np.add.at(votes, (np.repeat(np.arange(len(X)), k), self._y[idx].ravel()), w.ravel())
        # With k > 1 the k-th neighbour has weight 0; fall back to plain votes on ties at 0.
        total = votes.sum(axis=1, keepdims=True)
        return np.where(total > 0, votes / np.where(total > 0, total, 1), 1 / len(self.classes_))


class AdaptiveKNNClassifier(_KNNBase):
    """Adaptive nearest neighbour rule.

    Each training sample ``x_i`` gets a radius ``r_i``: its distance to the
    nearest training sample of another class, the largest sphere around it
    that holds only its own class. The distance from a query to ``x_i`` is
    divided by ``r_i``, so samples deep inside their class reach far and
    samples near the boundary, or mislabelled ones, reach little. The query
    takes the majority class of its k nearest neighbours under this
    adaptive distance.

    Prefer it to k-NN when class density varies and the boundary is noisy.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of nearest neighbours.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    radii_ : ndarray of shape (n_samples,)
        Distance from each training sample to its nearest sample of another class.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.neighbors.KNeighborsClassifier : The vanilla model it is benchmarked against.

    References
    ----------
    J. Wang, P. Neskovic and L. N. Cooper. Improving nearest neighbor rule
    with a simple adaptive distance measure. Pattern Recognition Letters,
    28(2):207-213, 2007.

    Examples
    --------
    >>> from aspective.neighbors import AdaptiveKNNClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = AdaptiveKNNClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.98
    """

    def fit(self, X, y):
        X = self._fit_common(X, y)
        n = len(X)
        self.radii_ = np.full(n, np.inf)
        for c in range(len(self.classes_)):
            own = self._y == c
            if own.all():
                continue
            other = X[~own]
            idx_own = np.flatnonzero(own)
            block = max(1, (1 << 20) // len(other))
            for s in range(0, len(idx_own), block):
                part = idx_own[s : s + block]
                self.radii_[part] = cdist(X[part], other, "euclidean").min(axis=1)
        finite = np.isfinite(self.radii_)
        fill = self.radii_[finite].max() if finite.any() else 1.0
        self.radii_ = np.where(finite, self.radii_, fill)
        # Duplicates of other-class points have radius 0; keep them reachable only at distance 0.
        self.radii_ = np.maximum(self.radii_, 1e-12)
        return self

    def predict_proba(self, X):
        X = self._check(X)
        n = len(self._X)
        k = min(self.n_neighbors, n)
        n_classes = len(self.classes_)
        block = max(1, (1 << 20) // n)
        out = np.empty((len(X), n_classes))
        for s in range(0, len(X), block):
            e = min(s + block, len(X))
            b = e - s
            adaptive = cdist(X[s:e], self._X, "euclidean") / self.radii_
            if k == 1:
                idx = np.argmin(adaptive, axis=1)[:, None]
            elif k < n:
                idx = np.argpartition(adaptive, k - 1, axis=1)[:, :k]
            else:
                idx = np.broadcast_to(np.arange(n), (b, n))
            votes = np.zeros((b, n_classes))
            np.add.at(votes, (np.repeat(np.arange(b), k), self._y[idx].ravel()), 1.0)
            out[s:e] = votes / k
        return out


class OptimallyWeightedNNClassifier(_KNNBase):
    """Samworth's optimally weighted nearest neighbour classifier.

    Among all classifiers that weight the i-th nearest neighbour's vote by
    a fixed ``w_i``, Samworth derived the weights that minimize the
    asymptotic excess risk: for the ``k*`` nearest neighbours in ``d``
    dimensions,

        w_i = (1 / k*) [1 + d/2 - d / (2 k*^(2/d)) (i^(1+2/d) - (i-1)^(1+2/d))]

    and 0 beyond. With ``k* = floor({2(d+4)/(d+2)}^(d/(d+4)) k)`` it has
    the same variance as the unweighted k-NN classifier but a smaller bias,
    so its regret is asymptotically lower for every d >= 5 and never worse.

    Prefer it to k-NN when you would use k-NN with a given k: the same
    neighbourhood size, weighted optimally.

    Parameters
    ----------
    n_neighbors : int, default=5
        The k of the unweighted k-NN classifier it replaces; ``k*`` follows
        from it as above.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    weights_ : ndarray of shape (k*,)
        Weights of the ``k*`` nearest neighbours, nearest first.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.neighbors.KNeighborsClassifier : The vanilla model it is benchmarked against.

    References
    ----------
    R. J. Samworth. Optimal weighted nearest neighbour classifiers. The
    Annals of Statistics, 40(5):2733-2763, 2012.

    Examples
    --------
    >>> from aspective.neighbors import OptimallyWeightedNNClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = OptimallyWeightedNNClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.97
    """

    def fit(self, X, y):
        X = self._fit_common(X, y)
        n, d = X.shape
        k_star = int(np.floor((2 * (d + 4) / (d + 2)) ** (d / (d + 4)) * self.n_neighbors))
        k_star = int(np.clip(k_star, 1, n))
        i = np.arange(1, k_star + 1)
        a = 1 + 2 / d
        w = (1 + d / 2 - d / (2 * k_star ** (2 / d)) * (i**a - (i - 1) ** a)) / k_star
        self.weights_ = w
        self._nn = NearestNeighbors().fit(X)
        return self

    def predict_proba(self, X):
        X = self._check(X)
        k = len(self.weights_)
        idx = self._nn.kneighbors(X, n_neighbors=k, return_distance=False)
        votes = np.zeros((len(X), len(self.classes_)))
        np.add.at(
            votes,
            (np.repeat(np.arange(len(X)), k), self._y[idx].ravel()),
            np.tile(self.weights_, len(X)),
        )
        # Weights sum to 1 but some are negative; clip and renormalize for probabilities.
        votes = np.clip(votes, 0, None)
        total = votes.sum(axis=1, keepdims=True)
        return np.where(total > 0, votes / np.where(total > 0, total, 1), 1 / len(self.classes_))
