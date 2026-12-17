"""Naive Bayes on entropy-MDL discretized features (Fayyad & Irani, IJCAI 1993)."""

from numbers import Real

import numpy as np
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


def _entropy(counts):
    """Entropy in bits of each row of class counts."""
    counts = np.atleast_2d(counts)
    total = counts.sum(axis=1, keepdims=True)
    p = np.divide(counts, total, out=np.zeros_like(counts, dtype=float), where=total > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=1)


def _mdlp_cuts(values, counts):
    """Fayyad-Irani cut points for sorted distinct ``values`` with per-value class ``counts``."""
    cuts = []
    stack = [(0, len(values))]
    while stack:
        lo, hi = stack.pop()
        block = counts[lo:hi]
        if hi - lo < 2:
            continue
        total = block.sum(axis=0)
        n = total.sum()
        left = np.cumsum(block, axis=0)[:-1]
        right = total - left
        n_left = left.sum(axis=1)
        e_left, e_right = _entropy(left), _entropy(right)
        weighted = (n_left * e_left + (n - n_left) * e_right) / n
        best = int(np.argmin(weighted))
        e_all = _entropy(total)[0]
        gain = e_all - weighted[best]
        k = np.count_nonzero(total)
        k1, k2 = np.count_nonzero(left[best]), np.count_nonzero(right[best])
        delta = np.log2(3.0**k - 2) - (k * e_all - k1 * e_left[best] - k2 * e_right[best])
        if gain > (np.log2(n - 1) + delta) / n:
            cut = lo + best
            cuts.append((values[cut] + values[cut + 1]) / 2)
            stack.append((lo, cut + 1))
            stack.append((cut + 1, hi))
    return np.sort(np.array(cuts))


class MDLDiscretizedNB(ClassifierMixin, BaseEstimator):
    """Naive Bayes on features discretized by Fayyad and Irani's MDL criterion.

    Naive Bayes on numeric features needs either a density assumption or a
    discretization, and the fixed equal-frequency bins ignore the class.
    Fayyad and Irani's method splits each feature recursively at the cut
    point of least class entropy and stops by a minimum description length
    test, so bins follow the class boundaries and a feature that says
    nothing about the class gets a single bin, which removes it from the
    model. Dougherty, Kohavi and Sahami found this supervised discretization
    the best of the methods they compared for naive Bayes. Probabilities use
    Laplace smoothing.

    Prefer it to naive Bayes with fixed bins when features differ in how
    finely they separate the classes, or many are irrelevant.

    Parameters
    ----------
    alpha : float, default=1.0
        Additive (Laplace) smoothing.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    cut_points_ : list of ndarray
        Cut points of each feature; empty for a feature left in one bin.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.naive_bayes.CategoricalNB : The vanilla model it is benchmarked against.

    References
    ----------
    U. M. Fayyad and K. B. Irani. Multi-Interval Discretization of
    Continuous-Valued Attributes for Classification Learning. In Proceedings
    of the 13th International Joint Conference on Artificial Intelligence
    (IJCAI), pages 1022-1027, 1993.
    J. Dougherty, R. Kohavi and M. Sahami. Supervised and Unsupervised
    Discretization of Continuous Features. In Proceedings of the 12th
    International Conference on Machine Learning (ICML), pages 194-202, 1995.

    Examples
    --------
    >>> from aspective.naive_bayes import MDLDiscretizedNB
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = MDLDiscretizedNB().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.95
    """

    _parameter_constraints = {"alpha": [Interval(Real, 0, None, closed="neither")]}

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        k = len(self.classes_)
        a = self.alpha
        self.cut_points_ = []
        self._tables = []
        class_counts = np.bincount(y_idx, minlength=k).astype(float)
        self._log_prior = np.log(class_counts + a) - np.log(len(y) + a * k)
        for j in range(X.shape[1]):
            values, inv = np.unique(X[:, j], return_inverse=True)
            counts = np.zeros((len(values), k))
            np.add.at(counts, (inv, y_idx), 1.0)
            cuts = _mdlp_cuts(values, counts)
            self.cut_points_.append(cuts)
            codes = np.searchsorted(cuts, X[:, j], side="right")
            table = np.zeros((k, len(cuts) + 1))
            np.add.at(table, (y_idx, codes), 1.0)
            card = table.shape[1]
            self._tables.append(np.log(table + a) - np.log(class_counts[:, None] + a * card))
        return self

    def _joint_log_likelihood(self, X):
        jll = np.tile(self._log_prior, (len(X), 1))
        for j, (cuts, table) in enumerate(zip(self.cut_points_, self._tables, strict=True)):
            jll += table[:, np.searchsorted(cuts, X[:, j], side="right")].T
        return jll

    def predict_log_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        jll = self._joint_log_likelihood(X)
        return jll - logsumexp(jll, axis=1, keepdims=True)

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        proba = self.predict_log_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
