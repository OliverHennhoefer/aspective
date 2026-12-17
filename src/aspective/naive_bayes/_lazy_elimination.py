"""AODE with lazy elimination (Zheng & Webb, ICML 2006)."""

from numbers import Integral, Real

import numpy as np
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from ._discrete import _DiscreteEncoderMixin


class LazyEliminationAODEClassifier(_DiscreteEncoderMixin, ClassifierMixin, BaseEstimator):
    """AODE with lazy elimination of generalized attribute values.

    When one attribute value implies another (every training sample with
    ``x_i = a`` also has ``x_j = b``, say *pregnant* and *female*), ``x_j``
    adds no information once ``x_i`` is known, but AODE and naive Bayes
    still multiply in ``P(x_j | ...)`` and so double-count it. Lazy
    elimination looks, for each test sample, for such pairs among its own
    values: ``x_i`` is a specialization of ``x_j`` when ``count(x_i) =
    count(x_i, x_j) >= min_specialization``. It then deletes every
    generalization ``x_j`` and applies AODE to the remaining attributes.
    Zheng and Webb showed it removes a bias of AODE at no training cost and
    reduces its error significantly.

    Prefer it to AODE when some attribute values imply others, as with
    hierarchical or derived features.

    Parameters
    ----------
    n_bins : int or None, default=None
        Number of quantile bins per feature, or None for categorical input.
    min_specialization : int, default=50
        Training frequency a value needs before a relationship it takes part
        in is trusted (the critical value of Weka's AODEsr by the same
        authors).
    alpha : float, default=1.0
        Additive (Laplace) smoothing.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    n_categories_ : ndarray of shape (n_features,)
        Number of codes per feature, including one for unseen values.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    aspective.naive_bayes.AODEClassifier : The vanilla model it is benchmarked against.

    References
    ----------
    F. Zheng and G. I. Webb. Efficient Lazy Elimination for Averaged
    One-Dependence Estimators. In Proceedings of the 23rd International
    Conference on Machine Learning (ICML), 1113-1120, 2006.

    Examples
    --------
    >>> from aspective.naive_bayes import LazyEliminationAODEClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = LazyEliminationAODEClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    _parameter_constraints = {
        "n_bins": [Interval(Integral, 2, None, closed="left"), None],
        "min_specialization": [Interval(Integral, 1, None, closed="left")],
        "alpha": [Interval(Real, 0, None, closed="neither")],
    }

    def __init__(self, n_bins=None, min_specialization=50, alpha=1.0):
        self.n_bins = n_bins
        self.min_specialization = min_specialization
        self.alpha = alpha

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        codes = self._encode(X, fit=True)
        n, p = codes.shape
        k = len(self.classes_)
        self.n_categories_ = np.array([len(c) + 1 for c in self._categories])
        self._offsets = np.concatenate([[0], np.cumsum(self.n_categories_)[:-1]])
        n_values = int(self.n_categories_.sum())
        onehot = np.zeros((n, n_values))
        onehot[np.repeat(np.arange(n), p), (codes + self._offsets).ravel()] = 1.0
        self._pair_counts = np.empty((k, n_values, n_values))
        for c in range(k):
            block = onehot[y_idx == c]
            self._pair_counts[c] = block.T @ block
        self._joint = self._pair_counts.sum(axis=0)  # count(x_i, x_j) over all classes
        self._n = n
        return self

    def _active(self, flat):
        """Attributes kept for each row after deleting generalizations."""
        n, p = flat.shape
        joint = self._joint[flat[:, :, None], flat[:, None, :]]  # (n, p, p): count(x_i, x_j)
        single = np.diagonal(joint, axis1=1, axis2=2)  # count(x_i)
        spec = (single[:, :, None] == joint) & (single[:, :, None] >= self.min_specialization)
        idx = np.arange(p)
        spec[:, idx, idx] = False
        # x_i specializes x_j: delete j. If both specialize each other (equal sets), keep the first.
        mutual = spec & np.transpose(spec, (0, 2, 1))
        spec &= ~(mutual & (idx[None, :, None] > idx[None, None, :]))
        return ~spec.any(axis=1)

    def _jll_chunk(self, flat):
        n, p = flat.shape
        k = len(self.classes_)
        a = self.alpha
        card = self.n_categories_.astype(float)
        active = self._active(flat)  # (n, p)
        counts = np.moveaxis(
            self._pair_counts[:, flat[:, :, None], flat[:, None, :]], 0, 1
        )  # (n,k,p,p)
        parent = np.diagonal(counts, axis1=2, axis2=3)  # (n, k, p)
        log_parent = np.log(parent + a) - np.log(self._n + a * k * card)
        log_child = np.log(counts + a) - np.log(parent[..., None] + a * card[None, None, None, :])
        mask = active[:, None, None, :] & ~np.eye(p, dtype=bool)[None, None]
        spode = log_parent + np.where(mask, log_child, 0.0).sum(axis=3)
        spode = np.where(active[:, None, :], spode, -np.inf)
        return logsumexp(spode, axis=2) - np.log(active.sum(axis=1))[:, None]

    def _joint_log_likelihood(self, X):
        flat = self._encode(X, fit=False) + self._offsets
        n, p = flat.shape
        chunk = max(1, int(2e7 // max(1, len(self.classes_) * p * p)))
        return np.vstack([self._jll_chunk(flat[s : s + chunk]) for s in range(0, n, chunk)])

    def predict_log_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        jll = self._joint_log_likelihood(X)
        return jll - logsumexp(jll, axis=1, keepdims=True)

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return self.classes_[np.argmax(self._joint_log_likelihood(X), axis=1)]
