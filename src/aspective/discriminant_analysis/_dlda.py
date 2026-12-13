"""Diagonal linear discriminant analysis (Dudoit, Fridlyand & Speed, JASA 2002)."""

from numbers import Real

import numpy as np
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


class DiagonalLDA(ClassifierMixin, BaseEstimator):
    """Diagonal linear discriminant analysis.

    LDA with the pooled covariance replaced by its diagonal, so features are
    treated as conditionally independent with a shared variance per feature.
    Dudoit, Fridlyand and Speed (2002) found this "naive" rule matched or beat
    full LDA when the covariance is poorly estimated, because it has ``p``
    variance parameters instead of ``p (p + 1) / 2``. The discriminant score of
    class ``k`` is::

        delta_k(x) = -1/2 sum_j (x_j - mu_kj)^2 / s_j^2 + log pi_k

    with ``s_j^2`` the pooled within-class variance of feature ``j``.

    Parameters
    ----------
    priors : array-like of shape (n_classes,), default=None
        Class priors. Estimated from the training data when None.
    var_smoothing : float, default=1e-9
        Fraction of the largest feature variance added to every variance, so
        a constant feature does not divide by zero.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    priors_ : ndarray of shape (n_classes,)
    means_ : ndarray of shape (n_classes, n_features)
    var_ : ndarray of shape (n_features,)
        Pooled within-class variance of each feature.

    References
    ----------
    S. Dudoit, J. Fridlyand and T. P. Speed. Comparison of Discrimination
    Methods for the Classification of Tumors Using Gene Expression Data.
    Journal of the American Statistical Association, 97(457):77-87, 2002.
    """

    _parameter_constraints = {
        "priors": ["array-like", None],
        "var_smoothing": [Interval(Real, 0, None, closed="left")],
    }

    def __init__(self, priors=None, var_smoothing=1e-9):
        self.priors = priors
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y)
        check_classification_targets(y)
        self.classes_, y_idx, counts = np.unique(y, return_inverse=True, return_counts=True)
        n_classes = len(self.classes_)
        if n_classes < 2:
            raise ValueError("The number of classes has to be greater than one; got 1 class.")
        n = X.shape[0]
        if self.priors is None:
            self.priors_ = counts / n
        else:
            priors = np.asarray(self.priors, dtype=float)
            if priors.shape != (n_classes,) or np.any(priors < 0):
                raise ValueError("priors must be non-negative with one entry per class.")
            self.priors_ = priors / priors.sum()
        self.means_ = np.stack([X[y_idx == k].mean(axis=0) for k in range(n_classes)])
        resid = X - self.means_[y_idx]
        dof = max(n - n_classes, 1)
        var = (resid**2).sum(axis=0) / dof
        self.var_ = var + self.var_smoothing * max(var.max(), np.finfo(float).tiny)
        if not np.all(self.var_ > 0):
            self.var_ = np.where(self.var_ > 0, self.var_, 1.0)
        return self

    def decision_function(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        inv = 1.0 / self.var_
        d = (
            (X**2) @ inv[:, None]
            - 2 * X @ (self.means_ * inv).T
            + (self.means_**2 * inv).sum(axis=1)
        )
        with np.errstate(divide="ignore"):
            log_prior = np.log(self.priors_)
        scores = -0.5 * d + log_prior
        if len(self.classes_) == 2:
            return scores[:, 1] - scores[:, 0]
        return scores

    def _joint(self, X):
        scores = self.decision_function(X)
        if scores.ndim == 1:
            scores = np.column_stack([np.zeros_like(scores), scores])
        return scores

    def predict_log_proba(self, X):
        s = self._joint(X)
        return s - logsumexp(s, axis=1, keepdims=True)

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        scores = self._joint(X)
        return self.classes_[np.argmax(scores, axis=1)]
