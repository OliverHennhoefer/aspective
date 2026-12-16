"""Nearest shrunken centroids (Tibshirani, Hastie, Narasimhan & Chu, PNAS 2002)."""

from numbers import Integral

import numpy as np
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


def _statistics(X, y_idx, n_classes):
    n = len(X)
    counts = np.bincount(y_idx, minlength=n_classes).astype(float)
    centroids = np.stack([X[y_idx == k].mean(axis=0) for k in range(n_classes)])
    overall = X.mean(axis=0)
    resid = X - centroids[y_idx]
    s = np.sqrt((resid**2).sum(axis=0) / max(n - n_classes, 1))
    s0 = float(np.median(s))
    if s0 <= 0:
        s0 = float(s[s > 0].min()) if np.any(s > 0) else 1.0
    m = np.sqrt(1.0 / counts - 1.0 / n)
    scale = m[:, None] * (s + s0)[None, :]
    d = (centroids - overall) / scale
    return overall, scale, d, s + s0, counts / n


def _discriminant(X, overall, scale, d, spread, priors, delta):
    shrunk = np.sign(d) * np.maximum(np.abs(d) - delta, 0.0)
    cents = overall + scale * shrunk
    w = 1.0 / spread**2
    dist = (X**2) @ w[:, None] - 2 * X @ (cents * w).T + (cents**2 * w).sum(axis=1)
    return -0.5 * dist + np.log(priors)


class NearestShrunkenCentroidClassifier(ClassifierMixin, BaseEstimator):
    """Nearest shrunken centroids (PAM).

    Each class centroid is written as the overall centroid plus a
    standardized offset per feature, and every offset is soft-thresholded
    toward zero by the same amount ``Delta``. A feature whose offsets all
    reach zero drops out of the rule, so the classifier selects features
    while it fits. A new point goes to the class whose shrunken centroid is
    nearest in the diagonal, pooled-variance metric, corrected for the
    class priors. Following the paper, the standardized offsets are::

        d_ik = (xbar_ik - xbar_i) / (m_k (s_i + s_0)),   m_k = sqrt(1/n_k - 1/n)

    with ``s_i`` the pooled within-class standard deviation and ``s_0`` its
    median, and ``Delta`` is chosen by 10-fold cross-validation over 30
    values from 0 to the largest ``|d_ik|`` (the largest value among ties,
    as pamr suggests).

    Prefer it to Gaussian naive Bayes when many features are irrelevant, or
    to see which features separate the classes.

    Parameters
    ----------
    n_thresholds : int, default=30
    cv : int, default=10

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    threshold_ : float
        The selected ``Delta``.
    centroids_ : ndarray of shape (n_classes, n_features)
        Shrunken centroids.
    n_features_used_ : int
        Features with a nonzero shrunken offset in some class.

    References
    ----------
    R. Tibshirani, T. Hastie, B. Narasimhan and G. Chu. Diagnosis of
    multiple cancer types by shrunken centroids of gene expression.
    Proceedings of the National Academy of Sciences, 99(10):6567-6572, 2002.
    """

    _parameter_constraints = {
        "n_thresholds": [Interval(Integral, 1, None, closed="left")],
        "cv": [Interval(Integral, 2, None, closed="left")],
    }

    def __init__(self, n_thresholds=30, cv=10):
        self.n_thresholds = n_thresholds
        self.cv = cv

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        k = len(self.classes_)
        if k < 2:
            raise ValueError("The number of classes has to be greater than one; got 1 class.")
        stats = _statistics(X, y_idx, k)
        grid = np.linspace(0, np.abs(stats[2]).max(), self.n_thresholds)
        errors = np.zeros(len(grid))
        n_splits = min(self.cv, int(np.bincount(y_idx).min()))
        if n_splits >= 2 and len(grid) > 1:
            folds = StratifiedKFold(n_splits, shuffle=True, random_state=0)
            for train, test in folds.split(X, y_idx):
                if len(np.unique(y_idx[train])) < k:
                    continue
                st = _statistics(X[train], y_idx[train], k)
                for g, delta in enumerate(grid):
                    pred = _discriminant(X[test], *st, delta).argmax(axis=1)
                    errors[g] += np.sum(pred != y_idx[test])
        best = np.flatnonzero(errors == errors.min()).max()
        self.threshold_ = float(grid[best])
        self.cv_errors_ = errors / len(X)
        self._stats = stats
        overall, scale, d, _, _ = stats
        shrunk = np.sign(d) * np.maximum(np.abs(d) - self.threshold_, 0.0)
        self.centroids_ = overall + scale * shrunk
        self.n_features_used_ = int(np.any(shrunk != 0, axis=0).sum())
        return self

    def _scores(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return _discriminant(X, *self._stats, self.threshold_)

    def decision_function(self, X):
        scores = self._scores(X)
        return scores[:, 1] - scores[:, 0] if scores.shape[1] == 2 else scores

    def predict_proba(self, X):
        return softmax(self._scores(X), axis=1)

    def predict(self, X):
        scores = self._scores(X)
        return self.classes_[np.argmax(scores, axis=1)]
