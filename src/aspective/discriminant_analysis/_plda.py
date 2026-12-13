"""Penalized linear discriminant analysis (Witten & Tibshirani, JRSS-B 2011)."""

from numbers import Integral, Real

import numpy as np
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


def _soft_threshold(z, t):
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


class PenalizedLDA(ClassifierMixin, BaseEstimator):
    """Penalized linear discriminant analysis with an L1 penalty.

    Fisher's discriminant vectors maximize the between-class variance
    ``b' Sigma_b b`` subject to unit within-class variance ``b' Sigma_w b =
    1``. When features are many, ``Sigma_w`` cannot be estimated and the
    vectors use every feature. Penalized LDA replaces ``Sigma_w`` by its
    diagonal and adds a lasso penalty::

        maximize  b' Sigma_b^k b - lam * sum_j sigma_j |b_j|   s.t.  b' diag(Sigma_w) b <= 1

    which it solves by minorization-maximization: each step soft-thresholds
    ``Sigma_b^k b`` (on features scaled to unit within-class variance) and
    renormalizes. The k-th vector uses ``Sigma_b`` with the earlier vectors'
    directions projected out, as in the paper. A sample is assigned to the
    class whose projected centroid is nearest, with a Gaussian model on the
    discriminant scores and the class priors.

    Prefer it to LDA when features are many relative to samples, or when the
    discriminant vectors should use few features.

    Parameters
    ----------
    lam : float, default=0.01
        Lasso penalty on the standardized discriminant vectors; 0 gives
        diagonal LDA's discriminant vectors.
    n_components : int or None, default=None
        Number of discriminant vectors, at most ``n_classes - 1``. None
        uses ``n_classes - 1``.
    max_iter : int, default=50
        Minorization-maximization steps per vector.
    tol : float, default=1e-6
        Stop when the vector changes by less than this.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    priors_ : ndarray of shape (n_classes,)
    discriminants_ : ndarray of shape (n_features, n_components)
        Discriminant vectors on the original feature scale.
    n_iter_ : int
        Most minorization-maximization steps taken for any vector.

    References
    ----------
    D. M. Witten and R. Tibshirani. Penalized classification using Fisher's
    linear discriminant. Journal of the Royal Statistical Society, Series B,
    73(5):753-772, 2011.
    """

    _parameter_constraints = {
        "lam": [Interval(Real, 0, None, closed="left")],
        "n_components": [Interval(Integral, 1, None, closed="left"), None],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="left")],
    }

    def __init__(self, lam=0.01, n_components=None, max_iter=50, tol=1e-6):
        self.lam = lam
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n, p = X.shape
        n_classes = len(self.classes_)
        counts = np.bincount(y_idx, minlength=n_classes).astype(float)
        self.priors_ = counts / n
        means = np.stack([X[y_idx == k].mean(axis=0) for k in range(n_classes)])
        resid = X - means[y_idx]
        sd = np.sqrt((resid**2).sum(axis=0) / max(n - n_classes, 1))
        sd = np.where(sd > 1e-12 * max(sd.max(), 1.0), sd, 1.0)
        self._center = X.mean(axis=0)
        # Between-class matrix in standardized units: Sigma_b = M' M.
        M = np.sqrt(self.priors_)[:, None] * (means - self._center) / sd
        q = min(self.n_components or n_classes - 1, n_classes - 1)
        betas = []
        self.n_iter_ = 1
        for _ in range(q):
            if betas:
                V = M @ np.column_stack(betas)
                Q, _ = np.linalg.qr(V)
                Mk = M - Q @ (Q.T @ M)
            else:
                Mk = M
            B = Mk.T @ Mk
            _, vecs = np.linalg.eigh(B)
            beta = vecs[:, -1]
            for it in range(1, self.max_iter + 1):
                self.n_iter_ = max(self.n_iter_, it)
                z = _soft_threshold(B @ beta, self.lam / 2)
                norm = np.linalg.norm(z)
                if norm == 0:
                    beta = z
                    break
                new = z / norm
                done = np.linalg.norm(new - beta) < self.tol
                beta = new
                if done:
                    break
            betas.append(beta)
        betas = np.column_stack(betas) if betas else np.zeros((p, 0))
        self.discriminants_ = betas / sd[:, None]
        scores = (X - self._center) @ self.discriminants_
        self._score_means = np.stack([scores[y_idx == k].mean(axis=0) for k in range(n_classes)])
        r = scores - self._score_means[y_idx]
        var = (r**2).sum(axis=0) / max(n - n_classes, 1)
        self._score_var = np.where(var > 1e-12, var, 1.0)
        return self

    def _joint_log_likelihood(self, X):
        scores = (X - self._center) @ self.discriminants_
        d = ((scores[:, None, :] - self._score_means[None]) ** 2 / self._score_var).sum(axis=2)
        return np.log(self.priors_) - 0.5 * d

    def decision_function(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        jll = self._joint_log_likelihood(X)
        return jll[:, 1] - jll[:, 0] if len(self.classes_) == 2 else jll

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        jll = self._joint_log_likelihood(X)
        return np.exp(jll - logsumexp(jll, axis=1, keepdims=True))

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return self.classes_[np.argmax(self._joint_log_likelihood(X), axis=1)]
