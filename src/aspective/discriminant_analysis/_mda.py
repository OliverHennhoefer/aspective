"""Mixture Discriminant Analysis (Hastie & Tibshirani, JRSS-B 1996)."""

from numbers import Integral, Real

import numpy as np
from scipy.linalg import cho_factor, solve_triangular
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


def _logsumexp(a):
    m = np.max(a, axis=1, keepdims=True)
    return m + np.log(np.sum(np.exp(a - m), axis=1, keepdims=True))


def _whitened_log_density(U, V, log_const):
    diff = U[:, None, :] - V[None, :, :]
    maha = np.einsum("nkp,nkp->nk", diff, diff)
    return -0.5 * (maha + log_const)


class MixtureDiscriminantAnalysis(ClassifierMixin, BaseEstimator):
    """Mixture Discriminant Analysis.

    LDA models each class as one Gaussian, all sharing a covariance matrix,
    so its decision boundaries are linear and a class made of several
    clusters is summarized by a single centroid. MDA models each class as a
    mixture of ``n_subclasses`` Gaussians, still with one covariance matrix
    shared by every subclass of every class, and fits the mixtures jointly by
    EM. Boundaries become piecewise smooth while the number of covariance
    parameters stays that of LDA, so MDA does not overfit like QDA does on
    small samples. ``n_subclasses=1`` is LDA.

    Prefer MDA over LDA when a class is multimodal or non-convex, for example
    a class that is the union of several groups. Tune ``n_subclasses`` by
    cross-validation; Hastie & Tibshirani used 2 to 5.

    EM starts from k-means within each class (the paper's initialization)
    and stops when the log-likelihood improves by less than ``tol``
    relative to its size.

    Parameters
    ----------
    n_subclasses : int, default=3
        Mixture components per class, capped at the class size.
    max_iter : int, default=100
        Maximum EM iterations.
    tol : float, default=1e-5
        Relative log-likelihood tolerance for stopping EM.
    reg_covar : float, default=1e-6
        Added to the diagonal of the shared covariance, relative to its mean
        variance, to keep it invertible.
    random_state : int, RandomState instance or None, default=None
        Seeds the k-means initialization.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    means_ : list of ndarray of shape (n_subclasses_k, n_features)
        Subclass centroids of each class.
    weights_ : list of ndarray of shape (n_subclasses_k,)
        Mixing proportions within each class.
    covariance_ : ndarray of shape (n_features, n_features)
        The shared covariance matrix.
    priors_ : ndarray of shape (n_classes,)
        Class prior probabilities.
    n_iter_ : int
        Number of iterations run.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.discriminant_analysis.LinearDiscriminantAnalysis : The vanilla model it is benchmarked against.

    References
    ----------
    T. Hastie and R. Tibshirani. Discriminant Analysis by Gaussian Mixtures.
    Journal of the Royal Statistical Society, Series B, 58(1):155-176, 1996.

    Examples
    --------
    >>> from aspective.discriminant_analysis import MixtureDiscriminantAnalysis
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = MixtureDiscriminantAnalysis(random_state=0).fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.98
    """

    _parameter_constraints = {
        "n_subclasses": [Interval(Integral, 1, None, closed="left")],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="left")],
        "reg_covar": [Interval(Real, 0, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(self, n_subclasses=3, max_iter=100, tol=1e-5, reg_covar=1e-6, random_state=None):
        self.n_subclasses = n_subclasses
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state

    def _shared_covariance(self, Z_by_class, n, p, resp, means):
        cov = np.zeros((p, p))
        for Zk, r, mu in zip(Z_by_class, resp, means, strict=True):
            for s in range(len(mu)):
                d = Zk - mu[s]
                cov += (d * r[:, s : s + 1]).T @ d
        cov /= n
        cov.flat[:: p + 1] += self.reg_covar * max(np.trace(cov) / p, 1e-12)
        return cov

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        rng = check_random_state(self.random_state)
        n_classes = len(self.classes_)
        n, p = X.shape
        counts = np.bincount(y_idx, minlength=n_classes)
        self.priors_ = counts / n
        # Center and scale for numerical stability; the model is affine-equivariant.
        self._shift = X.mean(axis=0)
        scale = X.std(axis=0)
        self._scale = np.where(scale > 0, scale, 1.0)
        Z = (X - self._shift) / self._scale
        # Stable sort groups each class into a contiguous slice while preserving row order.
        order = np.argsort(y_idx, kind="stable")
        Z_sorted = Z[order]
        bounds = np.r_[0, np.cumsum(counts)]
        slices = [slice(bounds[k], bounds[k + 1]) for k in range(n_classes)]
        Z_by_class = [Z_sorted[sl] for sl in slices]
        ZT = Z_sorted.T

        resp, means = [], []
        for Zk in Z_by_class:
            r = 1 if self.n_subclasses == 1 else min(self.n_subclasses, len(np.unique(Zk, axis=0)))
            if r == 1:
                labels = np.zeros(len(Zk), dtype=int)
            else:
                labels = KMeans(r, n_init=3, random_state=rng.randint(2**31 - 1)).fit_predict(Zk)
            onehot = np.eye(r)[labels]
            resp.append(onehot)
            means.append(onehot.T @ Zk / onehot.sum(axis=0)[:, None])
        weights = [r.mean(axis=0) for r in resp]
        log_weights = [np.log(w) for w in weights]
        log_2pi_p = p * np.log(2.0 * np.pi)

        prev = -np.inf
        self.n_iter_ = 0
        for it in range(self.max_iter):
            cov = self._shared_covariance(Z_by_class, n, p, resp, means)
            L = cho_factor(cov, lower=True, check_finite=False)[0]
            log_const = 2.0 * np.sum(np.log(np.diag(L))) + log_2pi_p
            # Whiten all samples once per iteration using only forward substitution.
            U = solve_triangular(L, ZT, lower=True, check_finite=False).T
            loglik = 0.0
            for k in range(n_classes):
                Vk = solve_triangular(L, means[k].T, lower=True, check_finite=False).T
                logp = _whitened_log_density(U[slices[k]], Vk, log_const) + log_weights[k]
                norm = _logsumexp(logp)
                loglik += float(norm.sum())
                resp[k] = np.exp(logp - norm)
            self.n_iter_ = it + 1
            if loglik - prev <= self.tol * abs(loglik):
                break
            prev = loglik
            # M-step: subclass weights and means; the covariance is updated at the loop top.
            for k in range(n_classes):
                mass = resp[k].sum(axis=0)
                keep = mass > 1e-10
                resp[k] = resp[k][:, keep]
                mass = mass[keep]
                weights[k] = mass / mass.sum()
                log_weights[k] = np.log(weights[k])
                means[k] = resp[k].T @ Z_by_class[k] / mass[:, None]

        cov = self._shared_covariance(Z_by_class, n, p, resp, means)
        self._L = cho_factor(cov, lower=True, check_finite=False)[0]
        self._log_const = 2.0 * np.sum(np.log(np.diag(self._L))) + log_2pi_p
        self._means_w = [
            solve_triangular(self._L, m.T, lower=True, check_finite=False).T for m in means
        ]
        self._log_weights = log_weights
        self._log_priors = np.log(self.priors_)
        self.means_ = [m * self._scale + self._shift for m in means]
        self.weights_ = weights
        self.covariance_ = cov * np.outer(self._scale, self._scale)
        return self

    def _joint_log_likelihood(self, X):
        Z = (X - self._shift) / self._scale
        U = solve_triangular(self._L, Z.T, lower=True, check_finite=False).T
        jll = np.empty((len(U), len(self.classes_)))
        for k, (Vw, logw) in enumerate(zip(self._means_w, self._log_weights, strict=True)):
            jll[:, k] = _logsumexp(_whitened_log_density(U, Vw, self._log_const) + logw)[:, 0]
        return jll + self._log_priors

    def predict_log_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        jll = self._joint_log_likelihood(X)
        return jll - _logsumexp(jll)

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return self.classes_[np.argmax(self._joint_log_likelihood(X), axis=1)]
