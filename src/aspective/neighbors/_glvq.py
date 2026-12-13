"""Generalized learning vector quantization (Sato & Yamada, NeurIPS 1995)."""

from numbers import Integral, Real

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


def _sq_dist(X, W):
    return np.maximum((X**2).sum(1)[:, None] - 2 * X @ W.T + (W**2).sum(1)[None, :], 0.0)


class GLVQClassifier(ClassifierMixin, BaseEstimator):
    """Generalized learning vector quantization.

    LVQ classifies a point by its nearest labelled prototype and moves the
    prototypes by heuristic rules that need not converge. GLVQ derives the
    updates from a cost function instead. For each training point, with
    ``d1`` the squared distance to the nearest prototype of its class and
    ``d2`` the squared distance to the nearest prototype of another class,
    the relative distance difference::

        mu = (d1 - d2) / (d1 + d2)

    lies in ``[-1, 1]`` and is negative when the point is classified
    correctly. GLVQ minimizes ``sum f(mu)`` for a monotone ``f``, here the
    sigmoid ``f(mu) = 1 / (1 + exp(-beta mu))``, which Sato and Yamada showed
    converges and is robust to the initial prototypes. The prototypes start
    at k-means centres of each class and the cost is minimized with L-BFGS.
    The model stores a handful of prototypes instead of the training set,
    so prediction is fast.

    Inputs should be on a common scale (for example standardized).

    Parameters
    ----------
    n_prototypes_per_class : int, default=5
    beta : float, default=1.0
        Slope of the sigmoid cost.
    max_iter : int, default=500
    random_state : int, RandomState instance or None, default=None
        Seeds the k-means initialization.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    prototypes_ : ndarray of shape (n_prototypes, n_features)
    prototype_labels_ : ndarray of shape (n_prototypes,)
        Class index of each prototype.

    References
    ----------
    A. Sato and K. Yamada. Generalized Learning Vector Quantization. In
    Advances in Neural Information Processing Systems 8 (NIPS), pages
    423-429, 1995.
    """

    _parameter_constraints = {
        "n_prototypes_per_class": [Interval(Integral, 1, None, closed="left")],
        "beta": [Interval(Real, 0, None, closed="neither")],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(self, n_prototypes_per_class=5, beta=1.0, max_iter=500, random_state=None):
        self.n_prototypes_per_class = n_prototypes_per_class
        self.beta = beta
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        rng = check_random_state(self.random_state)
        protos, labels = [], []
        for k in range(len(self.classes_)):
            Xk = np.unique(X[y_idx == k], axis=0)
            m = min(self.n_prototypes_per_class, len(Xk))
            if m == 1:
                centres = Xk.mean(axis=0, keepdims=True)
            else:
                seed = int(rng.randint(np.iinfo(np.int32).max))
                centres = KMeans(m, n_init=3, random_state=seed).fit(Xk).cluster_centers_
            protos.append(centres)
            labels.append(np.full(len(centres), k))
        W0 = np.vstack(protos)
        labels = np.concatenate(labels)
        self.prototype_labels_ = labels
        if len(self.classes_) < 2:
            self.prototypes_ = W0
            return self
        same = labels[None, :] == y_idx[:, None]
        n, p = X.shape
        rows = np.arange(n)
        beta = self.beta

        def objective(w):
            W = w.reshape(W0.shape)
            D = _sq_dist(X, W)
            j1 = np.argmin(np.where(same, D, np.inf), axis=1)
            j2 = np.argmin(np.where(same, np.inf, D), axis=1)
            d1, d2 = D[rows, j1], D[rows, j2]
            s = np.maximum(d1 + d2, 1e-12)
            mu = (d1 - d2) / s
            f = expit(beta * mu)
            df = beta * f * (1 - f)
            # d mu / d d1 = 2 d2 / s^2, d mu / d d2 = -2 d1 / s^2, d d / d w = -2 (x - w).
            g1 = df * 2 * d2 / s**2
            g2 = -df * 2 * d1 / s**2
            G = np.zeros_like(W)
            np.add.at(G, j1, -2 * g1[:, None] * (X - W[j1]))
            np.add.at(G, j2, -2 * g2[:, None] * (X - W[j2]))
            return f.sum() / n, G.ravel() / n

        res = minimize(
            objective, W0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter}
        )
        self.prototypes_ = res.x.reshape(W0.shape)
        self.n_iter_ = int(res.nit)
        return self

    def _class_distances(self, X):
        D = _sq_dist(X, self.prototypes_)
        out = np.full((len(X), len(self.classes_)), np.inf)
        for k in range(len(self.classes_)):
            mask = self.prototype_labels_ == k
            if mask.any():
                out[:, k] = D[:, mask].min(axis=1)
        return out

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return softmax(-self._class_distances(X), axis=1)

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return self.classes_[np.argmin(self._class_distances(X), axis=1)]
