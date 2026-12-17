"""Random projection ensemble classification (Cannings & Samworth, JRSS-B 2017)."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets, type_of_target
from sklearn.utils.validation import check_is_fitted, validate_data


def _haar_projections(rng, n, p, d):
    """``n`` random p x d matrices with orthonormal columns, Haar distributed."""
    G = rng.standard_normal((n, p, d))
    Q, R = np.linalg.qr(G)
    return Q * np.sign(np.diagonal(R, axis1=1, axis2=2))[:, None, :]


def _project(Xc, A):
    """Xc (n, p) projected by each of A (b, p, d), as (b, n, d), with one matrix product."""
    b, p, d = A.shape
    return (Xc @ A.transpose(1, 0, 2).reshape(p, b * d)).reshape(len(Xc), b, d).transpose(1, 0, 2)


def _lda_batch(Z, y01, log_prior_ratio):
    """Fit LDA in each of a batch of projected spaces Z (b, n, d); return w (b, d) and c (b,)."""
    b, n, d = Z.shape
    mu0 = Z[:, y01 == 0].mean(axis=1)
    mu1 = Z[:, y01 == 1].mean(axis=1)
    resid = Z - np.where(y01[None, :, None] == 1, mu1[:, None, :], mu0[:, None, :])
    S = np.einsum("bni,bnj->bij", resid, resid) / max(n - 2, 1)
    S += 1e-10 * np.trace(S, axis1=1, axis2=2)[:, None, None] / d * np.eye(d) + 1e-300 * np.eye(d)
    w = np.linalg.solve(S, (mu1 - mu0)[..., None])[..., 0]
    c = np.einsum("bi,bi->b", w, (mu0 + mu1) / 2) - log_prior_ratio
    return w, c


class RandomProjectionEnsembleClassifier(ClassifierMixin, BaseEstimator):
    """Random projection ensemble classifier with LDA in each projection.

    LDA in many dimensions estimates a large covariance badly. Cannings and
    Samworth project the data to ``d`` dimensions many times, keep only the
    projections in which the base classifier does well, and vote. The
    ``n_estimators`` (B1) members are chosen independently: each draws
    ``n_candidates`` (B2) Haar-random projections and keeps the one whose
    LDA has the lowest training error. A point is assigned to class 1 when
    the share ``nu`` of members voting for it is at least ``alpha``, and
    ``alpha`` is chosen to minimize the training error of this rule, which
    corrects the vote for the members' bias toward one class. The defaults
    are the paper's: ``d=2``, B1 = 500, B2 = 50.

    Binary classification only.

    Prefer it to LDA with many features, nonlinear boundaries that some low
    dimensional view separates well, or classes that are not Gaussian.

    Parameters
    ----------
    n_estimators : int, default=500
        Number of projections in the ensemble (B1).
    n_candidates : int, default=50
        Random projections tried per member (B2); the best by training error is kept.
    n_components : int, default=2
        Dimension of each projection.
    random_state : int, RandomState instance or None, default=None
        Seed or random number generator for reproducible results.

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
        Class labels seen during fit.
    alpha_ : float
        Voting threshold.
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
    T. I. Cannings and R. J. Samworth. Random-projection ensemble
    classification. Journal of the Royal Statistical Society: Series B,
    79(4):959-1035, 2017.

    Examples
    --------
    >>> from aspective.ensemble import RandomProjectionEnsembleClassifier
    >>> from sklearn.datasets import load_breast_cancer
    >>> X, y = load_breast_cancer(return_X_y=True)
    >>> clf = RandomProjectionEnsembleClassifier(n_estimators=20, random_state=0).fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.94
    """

    _parameter_constraints = {
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "n_candidates": [Interval(Integral, 1, None, closed="left")],
        "n_components": [Interval(Integral, 1, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(self, n_estimators=500, n_candidates=50, n_components=2, random_state=None):
        self.n_estimators = n_estimators
        self.n_candidates = n_candidates
        self.n_components = n_components
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        if type_of_target(y) != "binary":
            raise ValueError(
                "Only binary classification is supported. The type of the target "
                f"is {type_of_target(y)}. Wrap the model in OneVsRestClassifier for more classes."
            )
        self.classes_, y01 = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError(f"Need samples of 2 classes, got {len(self.classes_)} class.")
        rng = check_random_state(self.random_state)
        n, p = X.shape
        d = min(self.n_components, p)
        pi1 = y01.mean()
        log_ratio = np.log(pi1 / (1 - pi1))
        self._mean = X.mean(axis=0)
        Xc = X - self._mean
        A_kept = np.empty((self.n_estimators, p, d))
        w_kept = np.empty((self.n_estimators, d))
        c_kept = np.empty(self.n_estimators)
        votes = np.zeros(n)
        for b in range(self.n_estimators):
            A = _haar_projections(rng, self.n_candidates, p, d)
            Z = _project(Xc, A)
            w, c = _lda_batch(Z, y01, log_ratio)
            pred = np.einsum("bnd,bd->bn", Z, w) > c[:, None]
            errors = (pred != (y01 == 1)[None, :]).sum(axis=1)
            best = int(np.argmin(errors))
            A_kept[b], w_kept[b], c_kept[b] = A[best], w[best], c[best]
            votes += pred[best]
        nu = votes / self.n_estimators
        # alpha minimizes the training error of [nu >= alpha]; midpoints between observed shares.
        grid = np.unique(np.r_[0.0, nu, 1.0 + 1e-9])
        candidates = (grid[:-1] + grid[1:]) / 2
        err = np.array([np.sum((nu >= a) != (y01 == 1)) for a in candidates])
        best = np.flatnonzero(err == err.min())
        self.alpha_ = float(np.median(candidates[best]))
        self._A, self._w, self._c = A_kept, w_kept, c_kept
        return self

    def _vote_share(self, X):
        Xc = X - self._mean
        out = np.zeros(len(X))
        for s in range(0, len(self._A), 50):
            Z = _project(Xc, self._A[s : s + 50])
            out += (
                np.einsum("bnd,bd->bn", Z, self._w[s : s + 50]) > self._c[s : s + 50, None]
            ).sum(axis=0)
        return out / len(self._A)

    def decision_function(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return self._vote_share(X) - self.alpha_

    def predict_proba(self, X):
        # The vote share, recentred so that the decision threshold maps to 1/2.
        s = self.decision_function(X)
        a = self.alpha_
        p1 = np.where(s >= 0, 0.5 + 0.5 * s / max(1 - a, 1e-12), 0.5 + 0.5 * s / max(a, 1e-12))
        p1 = np.clip(p1, 0.0, 1.0)
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[(scores >= 0).astype(int)]
