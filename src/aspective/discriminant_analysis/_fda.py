"""Flexible discriminant analysis by optimal scoring (Hastie, Tibshirani & Buja, JASA 1994)."""

import numpy as np
from scipy import linalg
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.utils._param_validation import HasMethods
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from ..linear_model import MARSRegressor


class FlexibleDiscriminantAnalysis(ClassifierMixin, BaseEstimator):
    """Flexible discriminant analysis: LDA through nonparametric regression.

    LDA is equivalent to *optimal scoring*: find scores for the classes and
    a linear regression of the scored class indicators on the features that
    fit each other best. FDA replaces the linear regression by any
    nonparametric regression, by default MARS, so the discriminant
    variables become additive or interacting nonlinear functions of the
    features. It fits the regression to each class indicator, computes the
    optimal scores from the eigen-decomposition of the indicators against
    their fitted values, and classifies by the nearest class centroid of the
    discriminant variables, weighting each by ``1 / (a^2 (1 - a^2))``
    (``a^2`` its eigenvalue) and adding the log prior, as in the paper.

    Prefer it to LDA when class boundaries are nonlinear but you want an
    LDA-like model with few discriminant directions.

    Parameters
    ----------
    regressor : regressor or None, default=None
        Nonparametric regression fitted to each class indicator; None uses
        additive MARS (``MARSRegressor(max_degree=1)``), the paper's
        FDA/MARS.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    priors_ : ndarray of shape (n_classes,)
        Class prior probabilities.
    eigenvalues_ : ndarray of shape (n_components,)
        Squared canonical correlations ``a^2`` of the discriminant variables.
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
    T. Hastie, R. Tibshirani and A. Buja. Flexible Discriminant Analysis by
    Optimal Scoring. Journal of the American Statistical Association,
    89(428):1255-1270, 1994.

    Examples
    --------
    >>> from aspective.discriminant_analysis import FlexibleDiscriminantAnalysis
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = FlexibleDiscriminantAnalysis().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.97
    """

    _parameter_constraints = {"regressor": [HasMethods(["fit", "predict"]), None]}

    def __init__(self, regressor=None):
        self.regressor = regressor

    def _fitted(self, X):
        return np.column_stack([m.predict(X) for m in self._models])

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n = len(X)
        K = len(self.classes_)
        Y = np.eye(K)[y_idx]
        self.priors_ = Y.mean(axis=0)
        base = MARSRegressor(max_degree=1) if self.regressor is None else self.regressor
        self._models = []
        for c in range(K):
            target = Y[:, c]
            if np.ptp(target) == 0:
                self._models.append(_Constant(target[0]))
            else:
                self._models.append(clone(base).fit(X, target))
        Yhat = self._fitted(X)
        # Optimal scores: Y'Yhat theta = a^2 (Y'Y) theta, theta normalized so theta' D theta = 1.
        D = np.diag(np.maximum(self.priors_, 1e-12))
        M = Y.T @ Yhat / n
        M = (M + M.T) / 2
        vals, vecs = linalg.eigh(M, D)
        order = np.argsort(-vals)
        vals, vecs = vals[order], vecs[:, order]
        # Drop the trivial constant score (eigenvalue 1, theta constant) and keep K - 1 at most.
        const = np.abs(vecs.T @ D @ np.ones(K))
        keep = np.argsort(const)[: K - 1] if K > 1 else np.array([], dtype=int)
        keep = keep[np.argsort(-vals[keep])]
        a2 = np.clip(vals[keep], 1e-6, 1 - 1e-6)
        self.eigenvalues_ = a2
        self._theta = vecs[:, keep]
        self._weights = 1.0 / (a2 * (1.0 - a2))
        eta = Yhat @ self._theta
        self._centroids = np.stack([eta[y_idx == c].mean(axis=0) for c in range(K)])
        return self

    def _joint_log_likelihood(self, X):
        eta = self._fitted(X) @ self._theta
        d = ((eta[:, None, :] - self._centroids[None]) ** 2 * self._weights).sum(axis=2)
        return np.log(np.maximum(self.priors_, 1e-300)) - 0.5 * d

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        jll = self._joint_log_likelihood(X)
        return np.exp(jll - logsumexp(jll, axis=1, keepdims=True))

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class _Constant(RegressorMixin, BaseEstimator):
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value, dtype=float)
