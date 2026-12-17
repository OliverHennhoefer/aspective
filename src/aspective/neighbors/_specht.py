"""Specht's probabilistic (1990) and general regression (1991) neural networks."""

import numpy as np
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

_SIGMA_GRID = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


def _base_scale(X):
    """Mean distance from a sample to its nearest other sample, the unit of the sigma grid."""
    n = len(X)
    rng = np.random.RandomState(0)
    sample = X[rng.choice(n, min(n, 1000), replace=False)]
    D = euclidean_distances(sample, X)
    D[D == 0] = np.inf
    nearest = D.min(axis=1)
    nearest = nearest[np.isfinite(nearest)]
    return float(nearest.mean()) if len(nearest) and nearest.mean() > 0 else 1.0


class _ParzenBase(BaseEstimator):
    _parameter_constraints = {"sigmas": [tuple, list]}

    def __init__(self, sigmas=_SIGMA_GRID):
        self.sigmas = sigmas

    def _log_kernel(self, D2, sigma):
        return -D2 / (2.0 * sigma**2)

    def _select(self, X, loss):
        """Fit-time choice of sigma by leave-one-out ``loss(logK)``."""
        self._validate_params()
        self.scale_ = _base_scale(X)
        D2 = euclidean_distances(X, squared=True)
        np.fill_diagonal(D2, np.inf)  # leave each sample out of its own estimate
        losses = []
        for f in self.sigmas:
            losses.append(loss(self._log_kernel(D2, f * self.scale_)))
        self.loo_losses_ = np.array(losses)
        self.sigma_ = self.sigmas[int(np.argmin(losses))] * self.scale_
        self._X = X

    def _test_log_kernel(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return self._log_kernel(euclidean_distances(X, self._X, squared=True), self.sigma_)


class PNNClassifier(ClassifierMixin, _ParzenBase):
    """Specht's probabilistic neural network: a Bayes rule on Parzen densities.

    The probabilistic neural network estimates each class density with a
    Gaussian kernel on every training sample of the class (Parzen windows)
    and picks the class of largest prior times density, which approaches the
    Bayes rule as samples grow. Its one parameter, the kernel width
    ``sigma``, is chosen here from ``sigmas`` times the mean
    nearest-neighbour distance by leave-one-out accuracy, as Specht chose it
    by testing held-out samples.

    Prefer it to k-NN when class probabilities are wanted, or classes
    differ in local density.

    Parameters
    ----------
    sigmas : tuple of float, default=(0.125, ..., 8)
        Candidate kernel widths, in mean nearest-neighbour distances.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    sigma_ : float
        The chosen kernel width.
    loo_losses_ : ndarray of shape (len(sigmas),)
        Leave-one-out error rate of each width.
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
    D. F. Specht. Probabilistic Neural Networks. Neural Networks,
    3(1):109-118, 1990.

    Examples
    --------
    >>> from aspective.neighbors import PNNClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = PNNClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, self._y = np.unique(y, return_inverse=True)

        def loss(logK):
            return float(np.mean(np.argmax(self._class_logs(logK), axis=1) != self._y))

        self._select(X, loss)
        return self

    def _class_logs(self, logK):
        out = np.full((len(logK), len(self.classes_)), -np.inf)
        for c in range(len(self.classes_)):
            cols = logK[:, self._y == c]
            if cols.shape[1]:
                out[:, c] = logsumexp(cols, axis=1)
        return out

    def _log_proba(self, X):
        L = self._class_logs(self._test_log_kernel(X))
        return L - logsumexp(L, axis=1, keepdims=True)

    def predict_proba(self, X):
        return np.exp(self._log_proba(X))

    def predict(self, X):
        proba = self._log_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class GRNNRegressor(RegressorMixin, _ParzenBase):
    """Specht's general regression neural network: Gaussian kernel regression.

    The general regression neural network predicts the conditional mean of
    the target from a Parzen estimate of the joint density, which gives the
    Nadaraya-Watson estimate: a weighted mean of all training targets, each
    weighted by a Gaussian kernel of its distance to the query. Its one
    parameter, the kernel width ``sigma``, is chosen here from
    ``sigmas`` times the mean nearest-neighbour distance by
    leave-one-out mean squared error, as Specht chose it by held-out error.

    Prefer it to k-NN regression for a smooth fit with one width to tune.

    Parameters
    ----------
    sigmas : tuple of float, default=(0.125, ..., 8)
        Candidate kernel widths, in mean nearest-neighbour distances.

    Attributes
    ----------
    sigma_ : float
        The chosen kernel width.
    loo_losses_ : ndarray of shape (len(sigmas),)
        Leave-one-out mean squared error of each width.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.neighbors.KNeighborsRegressor : The vanilla model it is benchmarked against.

    References
    ----------
    D. F. Specht. A General Regression Neural Network. IEEE Transactions on
    Neural Networks, 2(6):568-576, 1991.

    Examples
    --------
    >>> from aspective.neighbors import GRNNRegressor
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = GRNNRegressor().fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([179.5,  92.3])
    >>> round(reg.score(X, y), 2)
    0.62
    """

    def fit(self, X, y):
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        self._y = y.astype(float)
        self._fallback = float(self._y.mean())

        def loss(logK):
            return float(np.mean((self._y - self._weighted_mean(logK)) ** 2))

        self._select(X, loss)
        return self

    def _weighted_mean(self, logK):
        top = logK.max(axis=1, keepdims=True)
        finite = np.isfinite(top[:, 0])
        W = np.exp(logK - np.where(np.isfinite(top), top, 0.0))
        total = W.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            pred = (W @ self._y) / total
        return np.where(finite & (total > 0), pred, self._fallback)

    def predict(self, X):
        return self._weighted_mean(self._test_log_kernel(X))
