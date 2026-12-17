"""Regularized extreme learning machine regression (Huang, Zhou, Ding & Zhang, IEEE TSMC-B 2012)."""

from numbers import Integral

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.validation import check_is_fitted, validate_data

from .._utils import _grid


class _ELMBase(BaseEstimator):
    _parameter_constraints = {
        "n_hidden": [Interval(Integral, 1, None, closed="left")],
        "Cs": [Interval(Integral, 1, None, closed="left"), "array-like"],
        "random_state": ["random_state"],
    }

    def __init__(self, n_hidden=1000, Cs=50, random_state=None):
        self.n_hidden = n_hidden
        self.Cs = Cs
        self.random_state = random_state

    def _hidden(self, X):
        return expit(X @ self._W + self._b)

    def _fit_targets(self, X, T, score):
        """Random hidden layer, then ridge output weights with C chosen by exact leave-one-out."""
        rng = check_random_state(self.random_state)
        p = X.shape[1]
        self._W = rng.uniform(-1, 1, (p, self.n_hidden))
        self._b = rng.uniform(-1, 1, self.n_hidden)
        H = self._hidden(X)
        U, s, Vt = np.linalg.svd(H, full_matrices=False)
        UtT = U.T @ T
        U2 = U**2
        best, losses = None, []
        for C in _grid(self.Cs, -24, 25, base=2.0):
            f = s**2 / (s**2 + 1.0 / C)
            fitted = U @ (f[:, None] * UtT)
            h = U2 @ f
            loo = T - (T - fitted) / np.maximum(1 - h, 1e-12)[:, None]
            loss = score(loo)
            losses.append(loss)
            if best is None or loss < best[0]:
                best = (loss, C)
        self.C_ = best[1]
        self.loo_losses_ = np.array(losses)
        shrink = s / (s**2 + 1.0 / self.C_)
        self.coef_ = Vt.T @ (shrink[:, None] * UtT)

    def _output(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return self._hidden(X) @ self.coef_


class ELMRegressor(RegressorMixin, _ELMBase):
    """Regularized extreme learning machine for regression.

    A single-hidden-layer network whose hidden weights and biases are drawn
    at random and never trained: only the output weights are fitted, by
    ridge regression on the hidden activations ``H``,
    ``beta = (I / C + H'H)^-1 H'T``. Huang et al. showed this equality-
    constrained form gives the same solution family as LS-SVM with a
    random feature map, trains in one linear solve, and matches SVR
    accuracy. As in the paper the network has 1000 sigmoid nodes with
    weights and biases uniform in [-1, 1], and ``C`` is chosen from 2^-24
    to 2^25; here by exact leave-one-out error from one SVD of ``H``. The
    target is standardized internally.

    Prefer it to SVR or kernel ridge regression on larger data sets, where
    an n x n kernel matrix is too expensive.

    Parameters
    ----------
    n_hidden : int, default=1000
        Number of random hidden units.
    Cs : int or array-like of float, default=50
        Candidate regularization values, or how many to space log-uniformly
        from 2^-24 to 2^25, as in the paper. The best by leave-one-out error
        is used.
    random_state : int, RandomState instance or None, default=None
        Seed or random number generator for reproducible results.

    Attributes
    ----------
    C_ : float
        The chosen regularization parameter.
    coef_ : ndarray of shape (n_hidden, 1)
        Coefficients of the features, on their original scale.
    loo_losses_ : ndarray of shape (len(Cs),)
        Leave-one-out mean squared error of each ``C``.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.svm.SVR : The vanilla model it is benchmarked against.

    References
    ----------
    G.-B. Huang, H. Zhou, X. Ding and R. Zhang. Extreme Learning Machine for
    Regression and Multiclass Classification. IEEE Transactions on Systems,
    Man, and Cybernetics, Part B, 42(2):513-529, 2012.

    Examples
    --------
    >>> from aspective.linear_model import ELMRegressor
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = ELMRegressor(random_state=0).fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([207.8,  73.3])
    >>> round(reg.score(X, y), 2)
    0.55
    """

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        self._y_mean = y.mean()
        self._y_scale = y.std() if y.std() > 0 else 1.0
        T = ((y - self._y_mean) / self._y_scale)[:, None]
        self._fit_targets(X, T, lambda loo: float(np.mean((T - loo) ** 2)))
        return self

    def predict(self, X):
        return self._output(X)[:, 0] * self._y_scale + self._y_mean
