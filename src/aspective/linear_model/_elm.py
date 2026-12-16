"""Regularized extreme learning machine regression (Huang, Zhou, Ding & Zhang, IEEE TSMC-B 2012)."""

from numbers import Integral

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.validation import check_is_fitted, validate_data

_C_GRID = tuple(2.0 ** np.arange(-24, 26))


class _ELMBase(BaseEstimator):
    _parameter_constraints = {
        "n_hidden": [Interval(Integral, 1, None, closed="left")],
        "C_grid": [tuple, list],
        "random_state": ["random_state"],
    }

    def __init__(self, n_hidden=1000, C_grid=_C_GRID, random_state=None):
        self.n_hidden = n_hidden
        self.C_grid = C_grid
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
        for C in self.C_grid:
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
    C_grid : tuple of float, default=2^-24 ... 2^25
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    C_ : float
    coef_ : ndarray of shape (n_hidden, 1)
    loo_losses_ : ndarray of shape (len(C_grid),)

    References
    ----------
    G.-B. Huang, H. Zhou, X. Ding and R. Zhang. Extreme Learning Machine for
    Regression and Multiclass Classification. IEEE Transactions on Systems,
    Man, and Cybernetics, Part B, 42(2):513-529, 2012.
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
