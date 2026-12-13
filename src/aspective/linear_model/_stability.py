"""Stability selection with the randomized lasso (Meinshausen & Bühlmann, JRSS-B 2010)."""

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression, lasso_path
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.validation import check_is_fitted, validate_data


class StabilitySelectionRegressor(RegressorMixin, BaseEstimator):
    """Stability selection with the randomized lasso, then least squares.

    The lasso's selected set depends heavily on its penalty, and choosing
    the penalty by cross-validation favours prediction, which lets in many
    noise variables. Stability selection runs the randomized lasso, which
    rescales each feature's penalty by a random factor in
    ``[weakness, 1]``, on many random halves of the data along a path of
    penalties, and keeps the variables whose selection probability reaches
    ``threshold`` for some penalty. The path is cut where the halves select
    on average ``q = sqrt((2 threshold - 1) p E[V])`` variables, which bounds
    the expected number of falsely selected variables by ``E[V]``. The kept
    variables are refitted by ordinary least squares.

    Prefer it to the lasso when the selected variables matter and false
    positives must be controlled.

    Parameters
    ----------
    n_subsamples : int, default=100
        Random halves of the data.
    threshold : float in (0.5, 1), default=0.6
        Selection probability a variable must reach.
    expected_false : float, default=1.0
        Bound ``E[V]`` on the expected number of false selections.
    weakness : float in (0, 1], default=0.5
        Smallest random penalty factor; 1 is the plain lasso.
    n_alphas : int, default=50
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    selection_probabilities_ : ndarray of shape (n_features,)
        Highest selection probability of each variable on the kept path.
    support_ : ndarray of int
    coef_ : ndarray of shape (n_features,)
    intercept_ : float

    References
    ----------
    N. Meinshausen and P. Bühlmann. Stability selection. Journal of the
    Royal Statistical Society: Series B, 72(4):417-473, 2010.
    """

    _parameter_constraints = {
        "n_subsamples": [Interval(Integral, 1, None, closed="left")],
        "threshold": [Interval(Real, 0.5, 1, closed="neither")],
        "expected_false": [Interval(Real, 0, None, closed="neither")],
        "weakness": [Interval(Real, 0, 1, closed="right")],
        "n_alphas": [Interval(Integral, 2, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        n_subsamples=100,
        threshold=0.6,
        expected_false=1.0,
        weakness=0.5,
        n_alphas=50,
        random_state=None,
    ):
        self.n_subsamples = n_subsamples
        self.threshold = threshold
        self.expected_false = expected_false
        self.weakness = weakness
        self.n_alphas = n_alphas
        self.random_state = random_state

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        rng = check_random_state(self.random_state)
        n, p = X.shape
        Xc, yc = X - X.mean(axis=0), y - y.mean()
        alpha_max = np.max(np.abs(Xc.T @ yc)) / n
        if alpha_max <= 0:
            alpha_max = 1.0
        alphas = alpha_max * np.logspace(0, -3, self.n_alphas)
        hits = np.zeros((self.n_alphas, p))
        half = max(n // 2, 1)
        for _ in range(self.n_subsamples):
            idx = rng.choice(n, half, replace=False)
            w = rng.uniform(self.weakness, 1.0, p)
            Xs = X[idx] * w
            Xs = Xs - Xs.mean(axis=0)
            _, coefs, _ = lasso_path(Xs, y[idx] - y[idx].mean(), alphas=alphas)
            hits += (coefs != 0).T
        freq = hits / self.n_subsamples  # (n_alphas, p), alphas decreasing
        q = np.sqrt((2 * self.threshold - 1) * p * self.expected_false)
        n_selected = freq.sum(axis=1)  # average number selected per subsample
        keep = np.flatnonzero(n_selected <= q)
        stop = keep.max() + 1 if keep.size else 1
        self.selection_probabilities_ = freq[:stop].max(axis=0)
        self.support_ = np.flatnonzero(self.selection_probabilities_ >= self.threshold)
        self.coef_ = np.zeros(p)
        if self.support_.size:
            ols = LinearRegression().fit(X[:, self.support_], y)
            self.coef_[self.support_] = ols.coef_
            self.intercept_ = float(ols.intercept_)
        else:
            self.intercept_ = float(y.mean())
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return X @ self.coef_ + self.intercept_
