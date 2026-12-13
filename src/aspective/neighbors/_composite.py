"""Instance-based learning corrected by a model (Quinlan, ICML 1993)."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.neighbors import NearestNeighbors
from sklearn.utils._param_validation import HasMethods, Interval
from sklearn.utils.validation import check_is_fitted, validate_data


class ModelAdjustedNeighborsRegressor(RegressorMixin, BaseEstimator):
    """k-nearest-neighbour regression with the neighbours' targets adjusted by a model.

    Plain k-NN predicts the mean target of the k training cases closest to
    ``x``, so it is biased wherever the target changes between ``x`` and its
    neighbours. Quinlan's composite asks a regression model how much it
    changes: each neighbour ``x_i`` contributes ``y_i - (M(x_i) - M(x))``,
    its target shifted by the model's predicted difference, and the
    prediction is the mean of these adjusted targets. The model supplies the
    trend and the neighbours supply the local detail the model misses.

    Prefer it to the model alone when the model is good but not exact (a
    model tree, a linear model on a non-linear target), and to k-NN when the
    target has a trend across the neighbourhoods. It can lose to the model
    when the model is almost exact and the targets are noisy.

    Distances are Manhattan distances on features scaled by their training
    range, as in the paper.

    Parameters
    ----------
    estimator : regressor or None, default=None
        The model ``M``. None uses :class:`~aspective.tree.M5ModelTreeRegressor`,
        the paper's best composite.
    n_neighbors : int, default=3
        Number of neighbours (3 in the paper).

    Attributes
    ----------
    estimator_ : regressor
        The fitted model.
    residuals_ : ndarray of shape (n_samples,)
        ``y_i - M(x_i)`` for the training cases.

    References
    ----------
    J. R. Quinlan. Combining Instance-Based and Model-Based Learning. In
    Proceedings of the Tenth International Conference on Machine Learning
    (ICML), 236-243, 1993.
    """

    _parameter_constraints = {
        "estimator": [HasMethods(["fit", "predict"]), None],
        "n_neighbors": [Interval(Integral, 1, None, closed="left")],
    }

    def __init__(self, estimator=None, n_neighbors=3):
        self.estimator = estimator
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        if self.estimator is None:
            from aspective.tree import M5ModelTreeRegressor

            self.estimator_ = M5ModelTreeRegressor()
        else:
            self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        self.residuals_ = y - self.estimator_.predict(X)
        self._min = X.min(axis=0)
        span = X.max(axis=0) - self._min
        self._scale = np.where(span > 0, span, 1.0)
        k = min(self.n_neighbors, len(X))
        self._nn = NearestNeighbors(n_neighbors=k, metric="manhattan")
        self._nn.fit((X - self._min) / self._scale)
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        idx = self._nn.kneighbors((X - self._min) / self._scale, return_distance=False)
        return self.estimator_.predict(X) + self.residuals_[idx].mean(axis=1)
