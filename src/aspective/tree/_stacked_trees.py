"""Stacked regression trees (Breiman, Machine Learning 1996)."""

from numbers import Integral

import numpy as np
from scipy.optimize import nnls
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.validation import check_is_fitted, validate_data


class StackedTreesRegressor(RegressorMixin, BaseEstimator):
    """A nonnegative combination of the subtrees of one pruning sequence.

    CART grows a large tree, prunes it into a nested sequence of subtrees
    and keeps the one subtree with the lowest cross-validated error.
    Breiman's stacked regression keeps them all: it collects
    cross-validated predictions of every subtree size, regresses the
    response on them by least squares with nonnegative coefficients and no
    intercept, and predicts with that combination of the subtrees grown on
    all the data. The nonnegativity constraint, which Breiman found
    essential, lets the combination fall back to a single subtree when
    combining does not help.

    Subtrees are indexed by the cost-complexity penalty: the penalties of
    the full-data pruning sequence are replaced by the geometric means of
    neighbouring values, as in CART's own cross-validation, and at most
    ``max_subtrees`` of them, evenly spaced along the sequence, are used.

    Parameters
    ----------
    max_subtrees : int, default=30
        Maximum number of pruned subtrees that are stacked.
    cv : int, default=10
        Number of cross-validation folds.
    random_state : int, RandomState instance or None, default=None
        Seed or random number generator for reproducible results.

    Attributes
    ----------
    ccp_alphas_ : ndarray of shape (n_subtrees,)
        Penalties of the combined subtrees.
    weights_ : ndarray of shape (n_subtrees,)
        Nonnegative stacking weights.
    estimators_ : list of DecisionTreeRegressor
        Subtrees with a nonzero weight.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.tree.DecisionTreeRegressor : The vanilla model it is benchmarked against.

    References
    ----------
    L. Breiman. Stacked Regressions. Machine Learning, 24(1):49-64, 1996.

    Examples
    --------
    >>> from aspective.tree import StackedTreesRegressor
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = StackedTreesRegressor(random_state=0).fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([217.4,  88.7])
    >>> round(reg.score(X, y), 2)
    0.6
    """

    _parameter_constraints = {
        "max_subtrees": [Interval(Integral, 1, None, closed="left")],
        "cv": [Interval(Integral, 2, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(self, max_subtrees=30, cv=10, random_state=None):
        self.max_subtrees = max_subtrees
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        rng = check_random_state(self.random_state)
        seed = int(rng.randint(np.iinfo(np.int32).max))
        n = len(y)
        path = DecisionTreeRegressor(random_state=seed).cost_complexity_pruning_path(X, y)
        alphas = np.unique(path.ccp_alphas)
        mids = np.sqrt(alphas[:-1] * alphas[1:]) if len(alphas) > 1 else alphas
        mids = np.r_[0.0, mids[mids > 0]] if len(mids) else np.array([0.0])
        if len(mids) > self.max_subtrees:
            mids = mids[
                np.unique(np.linspace(0, len(mids) - 1, self.max_subtrees).round().astype(int))
            ]
        self.ccp_alphas_ = mids
        n_folds = min(self.cv, n)
        if n_folds >= 2:
            level_one = np.zeros((n, len(mids)))
            for train, test in KFold(n_folds, shuffle=True, random_state=seed).split(X):
                for m, a in enumerate(mids):
                    tree = DecisionTreeRegressor(ccp_alpha=a, random_state=seed)
                    level_one[test, m] = tree.fit(X[train], y[train]).predict(X[test])
            weights, _ = nnls(level_one, y)
        else:
            weights = np.zeros(len(mids))
        if not np.any(weights > 0):
            weights = np.zeros(len(mids))
            weights[-1] = 1.0
        self.weights_ = weights
        self.estimators_ = [
            DecisionTreeRegressor(ccp_alpha=a, random_state=seed).fit(X, y)
            for a, w in zip(mids, weights, strict=True)
            if w > 0
        ]
        self._used_weights = weights[weights > 0]
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return sum(
            w * t.predict(X) for w, t in zip(self._used_weights, self.estimators_, strict=True)
        )
