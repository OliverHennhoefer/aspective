"""RuleFit (Friedman & Popescu, Annals of Applied Statistics 2008)."""

from numbers import Integral, Real

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LassoCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.validation import check_is_fitted, validate_data


class RuleFitRegressor(RegressorMixin, BaseEstimator):
    """RuleFit: a lasso over rules taken from a boosted tree ensemble, plus linear terms.

    Tree ensembles predict well but are hard to read, and a lasso is
    readable but linear. RuleFit grows a gradient-boosted ensemble of small
    trees of random size on random subsamples, turns every node of every
    tree into a rule (the conjunction of the conditions on the path to it,
    a 0/1 feature), adds the original features as winsorized linear terms
    scaled to the influence of a typical rule, and fits the lasso on all of
    them with the penalty chosen by cross-validation. Most rules get a zero
    coefficient; the rest form a sparse, readable model that keeps much of
    the ensemble's accuracy and captures linear trends the trees
    approximate by steps.

    Prefer it to gradient boosting when the model must be read and checked,
    or when the signal mixes linear trends and interactions.

    Parameters
    ----------
    n_rules : int, default=2000
        Approximate number of rules generated; trees are grown until it is
        reached.
    mean_leaves : float, default=4.0
        Mean number of leaves per tree; sizes are 2 plus an exponential
        variate with mean ``mean_leaves - 2``.
    learning_rate : float, default=0.01
        Shrinkage applied to each boosting step.
    winsorize : float, default=0.025
        Linear terms are clipped at these lower and upper quantiles.
    cv : int, default=5
        Number of cross-validation folds.
    random_state : int, RandomState instance or None, default=None
        Seed or random number generator for reproducible results.

    Attributes
    ----------
    estimators_ : list of DecisionTreeRegressor
        The fitted ensemble members.
    n_rules_ : int
        Number of rules after constant ones are dropped.
    lasso_ : LassoCV
        The final model on ``[rules, linear terms]``.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.ensemble.GradientBoostingRegressor : The vanilla model it is benchmarked against.

    References
    ----------
    J. H. Friedman and B. E. Popescu. Predictive learning via rule
    ensembles. The Annals of Applied Statistics, 2(3):916-954, 2008.

    Examples
    --------
    >>> from aspective.ensemble import RuleFitRegressor
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = RuleFitRegressor(n_rules=200, random_state=0).fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([195.9,  86.6])
    >>> round(reg.score(X, y), 2)
    0.59
    """

    _parameter_constraints = {
        "n_rules": [Interval(Integral, 1, None, closed="left")],
        "mean_leaves": [Interval(Real, 2, None, closed="left")],
        "learning_rate": [Interval(Real, 0, 1, closed="right")],
        "winsorize": [Interval(Real, 0, 0.5, closed="left")],
        "cv": [Interval(Integral, 2, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        n_rules=2000,
        mean_leaves=4.0,
        learning_rate=0.01,
        winsorize=0.025,
        cv=5,
        random_state=None,
    ):
        self.n_rules = n_rules
        self.mean_leaves = mean_leaves
        self.learning_rate = learning_rate
        self.winsorize = winsorize
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        rng = check_random_state(self.random_state)
        n = len(X)
        if n < 2:
            raise ValueError("RuleFitRegressor needs at least 2 samples, got n_samples=1.")
        eta = int(min(n / 2, 100 + 6 * np.sqrt(n)))
        F = np.full(n, y.mean())
        self.estimators_, count = [], 0
        while count < self.n_rules:
            leaves = 2 + int(np.floor(rng.exponential(max(self.mean_leaves - 2, 1e-12))))
            idx = rng.choice(n, min(max(eta, 2), n), replace=False)
            tree = DecisionTreeRegressor(
                max_leaf_nodes=leaves, random_state=rng.randint(np.iinfo(np.int32).max)
            )
            tree.fit(X[idx], (y - F)[idx])
            F += self.learning_rate * tree.predict(X)
            self.estimators_.append(tree)
            count += max(tree.tree_.node_count - 1, 1)
        R = self._rules(X)
        support = np.asarray(R.mean(axis=0)).ravel()
        self._keep = np.flatnonzero((support > 0) & (support < 1))
        self.n_rules_ = len(self._keep)
        self._lo = np.quantile(X, self.winsorize, axis=0)
        self._hi = np.quantile(X, 1 - self.winsorize, axis=0)
        L = np.clip(X, self._lo, self._hi)
        sd = L.std(axis=0)
        self._scale = np.where(sd > 0, 0.4 / np.where(sd > 0, sd, 1), 0.0)
        Z = self._design(R, X)
        cv = min(self.cv, n) if n >= 2 else 2
        self.lasso_ = LassoCV(cv=cv, random_state=0).fit(Z, y)
        return self

    def _rules(self, X):
        # Every node but the root of every tree is a rule: 1 where the sample passes through it.
        return sparse.hstack([t.decision_path(X)[:, 1:] for t in self.estimators_], format="csc")

    def _design(self, R, X):
        L = np.clip(X, self._lo, self._hi) * self._scale
        return np.hstack([R[:, self._keep].toarray(), L])

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return self.lasso_.predict(self._design(self._rules(X), X))
