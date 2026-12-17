"""Iterated bagging (Breiman, Machine Learning 2001)."""

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import BaggingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import HasMethods, Interval
from sklearn.utils.validation import check_is_fitted, validate_data


class IteratedBaggingRegressor(RegressorMixin, BaseEstimator):
    """Iterated bagging: bagging stages fitted to out-of-bag residuals.

    Bagging removes variance but keeps the bias of its trees. Iterated
    bagging adds stages: stage 1 bags trees on ``y``; each later stage bags
    trees on the out-of-bag residuals of the stages so far, which are
    honest estimates of the remaining bias because no tree saw the sample it
    predicts. Iteration stops once the out-of-bag mean squared residual
    rises above ``stop_ratio`` times the smallest seen, and the stages
    before that are kept. The prediction is the sum of the stages. Breiman
    found it reduced the error of bagging on all of his test problems,
    most on those where bagging was most biased.

    Prefer it to bagging or random forests when trees underfit smooth
    trends.

    Parameters
    ----------
    estimator : regressor or None, default=None
        Base learner; None uses an unpruned regression tree.
    n_estimators : int, default=50
        Trees per stage.
    max_stages : int, default=10
        Maximum number of bagging stages.
    stop_ratio : float, default=1.1
        Stop when a stage's out-of-bag mean squared residual exceeds this
        times the smallest so far (1.1 in the paper).
    random_state : int, RandomState instance or None, default=None
        Seed or random number generator for reproducible results.

    Attributes
    ----------
    stages_ : list of BaggingRegressor
        The fitted stages; each one models the out-of-bag residuals of the previous ones.
    oob_mse_ : ndarray
        Out-of-bag mean squared residual after each stage fitted.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.ensemble.BaggingRegressor : The vanilla model it is benchmarked against.

    References
    ----------
    L. Breiman. Using Iterated Bagging to Debias Regressions. Machine
    Learning, 45(3):261-277, 2001.

    Examples
    --------
    >>> from aspective.ensemble import IteratedBaggingRegressor
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = IteratedBaggingRegressor(random_state=0).fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([174.6,  83.6])
    >>> round(reg.score(X, y), 2)
    0.92
    """

    _parameter_constraints = {
        "estimator": [HasMethods(["fit", "predict"]), None],
        "n_estimators": [Interval(Integral, 2, None, closed="left")],
        "max_stages": [Interval(Integral, 1, None, closed="left")],
        "stop_ratio": [Interval(Real, 1, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(
        self, estimator=None, n_estimators=50, max_stages=10, stop_ratio=1.1, random_state=None
    ):
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_stages = max_stages
        self.stop_ratio = stop_ratio
        self.random_state = random_state

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, y_numeric=True)
        y = y.astype(float)
        rng = check_random_state(self.random_state)
        base = DecisionTreeRegressor() if self.estimator is None else self.estimator
        residual = y.copy()
        stages, mses = [], []
        best = np.inf
        for _ in range(self.max_stages):
            bag = BaggingRegressor(
                clone(base),
                n_estimators=self.n_estimators,
                oob_score=len(y) > 1,
                random_state=rng.randint(np.iinfo(np.int32).max),
            )
            with np.errstate(invalid="ignore", divide="ignore"):
                bag.fit(X, residual)
            oob = getattr(bag, "oob_prediction_", None)
            if oob is None:
                oob = bag.predict(X)
            # Samples in every bootstrap sample have no out-of-bag prediction.
            oob = np.where(np.isfinite(oob), oob, bag.predict(X))
            new_residual = residual - oob
            mse = float(np.mean(new_residual**2))
            mses.append(mse)
            if stages and mse > self.stop_ratio * best:
                break
            stages.append(bag)
            best = min(best, mse)
            residual = new_residual
        self.stages_ = stages
        self.oob_mse_ = np.array(mses)
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return np.sum([stage.predict(X) for stage in self.stages_], axis=0)
