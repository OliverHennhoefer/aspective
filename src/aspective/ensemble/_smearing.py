"""Output smearing (Breiman, Machine Learning 2000)."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.validation import check_is_fitted, validate_data


class OutputSmearingRegressor(RegressorMixin, BaseEstimator):
    """An ensemble of maximal trees, each fitted to targets with added Gaussian noise.

    Bagging makes trees differ by resampling the inputs. Breiman's output
    smearing keeps every sample and randomizes the targets instead: each
    tree is grown to full size on ``y + z * sd``, with ``z`` independent
    standard normal draws and ``sd`` the standard deviation of the targets
    (recomputed without targets more than 2.5 standard deviations from the
    mean), and the ensemble averages the trees. Breiman found it more
    accurate than bagging, because the noise makes the trees less correlated
    while each still sees all the data.

    Prefer it to bagging for regression with smooth targets.

    Parameters
    ----------
    n_estimators : int, default=100
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    estimators_ : list of DecisionTreeRegressor
    noise_sd_ : float

    References
    ----------
    L. Breiman. Randomizing Outputs to Increase Prediction Accuracy. Machine
    Learning, 40(3):229-242, 2000.
    """

    _parameter_constraints = {
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(self, n_estimators=100, random_state=None):
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, y_numeric=True, dtype=np.float64)
        y = y.astype(float)
        sd = y.std(ddof=1) if len(y) > 1 else 0.0
        inner = np.abs(y - y.mean()) <= 2.5 * sd
        if sd > 0 and inner.sum() > 1:
            sd = y[inner].std(ddof=1)
        self.noise_sd_ = float(sd)
        rng = check_random_state(self.random_state)
        self.estimators_ = []
        for _ in range(self.n_estimators):
            tree = DecisionTreeRegressor(random_state=rng.randint(np.iinfo(np.int32).max))
            tree.fit(X, y + rng.standard_normal(len(y)) * sd)
            self.estimators_.append(tree)
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return np.mean([t.predict(X) for t in self.estimators_], axis=0)
