"""RotBoost (Zhang & Zhang, Pattern Recognition Letters 2008)."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from ._rotation_forest import RotationForestClassifier


class RotBoostClassifier(ClassifierMixin, BaseEstimator):
    """RotBoost: AdaBoost run inside each rotation of a Rotation Forest.

    Rotation Forest trains each tree on the data rotated by principal
    components of random feature groups, which makes the members diverse
    yet accurate; AdaBoost reduces bias by reweighting. RotBoost combines
    them: it draws ``n_rotations`` rotations as Rotation Forest does, runs
    AdaBoost with ``n_boost`` rounds on the data in each rotation, and
    averages the class probabilities of the resulting AdaBoost ensembles.
    Zhang and Zhang found it more accurate than either Rotation Forest or
    AdaBoost on most of 36 UCI data sets.

    Prefer it to AdaBoost on continuous features when you can afford
    ``n_rotations`` times more base learners per round of boosting.

    Parameters
    ----------
    n_rotations : int, default=10
        Rotations ``S``.
    n_boost : int, default=10
        AdaBoost rounds ``T`` per rotation.
    max_depth : int or None, default=3
        Depth of the boosted trees.
    n_features_per_subset : int, default=3
        Features per rotation group, as in Rotation Forest.
    random_state : int, RandomState instance or None, default=None
        Seed or random number generator for reproducible results.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    estimators_ : list of AdaBoostClassifier
        The fitted ensemble members.
    rotations_ : list of ndarray
        Rotation matrix of each AdaBoost ensemble.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.ensemble.AdaBoostClassifier : The vanilla model it is benchmarked against.

    References
    ----------
    C.-X. Zhang and J.-S. Zhang. RotBoost: A technique for combining
    Rotation Forest and AdaBoost. Pattern Recognition Letters,
    29(10):1524-1536, 2008.

    Examples
    --------
    >>> from aspective.ensemble import RotBoostClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = RotBoostClassifier(random_state=0).fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    _parameter_constraints = {
        "n_rotations": [Interval(Integral, 1, None, closed="left")],
        "n_boost": [Interval(Integral, 1, None, closed="left")],
        "max_depth": [Interval(Integral, 1, None, closed="left"), None],
        "n_features_per_subset": [Interval(Integral, 1, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(
        self, n_rotations=10, n_boost=10, max_depth=3, n_features_per_subset=3, random_state=None
    ):
        self.n_rotations = n_rotations
        self.n_boost = n_boost
        self.max_depth = max_depth
        self.n_features_per_subset = n_features_per_subset
        self.random_state = random_state

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        rng = check_random_state(self.random_state)
        self._mean = X.mean(axis=0)
        sd = X.std(axis=0)
        self._sd = np.where(sd > 0, sd, 1.0)
        Z = (X - self._mean) / self._sd
        rotator = RotationForestClassifier(n_features_per_subset=self.n_features_per_subset)
        self.estimators_, self.rotations_ = [], []
        for _ in range(self.n_rotations):
            R = rotator._rotation(Z, y_idx, len(self.classes_), rng)
            boost = AdaBoostClassifier(
                DecisionTreeClassifier(max_depth=self.max_depth),
                n_estimators=self.n_boost,
                random_state=rng.randint(np.iinfo(np.int32).max),
            ).fit(Z @ R, y_idx)
            self.estimators_.append(boost)
            self.rotations_.append(R)
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        Z = (X - self._mean) / self._sd
        proba = np.zeros((len(X), len(self.classes_)))
        for boost, R in zip(self.estimators_, self.rotations_, strict=True):
            proba[:, boost.classes_] += boost.predict_proba(Z @ R)
        return proba / len(self.estimators_)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
