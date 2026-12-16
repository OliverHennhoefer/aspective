"""Arc-x4 (Breiman 1998), MadaBoost (Domingo & Watanabe 2000) and AveBoost2 (Oza 2003)."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import HasMethods, Interval
from sklearn.utils.multiclass import check_classification_targets, type_of_target
from sklearn.utils.validation import check_is_fitted, validate_data


def _seeded(base, rng):
    est = clone(base)
    if "random_state" in est.get_params():
        est.set_params(random_state=rng.randint(np.iinfo(np.int32).max))
    return est


class _VotingEnsemble(ClassifierMixin, BaseEstimator):
    """Shared prediction for ensembles that vote with ``estimator_weights_``."""

    def _votes(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        votes = np.zeros((len(X), len(self.classes_)))
        rows = np.arange(len(X))
        for est, a in zip(self.estimators_, self.estimator_weights_, strict=True):
            votes[rows, est.predict(X)] += a
        return votes / max(self.estimator_weights_.sum(), 1e-300)

    def decision_function(self, X):
        """Normalized weighted votes; for two classes, the vote margin of the second."""
        votes = self._votes(X)
        return votes[:, 1] - votes[:, 0] if votes.shape[1] == 2 else votes

    def predict_proba(self, X):
        """Share of the weighted vote for each class."""
        return self._votes(X)

    def predict(self, X):
        votes = self._votes(X)
        return self.classes_[np.argmax(votes, axis=1)]


_BASE_CONSTRAINTS = {
    "estimator": [HasMethods(["fit", "predict"]), None],
    "n_estimators": [Interval(Integral, 1, None, closed="left")],
    "random_state": ["random_state"],
}


class ArcX4Classifier(_VotingEnsemble):
    """Arc-x4: adaptive resampling by the fourth power of past mistakes.

    Breiman's arc-x4 trains each member on a sample drawn with
    probabilities ``p_i ~ 1 + m_i^4``, where ``m_i`` counts how often the
    members so far misclassified sample ``i``, and combines the members by
    an unweighted vote. It has no learning rate and no member weights, and
    keeps working when a member is perfect, yet Breiman found it as
    accurate as AdaBoost; he used it to argue that adaptive resampling, not
    AdaBoost's particular weights, is what makes boosting work.

    Prefer it to AdaBoost when you want a boosting-like ensemble that does
    not stop early on a perfect or useless member.

    Parameters
    ----------
    estimator : classifier or None, default=None
        Base learner; None uses a decision tree of depth 3.
    n_estimators : int, default=100
    resample : bool, default=True
        Draw a weighted bootstrap sample for each member, as in the paper;
        False passes the probabilities as sample weights instead.
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    estimators_ : list of classifiers
    estimator_weights_ : ndarray of shape (n_estimators,)
        All ones: arc-x4 votes unweighted.

    References
    ----------
    L. Breiman. Arcing classifiers. The Annals of Statistics, 26(3):801-849, 1998.
    """

    _parameter_constraints = dict(_BASE_CONSTRAINTS, resample=["boolean"])

    def __init__(self, estimator=None, n_estimators=100, resample=True, random_state=None):
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.resample = resample
        self.random_state = random_state

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n = len(X)
        rng = check_random_state(self.random_state)
        base = DecisionTreeClassifier(max_depth=3) if self.estimator is None else self.estimator
        mistakes = np.zeros(n)
        self.estimators_ = []
        for _ in range(self.n_estimators):
            p = 1.0 + mistakes**4
            p /= p.sum()
            est = _seeded(base, rng)
            if self.resample:
                idx = rng.choice(n, size=n, replace=True, p=p)
                # Keep every class in the sample so member predictions index classes_.
                missing = np.setdiff1d(np.arange(len(self.classes_)), y_idx[idx])
                if len(missing):
                    idx = np.concatenate([idx, [np.flatnonzero(y_idx == k)[0] for k in missing]])
                est.fit(X[idx], y_idx[idx])
            else:
                est.fit(X, y_idx, sample_weight=p * n)
            mistakes += est.predict(X) != y_idx
            self.estimators_.append(est)
        self.estimator_weights_ = np.ones(len(self.estimators_))
        return self


class _BinaryBoost(_VotingEnsemble):
    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def _check_binary(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y)
        check_classification_targets(y)
        if type_of_target(y) != "binary":
            raise ValueError(
                "Only binary classification is supported. The type of the target "
                f"is {type_of_target(y)}. Wrap the model in OneVsRestClassifier for more classes."
            )
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        return X, y_idx


class MadaBoostClassifier(_BinaryBoost):
    """MadaBoost: AdaBoost with sample weights capped at their initial value.

    AdaBoost multiplies the weight of a misclassified sample by ``e^alpha``
    each round, so a few noisy or mislabelled samples can end up with
    nearly all the weight. MadaBoost (MArginal ADAptive boosting) keeps the
    same member weights but caps every sample weight at its starting value:
    ``w_i ~ min(1, exp(-y_i F(x_i)))`` with ``F`` the weighted vote so far.
    Correctly classified samples are down-weighted as in AdaBoost; wrongly
    classified ones are never up-weighted past uniform. Domingo and
    Watanabe showed it is still a boosting algorithm and made it robust to
    label noise.

    Prefer it to AdaBoost when labels are noisy. It is binary, like the
    paper's algorithm.

    Parameters
    ----------
    estimator : classifier or None, default=None
        Base learner with ``sample_weight`` support; None uses a decision
        tree of depth 3.
    n_estimators : int, default=100
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
    estimators_ : list of classifiers
    estimator_weights_ : ndarray of shape (n_members,)

    References
    ----------
    C. Domingo and O. Watanabe. MadaBoost: A Modification of AdaBoost. In
    Proceedings of the 13th Annual Conference on Computational Learning
    Theory (COLT), 180-189, 2000.
    """

    _parameter_constraints = dict(_BASE_CONSTRAINTS)

    def __init__(self, estimator=None, n_estimators=100, random_state=None):
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X, y):
        X, y_idx = self._check_binary(X, y)
        n = len(X)
        rng = check_random_state(self.random_state)
        base = DecisionTreeClassifier(max_depth=3) if self.estimator is None else self.estimator
        sign = 2.0 * y_idx - 1.0
        F = np.zeros(n)
        self.estimators_, weights = [], []
        for _ in range(self.n_estimators):
            w = np.minimum(1.0, np.exp(-sign * F))
            w /= w.sum()
            est = _seeded(base, rng)
            est.fit(X, y_idx, sample_weight=w * n)
            h = 2.0 * est.predict(X) - 1.0
            err = float(w[h != sign].sum())
            if len(self.classes_) == 1 or err <= 0:
                self.estimators_.append(est)
                weights.append(10.0)  # a perfect member decides alone, as AdaBoost stops there
                break
            if err >= 0.5:
                if not self.estimators_:
                    self.estimators_.append(est)
                    weights.append(1.0)
                break
            alpha = 0.5 * np.log((1 - err) / err)
            self.estimators_.append(est)
            weights.append(alpha)
            F += alpha * h
        self.estimator_weights_ = np.array(weights)
        return self


class AveBoost2Classifier(_BinaryBoost):
    """AveBoost2: boosting with a running average of the AdaBoost distributions.

    AdaBoost builds the next member's sample weights from the current
    member's mistakes alone, so a few hard or mislabelled samples can
    collect most of the weight. AveBoost2 computes the distribution
    ``c_t`` that AdaBoost would use next, but trains the next member on the
    running average of the initial uniform distribution and all of
    ``c_1, ..., c_t``::

        d_{t+1} = (t d_t + c_t) / (t + 1)

    which is AdaBoost with the down-weighting factor ``beta_t =
    eps_t / (1 - eps_t)`` of correctly classified samples replaced by
    ``beta_t gamma_t``, ``gamma_t = (2 (1 - eps_t) t + 1) / (2 eps_t t + 1)``.
    Members vote with weight ``log(1 / (beta_t gamma_t))``. Oza showed the
    smoother distributions give a better generalization bound and found it
    more accurate than AdaBoost under label noise. Training stops when a
    member's weighted error reaches 1/2.

    Prefer it to AdaBoost when labels are noisy. It is binary, which makes
    it the same as the paper's AdaBoost.M1-based algorithm.

    Parameters
    ----------
    estimator : classifier or None, default=None
        Base learner with ``sample_weight`` support; None uses a decision
        stump.
    n_estimators : int, default=100
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
    estimators_ : list of classifiers
    estimator_weights_ : ndarray of shape (n_members,)

    References
    ----------
    N. C. Oza. Boosting with Averaged Weight Vectors. In Multiple Classifier
    Systems (MCS), LNCS 2709, 15-24, 2003.
    """

    _parameter_constraints = dict(_BASE_CONSTRAINTS)

    def __init__(self, estimator=None, n_estimators=100, random_state=None):
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X, y):
        X, y_idx = self._check_binary(X, y)
        n = len(X)
        rng = check_random_state(self.random_state)
        base = DecisionTreeClassifier(max_depth=1) if self.estimator is None else self.estimator
        d = np.full(n, 1.0 / n)
        self.estimators_, weights = [], []
        for t in range(1, self.n_estimators + 1):
            est = _seeded(base, rng)
            est.fit(X, y_idx, sample_weight=d * n)
            wrong = est.predict(X) != y_idx
            err = float(d[wrong].sum())
            if len(self.classes_) == 1 or err <= 0:
                self.estimators_.append(est)
                weights.append(10.0)  # a perfect member decides alone, as AdaBoost stops there
                break
            if err >= 0.5:
                if not self.estimators_:
                    self.estimators_.append(est)
                    weights.append(1.0)
                break
            beta = err / (1.0 - err)
            gamma = (2.0 * (1.0 - err) * t + 1.0) / (2.0 * err * t + 1.0)
            c = np.where(wrong, d, d * beta)
            c /= c.sum()
            d = (t * d + c) / (t + 1)
            self.estimators_.append(est)
            weights.append(np.log(1.0 / (beta * gamma)))
        self.estimator_weights_ = np.array(weights)
        return self
