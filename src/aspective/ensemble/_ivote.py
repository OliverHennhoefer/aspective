"""Pasting small votes: Ivote (Breiman, Machine Learning 1999)."""

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


class IvoteClassifier(ClassifierMixin, BaseEstimator):
    """Ivote: an ensemble of unpruned trees grown on small, importance-sampled bites.

    Bagging grows every tree on a bootstrap sample as large as the data.
    Breiman's Ivote grows each tree on a small "bite" of ``bite_size``
    samples drawn by importance sampling, as arcing does: a training
    sample drawn at random enters the next bite always if the out-of-bag
    vote (the vote of the trees whose bites did not contain it)
    misclassifies it, and otherwise only with probability ``e / (1 - e)``,
    with ``e`` the current estimate of the ensemble's error. That estimate
    is the out-of-bag error ``r(k)`` smoothed over the trees,
    ``e(k) = p e(k - 1) + (1 - p) r(k)``, and pasting stops when it stops
    decreasing, keeping the trees up to its lowest value. The estimate is
    noisy while few trees vote, so here it is only tracked from
    ``min_estimators`` trees on, and "stops decreasing" means no new minimum
    in ``patience`` trees. The ensemble is an unweighted vote of unpruned
    trees.

    Prefer it to bagging on large data sets: each tree sees only a few
    hundred samples, yet the importance sampling makes the ensemble as
    accurate as boosting.

    Parameters
    ----------
    bite_size : int, default=200
        Number of samples in each bite.
    p : float, default=0.75
        Smoothing of the out-of-bag error estimate.
    min_estimators : int, default=10
        Trees grown before the error estimate is tracked.
    patience : int, default=50
        Trees grown without a new lowest error estimate before stopping.
    max_estimators : int, default=1000
        Upper limit on the number of trees.
    random_state : int, RandomState instance or None, default=None
        Seed or random number generator for reproducible results.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    estimators_ : list of DecisionTreeClassifier
        The fitted ensemble members.
    oob_error_path_ : ndarray of shape (n_estimators,)
        The smoothed out-of-bag error estimate after each tree.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.ensemble.BaggingClassifier : The vanilla model it is benchmarked against.

    References
    ----------
    L. Breiman. Pasting Small Votes for Classification in Large Databases
    and On-Line. Machine Learning, 36(1-2):85-103, 1999.

    Examples
    --------
    >>> from aspective.ensemble import IvoteClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = IvoteClassifier(random_state=0).fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    _parameter_constraints = {
        "bite_size": [Interval(Integral, 1, None, closed="left")],
        "p": [Interval(Real, 0, 1, closed="left")],
        "min_estimators": [Interval(Integral, 1, None, closed="left")],
        "patience": [Interval(Integral, 1, None, closed="left")],
        "max_estimators": [Interval(Integral, 1, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        bite_size=200,
        p=0.75,
        min_estimators=10,
        patience=50,
        max_estimators=1000,
        random_state=None,
    ):
        self.bite_size = bite_size
        self.p = p
        self.min_estimators = min_estimators
        self.patience = patience
        self.max_estimators = max_estimators
        self.random_state = random_state

    def _draw_bite(self, rng, oob_wrong, e):
        n = len(oob_wrong)
        accept_p = 1.0 if e >= 0.5 else e / (1.0 - e)
        chosen = []
        need = self.bite_size
        while need > 0:
            cand = rng.randint(n, size=2 * need + 16)
            keep = oob_wrong[cand] | (rng.random_sample(len(cand)) < accept_p)
            got = cand[keep][:need]
            chosen.append(got)
            need -= len(got)
        return np.concatenate(chosen)

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n, m = len(X), len(self.classes_)
        rng = check_random_state(self.random_state)
        votes = np.zeros((n, m))
        trees, path = [], []
        e = None
        oob_wrong = np.ones(n, dtype=bool)
        best_k, best_e = 0, np.inf
        for k in range(self.max_estimators):
            bite = (
                rng.randint(n, size=self.bite_size)
                if k == 0
                else self._draw_bite(rng, oob_wrong, e)
            )
            tree = DecisionTreeClassifier(random_state=rng.randint(np.iinfo(np.int32).max))
            tree.fit(X[bite], y_idx[bite])
            out = np.ones(n, dtype=bool)
            out[bite] = False
            if out.any():
                votes[np.flatnonzero(out), tree.predict(X[out])] += 1
            covered = votes.sum(axis=1) > 0
            oob_wrong = ~covered | (np.argmax(votes, axis=1) != y_idx)
            r = float(np.mean(oob_wrong[covered])) if covered.any() else 1.0
            e = r if e is None else self.p * e + (1.0 - self.p) * r
            trees.append(tree)
            path.append(e)
            if k + 1 >= self.min_estimators:
                if e < best_e:
                    best_k, best_e = k + 1, e
                elif k + 1 - best_k >= self.patience:
                    break
        trees = trees[: max(best_k, 1)]
        path = path[: len(trees)]
        self.estimators_ = trees
        self.oob_error_path_ = np.array(path)
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        votes = np.zeros((len(X), len(self.classes_)))
        rows = np.arange(len(X))
        for tree in self.estimators_:
            votes[rows, tree.predict(X)] += 1
        return votes / len(self.estimators_)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
