"""Naive Bayes classifiers with structure chosen by accuracy.

Selective naive Bayes (Langley & Sage, UAI 1994), SuperParent TAN (Keogh &
Pazzani, IJAIT 2002) and selective KDB (Martinez, Webb, Chen & Zaidi, JMLR
2016).
"""

from numbers import Integral, Real

import numpy as np
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from ._discrete import _DiscreteEncoderMixin
from ._kdb import _mutual_information_with_class
from ._tan import _conditional_mutual_information


def _flat_parents(codes, parents, n_categories):
    flat = np.zeros(len(codes), dtype=np.int64)
    for j in parents:
        flat = flat * int(n_categories[j]) + codes[:, j]
    return flat


class _Table:
    """Counts N(y, parents, x) of one feature, stored sparsely by observed (parents, x) cells."""

    def __init__(self, codes, y_idx, n_classes, i, parents, n_categories):
        self.i, self.parents, self.card = (
            i,
            np.asarray(parents, dtype=np.intp),
            int(n_categories[i]),
        )
        self.n_categories = n_categories
        pf = _flat_parents(codes, self.parents, n_categories)
        cell = pf * self.card + codes[:, i]
        self.cells, cell_idx = np.unique(cell, return_inverse=True)
        self.parent_keys, parent_idx = np.unique(pf, return_inverse=True)
        self.counts = np.zeros((n_classes, len(self.cells)))
        np.add.at(self.counts, (y_idx, cell_idx), 1.0)
        self.parent_counts = np.zeros((n_classes, len(self.parent_keys)))
        np.add.at(self.parent_counts, (y_idx, parent_idx), 1.0)
        self._train = (cell_idx, parent_idx)

    def log_cond(self, codes=None, alpha=1.0, loo_y=None):
        """log P(x_i | y, parents) for every class, rows of ``codes`` (or training rows, leave-one-out)."""
        if codes is None:
            cell_idx, parent_idx = self._train
            cnt = self.counts[:, cell_idx].T.copy()
            tot = self.parent_counts[:, parent_idx].T.copy()
            rows = np.arange(len(cell_idx))
            cnt[rows, loo_y] -= 1.0
            tot[rows, loo_y] -= 1.0
        else:
            pf = _flat_parents(codes, self.parents, self.n_categories)
            cell = pf * self.card + codes[:, self.i]
            cnt = _lookup(self.cells, self.counts, cell)
            tot = _lookup(self.parent_keys, self.parent_counts, pf)
        return np.log(cnt + alpha) - np.log(tot + alpha * self.card)


def _lookup(keys, table, query):
    pos = np.searchsorted(keys, query)
    pos_c = np.minimum(pos, len(keys) - 1)
    found = keys[pos_c] == query
    out = table[:, pos_c].T.copy()
    out[~found] = 0.0
    return out


class _SelectedStructureNB(_DiscreteEncoderMixin, ClassifierMixin, BaseEstimator):
    """Shared fitting state and prediction for the structure-searching classifiers."""

    def _prepare(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        codes = self._encode(X, fit=True)
        self.n_categories_ = np.array([len(c) + 1 for c in self._categories])
        return codes, y_idx

    def _prior(self, y_idx, loo=False):
        k = len(self.classes_)
        counts = np.bincount(y_idx, minlength=k).astype(float)
        n = len(y_idx)
        if not loo:
            return np.log(counts + self.alpha) - np.log(n + self.alpha * k)
        c = np.tile(counts, (n, 1))
        c[np.arange(n), y_idx] -= 1.0
        return np.log(c + self.alpha) - np.log(n - 1 + self.alpha * k)

    def _finish(self, codes, y_idx, structure):
        """Store tables for ``structure``: a dict feature -> parent list (features left out are absent)."""
        k = len(self.classes_)
        self._log_prior = self._prior(y_idx)
        self._tables = [
            _Table(codes, y_idx, k, i, ps, self.n_categories_) for i, ps in structure.items()
        ]

    def _joint_log_likelihood(self, X):
        codes = self._encode(X, fit=False)
        jll = np.tile(self._log_prior, (len(codes), 1))
        for t in self._tables:
            jll += t.log_cond(codes, self.alpha)
        return jll

    def predict_log_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        jll = self._joint_log_likelihood(X)
        return jll - logsumexp(jll, axis=1, keepdims=True)

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return self.classes_[np.argmax(self._joint_log_likelihood(X), axis=1)]


_COMMON = {
    "n_bins": [Interval(Integral, 2, None, closed="left"), None],
    "alpha": [Interval(Real, 0, None, closed="neither")],
}


class SelectiveNB(_SelectedStructureNB):
    """Selective naive Bayes: naive Bayes on greedily selected features.

    Naive Bayes counts every feature as independent evidence, so redundant
    features are counted several times and irrelevant ones add noise.
    Langley and Sage's selective Bayesian classifier starts with no features
    and adds, one at a time, the feature that most improves accuracy on the
    training set, as long as accuracy does not drop. It is naive Bayes on
    the selected features.

    Prefer it to naive Bayes when features are redundant.

    Parameters
    ----------
    n_bins : int or None, default=None
        Number of quantile bins per feature, or None for categorical input.
    alpha : float, default=1.0
        Additive (Laplace) smoothing.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    selected_ : ndarray of int
        Selected features, in the order they were added.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.naive_bayes.CategoricalNB : The vanilla model it is benchmarked against.

    References
    ----------
    P. Langley and S. Sage. Induction of Selective Bayesian Classifiers. In
    Proceedings of the 10th Conference on Uncertainty in Artificial
    Intelligence (UAI), 399-406, 1994.

    Examples
    --------
    >>> from aspective.naive_bayes import SelectiveNB
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = SelectiveNB().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.97
    """

    _parameter_constraints = dict(_COMMON)

    def __init__(self, n_bins=None, alpha=1.0):
        self.n_bins = n_bins
        self.alpha = alpha

    def fit(self, X, y):
        codes, y_idx = self._prepare(X, y)
        n, p = codes.shape
        k = len(self.classes_)
        terms = [
            _Table(codes, y_idx, k, j, [], self.n_categories_).log_cond(codes, self.alpha)
            for j in range(p)
        ]
        current = np.tile(self._prior(y_idx), (n, 1))
        acc = np.mean(np.argmax(current, axis=1) == y_idx)
        selected, remaining = [], list(range(p))
        while remaining:
            scores = [np.mean(np.argmax(current + terms[j], axis=1) == y_idx) for j in remaining]
            b = int(np.argmax(scores))
            if scores[b] < acc:
                break
            acc = scores[b]
            j = remaining.pop(b)
            selected.append(j)
            current = current + terms[j]
        self.selected_ = np.array(selected, dtype=np.intp)
        self._finish(codes, y_idx, {j: [] for j in selected})
        return self


class SuperParentTANClassifier(_SelectedStructureNB):
    """SuperParent TAN: tree-augmented naive Bayes grown greedily by accuracy.

    TAN picks its dependence tree by conditional mutual information, which
    is not the classification accuracy it is used for. Keogh and Pazzani's
    SuperParent search starts from naive Bayes and repeatedly adds one arc,
    chosen by leave-one-out accuracy: first the "super parent", the feature
    that helps most as parent of all features that have no parent yet, then
    its "favourite child", the one of those features that gains most from it
    alone. The arc is kept while leave-one-out accuracy improves. Every
    feature has at most one feature parent, as in TAN.

    Prefer it to TAN when accuracy, not likelihood, is the goal, and only
    the dependencies that help should be kept.

    Parameters
    ----------
    n_bins : int or None, default=None
        Number of quantile bins per feature, or None for categorical input.
    alpha : float, default=1.0
        Additive (Laplace) smoothing.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    parents_ : ndarray of shape (n_features,)
        Feature parent of each feature, -1 for none.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    aspective.naive_bayes.TANClassifier : The vanilla model it is benchmarked against.

    References
    ----------
    E. J. Keogh and M. J. Pazzani. Learning the structure of augmented
    Bayesian classifiers. International Journal on Artificial Intelligence
    Tools, 11(4):587-601, 2002.

    Examples
    --------
    >>> from aspective.naive_bayes import SuperParentTANClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = SuperParentTANClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.97
    """

    _parameter_constraints = dict(_COMMON)

    def __init__(self, n_bins=None, alpha=1.0):
        self.n_bins = n_bins
        self.alpha = alpha

    def fit(self, X, y):
        codes, y_idx = self._prepare(X, y)
        n, p = codes.shape
        k = len(self.classes_)
        cache = {}

        def term(i, par):
            if (i, par) not in cache:
                ps = [] if par < 0 else [par]
                cache[(i, par)] = _Table(codes, y_idx, k, i, ps, self.n_categories_).log_cond(
                    alpha=self.alpha, loo_y=y_idx
                )
            return cache[(i, par)]

        def accuracy(total):
            return np.mean(np.argmax(total, axis=1) == y_idx)

        parents = np.full(p, -1, dtype=np.intp)
        total = self._prior(y_idx, loo=True) + sum(
            (term(i, -1) for i in range(p)), np.zeros((n, k))
        )
        acc = accuracy(total)

        def ancestors(i):
            out = set()
            while parents[i] >= 0:
                i = parents[i]
                out.add(i)
            return out

        while True:
            orphans = [i for i in range(p) if parents[i] < 0]
            best_sp, best_sp_acc = -1, -1.0
            for sp in range(p):
                children = [c for c in orphans if c != sp and c not in ancestors(sp)]
                if not children:
                    continue
                t = total + sum(term(c, sp) - term(c, -1) for c in children)
                a = accuracy(t)
                if a > best_sp_acc:
                    best_sp, best_sp_acc = sp, a
            if best_sp < 0:
                break
            children = [c for c in orphans if c != best_sp and c not in ancestors(best_sp)]
            gains = [accuracy(total + term(c, best_sp) - term(c, -1)) for c in children]
            b = int(np.argmax(gains))
            if gains[b] <= acc:
                break
            child = children[b]
            total = total + term(child, best_sp) - term(child, -1)
            parents[child] = best_sp
            acc = gains[b]
        self.parents_ = parents
        self._finish(codes, y_idx, {i: ([] if parents[i] < 0 else [parents[i]]) for i in range(p)})
        return self


class SelectiveKDBClassifier(_SelectedStructureNB):
    """Selective KDB: k-dependence Bayes with k and the features chosen by leave-one-out.

    KDB lets each feature depend on up to ``k`` earlier features (in order
    of mutual information with the class), and ``k`` must be chosen. SKDB
    builds the KDB structure for the largest ``k`` once; the models with
    the first ``s`` features and the first ``k' <= k`` parents of each are
    nested in it, so the leave-one-out error of all of them is computed in
    one more pass over the data, and the best ``(s, k')`` is kept. Following
    the paper, models are compared by leave-one-out root mean squared error
    of the class probabilities.

    Prefer it to KDB when you do not want to tune ``k`` and some features
    are irrelevant.

    Parameters
    ----------
    max_k : int, default=5
        Largest number of feature parents considered.
    n_bins : int or None, default=None
        Number of quantile bins per continuous feature; None treats every feature as categorical.
    alpha : float, default=1.0
        Additive (Laplace) smoothing of the conditional probabilities.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    k_ : int
        Chosen number of parents per feature.
    selected_ : ndarray of int
        Features used, in order of mutual information with the class.
    parents_ : list of ndarray
        Parents of each selected feature, in order of mutual information.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    aspective.naive_bayes.KDBClassifier : The vanilla model it is benchmarked against.

    References
    ----------
    A. M. Martinez, G. I. Webb, S. Chen and N. A. Zaidi. Scalable Learning of
    Bayesian Network Classifiers. Journal of Machine Learning Research,
    17(44):1-35, 2016.

    Examples
    --------
    >>> from aspective.naive_bayes import SelectiveKDBClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = SelectiveKDBClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.97
    """

    _parameter_constraints = dict(_COMMON, max_k=[Interval(Integral, 0, None, closed="left")])

    def __init__(self, max_k=5, n_bins=None, alpha=1.0):
        self.max_k = max_k
        self.n_bins = n_bins
        self.alpha = alpha

    def fit(self, X, y):
        codes, y_idx = self._prepare(X, y)
        n, p = codes.shape
        k = len(self.classes_)
        mi = _mutual_information_with_class(codes, y_idx, self.n_categories_, k)
        order = np.argsort(-mi, kind="stable")
        cmi = (
            _conditional_mutual_information(codes, y_idx, self.n_categories_, k)
            if p > 1 and self.max_k > 0
            else np.zeros((p, p))
        )
        ranked = []  # parents of each feature (by position in order), best first
        for pos, i in enumerate(order):
            earlier = order[:pos]
            ranked.append(earlier[np.argsort(-cmi[i, earlier], kind="stable")[: self.max_k]])
        onehot = np.eye(k)[y_idx]
        prior = self._prior(y_idx, loo=True)
        best = (np.inf, 0, 0)
        for kk in range(self.max_k + 1):
            total = prior.copy()
            sq = self._rmse(total, onehot)
            if sq < best[0]:
                best = (sq, kk, 0)
            for s, i in enumerate(order, start=1):
                ps = ranked[s - 1][:kk]
                total = total + _Table(codes, y_idx, k, i, ps, self.n_categories_).log_cond(
                    alpha=self.alpha, loo_y=y_idx
                )
                sq = self._rmse(total, onehot)
                if sq < best[0] - 1e-12:
                    best = (sq, kk, s)
            if kk >= max(len(r) for r in ranked) if ranked else 0:
                break
        _, self.k_, s = best
        self.selected_ = order[:s]
        self.parents_ = [np.sort(ranked[pos][: self.k_]) for pos in range(s)]
        self._finish(codes, y_idx, {int(order[pos]): self.parents_[pos] for pos in range(s)})
        return self

    @staticmethod
    def _rmse(jll, onehot):
        proba = np.exp(jll - logsumexp(jll, axis=1, keepdims=True))
        return float(np.sqrt(np.mean((proba - onehot) ** 2)))
