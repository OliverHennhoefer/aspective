"""GUIDE regression trees (Loh, Statistica Sinica 2002)."""

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import KFold
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.validation import check_is_fitted, validate_data

from ._array_tree import _first_leaf, grow, pruning_sequence
from ._oc1 import _reachable_leaves


def _chi2_scores(pos, tot, n_pos, n):
    """Significance of chi-square tests of 2 x m tables, on a common scale.

    ``pos`` and ``tot`` have the m columns on axis 0; the tests run over
    the remaining axes, and empty columns are dropped. Statistics with
    different degrees of freedom are made comparable by the Wilson-Hilferty
    transformation to a standard normal deviate, as in GUIDE; larger is
    more significant.
    """
    n_neg = n - n_pos
    out = np.full(tot.shape[1:], -np.inf)
    if n_pos == 0 or n_neg == 0:
        return out
    neg = tot - pos
    with np.errstate(divide="ignore", invalid="ignore"):
        e_pos = tot * n_pos / n
        e_neg = tot * n_neg / n
        stat = np.where(tot > 0, (pos - e_pos) ** 2 / e_pos + (neg - e_neg) ** 2 / e_neg, 0.0).sum(
            axis=0
        )
    df = (tot > 0).sum(axis=0) - 1
    ok = df >= 1
    k = df[ok].astype(float)
    c = 2.0 / (9.0 * k)
    out[ok] = (np.cbrt(stat[ok] / k) - (1.0 - c)) / np.sqrt(c)
    return out


def _pair_scores(z, high):
    """Significance of the 2 x 4 interaction tests for all pairs of features.

    ``high[:, j]`` marks rows above feature j's median; the four cells of a
    pair are the quadrants of the two median splits.
    """
    n, p = high.shape
    H = high.astype(float)
    L = 1.0 - H
    zp = z.astype(float)[:, None]
    cells = [(H, H), (H, L), (L, H), (L, L)]
    pos = np.stack([(A * zp).T @ B for A, B in cells])  # (4, p, p) counts with z = 1
    tot = np.stack([A.T @ B for A, B in cells])
    return _chi2_scores(pos, tot, zp.sum(), n)


def _best_sse_split(x, y, min_leaf):
    """Split ``x <= t`` of least total SSE with at least ``min_leaf`` rows per side."""
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    n = len(y)
    cs, cs2 = np.cumsum(ys), np.cumsum(ys**2)
    i = np.arange(min_leaf, n - min_leaf + 1)  # rows in the left child
    if not len(i):
        return np.inf, None
    i = i[xs[i - 1] < xs[np.minimum(i, n - 1)]]
    if not len(i):
        return np.inf, None
    sl, sl2 = cs[i - 1], cs2[i - 1]
    sr, sr2 = cs[-1] - sl, cs2[-1] - sl2
    sse = sl2 - sl**2 / i + sr2 - sr**2 / (n - i)
    k = int(np.argmin(sse))
    j = i[k]
    return float(sse[k]), 0.5 * (xs[j - 1] + xs[j])


class _GuideSplitter:
    def __init__(self, X, y, min_leaf, interactions):
        self.X, self.y, self.min_leaf, self.interactions = X, y, min_leaf, interactions

    def __call__(self, rows):
        X, y = self.X[rows], self.y[rows]
        n, p = X.shape
        z = y > y.mean()
        # Curvature tests: residual sign against the quartile group of each feature.
        q = np.quantile(X, [0.25, 0.5, 0.75], axis=0)
        groups = np.greater(X, q[0]).astype(int) + np.greater(X, q[1]) + np.greater(X, q[2])
        member = np.stack([groups == g for g in range(4)])  # (4, n, p)
        tot = member.sum(axis=1).astype(float)
        pos = (member & z[None, :, None]).sum(axis=1).astype(float)
        score = _chi2_scores(pos, tot, float(z.sum()), n)
        varying = X.max(axis=0) > X.min(axis=0)
        score[~varying] = -np.inf
        if not varying.any():
            return None
        candidates = [int(np.argmax(score))]
        best_score = score[candidates[0]]
        if self.interactions and p > 1:
            high = np.greater(X, np.median(X, axis=0))
            pair = _pair_scores(z, high)
            iu = np.triu_indices(p, 1)
            vals = np.where(varying[iu[0]] & varying[iu[1]], pair[iu], -np.inf)
            if len(vals):
                k = int(np.argmax(vals))
                if vals[k] > best_score:
                    candidates = [int(iu[0][k]), int(iu[1][k])]
        best = (np.inf, None, None)
        for j in candidates:
            sse, t = _best_sse_split(X[:, j], y, self.min_leaf)
            if sse < best[0]:
                best = (sse, j, t)
        if best[1] is None:
            return None
        w = np.zeros(p)
        w[best[1]] = 1.0
        return w, best[2]


def _regression_stats(y):
    def stats(rows):
        v = y[rows]
        m = v.mean()
        return [m], float(((v - m) ** 2).sum())

    return stats


class GUIDERegressor(RegressorMixin, BaseEstimator):
    """GUIDE: regression tree with unbiased variable selection.

    CART chooses the split variable and the split point together by
    searching every split, which favours variables with many distinct
    values and is slow. GUIDE separates the two. At each node it fits the
    mean, and tests whether the signs of the residuals depend on each
    feature (a chi-square test of the residual sign against the feature's
    quartile groups) and on each pair of features (against the quadrants of
    their median splits). The feature with the most significant test is
    split, at the point that minimizes the sum of squared errors; if a pair
    wins, whichever of its two features splits better. The tree is pruned
    by cost complexity with 10-fold cross-validation and the 0.5-SE rule.

    This is GUIDE's piecewise constant model for numeric features, without
    the bootstrap calibration of the test levels described in the paper.

    Prefer it to CART when you want to read which features matter: the
    choice of split variable is not biased toward features with many
    values, and interactions are detected even when no single split shows
    them.

    Parameters
    ----------
    min_samples_split : int, default=10
        Nodes with fewer rows are not split.
    min_samples_leaf : int, default=5
    interactions : bool, default=True
        Also test pairs of features.
    cv : int, default=10
        Folds of the cross-validation that chooses the pruned subtree; 0 or
        1 keeps the full tree.
    se_rule : float, default=0.5
        Prune to the smallest subtree whose CV error is within this many
        standard errors of the minimum.
    random_state : int, RandomState instance or None, default=None
        Fold assignment of the pruning CV.

    Attributes
    ----------
    tree_ : object
    n_leaves_ : int

    References
    ----------
    W.-Y. Loh. Regression Trees with Unbiased Variable Selection and
    Interaction Detection. Statistica Sinica, 12(2):361-386, 2002.
    """

    _parameter_constraints = {
        "min_samples_split": [Interval(Integral, 2, None, closed="left")],
        "min_samples_leaf": [Interval(Integral, 1, None, closed="left")],
        "interactions": ["boolean"],
        "cv": [Interval(Integral, 0, None, closed="left")],
        "se_rule": [Interval(Real, 0, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        min_samples_split=10,
        min_samples_leaf=5,
        interactions=True,
        cv=10,
        se_rule=0.5,
        random_state=None,
    ):
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.interactions = interactions
        self.cv = cv
        self.se_rule = se_rule
        self.random_state = random_state

    def _grow(self, X, y):
        splitter = _GuideSplitter(X, y, self.min_samples_leaf, self.interactions)
        return grow(X, y, splitter, _regression_stats(y), min_samples_split=self.min_samples_split)

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, y_numeric=True)
        y = y.astype(float)
        tree = self._grow(X, y)
        n = len(y)
        seq = pruning_sequence(tree)
        if self.cv >= 2 and n >= 2 * self.cv and len(seq) > 1:
            alphas = np.array([a for a, _ in seq])
            # Geometric means of consecutive alphas, as in CART.
            betas = np.sqrt(alphas * np.append(alphas[1:], np.inf))
            betas[-1] = np.inf
            sq_err = np.zeros((len(seq), n))
            rng = check_random_state(self.random_state)
            folds = KFold(self.cv, shuffle=True, random_state=rng.randint(np.iinfo(np.int32).max))
            for train, test in folds.split(X):
                fold_tree = self._grow(X[train], y[train])
                fold_seq = pruning_sequence(fold_tree)
                fold_alphas = np.array([a for a, _ in fold_seq])
                P = fold_tree.paths(X[test])
                for k, b in enumerate(betas):
                    idx = max(int(np.searchsorted(fold_alphas, b, side="right")) - 1, 0)
                    leaves = _first_leaf(P, fold_seq[idx][1])
                    sq_err[k, test] = (y[test] - fold_tree.value[leaves, 0]) ** 2
            risk = sq_err.mean(axis=1)
            se = sq_err.std(axis=1, ddof=1) / np.sqrt(n)
            k_min = int(np.argmin(risk))
            ok = np.flatnonzero(risk <= risk[k_min] + self.se_rule * se[k_min])
            tree.is_leaf = seq[int(ok.max())][1].copy()  # the largest alpha: the smallest tree
        self.tree_ = tree
        self.n_leaves_ = int(_reachable_leaves(tree))
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return self.tree_.value[self.tree_.apply(X), 0]
