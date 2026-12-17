"""Exact model averaging over selective naive Bayes models (Dash & Cooper, ICML 2002)."""

from numbers import Real

import numpy as np
from scipy.special import gammaln, logsumexp
from sklearn.utils._param_validation import Interval

from ._weighted import _COMMON_CONSTRAINTS, _DiscreteNBBase


def _log_dirichlet_marginal(counts, a):
    """log P(counts) under a symmetric Dirichlet(a) prior on a categorical."""
    counts = np.asarray(counts, dtype=float)
    card = counts.shape[-1]
    return (
        gammaln(card * a)
        - gammaln(counts.sum(axis=-1) + card * a)
        + (gammaln(counts + a) - gammaln(a)).sum(axis=-1)
    )


class ModelAveragedNB(_DiscreteNBBase):
    """Naive Bayes averaged exactly over all 2^p feature subsets.

    Selective naive Bayes picks one subset of features; Dash and Cooper
    average the predictions of all ``2^p`` selective models, each weighted by
    its posterior probability given the data. In a selective model a feature
    either depends on the class (``P(x_j | y)``) or not (``P(x_j)``). With
    Dirichlet parameter priors and independent structure priors the
    posterior factorizes over features, so the average has a closed form
    that costs no more than one naive Bayes::

        P(y, x) ~ P(y) prod_j [ w_j P(x_j | y) + (1 - w_j) P(x_j) ]

    where ``w_j`` is the posterior probability that feature ``j`` is linked to
    the class, from the ratio of the two Dirichlet marginal likelihoods.

    Prefer it to naive Bayes when some features are irrelevant, and to
    selective naive Bayes when you want no search and smooth weights.

    Parameters
    ----------
    n_bins : int or None, default=None
        Number of quantile bins per feature, or None for categorical input.
    alpha : float, default=1.0
        Dirichlet parameter (additive smoothing) of every distribution.
    link_prior : float in (0, 1), default=0.5
        Prior probability that a feature is linked to the class.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    link_probabilities_ : ndarray of shape (n_features,)
        Posterior probability ``w_j`` that each feature depends on the class.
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
    D. Dash and G. F. Cooper. Exact model averaging with naive Bayesian
    classifiers. In Proceedings of the 19th International Conference on
    Machine Learning (ICML), pages 91-98, 2002.

    Examples
    --------
    >>> from aspective.naive_bayes import ModelAveragedNB
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = ModelAveragedNB().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.96
    """

    _parameter_constraints = {
        **_COMMON_CONSTRAINTS,
        "link_prior": [Interval(Real, 0, 1, closed="neither")],
    }

    def __init__(self, n_bins=None, alpha=1.0, link_prior=0.5):
        self.n_bins = n_bins
        self.alpha = alpha
        self.link_prior = link_prior

    def fit(self, X, y):
        X, codes, y_idx = self._prepare(X, y)
        self._tables = self._nb_log_cond(codes, y_idx)
        a = self.alpha
        k = len(self.classes_)
        n = len(y_idx)
        self._marginals = []
        w = np.empty(codes.shape[1])
        log_odds_prior = np.log(self.link_prior) - np.log1p(-self.link_prior)
        for j, card in enumerate(self.n_categories_):
            joint = np.zeros((k, card))
            np.add.at(joint, (y_idx, codes[:, j]), 1.0)
            overall = joint.sum(axis=0)
            linked = _log_dirichlet_marginal(joint, a).sum()
            unlinked = _log_dirichlet_marginal(overall, a)
            w[j] = 1.0 / (1.0 + np.exp(-(log_odds_prior + linked - unlinked)))
            self._marginals.append(np.log(overall + a) - np.log(n + a * card))
        self.link_probabilities_ = w
        return self

    def _joint_log_likelihood(self, X):
        codes = self._encode(X, fit=False)
        jll = np.tile(self._log_prior, (len(codes), 1))
        for j, w in enumerate(self.link_probabilities_):
            cond = self._tables[j][:, codes[:, j]].T  # (n, k)
            marg = self._marginals[j][codes[:, j]][:, None]
            with np.errstate(divide="ignore"):
                terms = np.stack(
                    [np.log(w) + cond, np.log1p(-w) + np.broadcast_to(marg, cond.shape)]
                )
            jll += logsumexp(terms, axis=0)
        return jll
