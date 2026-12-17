"""Discriminative frequency estimate naive Bayes (Su, Zhang, Ling & Matwin, ICML 2008)."""

from numbers import Integral

import numpy as np
from scipy.special import logsumexp
from sklearn.utils._param_validation import Interval

from ._weighted import _COMMON_CONSTRAINTS, _DiscreteNBBase


class DiscriminativeFrequencyNB(_DiscreteNBBase):
    """Naive Bayes with frequencies learned by discriminative frequency estimate.

    Naive Bayes counts how often each feature value occurs with each class,
    which maximizes the likelihood of the data rather than the accuracy of
    the class posterior. Discriminative frequency estimate (DFE) keeps the
    model and its counting form but adds each training instance only by
    the amount the current model gets it wrong: starting from zero counts,
    it visits the instances in turn, computes the posterior ``P(c | x)`` of
    the true class with the counts so far, and adds ``1 - P(c | x)`` to the
    class count and to the count of each of the instance's feature values
    with that class. Instances the model already classifies confidently
    add almost nothing. The paper makes 4 passes over the training data;
    probabilities from the counts use Laplace smoothing.

    Prefer it to naive Bayes when its independence assumption is badly
    wrong, as with redundant features; it trains almost as fast.

    Parameters
    ----------
    n_bins : int or None, default=10
        Number of quantile bins per feature, or None for categorical input.
    n_passes : int, default=4
        Passes over the training data.
    alpha : float, default=1.0
        Additive (Laplace) smoothing.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    class_frequencies_ : ndarray of shape (n_classes,)
        The learned (fractional) class counts.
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
    J. Su, H. Zhang, C. X. Ling and S. Matwin. Discriminative Parameter
    Learning for Bayesian Networks. In Proceedings of the 25th
    International Conference on Machine Learning (ICML), 1016-1023, 2008.

    Examples
    --------
    >>> from aspective.naive_bayes import DiscriminativeFrequencyNB
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = DiscriminativeFrequencyNB().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.97
    """

    _parameter_constraints = dict(
        _COMMON_CONSTRAINTS, n_passes=[Interval(Integral, 1, None, closed="left")]
    )

    def __init__(self, n_bins=10, n_passes=4, alpha=1.0):
        self.n_bins = n_bins
        self.n_passes = n_passes
        self.alpha = alpha

    def fit(self, X, y):
        X, codes, y_idx = self._prepare(X, y)
        n, p = codes.shape
        k = len(self.classes_)
        a = self.alpha
        card = self.n_categories_
        offsets = np.concatenate([[0], np.cumsum(card)[:-1]])
        flat = codes + offsets  # column of each value in one (k, sum(card)) table
        counts = np.zeros((k, int(card.sum())))
        class_counts = np.zeros(k)
        feature_of = np.repeat(np.arange(p), card)
        for _ in range(self.n_passes):
            for i in range(n):
                cols = flat[i]
                log_cond = np.log(counts[:, cols] + a) - np.log(
                    class_counts[:, None] + a * card[None, :]
                )
                jll = np.log(class_counts + a) + log_cond.sum(axis=1)
                c = y_idx[i]
                loss = 1.0 - np.exp(jll[c] - logsumexp(jll))
                class_counts[c] += loss
                counts[c, cols] += loss
        total = class_counts.sum()
        self._log_prior = np.log(class_counts + a) - np.log(total + a * k)
        self._log_cond = np.log(counts + a) - np.log(class_counts[:, None] + a * card[feature_of])
        self._offsets = offsets
        self.class_frequencies_ = class_counts
        return self

    def _joint_log_likelihood(self, X):
        flat = self._encode(X, fit=False) + self._offsets
        return self._log_prior + self._log_cond[:, flat].sum(axis=2).T
