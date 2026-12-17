"""Gain-ratio weighted naive Bayes (Zhang & Sheng, ICDM 2004)."""

import numpy as np

from ._weighted import _COMMON_CONSTRAINTS, _DiscreteNBBase


def _entropy(counts):
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


class GainRatioWeightedNB(_DiscreteNBBase):
    """Naive Bayes with each feature weighted by its gain ratio.

    Naive Bayes lets every feature vote with the same strength, so many
    weak or redundant features can outvote one strong one. Gain-ratio
    weighted naive Bayes raises each feature's conditional probability to a
    weight ``w_j``: the feature's gain ratio (information gain about the
    class divided by the feature's own entropy) divided by the mean gain
    ratio, so weights average 1 and informative features count more. The
    weights come in closed form from the training counts, with no search.

    Prefer it to naive Bayes when features differ much in relevance.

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
    weights_ : ndarray of shape (n_features,)
        Exponent of each feature's likelihood: its gain ratio over the mean gain ratio.
    gain_ratios_ : ndarray of shape (n_features,)
        Gain ratio of each feature with the class.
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
    H. Zhang and S. Sheng. Learning Weighted Naive Bayes with Accurate
    Ranking. In ICDM, pages 567-570, 2004.

    Examples
    --------
    >>> from aspective.naive_bayes import GainRatioWeightedNB
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = GainRatioWeightedNB().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.96
    """

    _parameter_constraints = dict(_COMMON_CONSTRAINTS)

    def __init__(self, n_bins=None, alpha=1.0):
        self.n_bins = n_bins
        self.alpha = alpha

    def fit(self, X, y):
        X, codes, y_idx = self._prepare(X, y)
        self._tables = self._nb_log_cond(codes, y_idx)
        k = len(self.classes_)
        h_class = _entropy(np.bincount(y_idx, minlength=k).astype(float))
        gr = np.zeros(codes.shape[1])
        for j, card in enumerate(self.n_categories_):
            joint = np.zeros((card, k))
            np.add.at(joint, (codes[:, j], y_idx), 1.0)
            values = joint.sum(axis=1)
            h_split = _entropy(values)
            if h_split <= 0:
                continue
            h_cond = sum(
                values[v] / len(y_idx) * _entropy(joint[v]) for v in np.flatnonzero(values)
            )
            gr[j] = (h_class - h_cond) / h_split
        self.gain_ratios_ = gr
        self.weights_ = gr * len(gr) / gr.sum() if gr.sum() > 0 else np.ones_like(gr)
        return self

    def _joint_log_likelihood(self, X):
        codes = self._encode(X, fit=False)
        p = codes.shape[1]
        L = np.stack([self._tables[j][:, codes[:, j]].T for j in range(p)], axis=2)
        return self._log_prior + L @ self.weights_
