"""Regularized extreme learning machine classification (Huang, Zhou, Ding & Zhang, IEEE TSMC-B 2012)."""

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from ._elm import _ELMBase


class ELMClassifier(ClassifierMixin, _ELMBase):
    """Regularized extreme learning machine for classification.

    A single-hidden-layer network whose hidden weights and biases are drawn
    at random and never trained: only the output weights are fitted, by
    ridge regression of the one-versus-rest targets +1/-1 on the hidden
    activations, ``beta = (I / C + H'H)^-1 H'T``, and a query goes to the
    class of largest output. Huang et al. showed this handles multiclass
    problems in one solve and matches SVM accuracy. As in the paper the
    network has 1000 sigmoid nodes with weights and biases uniform in
    [-1, 1], and ``C`` is chosen from 2^-24 to 2^25; here by exact
    leave-one-out error rate from one SVD of ``H``.

    Prefer it to an RBF SVM on larger data sets or with many classes, where
    training time matters.

    Parameters
    ----------
    n_hidden : int, default=1000
    C_grid : tuple of float, default=2^-24 ... 2^25
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    C_ : float
    coef_ : ndarray of shape (n_hidden, n_outputs)
    loo_losses_ : ndarray of shape (len(C_grid),)

    References
    ----------
    G.-B. Huang, H. Zhou, X. Ding and R. Zhang. Extreme Learning Machine for
    Regression and Multiclass Classification. IEEE Transactions on Systems,
    Man, and Cybernetics, Part B, 42(2):513-529, 2012.
    """

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n, m = len(X), max(len(self.classes_), 2)
        T = -np.ones((n, m))
        T[np.arange(n), y_idx] = 1.0

        def score(loo):
            wrong = np.mean(np.argmax(loo, axis=1) != y_idx)
            return float(wrong + 1e-6 * np.mean((T - loo) ** 2))

        self._fit_targets(X, T, score)
        return self

    def decision_function(self, X):
        F = self._output(X)
        return F[:, 1] - F[:, 0] if F.shape[1] == 2 else F

    def predict(self, X):
        F = self._output(X)
        return self.classes_[np.argmax(F[:, : len(self.classes_)], axis=1)]
