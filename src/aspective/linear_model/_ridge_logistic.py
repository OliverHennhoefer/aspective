"""Ridge logistic regression with a closed-form penalty (Schaefer, Roi & Wolfe 1984)."""

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.utils.multiclass import check_classification_targets, type_of_target
from sklearn.utils.validation import check_is_fitted, validate_data


class RidgeLogisticRegression(ClassifierMixin, BaseEstimator):
    """Logistic regression shrunk by a ridge step on the maximum-likelihood fit.

    Maximum-likelihood logistic regression has inflated, unstable
    coefficients when features are collinear. Schaefer, Roi and Wolfe carried
    Hoerl and Kennard's ridge estimator over to it: with ``W`` the diagonal
    of ``p (1 - p)`` at the maximum-likelihood fit, they shrink

        beta_R = (X'WX + k I)^-1 X'WX beta_ML,   k = p / ||beta_ML||^2,

    the logistic analogue of the Hoerl-Kennard-Baldwin penalty (the
    logistic model has unit dispersion). The intercept is not penalized; the
    features should be standardized, as the penalty depends on their scale.
    It is binary, like the paper's estimator.

    Prefer it to maximum-likelihood logistic regression with collinear
    features, when a penalty in closed form is wanted.

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
    coef_ : ndarray of shape (1, n_features)
    intercept_ : ndarray of shape (1,)
    alpha_ : float
        The penalty ``k``.

    References
    ----------
    R. L. Schaefer, L. D. Roi and R. A. Wolfe. A ridge logistic estimator.
    Communications in Statistics - Theory and Methods, 13(1):99-113, 1984.
    """

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        if type_of_target(y) != "binary":
            raise ValueError(
                "Only binary classification is supported. The type of the target "
                f"is {type_of_target(y)}. Wrap the model in OneVsRestClassifier for more classes."
            )
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n, p = X.shape
        ml = LogisticRegression(penalty=None, max_iter=10_000).fit(X, y_idx)
        b = np.concatenate([ml.intercept_, ml.coef_.ravel()])
        A = np.hstack([np.ones((n, 1)), X])
        prob = expit(A @ b)
        H = (A * (prob * (1 - prob))[:, None]).T @ A
        norm2 = float(b[1:] @ b[1:])
        k = p / norm2 if norm2 > 0 else np.inf
        if np.isfinite(k):
            P = k * np.eye(p + 1)
            P[0, 0] = 0.0
            b = np.linalg.lstsq(H + P, H @ b, rcond=None)[0]
        else:
            b = np.concatenate([b[:1], np.zeros(p)])
        self.alpha_ = float(k)
        self.intercept_ = b[:1]
        self.coef_ = b[None, 1:]
        return self

    def decision_function(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return X @ self.coef_[0] + self.intercept_[0]

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        f = self.decision_function(X)
        return self.classes_[(f > 0).astype(int)]
