"""Logistic regression with log-F(m, m) priors (Greenland & Mansournia, Stat Med 2015)."""

from numbers import Integral, Real

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets, type_of_target
from sklearn.utils.validation import check_is_fitted, validate_data


class LogFLogisticRegression(ClassifierMixin, BaseEstimator):
    """Binary logistic regression penalized by log-F(m, m) priors.

    Greenland and Mansournia proposed log-F(m, m) priors as a simple remedy
    for the sparse-data bias of maximum likelihood. The prior on each
    coefficient ``beta_j`` has log density::

        m / 2 * beta_j - m * log(1 + exp(beta_j))

    which is exactly the log likelihood of one pseudo-record per coefficient
    with ``m / 2`` events out of ``m`` trials and covariate vector ``e_j``.
    The fit is therefore ordinary maximum likelihood on augmented data, the
    estimate is always finite (also under separation), and the intercept is
    left unpenalized, unlike Firth's correction which also shrinks it. With
    ``m=1`` the prior puts 95% of its mass on odds ratios between about
    1/650 and 650, so it is weak; larger ``m`` shrinks more.

    Coefficients are penalized on the scale of the inputs given; put the
    inputs on a meaningful common scale first (for example standardize them).

    Parameters
    ----------
    m : float, default=1.0
        Degrees of freedom of the log-F(m, m) prior.
    max_iter : int, default=1000
        Maximum number of iterations.
    tol : float, default=1e-8
        Gradient tolerance of the L-BFGS solver.

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
        Class labels seen during fit.
    coef_ : ndarray of shape (1, n_features)
        Coefficients of the features, on their original scale.
    intercept_ : ndarray of shape (1,)
        Independent term of the linear model.
    n_iter_ : int
        Number of iterations run.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.linear_model.LogisticRegression : The vanilla model it is benchmarked against.

    References
    ----------
    S. Greenland and M. A. Mansournia. Penalization, Bias Reduction, and
    Default Priors in Logistic and Related Categorical and Survival
    Regressions. Statistics in Medicine, 34(23):3133-3143, 2015.

    Examples
    --------
    >>> from aspective.linear_model import LogFLogisticRegression
    >>> from sklearn.datasets import load_breast_cancer
    >>> X, y = load_breast_cancer(return_X_y=True)
    >>> clf = LogFLogisticRegression().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.96
    """

    _parameter_constraints = {
        "m": [Interval(Real, 0, None, closed="neither")],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="neither")],
    }

    def __init__(self, m=1.0, max_iter=1000, tol=1e-8):
        self.m = m
        self.max_iter = max_iter
        self.tol = tol

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        if type_of_target(y) != "binary":
            raise ValueError(
                "Only binary classification is supported. The type of the target "
                f"is {type_of_target(y)}. Wrap the model in OneVsRestClassifier for more classes."
            )
        self.classes_, y01 = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError(f"Need samples of 2 classes, got {len(self.classes_)} class.")
        y01 = y01.astype(float)
        n, p = X.shape
        design = np.column_stack([np.ones(n), X])
        m = float(self.m)

        def objective(beta):
            eta = design @ beta
            loglik = np.sum(y01 * eta + log_expit(-eta))
            grad = design.T @ (y01 - expit(eta))
            b = beta[1:]
            # m/2 events in m trials at covariate e_j: m/2 * b - m * log(1 + e^b).
            prior = np.sum(0.5 * m * b + m * log_expit(-b))
            prior_grad = np.r_[0.0, 0.5 * m - m * expit(b)]
            return -(loglik + prior), -(grad + prior_grad)

        result = minimize(
            objective,
            np.zeros(p + 1),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "gtol": self.tol},
        )
        self.n_iter_ = int(result.nit)
        self.coef_ = result.x[None, 1:]
        self.intercept_ = result.x[:1].copy()
        return self

    def decision_function(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return X @ self.coef_[0] + self.intercept_[0]

    def predict_proba(self, X):
        p1 = expit(self.decision_function(X))
        return np.column_stack([1 - p1, p1])

    def predict_log_proba(self, X):
        eta = self.decision_function(X)
        return np.column_stack([log_expit(-eta), log_expit(eta)])

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[(scores > 0).astype(int)]
