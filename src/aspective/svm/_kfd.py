"""Kernel Fisher discriminant (Mika, Rätsch, Weston, Schölkopf & Müller, NNSP 1999)."""

from numbers import Integral, Real

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve, eigh
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.multiclass import check_classification_targets, type_of_target
from sklearn.utils.validation import check_is_fitted, validate_data


def _scatter(K, y01):
    """Between-class direction M1 - M0 and within-class scatter N of the kernel expansion."""
    m0_mask = y01 == 0
    m1_mask = ~m0_mask
    B = K.copy()
    m0 = B[:, m0_mask].mean(axis=1)
    m1 = B[:, m1_mask].mean(axis=1)
    B[:, m0_mask] -= m0[:, None]
    B[:, m1_mask] -= m1[:, None]
    # Centered B @ B.T avoids cancellation from Kc @ Kc.T - nc * m m^T.
    return m1 - m0, B @ B.T


def _directions(K, y01, ratios):
    """Expansion coefficients (n, len(ratios)) for mu = ratio * mean(diag(N))."""
    d, N = _scatter(K, y01)
    n = len(d)
    base_diag = N.diagonal().copy()
    scale = max(float(base_diag.mean()), 1e-300)
    if len(ratios) <= 8 and np.all(np.isfinite(ratios) & (ratios > 0)):
        A = np.empty((n, len(ratios)))
        M = np.empty_like(N)
        try:
            for ri, r in enumerate(ratios):
                np.copyto(M, N)
                M.flat[:: n + 1] = base_diag + r * scale
                cf = cho_factor(M, lower=True, overwrite_a=True, check_finite=False)
                A[:, ri] = cho_solve(cf, d, check_finite=False)
            return A
        except LinAlgError:
            pass
    vals, vecs = eigh(N, driver="evd", overwrite_a=True, check_finite=False)
    vals = np.maximum(vals, 0.0)
    proj = vecs.T @ d
    return vecs @ (proj[:, None] / (vals[:, None] + ratios[None, :] * scale))


def _threshold(g, y01):
    """1-D LDA on the projections: slope and intercept of the log-odds of class 1."""
    m0, m1 = g[y01 == 0].mean(), g[y01 == 1].mean()
    resid = np.where(y01 == 1, g - m1, g - m0)
    var = max(float(resid @ resid) / max(len(g) - 2, 1), 1e-300)
    pi1 = y01.mean()
    slope = (m1 - m0) / var
    intercept = -slope * (m0 + m1) / 2 + np.log(pi1 / (1 - pi1))
    return slope, intercept


class KernelFisherDiscriminant(ClassifierMixin, BaseEstimator):
    """Kernel Fisher discriminant analysis with an RBF kernel.

    Fisher's discriminant finds the direction that best separates two class
    means relative to the spread within the classes. Mika et al. find it in
    the feature space of a kernel: the direction is ``sum_i alpha_i
    phi(x_i)``, and maximizing Fisher's ratio gives the closed form::

        alpha = (N + mu I)^-1 (M_1 - M_0)

    with ``M_c`` the class means of the kernel columns and ``N`` the
    within-class scatter of the expansion. The ridge ``mu`` keeps the
    problem well posed and is chosen, relative to the mean diagonal of
    ``N``, from ``mus`` by stratified 3-fold cross-validated accuracy.
    New points are classified by one-dimensional LDA on their projections,
    which also gives class probabilities.

    Binary classification only.

    Prefer it to an SVM when you want a closed-form fit without a
    quadratic program, or a projection that ranks points by class.

    Parameters
    ----------
    gamma : {"scale"} or float, default="scale"
        RBF kernel width; "scale" is ``1 / (n_features * X.var())``, as in
        scikit-learn's SVC.
    mus : array-like, default=(1e-4, 1e-3, 1e-2, 1e-1, 1, 10)
        Candidate regularizations, as multiples of the mean diagonal of N.
    cv : int, default=3
        Number of cross-validation folds.

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
        Class labels seen during fit.
    mu_ : float
        Selected multiple of the mean diagonal of N.
    dual_coef_ : ndarray of shape (n_samples,)
        Coefficients of the discriminant in the kernel expansion.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.svm.SVC : The vanilla model it is benchmarked against.

    References
    ----------
    S. Mika, G. Rätsch, J. Weston, B. Schölkopf and K.-R. Müller. Fisher
    discriminant analysis with kernels. In Neural Networks for Signal
    Processing IX (NNSP), pages 41-48, 1999.

    Examples
    --------
    >>> from aspective.svm import KernelFisherDiscriminant
    >>> from sklearn.datasets import load_breast_cancer
    >>> X, y = load_breast_cancer(return_X_y=True)
    >>> clf = KernelFisherDiscriminant().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.93
    """

    _parameter_constraints = {
        "gamma": [StrOptions({"scale"}), Interval(Real, 0, None, closed="neither")],
        "mus": ["array-like"],
        "cv": [Interval(Integral, 2, None, closed="left")],
    }

    def __init__(self, gamma="scale", mus=(1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0), cv=3):
        self.gamma = gamma
        self.mus = mus
        self.cv = cv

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
        if self.gamma == "scale":
            var = X.var()
            self._gamma = 1.0 / (X.shape[1] * var) if var > 0 else 1.0
        else:
            self._gamma = float(self.gamma)
        ratios = np.asarray(self.mus, dtype=float)
        K = rbf_kernel(X, X, gamma=self._gamma)
        n_splits = min(self.cv, int(np.bincount(y01).min()))
        correct = np.zeros(len(ratios))
        if len(ratios) > 1 and n_splits >= 2:
            for train, test in StratifiedKFold(n_splits, shuffle=True, random_state=0).split(
                X, y01
            ):
                Ktr, Kte = K[np.ix_(train, train)], K[np.ix_(test, train)]
                ytr, yte_is1 = y01[train], y01[test] == 1
                A = _directions(Ktr, ytr, ratios)
                Gtr = Ktr @ A
                Gte = Kte @ A
                for r in range(len(ratios)):
                    slope, icpt = _threshold(Gtr[:, r], ytr)
                    correct[r] += np.sum((Gte[:, r] * slope + icpt > 0) == yte_is1)
        best = int(np.argmax(correct))
        self.mu_ = float(ratios[best])
        self.dual_coef_ = _directions(K, y01, np.array([self.mu_]))[:, 0]
        self._slope, self._intercept = _threshold(K @ self.dual_coef_, y01)
        self._X = X
        return self

    def decision_function(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        g = rbf_kernel(X, self._X, gamma=self._gamma) @ self.dual_coef_
        return g * self._slope + self._intercept

    def predict_proba(self, X):
        p1 = expit(self.decision_function(X))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[(scores > 0).astype(int)]
