"""Relevance vector machine classification (Tipping, JMLR 2001; Tipping & Faul, AISTATS 2003)."""

import warnings
from numbers import Integral, Real

import numpy as np
from scipy.special import expit, log_expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.multiclass import check_classification_targets, type_of_target
from sklearn.utils.validation import check_is_fitted, validate_data

from ._rvm import _inverse_pd


def _posterior_mode(Phim, t, alpha, mu, max_steps=50):
    """Laplace approximation of the Bernoulli posterior of the active weights.

    Newton's method on the log posterior from ``mu``, with step halving.
    Returns the mode, the covariance (negative inverse Hessian) and the
    fitted probabilities.
    """

    def log_post(w):
        eta = Phim @ w
        return np.sum(t * log_expit(eta) + (1 - t) * log_expit(-eta)) - 0.5 * np.sum(alpha * w**2)

    value = log_post(mu)
    for _ in range(max_steps):
        y = expit(Phim @ mu)
        grad = Phim.T @ (t - y) - alpha * mu
        b = y * (1 - y)
        hessian = (Phim * b[:, None]).T @ Phim
        hessian[np.diag_indices_from(hessian)] += alpha
        step = np.linalg.solve(hessian, grad)
        size = 1.0
        while True:
            new = mu + size * step
            new_value = log_post(new)
            if new_value >= value - 1e-12 or size < 1e-8:
                break
            size *= 0.5
        converged = new_value - value < 1e-9 * (1 + abs(value))
        mu, value = new, new_value
        if converged or np.max(np.abs(size * step)) < 1e-8:
            break
    y = expit(Phim @ mu)
    b = y * (1 - y)
    hessian = (Phim * b[:, None]).T @ Phim
    hessian[np.diag_indices_from(hessian)] += alpha
    return mu, _inverse_pd(hessian), y


def _sparse_bayes_bernoulli(Phi, t, max_iter, tol):
    """Tipping & Faul's fast marginal likelihood maximization for binary targets.

    Each iteration finds the Laplace approximation at the current weight
    precisions, then adds, re-estimates or deletes the one basis function
    with the largest gain, as for regression, with the Bernoulli sparsity
    and quality factors S_m = phi_m^T B phi_m - phi_m^T B Phi Sigma Phi^T B
    phi_m and Q_m = phi_m^T (t - y), where B = diag(y (1 - y)).
    """
    N = Phi.shape[1]
    norms2 = np.einsum("ij,ij->j", Phi, Phi)
    Phi2T = (Phi**2).T
    # Start from the bias (the last column) alone, with a nearly flat prior.
    active = [N - 1]
    alpha = np.array([1e-6])
    mu = np.zeros(1)
    aligned = np.zeros(N, dtype=bool)
    n_iter, converged = 0, False
    for n_iter in range(1, max_iter + 1):
        Phim = Phi[:, active]
        mu, Sigma, y = _posterior_mode(Phim, t, alpha, mu)
        b = y * (1 - y)
        BPhim = Phim * b[:, None]
        C = BPhim.T @ Phi  # (M, N): Phi_m^T B Phi
        R_C = np.linalg.cholesky(Sigma).T @ C  # Sigma = R R^T
        S_diag = Phi2T @ b
        S = S_diag - np.einsum("ij,ij->j", R_C, R_C)
        S = np.maximum(S, 1e-10 * np.maximum(S_diag, 1e-300))
        Q = Phi.T @ (t - y)

        s, q = S.copy(), Q.copy()
        a_full = np.full(N, np.inf)
        a_full[active] = alpha
        in_model = np.isfinite(a_full)
        denom = a_full[in_model] - S[in_model]
        s[in_model] = a_full[in_model] * S[in_model] / denom
        q[in_model] = a_full[in_model] * Q[in_model] / denom
        theta = q**2 - s

        gain = np.full(N, -np.inf)
        add = (~in_model) & (theta > 0) & ~aligned
        gain[add] = (Q[add] ** 2 - S[add]) / S[add] + np.log(S[add] / Q[add] ** 2)
        reest = in_model & (theta > 0)
        new_alpha = np.full(N, np.inf)
        new_alpha[reest] = s[reest] ** 2 / theta[reest]
        delta_inv = 1.0 / new_alpha[reest] - 1.0 / a_full[reest]
        gain[reest] = Q[reest] ** 2 * delta_inv / (1.0 + S[reest] * delta_inv) - np.log1p(
            S[reest] * delta_inv
        )
        delete = in_model & (theta <= 0)
        if len(active) > 1:
            gain[delete] = Q[delete] ** 2 / (S[delete] - a_full[delete]) - np.log1p(
                -S[delete] / a_full[delete]
            )
        gain = 0.5 * gain
        gain[~np.isfinite(gain)] = -np.inf

        i = int(np.argmax(gain))
        if gain[i] <= 0:
            converged = True
            break
        if (
            reest[i]
            and abs(np.log(new_alpha[i] / a_full[i])) < tol
            and not (delete.any() and len(active) > 1)
        ):
            converged = True
            break
        if add[i]:
            col = Phi.T @ Phi[:, i]
            if np.max(col[active] / np.sqrt(norms2[i] * norms2[active])) > 1 - 1e-3:
                aligned[i] = True
                continue
            active.append(i)
            alpha = np.r_[alpha, s[i] ** 2 / theta[i]]
            mu = np.r_[mu, 0.0]
        elif reest[i]:
            alpha[active.index(i)] = new_alpha[i]
        else:
            j = active.index(i)
            keep = np.arange(len(active)) != j
            alpha, mu = alpha[keep], mu[keep]
            del active[j]

    mu, Sigma, _ = _posterior_mode(Phi[:, active], t, alpha, mu)
    return np.array(active), alpha, mu, Sigma, n_iter, converged


class RelevanceVectorClassifier(ClassifierMixin, BaseEstimator):
    """Relevance vector machine classification (RVM).

    The classification RVM is the Bayesian counterpart of the SVM: a
    logistic model on kernels centred on the training points plus a bias,
    with an independent zero-mean Gaussian prior on every weight whose
    precision ``alpha_i`` is learned by maximizing the marginal likelihood
    (automatic relevance determination). Most precisions go to infinity and
    prune their kernels, so few "relevance vectors" remain, usually far
    fewer than an SVM's support vectors. Tipping found it about as accurate
    as an SVM with a cross-validated ``C`` while using a small fraction of
    the kernels, and it returns class probabilities.

    The weights' posterior is approximated by a Gaussian at its mode
    (Laplace), and the marginal likelihood is maximized with Tipping and
    Faul's fast sequential algorithm, which adds, re-estimates or deletes
    one kernel at a time.

    Prefer it over :class:`sklearn.svm.SVC` when you want a sparse kernel
    classifier without tuning ``C``, or class probabilities from the model
    itself. The kernel width still matters; the default is scikit-learn's
    ``gamma="scale"``. It is binary, like the paper's; wrap it in
    :class:`~sklearn.multiclass.OneVsRestClassifier` for more classes.

    Parameters
    ----------
    kernel : {"rbf", "linear"}, default="rbf"
        ``"linear"`` uses the inputs themselves as basis functions (sparse
        Bayesian logistic regression).
    gamma : "scale", "auto" or float, default="scale"
        RBF kernel coefficient, as in scikit-learn's SVC.
    max_iter : int, default=1000
        Updates of the fast algorithm, so also a bound on the number of
        relevance vectors.
    tol : float, default=1e-3
        Stops when the best update only changes one ``log alpha`` by less
        than this and no kernel is waiting to be deleted.

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
    relevance_vectors_ : ndarray of shape (n_relevance, n_features)
        Training points whose kernels were kept (for ``kernel="rbf"``).
    relevance_ : ndarray of shape (n_relevance,)
        Indices of the kept basis functions, into the training rows (or
        features, for ``kernel="linear"``); ``-1`` is the bias.
    coef_ : ndarray of shape (n_relevance,)
        Posterior mode of their weights.
    sigma_ : ndarray of shape (n_relevance, n_relevance)
        Laplace covariance of their weights.
    alpha_ : ndarray of shape (n_relevance,)
    n_iter_ : int

    References
    ----------
    M. E. Tipping. Sparse Bayesian Learning and the Relevance Vector
    Machine. Journal of Machine Learning Research, 1:211-244, 2001.

    M. E. Tipping and A. C. Faul. Fast Marginal Likelihood Maximisation for
    Sparse Bayesian Models. AISTATS 2003.
    """

    _parameter_constraints = {
        "kernel": [StrOptions({"rbf", "linear"})],
        "gamma": [StrOptions({"scale", "auto"}), Interval(Real, 0, None, closed="neither")],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="neither")],
    }

    def __init__(self, kernel="rbf", gamma="scale", max_iter=1000, tol=1e-3):
        self.kernel = kernel
        self.gamma = gamma
        self.max_iter = max_iter
        self.tol = tol

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def _basis(self, X, columns):
        # Column index -1 is the bias.
        out = np.empty((X.shape[0], len(columns)))
        kept = columns >= 0
        if self.kernel == "linear":
            out[:, kept] = X[:, columns[kept]]
        else:
            out[:, kept] = rbf_kernel(X, self._centres[columns[kept]], gamma=self._gamma)
        out[:, ~kept] = 1.0
        return out

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        if type_of_target(y) != "binary":
            raise ValueError(
                "Only binary classification is supported. The type of the target "
                f"is {type_of_target(y)}. Wrap the model in OneVsRestClassifier for more classes."
            )
        self.classes_, t = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError(f"Need samples of 2 classes, got {len(self.classes_)} class.")
        t = t.astype(float)
        n, p = X.shape
        if self.gamma == "scale":
            var = X.var()
            self._gamma = 1.0 / (p * var) if var > 0 else 1.0
        elif self.gamma == "auto":
            self._gamma = 1.0 / p
        else:
            self._gamma = float(self.gamma)
        self._centres = X
        n_basis = p if self.kernel == "linear" else n
        columns = np.r_[np.arange(n_basis), -1]
        Phi = self._basis(X, columns)
        active, alpha, mu, sigma, n_iter, converged = _sparse_bayes_bernoulli(
            Phi, t, self.max_iter, self.tol
        )
        if not converged:
            warnings.warn(
                f"The marginal likelihood did not converge in {self.max_iter} updates; increase max_iter.",
                ConvergenceWarning,
                stacklevel=2,
            )
        order = np.argsort(columns[active])
        self.relevance_ = columns[active][order]
        self.alpha_ = alpha[order]
        self.coef_ = mu[order]
        self.sigma_ = sigma[np.ix_(order, order)]
        self.n_iter_ = n_iter
        kept = self.relevance_[self.relevance_ >= 0]
        if self.kernel == "rbf":
            self.relevance_vectors_ = X[kept]
            self._centres = X[kept]
            self._columns = np.where(self.relevance_ < 0, -1, np.cumsum(self.relevance_ >= 0) - 1)
        else:
            self.relevance_vectors_ = np.empty((0, p))
            self._columns = self.relevance_
        return self

    def decision_function(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return self._basis(X, self._columns) @ self.coef_

    def predict_proba(self, X):
        p1 = expit(self.decision_function(X))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[(scores > 0).astype(int)]
