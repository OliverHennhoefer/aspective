"""Relevance vector machine regression (Tipping, JMLR 2001; Tipping & Faul, AISTATS 2003)."""

import warnings
from numbers import Integral, Real

import numpy as np
from scipy.linalg import solve_triangular
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.validation import check_is_fitted, validate_data


def _inverse_pd(A):
    """Inverse of a symmetric positive definite matrix through its Cholesky factor."""
    L_inv = solve_triangular(np.linalg.cholesky(A), np.eye(len(A)), lower=True)
    return L_inv.T @ L_inv


def _sparse_bayes(Phi, t, max_iter, tol):
    """Tipping & Faul's fast marginal likelihood maximization for regression.

    Each iteration adds, re-estimates or deletes one basis function, chosen
    for the largest gain in log marginal likelihood, and updates the
    posterior and the sparsity and quality factors of every candidate by a
    rank-one update. The noise precision is re-estimated, with a full
    recomputation, at each of the first 10 iterations and then every 5th,
    the schedule of Tipping's SparseBayes.

    Returns the indices of the relevant columns of ``Phi``, their precisions
    ``alpha``, the posterior mean and covariance of their weights, the noise
    precision ``beta``, the number of iterations and whether it converged.
    """
    n, N = Phi.shape
    norms2 = np.einsum("ij,ij->j", Phi, Phi)
    norms2 = np.where(norms2 > 0, norms2, 1e-300)
    Phi_t = Phi.T @ t
    var_t = t.var()
    beta_max = 1e6 / max(var_t, 1e-300)
    beta = 1.0 / max(0.01 * var_t, 1e-12)

    # Start from the single basis function most aligned with the target.
    proj = Phi_t**2 / norms2
    first = int(np.argmax(proj))
    active = [first]
    excess = proj[first] - 1.0 / beta
    alpha = np.array(
        [norms2[first] / excess if excess > 0 else norms2[first] / (0.01 * proj[first] + 1e-12)]
    )
    G = (Phi.T @ Phi[:, first])[:, None]  # Phi^T Phi_m, unscaled

    def full_statistics():
        precision = beta * G[active]
        precision[np.diag_indices_from(precision)] += alpha
        Sigma = _inverse_pd(precision)
        mu = beta * Sigma @ Phi_t[active]
        GS = G @ Sigma
        S = beta * norms2 - beta**2 * np.einsum("ij,ij->i", GS, G)
        Q = beta * Phi_t - beta**2 * GS @ Phi_t[active]
        return Sigma, mu, S, Q

    Sigma, mu, S, Q = full_statistics()
    aligned = np.zeros(N, dtype=bool)
    n_iter, converged = 0, False
    for n_iter in range(1, max_iter + 1):
        # Rounding can push S of a basis function the model already explains to
        # or below zero; it is a precision, so keep it positive.
        S = np.maximum(S, 1e-10 * beta * norms2)
        s, q = S.copy(), Q.copy()
        a_full = np.full(N, np.inf)
        a_full[active] = alpha
        in_model = np.isfinite(a_full)
        denom = a_full[in_model] - S[in_model]
        s[in_model] = a_full[in_model] * S[in_model] / denom
        q[in_model] = a_full[in_model] * Q[in_model] / denom
        theta = q**2 - s

        # Change in log marginal likelihood of each possible action.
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
        # Tipping & Faul's stopping rule, as in Tipping's SparseBayes: the best
        # action only re-estimates an alpha, by a small factor, and no basis
        # function is waiting to be deleted.
        if (
            reest[i]
            and abs(np.log(new_alpha[i] / a_full[i])) < tol
            and not (delete.any() and len(active) > 1)
        ):
            converged = True
            break

        # Rank-one updates (Tipping & Faul 2003, Appendix A).
        if add[i]:
            col = Phi.T @ Phi[:, i]
            # A basis function (nearly) collinear with one in the model is never
            # added: it would only split that weight in two (duplicate/negated rows).
            if np.max(np.abs(col[active]) / np.sqrt(norms2[i] * norms2[active])) > 1 - 1e-3:
                aligned[i] = True
                continue
            a_i = s[i] ** 2 / theta[i]
            sigma_ii = 1.0 / (a_i + S[i])
            mu_i = sigma_ii * Q[i]
            comm = beta * Sigma @ G[i]
            e = beta * col - beta * G @ comm
            Sigma = np.block(
                [
                    [Sigma + sigma_ii * np.outer(comm, comm), -sigma_ii * comm[:, None]],
                    [-sigma_ii * comm[None, :], np.array([[sigma_ii]])],
                ]
            )
            mu = np.r_[mu - mu_i * comm, mu_i]
            S = S - sigma_ii * e**2
            Q = Q - mu_i * e
            active.append(i)
            alpha = np.r_[alpha, a_i]
            G = np.column_stack([G, col])
        else:
            j = active.index(i)
            Sigma_j = Sigma[:, j].copy()
            if reest[i]:
                kappa = 1.0 / (Sigma_j[j] + 1.0 / (new_alpha[i] - alpha[j]))
            else:
                kappa = 1.0 / Sigma_j[j]
            e = beta * G @ Sigma_j
            S = S + kappa * e**2
            Q = Q + kappa * mu[j] * e
            mu = mu - kappa * mu[j] * Sigma_j
            Sigma = Sigma - kappa * np.outer(Sigma_j, Sigma_j)
            if reest[i]:
                alpha[j] = new_alpha[i]
            else:
                keep = np.arange(len(active)) != j
                Sigma, mu, alpha, G = Sigma[np.ix_(keep, keep)], mu[keep], alpha[keep], G[:, keep]
                del active[j]

        if n_iter <= 10 or n_iter % 5 == 0:
            # Noise precision, capped at 1e6 / Var(t) as in Tipping's SparseBayes.
            resid = t - Phi[:, active] @ mu
            gamma = 1.0 - alpha * np.diag(Sigma)
            beta = min(max(n - gamma.sum(), 1e-12) / max(resid @ resid, 1e-300), beta_max)
            Sigma, mu, S, Q = full_statistics()

    Sigma, mu, S, Q = full_statistics()
    return np.array(active), alpha, mu, Sigma, beta, n_iter, converged


class RelevanceVectorRegressor(RegressorMixin, BaseEstimator):
    """Relevance vector machine regression (RVM).

    The RVM fits the same kind of model as support vector regression, a
    weighted sum of kernels centred on the training points plus a bias,
    but in a Bayesian way: every weight gets its own zero-mean Gaussian
    prior with a precision ``alpha_i`` (automatic relevance determination),
    and the precisions and the noise level are set by maximizing the
    marginal likelihood. Most precisions go to infinity, which prunes their
    kernels, so the model keeps only a few "relevance vectors", typically
    far fewer than an SVR's support vectors. Tipping found it about as
    accurate as SVR with a small fraction of the kernels, and with no ``C``
    or ``epsilon`` to tune by cross-validation; the noise level is
    estimated, and predictions come with a standard deviation.

    The marginal likelihood is maximized with Tipping and Faul's fast
    sequential algorithm, which starts from one kernel and adds, re-weights
    or deletes one at a time, so it never inverts an ``n x n`` matrix.

    Prefer it over ``sklearn.svm.SVR`` when you want a sparse kernel
    model without tuning ``C`` and ``epsilon``, or predictive uncertainty.
    The kernel width still matters; the default is scikit-learn's
    ``gamma="scale"``.

    Parameters
    ----------
    kernel : {"rbf", "linear"}, default="rbf"
        ``"linear"`` uses the inputs themselves as basis functions, which
        makes it sparse Bayesian linear regression (ARD).
    gamma : "scale", "auto" or float, default="scale"
        RBF kernel coefficient, as in scikit-learn's SVR.
    max_iter : int, default=1000
        Updates of the fast algorithm (one kernel added, re-weighted or
        deleted each), so also a bound on the number of relevance vectors.
    tol : float, default=1e-3
        Stops when the best update only changes one ``log alpha`` by less
        than this and no kernel is waiting to be deleted, as in Tipping's
        SparseBayes.

    Attributes
    ----------
    relevance_vectors_ : ndarray of shape (n_relevance, n_features)
        Training points whose kernels were kept (for ``kernel="rbf"``).
    relevance_ : ndarray of shape (n_relevance,)
        Indices of the kept basis functions, into the training rows (or
        features, for ``kernel="linear"``); ``-1`` is the bias.
    coef_ : ndarray of shape (n_relevance,)
        Posterior mean of their weights.
    sigma_ : ndarray of shape (n_relevance, n_relevance)
        Posterior covariance of their weights.
    alpha_ : ndarray of shape (n_relevance,)
        Their prior precisions.
    noise_std_ : float
        Estimated standard deviation of the noise, on the original scale.
    n_iter_ : int
        Number of iterations run.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.svm.SVR : The vanilla model it is benchmarked against.

    References
    ----------
    M. E. Tipping. Sparse Bayesian Learning and the Relevance Vector
    Machine. Journal of Machine Learning Research, 1:211-244, 2001.

    M. E. Tipping and A. C. Faul. Fast Marginal Likelihood Maximisation for
    Sparse Bayesian Models. AISTATS 2003.

    Examples
    --------
    >>> from aspective.svm import RelevanceVectorRegressor
    >>> from sklearn.datasets import load_diabetes
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = RelevanceVectorRegressor().fit(X, y)
    >>> reg.predict(X[:2]).round(1)
    array([225. ,  71.9])
    >>> round(reg.score(X, y), 2)
    0.57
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

    def _basis(self, X, columns):
        if self.kernel == "linear":
            B = X[:, columns[columns >= 0]]
        else:
            B = rbf_kernel(X, self._train[columns[columns >= 0]], gamma=self._gamma)
        # Column index -1 is the bias.
        out = np.empty((X.shape[0], len(columns)))
        out[:, columns >= 0] = B
        out[:, columns < 0] = 1.0
        return out

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        n, p = X.shape
        self._y_mean, self._y_scale = y.mean(), y.std()
        if self._y_scale == 0:
            self._y_scale = 1.0
        t = (y - self._y_mean) / self._y_scale
        if self.gamma == "scale":
            var = X.var()
            self._gamma = 1.0 / (p * var) if var > 0 else 1.0
        elif self.gamma == "auto":
            self._gamma = 1.0 / p
        else:
            self._gamma = float(self.gamma)
        self._train = X
        n_basis = p if self.kernel == "linear" else n
        columns = np.r_[np.arange(n_basis), -1]
        Phi = self._basis(X, columns)
        active, alpha, mu, sigma, beta, n_iter, converged = _sparse_bayes(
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
        self.noise_std_ = float(self._y_scale / np.sqrt(beta))
        self._beta = beta
        self.n_iter_ = n_iter
        kept = self.relevance_[self.relevance_ >= 0]
        self.relevance_vectors_ = X[kept] if self.kernel == "rbf" else np.empty((0, p))
        if self.kernel == "rbf":
            self._train = X[kept]
            # Columns of the stored relevance vectors, with -1 for the bias.
            self._columns = np.where(self.relevance_ < 0, -1, np.cumsum(self.relevance_ >= 0) - 1)
        else:
            self._columns = self.relevance_
        return self

    def predict(self, X, return_std=False):
        """Posterior predictive mean, and with ``return_std=True`` its standard deviation."""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        P = self._basis(X, self._columns)
        mean = P @ self.coef_ * self._y_scale + self._y_mean
        if not return_std:
            return mean
        var = 1.0 / self._beta + np.einsum("ij,jk,ik->i", P, self.sigma_, P)
        return mean, np.sqrt(var) * self._y_scale
