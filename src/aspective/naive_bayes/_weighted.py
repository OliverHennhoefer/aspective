"""Weighted and averaged naive Bayes variants: WAODE, WANBIA, ATAN and locally weighted NB."""

from numbers import Integral, Real

import numpy as np
from scipy.optimize import minimize
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from ._discrete import _DiscreteEncoderMixin
from ._tan import _conditional_mutual_information


class _DiscreteNBBase(_DiscreteEncoderMixin, ClassifierMixin, BaseEstimator):
    def _prepare(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        codes = self._encode(X, fit=True)
        self.n_categories_ = np.array([len(c) + 1 for c in self._categories])
        return X, codes, y_idx

    def _nb_log_cond(self, codes, y_idx):
        """log P(x_j = v | y) per feature as a list of (n_classes, n_values) tables."""
        n_classes = len(self.classes_)
        a = self.alpha
        class_counts = np.bincount(y_idx, minlength=n_classes).astype(float)
        self._log_prior = np.log(class_counts + a) - np.log(len(y_idx) + a * n_classes)
        tables = []
        for j, card in enumerate(self.n_categories_):
            counts = np.zeros((n_classes, card))
            np.add.at(counts, (y_idx, codes[:, j]), 1.0)
            tables.append(np.log(counts + a) - np.log(class_counts[:, None] + a * card))
        return tables

    def predict_log_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        jll = self._joint_log_likelihood(X)
        return jll - logsumexp(jll, axis=1, keepdims=True)

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return self.classes_[np.argmax(self._joint_log_likelihood(X), axis=1)]


_COMMON_CONSTRAINTS = {
    "n_bins": [Interval(Integral, 2, None, closed="left"), None],
    "alpha": [Interval(Real, 0, None, closed="neither")],
}


class WAODEClassifier(_DiscreteNBBase):
    """Weighted Averaged One-Dependence Estimators.

    AODE averages, with equal weights, the one-dependence models in which
    each feature in turn is a parent of all others. WAODE weights each model
    by the mutual information ``I(X_i; Y)`` between its super-parent and the
    class, so models built around informative features count more:

        P(y, x) ~ sum_i W_i P(y, x_i) prod_{j != i} P(x_j | y, x_i)

    There is still no search and training is a single pass over the data.

    Prefer it to AODE when features differ much in how much they say about
    the class.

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
        Mutual information of each super-parent with the class.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    aspective.naive_bayes.AODEClassifier : The vanilla model it is benchmarked against.

    References
    ----------
    L. Jiang and H. Zhang. Weightily Averaged One-Dependence Estimators. In
    Proceedings of the 9th Pacific Rim International Conference on
    Artificial Intelligence (PRICAI), LNAI 4099, 970-974, 2006.

    Examples
    --------
    >>> from aspective.naive_bayes import WAODEClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = WAODEClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.99
    """

    _parameter_constraints = dict(_COMMON_CONSTRAINTS)

    def __init__(self, n_bins=None, alpha=1.0):
        self.n_bins = n_bins
        self.alpha = alpha

    def fit(self, X, y):
        X, codes, y_idx = self._prepare(X, y)
        n, p = codes.shape
        n_classes = len(self.classes_)
        card = self.n_categories_
        self._offsets = np.concatenate([[0], np.cumsum(card)[:-1]])
        n_values = int(card.sum())
        onehot = np.zeros((n, n_values))
        onehot[np.repeat(np.arange(n), p), (codes + self._offsets).ravel()] = 1.0
        self._pair_counts = np.empty((n_classes, n_values, n_values))
        for k in range(n_classes):
            block = onehot[y_idx == k]
            self._pair_counts[k] = block.T @ block
        self._class_counts = np.bincount(y_idx, minlength=n_classes).astype(float)
        self._n = n
        # I(X_i; Y) from the diagonal counts N(y, x_i).
        joint = np.stack([np.diag(self._pair_counts[k]) for k in range(n_classes)]) / n
        w = np.empty(p)
        for i in range(p):
            block = joint[:, self._offsets[i] : self._offsets[i] + card[i]]
            p_y = block.sum(axis=1, keepdims=True)
            p_x = block.sum(axis=0, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                w[i] = np.nansum(block * np.log(block / (p_y * p_x)))
        w = np.maximum(w, 0)
        self.weights_ = w if w.sum() > 0 else np.ones(p)
        return self

    def _joint_log_likelihood(self, X):
        flat = self._encode(X, fit=False) + self._offsets
        n, p = flat.shape
        chunk = max(1, int(2e7 // max(1, len(self.classes_) * p * p)))
        return np.vstack([self._jll_chunk(flat[s : s + chunk]) for s in range(0, n, chunk)])

    def _jll_chunk(self, flat):
        n, p = flat.shape
        n_classes = len(self.classes_)
        a = self.alpha
        card = self.n_categories_.astype(float)
        counts = np.moveaxis(self._pair_counts[:, flat[:, :, None], flat[:, None, :]], 0, 1)
        parent = np.diagonal(counts, axis1=2, axis2=3)  # (n, k, p)
        log_parent = np.log(parent + a) - np.log(self._n + a * n_classes * card)
        log_child = np.log(counts + a) - np.log(parent[..., None] + a * card[None, None, None, :])
        log_child = np.where(np.eye(p, dtype=bool), 0.0, log_child)
        spode = log_parent + log_child.sum(axis=3)
        return logsumexp(spode + np.log(np.maximum(self.weights_, 1e-300)), axis=2)


class ATANClassifier(_DiscreteNBBase):
    """Averaged Tree-Augmented Naive Bayes.

    TAN builds one dependence tree over the features (the maximum spanning
    tree of conditional mutual information) and roots it at an arbitrary
    feature; the root decides the direction of every edge, so it changes the
    model. ATAN builds the TAN rooted at each feature in turn and averages
    their joint probabilities, as AODE averages its one-dependence models,
    which removes the arbitrary choice and lowers the variance of the class
    probability estimates.

    Prefer it to TAN when you need good class probability estimates.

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
    edges_ : list of tuple
        The undirected dependence tree shared by all the TANs.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    aspective.naive_bayes.TANClassifier : The vanilla model it is benchmarked against.

    References
    ----------
    L. Jiang, Z. Cai, D. Wang and H. Zhang. Improving Tree augmented Naive
    Bayes for class probability estimation. Knowledge-Based Systems,
    26:239-245, 2012.

    Examples
    --------
    >>> from aspective.naive_bayes import ATANClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = ATANClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    _parameter_constraints = dict(_COMMON_CONSTRAINTS)

    def __init__(self, n_bins=None, alpha=1.0):
        self.n_bins = n_bins
        self.alpha = alpha

    def fit(self, X, y):
        X, codes, y_idx = self._prepare(X, y)
        n, p = codes.shape
        n_classes = len(self.classes_)
        card = self.n_categories_
        a = self.alpha
        self._nb = self._nb_log_cond(codes, y_idx)
        self._parents = []
        self._pair_tables = {}
        self.edges_ = []
        if p > 1:
            cmi = _conditional_mutual_information(codes, y_idx, card, n_classes)
            weights = cmi.max() + 1.0 - cmi
            np.fill_diagonal(weights, 0.0)
            tree = minimum_spanning_tree(weights)
            tree = tree + tree.T
            rows, cols = tree.nonzero()
            self.edges_ = [(int(i), int(j)) for i, j in zip(rows, cols, strict=True) if i < j]
            for i, j in self.edges_:
                for child, par in ((i, j), (j, i)):
                    counts = np.zeros((n_classes, card[par], card[child]))
                    np.add.at(counts, (y_idx, codes[:, par], codes[:, child]), 1.0)
                    totals = counts.sum(axis=2, keepdims=True)
                    self._pair_tables[(child, par)] = np.log(counts + a) - np.log(
                        totals + a * card[child]
                    )
            for root in range(p):
                order, pred = breadth_first_order(tree, root, directed=False)
                parents = np.full(p, -1, dtype=np.intp)
                parents[order[1:]] = pred[order[1:]]
                self._parents.append(parents)
        else:
            self._parents.append(np.full(p, -1, dtype=np.intp))
        return self

    def _joint_log_likelihood(self, X):
        codes = self._encode(X, fit=False)
        n, p = codes.shape
        nb_terms = np.stack([self._nb[j][:, codes[:, j]].T for j in range(p)])  # (p, n, k)
        cache = {}
        jlls = []
        for parents in self._parents:
            jll = np.tile(self._log_prior, (n, 1))
            for j in range(p):
                par = parents[j]
                if par < 0:
                    jll += nb_terms[j]
                else:
                    if (j, par) not in cache:
                        cache[(j, par)] = self._pair_tables[(j, par)][
                            :, codes[:, par], codes[:, j]
                        ].T
                    jll += cache[(j, par)]
            jlls.append(jll)
        return logsumexp(np.stack(jlls), axis=0) - np.log(len(jlls))


class WANBIAClassifier(_DiscreteNBBase):
    """WANBIA: weighted naive Bayes with weights fitted to the conditional likelihood.

    Naive Bayes multiplies the class-conditional probabilities of all
    features, so correlated features are counted several times. WANBIA
    raises each feature's term to a weight, ``P(y | x) ~ P(y) prod_j
    P(x_j | y)^{w_j}``, and fits the weights by maximizing the conditional
    log-likelihood of the training data with L-BFGS, keeping the
    probabilities from counting. The weights correct for redundancy and
    irrelevance at the cost of one small convex-like optimization; with all
    weights 1 it is naive Bayes.

    Prefer it to naive Bayes when features are redundant or irrelevant and
    there is enough data to fit one weight per feature.

    Parameters
    ----------
    n_bins : int or None, default=None
        Number of quantile bins per feature, or None for categorical input.
    alpha : float, default=1.0
        Additive (Laplace) smoothing.
    max_iter : int, default=1000
        Iterations of L-BFGS-B.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    weights_ : ndarray of shape (n_features,)
        Exponent of each feature's likelihood, fitted by minimizing the log loss.
    n_iter_ : int
        Iterations of L-BFGS-B.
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
    N. A. Zaidi, J. Cerquides, M. J. Carman and G. I. Webb. Alleviating
    Naive Bayes Attribute Independence Assumption by Attribute Weighting.
    Journal of Machine Learning Research, 14:1947-1988, 2013.

    Examples
    --------
    >>> from aspective.naive_bayes import WANBIAClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = WANBIAClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.97
    """

    _parameter_constraints = dict(
        _COMMON_CONSTRAINTS, max_iter=[Interval(Integral, 1, None, closed="left")]
    )

    def __init__(self, n_bins=None, alpha=1.0, max_iter=1000):
        self.n_bins = n_bins
        self.alpha = alpha
        self.max_iter = max_iter

    def fit(self, X, y):
        X, codes, y_idx = self._prepare(X, y)
        n, p = codes.shape
        self._tables = self._nb_log_cond(codes, y_idx)
        L = np.stack([self._tables[j][:, codes[:, j]].T for j in range(p)], axis=2)  # (n, k, p)
        prior = self._log_prior
        rows = np.arange(n)

        def objective(w):
            scores = prior + L @ w
            log_post = scores - logsumexp(scores, axis=1, keepdims=True)
            post = np.exp(log_post)
            loss = -log_post[rows, y_idx].sum()
            grad = -(L[rows, y_idx] - np.einsum("nk,nkp->np", post, L)).sum(axis=0)
            return loss / n, grad / n

        result = minimize(
            objective,
            np.ones(p),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, None)] * p,
            options={"maxiter": self.max_iter},
        )
        self.weights_ = result.x
        self.n_iter_ = max(int(result.nit), 1)
        return self

    def _joint_log_likelihood(self, X):
        codes = self._encode(X, fit=False)
        p = codes.shape[1]
        L = np.stack([self._tables[j][:, codes[:, j]].T for j in range(p)], axis=2)
        return self._log_prior + L @ self.weights_


class LocallyWeightedNB(_DiscreteNBBase):
    """Locally weighted naive Bayes.

    Naive Bayes fits one global model, so its independence assumption must
    hold everywhere. Locally weighted naive Bayes fits a naive Bayes model
    for each query on its ``n_neighbors`` nearest training samples, weighted
    linearly by distance: ``w = 1 - d / d_max`` with ``d_max`` just beyond
    the farthest of them. Locally the assumption is closer to true, and the
    weighting keeps the model smooth in the query. Distances are Euclidean on
    features scaled to [0, 1].

    Prefer it to naive Bayes on larger data where the dependence between
    features changes across the feature space, and to k-NN when the
    neighbourhood should be large.

    Parameters
    ----------
    n_neighbors : int, default=50
        Neighbours of each local model (50 in the paper).
    n_bins : int or None, default=None
        Number of quantile bins per feature, or None for categorical input.
    alpha : float, default=1.0
        Additive (Laplace) smoothing of the local models.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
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
    E. Frank, M. Hall and B. Pfahringer. Locally Weighted Naive Bayes. In
    Proceedings of the 19th Conference on Uncertainty in Artificial
    Intelligence (UAI), 249-256, 2003.

    Examples
    --------
    >>> from aspective.naive_bayes import LocallyWeightedNB
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = LocallyWeightedNB().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.99
    """

    _parameter_constraints = dict(
        _COMMON_CONSTRAINTS, n_neighbors=[Interval(Integral, 1, None, closed="left")]
    )

    def __init__(self, n_neighbors=50, n_bins=None, alpha=1.0):
        self.n_neighbors = n_neighbors
        self.n_bins = n_bins
        self.alpha = alpha

    def fit(self, X, y):
        X, codes, y_idx = self._prepare(X, y)
        self._codes = codes
        self._y = y_idx
        self._scaler = MinMaxScaler().fit(X)
        self._nn = NearestNeighbors().fit(self._scaler.transform(X))
        return self

    def _joint_log_likelihood(self, X):
        codes = self._encode(X, fit=False)
        n, p = codes.shape
        n_classes = len(self.classes_)
        k = min(self.n_neighbors, len(self._y))
        dist, idx = self._nn.kneighbors(self._scaler.transform(X), n_neighbors=k)
        d_max = dist[:, -1:] * 1.0001 + 1e-12
        w = 1.0 - dist / d_max  # (n, k)
        a = self.alpha
        yk = self._y[idx]  # (n, k)
        onehot_y = np.eye(n_classes)[yk]  # (n, k, c)
        class_w = np.einsum("nk,nkc->nc", w, onehot_y)
        jll = np.log(class_w + a) - np.log(w.sum(axis=1, keepdims=True) + a * n_classes)
        for j in range(p):
            match = (self._codes[idx, j] == codes[:, j : j + 1]).astype(float) * w  # (n, k)
            value_w = np.einsum("nk,nkc->nc", match, onehot_y)
            jll += np.log(value_w + a) - np.log(class_w + a * self.n_categories_[j])
        return jll
