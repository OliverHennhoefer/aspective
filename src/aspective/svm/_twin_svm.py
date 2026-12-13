"""Twin support vector machines (Jayadeva, Khemchandani & Chandra, IEEE TPAMI 2007)."""

import warnings
from numbers import Integral, Real

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import LinearSVC
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.multiclass import check_classification_targets, type_of_target
from sklearn.utils.validation import check_is_fitted, validate_data


def _plane(H, G, C, delta, tol, max_iter, seed):
    """Fit one TWSVM plane: near the rows of ``H``, at least 1 below the rows of ``G``.

    The plane solves
        min 1/2 u^T (H^T H + delta I) u + C sum(max(0, 1 + G u)).
    With H^T H + delta I = L L^T and v = L^T u this is a linear SVM without
    intercept, min 1/2 ||v||^2 + C sum(max(0, 1 + Z v)) with Z = G L^-T, whose
    dual is the paper's TWSVM dual. liblinear solves it by dual coordinate
    descent. A zero row with the opposite label is added only because
    liblinear needs two classes; its hinge loss is the constant 1.
    """
    M = H.T @ H
    M[np.diag_indices_from(M)] += delta
    L = cholesky(M, lower=True)
    Z = solve_triangular(L, G.T, lower=True).T
    d = Z.shape[1]
    svm = LinearSVC(
        C=C,
        loss="hinge",
        dual=True,
        fit_intercept=False,
        tol=tol,
        max_iter=max_iter,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        svm.fit(np.vstack([Z, np.zeros(d)]), np.r_[np.zeros(len(Z)), 1])
    u = solve_triangular(L.T, svm.coef_[0], lower=False)
    return u, int(np.max(svm.n_iter_))


class TwinSVC(ClassifierMixin, BaseEstimator):
    """Twin support vector machine classification (TWSVM).

    An SVM separates two classes by one hyperplane that sits in the middle
    of the widest margin, which takes one large quadratic program over all
    samples. The twin SVM instead fits two non-parallel planes, one per
    class. Plane ``k`` is as close as possible to the samples of class ``k``
    (least squares) while staying at distance at least one from the other
    class (hinge loss with weight ``C1`` for the plane of ``classes_[0]``
    and ``C2`` for that of ``classes_[1]``):

        min 1/2 ||A w + b||^2 + C_k sum(q)   s.t.  -(B w + b) + q >= 1, q >= 0,

    with ``A`` the samples of class ``k`` and ``B`` the others. Each problem
    has constraints only for the other class, so the two duals are about
    half the size of the SVM's, and each plane can follow the orientation of
    its own class. A new point goes to the class whose plane is nearest,
    ``|x w_k + b_k| / ||w_k||``. Jayadeva, Khemchandani and Chandra found it
    as accurate as the SVM on UCI benchmarks and about four times faster to
    train; it helps most when the classes are elongated or differently
    oriented, the case a single maximum-margin plane fits badly.

    With ``kernel="rbf"`` the planes become kernel-generated surfaces
    ``K(x, D) u_k + b_k = 0``, as in the paper. ``D`` is the rectangular
    kernel basis of Fung and Mangasarian that the paper uses: a random
    ``basis_fraction`` of the training samples, at most ``max_basis`` of them.
    A small ``delta * I`` is added to the matrix the dual inverts, as in the
    paper, for numerical stability. Each dual is solved by liblinear's dual
    coordinate descent, after a change of variables that turns it into a
    linear SVM without intercept.

    The twin SVM is a binary classifier, like the paper. Wrap it in
    :class:`~sklearn.multiclass.OneVsRestClassifier` or
    :class:`~sklearn.multiclass.OneVsOneClassifier` for more classes.

    Prefer it over :class:`sklearn.svm.SVC` when the two classes differ in
    shape or orientation, so that each is better described by a surface of
    its own than by one boundary between them. Tune ``C1`` and ``C2``
    separately, as the paper does: with unequal class sizes they balance the
    two planes. A large value can collapse a plane onto its intercept when
    the classes overlap. It gives no probabilities.

    Parameters
    ----------
    C1 : float, default=1.0
        Weight of the hinge loss of the plane of ``classes_[0]`` on the
        samples of ``classes_[1]`` (``c1`` in the paper).
    C2 : float, default=1.0
        The same for the plane of ``classes_[1]`` (``c2``).
    kernel : {"rbf", "linear"}, default="rbf"
    gamma : "scale", "auto" or float, default="scale"
        RBF kernel coefficient; ``"scale"`` is ``1 / (n_features * X.var())``
        and ``"auto"`` is ``1 / n_features``, as in scikit-learn's SVC.
    basis_fraction : float, default=0.8
        Share of the training samples used as kernel basis, the paper's 80%.
    max_basis : int, default=1000
        Upper bound on the kernel basis, which keeps the cost per class at
        ``O(n * max_basis**2)``.
    delta : float, default=1e-4
        Ridge term added to ``H^T H`` before it is inverted.
    tol : float, default=1e-4
        Stopping tolerance of the dual solver.
    max_iter : int, default=100000
        Iterations of the dual solver per plane.
    random_state : int, RandomState instance or None, default=None
        Draws the kernel basis.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    coef_ : ndarray of shape (2, n_basis)
        Plane coefficients, one row per class, on the inputs for
        ``kernel="linear"`` and on the kernel basis otherwise.
    intercept_ : ndarray of shape (2,)
    basis_ : ndarray of shape (n_basis, n_features)
        Kernel basis; None for the linear kernel.
    n_iter_ : ndarray of shape (2,)
        Iterations of the dual solver for each plane.

    References
    ----------
    Jayadeva, R. Khemchandani and S. Chandra. Twin Support Vector Machines
    for Pattern Classification. IEEE Transactions on Pattern Analysis and
    Machine Intelligence, 29(5):905-910, 2007.

    G. Fung and O. L. Mangasarian. Proximal support vector machine
    classifiers. KDD 2001 (the rectangular kernel).
    """

    _parameter_constraints = {
        "C1": [Interval(Real, 0, None, closed="neither")],
        "C2": [Interval(Real, 0, None, closed="neither")],
        "kernel": [StrOptions({"rbf", "linear"})],
        "gamma": [StrOptions({"scale", "auto"}), Interval(Real, 0, None, closed="neither")],
        "basis_fraction": [Interval(Real, 0, 1, closed="right")],
        "max_basis": [Interval(Integral, 1, None, closed="left")],
        "delta": [Interval(Real, 0, None, closed="neither")],
        "tol": [Interval(Real, 0, None, closed="neither")],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        C1=1.0,
        C2=1.0,
        kernel="rbf",
        gamma="scale",
        basis_fraction=0.8,
        max_basis=1000,
        delta=1e-4,
        tol=1e-4,
        max_iter=100_000,
        random_state=None,
    ):
        self.C1 = C1
        self.C2 = C2
        self.kernel = kernel
        self.gamma = gamma
        self.basis_fraction = basis_fraction
        self.max_basis = max_basis
        self.delta = delta
        self.tol = tol
        self.max_iter = max_iter
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def _features(self, X):
        if self.kernel == "linear":
            return X
        return rbf_kernel(X, self.basis_, gamma=self._gamma)

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        if type_of_target(y) != "binary":
            raise ValueError(
                "Only binary classification is supported. The type of the target "
                f"is {type_of_target(y)}. Wrap the model in OneVsRestClassifier for more classes."
            )
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError(f"Need samples of 2 classes, got {len(self.classes_)} class.")
        n, p = X.shape
        rng = check_random_state(self.random_state)

        if self.kernel == "linear":
            self.basis_ = None
        else:
            if self.gamma == "scale":
                var = X.var()
                self._gamma = 1.0 / (p * var) if var > 0 else 1.0
            elif self.gamma == "auto":
                self._gamma = 1.0 / p
            else:
                self._gamma = float(self.gamma)
            n_basis = min(self.max_basis, max(1, int(round(self.basis_fraction * n))))
            pick = (
                np.sort(rng.choice(n, size=n_basis, replace=False)) if n_basis < n else np.arange(n)
            )
            self.basis_ = X[pick]
        F = np.column_stack([self._features(X), np.ones(n)])

        # Plane k lies near class k and at least 1 from the other class on
        # its negative side. The paper puts the second plane's other class on
        # the positive side instead, which flips the sign of [w; b] only.
        coefs, intercepts, n_iter = [], [], []
        for k in range(2):
            seed = rng.randint(np.iinfo(np.int32).max)
            u, it = _plane(
                F[y_idx == k],
                F[y_idx != k],
                float(self.C1 if k == 0 else self.C2),
                self.delta,
                self.tol,
                self.max_iter,
                seed,
            )
            coefs.append(u[:-1])
            intercepts.append(u[-1])
            n_iter.append(it)
        self.coef_ = np.array(coefs)
        self.intercept_ = np.array(intercepts)
        self.n_iter_ = np.array(n_iter)
        norms = np.linalg.norm(self.coef_, axis=1)
        self._norms = np.where(norms > 0, norms, 1.0)
        return self

    def _distances(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return np.abs(self._features(X) @ self.coef_.T + self.intercept_) / self._norms

    def decision_function(self, X):
        """How much nearer ``X`` is to the plane of ``classes_[1]`` than to that of ``classes_[0]``."""
        dist = self._distances(X)
        return dist[:, 0] - dist[:, 1]

    def predict(self, X):
        dist = self._distances(X)
        return self.classes_[np.argmin(dist, axis=1)]
