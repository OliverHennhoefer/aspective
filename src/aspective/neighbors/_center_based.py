"""Center-based nearest neighbour classifier (Gao & Wang, Pattern Recognition 2007)."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


class CenterBasedNNClassifier(ClassifierMixin, BaseEstimator):
    """Nearest neighbour rule on the lines through each sample and its class centre.

    With few training samples, 1-NN sees only isolated points of each class.
    The center-based nearest neighbour (CNN) classifier enlarges every
    class by joining each of its samples to the class centre with a line,
    the "center-based line", and assigns a query to the class of the
    nearest such line::

        d(x, L_i) = || (x - m_c) - ((x - m_c) . u_i) u_i ||,   u_i = (x_i - m_c) / ||x_i - m_c||

    The lines pass through the centre and each sample, so they describe
    how the class spreads around its centre in every observed direction.
    The rule has no parameters. A sample at its class centre counts as a
    point.

    Prefer it to 1-NN with few training samples per class.

    ``predict_proba`` is a soft-min of the class distances, which preserves
    the ranking of the classes; it is not calibrated.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    centers_ : ndarray of shape (n_classes, n_features)
        Mean of each class.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when ``X`` has
        feature names that are all strings.

    See Also
    --------
    sklearn.neighbors.KNeighborsClassifier : The vanilla model it is benchmarked against.

    References
    ----------
    Q.-B. Gao and Z.-Z. Wang. Center-based nearest neighbor classifier.
    Pattern Recognition, 40(1):346-349, 2007.

    Examples
    --------
    >>> from aspective.neighbors import CenterBasedNNClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = CenterBasedNNClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    1.0
    """

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.centers_ = np.array([X[y_idx == c].mean(axis=0) for c in range(len(self.classes_))])
        self._dirs = []
        for c in range(len(self.classes_)):
            V = X[y_idx == c] - self.centers_[c]
            norm = np.linalg.norm(V, axis=1)
            is_line = norm > 1e-12 * max(norm.max(initial=0.0), 1.0)
            U = np.where(is_line[:, None], V / np.where(is_line, norm, 1.0)[:, None], 0.0)
            # A sample at the centre has no direction: keep the point itself.
            self._dirs.append((U, is_line))
        return self

    def _class_distances(self, X):
        out = np.empty((len(X), len(self.classes_)))
        for c, (U, _) in enumerate(self._dirs):
            R = X - self.centers_[c]
            r2 = np.einsum("ij,ij->i", R, R)
            best = np.full(len(X), np.inf)
            for start in range(0, len(U), 2048):
                proj = R @ U[start : start + 2048].T
                best = np.minimum(best, (r2[:, None] - proj**2).min(axis=1))
            out[:, c] = np.sqrt(np.maximum(best, 0.0))
        return out

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        d = self._class_distances(X)
        scale = np.maximum(d.min(axis=1, keepdims=True), 1e-12)
        logits = -d / scale
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
