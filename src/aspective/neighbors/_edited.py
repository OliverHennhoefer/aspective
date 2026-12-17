"""Wilson's edited nearest neighbour rule (IEEE Transactions on SMC 1972)."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


class EditedNNClassifier(ClassifierMixin, BaseEstimator):
    """Nearest neighbour classification on a training set edited by Wilson's rule.

    Training points near the class boundary or with wrong labels make the
    1-NN rule ragged. Wilson's rule first classifies every training point by
    the majority vote of its ``edit_neighbors`` nearest other training
    points, deletes those it gets wrong, and then classifies new points by
    the ``n_neighbors`` nearest of the points that remain. Wilson showed the
    1-NN rule on the edited set approaches the Bayes risk faster than on the
    raw data; the paper edits with 3 neighbours and classifies with 1.

    Prefer it to 1-NN with noisy labels or overlapping classes.

    Parameters
    ----------
    edit_neighbors : int, default=3
        Neighbours that vote on whether to keep each training sample.
    n_neighbors : int, default=1
        Number of nearest neighbours.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    kept_ : ndarray of shape (n_samples,) of bool
        Training points that survived editing.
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
    D. L. Wilson. Asymptotic Properties of Nearest Neighbor Rules Using
    Edited Data. IEEE Transactions on Systems, Man, and Cybernetics,
    2(3):408-421, 1972.

    Examples
    --------
    >>> from aspective.neighbors import EditedNNClassifier
    >>> from sklearn.datasets import load_iris
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = EditedNNClassifier().fit(X, y)
    >>> clf.predict(X[:3])
    array([0, 0, 0])
    >>> round(clf.score(X, y), 2)
    0.97
    """

    _parameter_constraints = {
        "edit_neighbors": [Interval(Integral, 1, None, closed="left")],
        "n_neighbors": [Interval(Integral, 1, None, closed="left")],
    }

    def __init__(self, edit_neighbors=3, n_neighbors=1):
        self.edit_neighbors = edit_neighbors
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n, k = len(X), len(self.classes_)
        kept = np.ones(n, dtype=bool)
        m = min(self.edit_neighbors, n - 1)
        if m >= 1:
            idx = NearestNeighbors(n_neighbors=m + 1).fit(X).kneighbors(X, return_distance=False)
            # Drop each point itself (it need not come first when there are duplicates).
            rows = np.arange(n)
            others = np.array([r[r != i][:m] for i, r in zip(rows, idx, strict=True)])
            votes = np.zeros((n, k))
            np.add.at(votes, (np.repeat(rows, m), y_idx[others].ravel()), 1.0)
            # Ties go to the point's own label, so only clear misclassifications are removed.
            own = votes[rows, y_idx]
            kept = own >= votes.max(axis=1)
        if not kept.any():
            kept[:] = True
        self.kept_ = kept
        self._knn = KNeighborsClassifier(n_neighbors=min(self.n_neighbors, int(kept.sum()))).fit(
            X[kept], y_idx[kept]
        )
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        proba = np.zeros((len(X), len(self.classes_)))
        proba[:, self._knn.classes_] = self._knn.predict_proba(X)
        return proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
