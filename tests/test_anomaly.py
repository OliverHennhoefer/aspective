"""PyOD-contract and detection-quality checks for the anomaly detectors."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

from aspective.anomaly import (
    CBLOFDetector,
    ExtendedIsolationForestDetector,
    FastABODDetector,
    HBOSDetector,
    KNNDistanceDetector,
    LeSiNNDetector,
    RBDADetector,
    RSHashDetector,
)
from aspective.anomaly._base import BaseDetector

DETECTORS = [
    RSHashDetector(n_estimators=50, random_state=0),
    LeSiNNDetector(random_state=0),
    ExtendedIsolationForestDetector(n_estimators=50, random_state=0),
    RBDADetector(),
    FastABODDetector(),
    KNNDistanceDetector(),
    HBOSDetector(),
    CBLOFDetector(random_state=0),
]
# Detectors that score training points leave-one-out (a point is not its own neighbour),
# so decision_function on the training data differs from decision_scores_.
LEAVE_ONE_OUT = (
    RSHashDetector,
    LeSiNNDetector,
    RBDADetector,
    FastABODDetector,
    KNNDistanceDetector,
)


@pytest.fixture
def planted():
    rng = np.random.RandomState(42)
    inliers = rng.randn(300, 4)
    outliers = rng.uniform(-6, 6, size=(20, 4))
    outliers = outliers[np.linalg.norm(outliers, axis=1) > 4.5]
    X = np.vstack([inliers, outliers])
    y = np.r_[np.zeros(len(inliers)), np.ones(len(outliers))]
    return X, y


@pytest.mark.parametrize("detector", DETECTORS, ids=repr)
def test_pyod_contract(detector, planted):
    X, _ = planted
    model = clone(detector)
    assert isinstance(model, BaseDetector)
    model.fit(X)
    for attr in ("decision_scores_", "threshold_", "labels_"):
        assert hasattr(model, attr)
    assert model.decision_scores_.shape == (len(X),)
    assert set(np.unique(model.labels_)) <= {0, 1}
    assert abs(model.labels_.mean() - model.contamination) < 0.03
    if not isinstance(model, LEAVE_ONE_OUT):
        np.testing.assert_allclose(model.decision_function(X), model.decision_scores_)
        np.testing.assert_array_equal(model.predict(X), model.labels_)
    assert set(np.unique(model.predict(X))) <= {0, 1}
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


# CBLOF weights scores by cluster size, so outliers that k-means puts in small clusters
# score low; it has its own test below.
@pytest.mark.parametrize(
    "detector", [d for d in DETECTORS if not isinstance(d, CBLOFDetector)], ids=repr
)
def test_detects_planted_outliers(detector, planted):
    X, y = planted
    model = clone(detector).fit(X)
    assert roc_auc_score(y, model.decision_scores_) > 0.95


@pytest.mark.parametrize("detector", DETECTORS, ids=repr)
def test_get_set_params_roundtrip(detector):
    params = detector.get_params()
    assert params["contamination"] == 0.1
    assert clone(detector).set_params(contamination=0.2).contamination == 0.2


@pytest.mark.parametrize("detector", DETECTORS, ids=repr)
def test_feature_count_is_checked(detector, planted):
    X, _ = planted
    model = clone(detector).fit(X)
    with pytest.raises(ValueError):
        model.decision_function(X[:, :2])


@pytest.mark.parametrize("detector", DETECTORS, ids=repr)
def test_integer_input_matches_float_input(detector):
    # uint8 arithmetic used to wrap around in the distance computations.
    X = np.random.RandomState(0).randint(0, 50, size=(200, 3)).astype(np.uint8)
    ints = clone(detector).fit(X).decision_scores_
    floats = clone(detector).fit(X.astype(float)).decision_scores_
    np.testing.assert_allclose(ints, floats)


def test_rshash_is_reproducible(planted):
    X, _ = planted
    a = RSHashDetector(random_state=3).fit(X).decision_scores_
    b = RSHashDetector(random_state=3).fit(X).decision_scores_
    np.testing.assert_array_equal(a, b)


def test_works_inside_pyod_ensembles(planted):
    pytest.importorskip("pyod")
    from pyod.models.lscp import LSCP

    X, y = planted
    members = [RSHashDetector(n_estimators=50, random_state=seed) for seed in range(3)]
    ensemble = LSCP(members, random_state=0).fit(X)
    assert roc_auc_score(y, ensemble.decision_scores_) > 0.9


@pytest.mark.parametrize("detector", DETECTORS, ids=repr)
def test_pyod_extras(detector, planted):
    pytest.importorskip("pyod")
    X, _ = planted
    model = clone(detector).fit(X)
    proba = model.predict_proba(X, method="unify")
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    labels, confidence = model.predict(X, return_confidence=True)
    assert labels.shape == confidence.shape == (len(X),)


@pytest.mark.parametrize("n_samples, max_samples", [(2, 8), (50, 1)])
def test_lesinn_training_scores_finite_with_singleton_subsamples(n_samples, max_samples):
    X = np.random.RandomState(0).randn(n_samples, 3)
    model = LeSiNNDetector(max_samples=max_samples, random_state=0).fit(X)
    assert np.all(np.isfinite(model.decision_scores_))
    assert np.isfinite(model.threshold_)


# --- Extended Isolation Forest -----------------------------------------------


def test_eif_extension_level_zero_cuts_one_axis(planted):
    X, _ = planted
    model = ExtendedIsolationForestDetector(n_estimators=5, extension_level=0, random_state=0)
    model.fit(X)
    for tree in model.estimators_:
        internal = tree.left != -1
        assert np.all(np.count_nonzero(tree.normal[internal], axis=1) == 1)


def test_eif_scores_are_rotation_symmetric_around_a_blob():
    # On a round blob, Isolation Forest scores points on a circle differently along the
    # axes and the diagonals (its star-shaped score map); oblique cuts remove that.
    rng = np.random.RandomState(0)
    X = rng.randn(2000, 2)
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    circle = 2.5 * np.column_stack([np.cos(angles), np.sin(angles)])
    eif = ExtendedIsolationForestDetector(n_estimators=300, random_state=0).fit(X)
    iso = IsolationForest(n_estimators=300, random_state=0).fit(X)
    assert np.std(eif.decision_function(circle)) < np.std(iso.score_samples(circle))


def test_rbda_scores_are_mean_ranks_in_the_neighbours_lists():
    rng = np.random.RandomState(0)
    X = rng.randn(60, 2)
    k = 4
    model = RBDADetector(n_neighbors=k).fit(X)
    D = np.linalg.norm(X[:, None] - X[None, :], axis=2)
    np.fill_diagonal(D, np.inf)
    expected = []
    for i in range(len(X)):
        neighbours = np.argsort(D[i])[:k]
        # Rank of i in p's list: 1 + points strictly closer to p than i is.
        expected.append(np.mean([1 + np.sum(D[p] < D[p, i] - 1e-12) for p in neighbours]))
    np.testing.assert_allclose(model.decision_scores_, expected)


def test_fastabod_detects_planted_outliers(planted):
    X, y = planted
    model = FastABODDetector().fit(X)
    assert roc_auc_score(y, model.decision_scores_) > 0.9
    # The score is the negated angle-based outlier factor: inliers see neighbours in all directions.
    assert model.decision_scores_[y == 0].mean() < model.decision_scores_[y == 1].mean()


def test_cblof_detects_a_small_outlying_cluster():
    rng = np.random.RandomState(0)
    centres = np.array([[0, 0], [8, 0], [0, 8]])
    inliers = np.vstack([c + rng.randn(150, 2) for c in centres])
    outliers = np.array([5.0, 5.0]) + 0.3 * rng.randn(10, 2)
    X = np.vstack([inliers, outliers])
    y = np.r_[np.zeros(len(inliers)), np.ones(len(outliers))]
    plain = CBLOFDetector(n_clusters=4, use_weights=False, random_state=0).fit(X)
    assert roc_auc_score(y, plain.decision_scores_) > 0.95
    # The paper's score multiplies the same distances by the size of the point's cluster.
    weighted = CBLOFDetector(n_clusters=4, random_state=0).fit(X)
    sizes = weighted.cluster_sizes_[weighted._kmeans.labels_]
    np.testing.assert_allclose(weighted.decision_scores_, sizes * plain.decision_scores_)
