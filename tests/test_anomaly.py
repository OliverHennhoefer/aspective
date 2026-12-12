"""PyOD-contract and detection-quality checks for the anomaly detectors."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

from aspective.anomaly import (
    ExtendedIsolationForestDetector,
    LeSiNNDetector,
    PIDForestDetector,
    RSHashDetector,
)
from aspective.anomaly._base import BaseDetector

DETECTORS = [
    RSHashDetector(n_estimators=50, random_state=0),
    LeSiNNDetector(random_state=0),
    ExtendedIsolationForestDetector(n_estimators=50, random_state=0),
    PIDForestDetector(n_estimators=20, random_state=0),
]
# Detectors that score training points leave-one-out (a point is not its own neighbour),
# so decision_function on the training data differs from decision_scores_.
LEAVE_ONE_OUT = (RSHashDetector, LeSiNNDetector)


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


@pytest.mark.parametrize("detector", DETECTORS, ids=repr)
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


def test_pidforest_partition_is_optimal():
    from itertools import combinations

    from aspective.anomaly._pidforest import _best_partition

    rng = np.random.RandomState(0)
    lengths, counts = rng.uniform(0.1, 1, 7), rng.randint(1, 5, 7)
    objective, starts = _best_partition(lengths, counts, 3)

    def value(cuts):
        bounds = [0, *cuts, 7]
        return sum(
            lengths[a:b].sum() ** 2 / counts[a:b].sum()
            for a, b in zip(bounds, bounds[1:], strict=False)
        )

    brute = max(combinations(range(1, 7), 2), key=value)
    assert list(brute) == starts
    assert np.isclose(objective, value(brute))


def test_pidforest_leaf_scores_are_sparsity():
    # Every leaf scores log(volume / points), and the volumes of a tree's leaves add up to 1.
    rng = np.random.RandomState(0)
    X = rng.randn(100, 3)
    tree = PIDForestDetector(n_estimators=1, max_samples=100, random_state=0).fit(X).estimators_[0]
    leaves = tree.dims < 0
    Z = rng.uniform(size=(20000, 3))
    hits = np.bincount(_leaf_ids(tree, Z), minlength=len(tree.dims))[leaves] / len(Z)
    counts = np.exp(-tree.values[leaves]) * hits  # volume / sparsity = points, up to sampling noise
    assert abs(counts.sum() - 100) < 5


def _leaf_ids(tree, Z):
    node = np.zeros(len(Z), dtype=int)
    for _ in range(64):
        internal = tree.dims[node] >= 0
        if not internal.any():
            break
        nd = node[internal]
        side = (Z[internal, tree.dims[nd]][:, None] >= tree.bps[nd]).sum(axis=1)
        node[internal] = tree.children[nd] + side
    return node


def test_pidforest_ignores_noise_features_better_than_isolation_forest():
    # The paper's claim: added uniform noise dimensions hurt PIDForest less.
    rng = np.random.RandomState(0)
    inliers = np.c_[rng.randn(500, 2) * [1, 0.1]]
    outliers = np.c_[rng.uniform(-3, 3, 25), rng.uniform(0.6, 1.0, 25) * rng.choice([-1, 1], 25)]
    signal = np.vstack([inliers, outliers])
    X = np.c_[signal, rng.uniform(size=(len(signal), 30))]
    y = np.r_[np.zeros(500), np.ones(25)]
    pid = roc_auc_score(y, PIDForestDetector(random_state=0).fit(X).decision_scores_)
    iforest = roc_auc_score(y, -IsolationForest(random_state=0).fit(X).score_samples(X))
    assert pid > 0.9
    assert pid > iforest + 0.1


def test_pidforest_scores_grow_outside_the_training_range():
    rng = np.random.RandomState(0)
    X = rng.uniform(size=(300, 2))
    model = PIDForestDetector(random_state=0).fit(X)
    scores = model.decision_function([[1.0, 0.5], [2.0, 0.5], [5.0, 0.5], [5.0, 5.0]])
    assert np.all(np.diff(scores) > 0)
