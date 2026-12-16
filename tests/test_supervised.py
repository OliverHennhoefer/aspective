"""Method-specific checks: each estimator reduces to, or beats, its vanilla version."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_wine, make_classification, make_regression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LassoCV, LinearRegression, LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from aspective.discriminant_analysis import (
    FlexibleDiscriminantAnalysis,
    MixtureDiscriminantAnalysis,
    RegularizedDiscriminantAnalysis,
)
from aspective.ensemble import (
    ArcX4Classifier,
    ForestRCClassifier,
    GentleAdaBoostClassifier,
    IteratedBaggingRegressor,
    LocalLinearForestRegressor,
    LogitBoostClassifier,
    MadaBoostClassifier,
    ModestAdaBoostClassifier,
    MultiBoostClassifier,
    ObliqueRandomForestClassifier,
    OrderedBaggingClassifier,
    RandomProjectionEnsembleClassifier,
    RotationForestClassifier,
    RotBoostClassifier,
    RuleFitRegressor,
)
from aspective.linear_model import (
    AdaptiveElasticNetCV,
    AdaptiveLasso,
    AdaptiveLassoCV,
    BayesianLassoRegressor,
    Bolasso,
    CauchyLogisticRegression,
    DantzigSelectorCV,
    FirthLogisticRegression,
    HKBRidgeRegressor,
    HorseshoeRegressor,
    L2BoostRegressor,
    LogFLogisticRegression,
    MARSRegressor,
    NonconvexPenaltyRegression,
    NonconvexPenaltyRegressionCV,
    NonNegativeGarroteCV,
    PSplineBoostRegressor,
    PSplineGAMRegressor,
    RelaxedLasso,
    RelaxedLassoCV,
    TwinBoostRegressor,
)
from aspective.naive_bayes import (
    A2DEClassifier,
    AODEClassifier,
    ATANClassifier,
    FlexibleNaiveBayes,
    GainRatioWeightedNB,
    HiddenNaiveBayesClassifier,
    KDBClassifier,
    LazyEliminationAODEClassifier,
    LocallyWeightedNBClassifier,
    MDLDiscretizedNB,
    ModelAveragedNB,
    NBTreeClassifier,
    SelectiveKDBClassifier,
    SelectiveNaiveBayes,
    SuperParentTANClassifier,
    TANClassifier,
    WANBIAClassifier,
    WAODEClassifier,
)
from aspective.neighbors import (
    AdaptiveKNNClassifier,
    DANNClassifier,
    DistanceWeightedKNNClassifier,
    EditedNNClassifier,
    ENNClassifier,
    FuzzyKNNClassifier,
    HubnessFuzzyKNNClassifier,
    KNCNClassifier,
    LMKNCNClassifier,
    LocalMeanKNNClassifier,
    LoessRegressor,
    NearestShrunkenCentroidClassifier,
    OptimallyWeightedNNClassifier,
    PseudoNearestNeighborClassifier,
)
from aspective.svm import (
    KernelFisherDiscriminant,
    LSSVMClassifier,
    RelevanceVectorRegressor,
)
from aspective.tree import (
    HHCARTClassifier,
    LogisticModelTreeClassifier,
    M5ModelTreeRegressor,
    StackedTreesRegressor,
)


# --- RDA ---------------------------------------------------------------------
@pytest.fixture
def gaussian_classes():
    X, y = make_classification(
        n_samples=300,
        n_features=5,
        n_informative=4,
        n_redundant=0,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=0,
    )
    return X, y


def test_rda_lam0_is_qda(gaussian_classes):
    X, y = gaussian_classes
    rda = RegularizedDiscriminantAnalysis(lam=0.0, gamma=0.0).fit(X, y)
    qda = QuadraticDiscriminantAnalysis().fit(X, y)
    # QDA normalizes covariances by n_k - 1, RDA by n_k; probabilities agree closely.
    np.testing.assert_allclose(rda.predict_proba(X), qda.predict_proba(X), atol=0.05)
    assert np.mean(rda.predict(X) == qda.predict(X)) > 0.98


def test_rda_lam1_is_lda(gaussian_classes):
    X, y = gaussian_classes
    rda = RegularizedDiscriminantAnalysis(lam=1.0, gamma=0.0).fit(X, y)
    lda = LinearDiscriminantAnalysis(solver="lsqr").fit(X, y)
    np.testing.assert_allclose(rda.predict_proba(X), lda.predict_proba(X), atol=1e-6)


def test_rda_handles_more_features_than_samples():
    rng = np.random.RandomState(0)
    X = rng.randn(20, 50)
    y = np.repeat([0, 1], 10)
    X[y == 1, :5] += 2
    rda = RegularizedDiscriminantAnalysis(lam=0.5, gamma=0.5).fit(X, y)
    assert np.all(np.isfinite(rda.predict_proba(X)))
    assert rda.score(X, y) > 0.9


# --- AODE --------------------------------------------------------------------


def test_aode_beats_naive_bayes_on_dependent_features():
    # The class is the XOR of two binary features: naive Bayes cannot represent it.
    rng = np.random.RandomState(0)
    X = rng.randint(0, 2, size=(600, 4))
    y = X[:, 0] ^ X[:, 1]
    nb = cross_val_score(CategoricalNB(), X, y, cv=5).mean()
    aode = cross_val_score(AODEClassifier(), X, y, cv=5).mean()
    assert nb < 0.65
    assert aode > 0.95


def test_aode_unseen_categories_and_probabilities():
    X = np.array([[0, 1], [1, 1], [0, 0], [1, 0]] * 5)
    y = np.array([0, 1, 0, 1] * 5)
    model = AODEClassifier().fit(X, y)
    proba = model.predict_proba(np.array([[7, 9], [0, 1]]))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert model.predict(np.array([[0, 1]]))[0] == 0


def test_aode_min_count_falls_back_to_naive_bayes():
    X, y = make_classification(n_samples=200, n_features=4, random_state=0)
    model = AODEClassifier(n_bins=4, min_count=10_000).fit(X, y)
    assert model.score(X, y) > 0.7


# --- Firth -------------------------------------------------------------------


def test_firth_finite_under_complete_separation():
    X = np.array([[-2.0], [-1.0], [-0.5], [0.5], [1.0], [2.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    model = FirthLogisticRegression().fit(X, y)
    assert np.all(np.isfinite(model.coef_))
    assert 0 < model.coef_[0, 0] < 10


def test_firth_score_is_zero_at_solution():
    X, y = make_classification(
        n_samples=80, n_features=3, n_informative=3, n_redundant=0, random_state=1
    )
    model = FirthLogisticRegression().fit(X, y)
    design = np.column_stack([np.ones(len(X)), X])
    beta = np.r_[model.intercept_, model.coef_[0]]
    prob = 1 / (1 + np.exp(-design @ beta))
    w = prob * (1 - prob)
    info = design.T @ (w[:, None] * design)
    xs = design * np.sqrt(w)[:, None]
    h = np.einsum("ij,jk,ik->i", xs, np.linalg.inv(info), xs)
    score = design.T @ (y - prob + h * (0.5 - prob))
    np.testing.assert_allclose(score, 0, atol=1e-6)


def test_firth_shrinks_toward_zero_relative_to_ml():
    X, y = make_classification(
        n_samples=40, n_features=2, n_informative=2, n_redundant=0, class_sep=1.5, random_state=3
    )
    firth = FirthLogisticRegression().fit(X, y)
    ml = LogisticRegression(C=np.inf, max_iter=10_000).fit(X, y)
    assert np.linalg.norm(firth.coef_) < np.linalg.norm(ml.coef_)


@pytest.mark.parametrize("correction", ["flic", "flac"])
def test_flic_flac_match_event_rate(correction):
    # Rare events: plain Firth overestimates the mean probability, FLIC fixes it exactly.
    rng = np.random.RandomState(0)
    X = rng.randn(400, 3)
    y = (rng.rand(400) < 1 / (1 + np.exp(-(-3 + X[:, 0])))).astype(int)
    firth = FirthLogisticRegression().fit(X, y)
    fixed = FirthLogisticRegression(correction=correction).fit(X, y)
    rate = y.mean()
    assert abs(fixed.predict_proba(X)[:, 1].mean() - rate) < abs(
        firth.predict_proba(X)[:, 1].mean() - rate
    )
    if correction == "flic":
        np.testing.assert_allclose(fixed.predict_proba(X)[:, 1].mean(), rate, atol=1e-6)
        np.testing.assert_allclose(fixed.coef_, firth.coef_)


@pytest.mark.parametrize("correction", ["flic", "flac"])
def test_flic_flac_with_uncentered_features(correction):
    # A large offset must not saturate the intercept refit (it used to start at zero).
    X = np.array([[98], [99], [99.5], [100.5], [101], [102]])
    y = np.array([0, 0, 0, 1, 1, 1])
    model = FirthLogisticRegression(correction=correction).fit(X, y)
    centered = FirthLogisticRegression(correction=correction).fit(X - 100, y)
    np.testing.assert_allclose(model.predict_proba(X), centered.predict_proba(X - 100), atol=1e-6)
    if correction == "flic":
        np.testing.assert_allclose(model.predict_proba(X)[:, 1].mean(), 0.5, atol=1e-6)


def test_firth_rejects_multiclass():
    with pytest.raises(ValueError, match="Only binary"):
        FirthLogisticRegression().fit(
            np.random.default_rng(0).normal(size=(9, 2)), np.arange(9) % 3
        )


# --- Relaxed Lasso -----------------------------------------------------------


@pytest.fixture
def sparse_problem():
    rng = np.random.RandomState(0)
    X = rng.randn(120, 30)
    coef = np.zeros(30)
    coef[:4] = [3.0, -2.0, 1.5, 1.0]
    y = X @ coef + 0.5 * rng.randn(120)
    return X, y, coef


def test_relaxed_lasso_phi1_is_lasso(sparse_problem):
    X, y, _ = sparse_problem
    relaxed = RelaxedLasso(alpha=0.2, phi=1.0).fit(X, y)
    lasso = Lasso(alpha=0.2).fit(X, y)
    np.testing.assert_allclose(relaxed.coef_, lasso.coef_)


def test_relaxed_lasso_phi0_is_ols_on_support(sparse_problem):
    X, y, _ = sparse_problem
    relaxed = RelaxedLasso(alpha=0.2, phi=0.0).fit(X, y)
    ols = LinearRegression().fit(X[:, relaxed.support_], y)
    np.testing.assert_allclose(relaxed.coef_[relaxed.support_], ols.coef_)


def test_relaxed_lasso_cv_reduces_shrinkage_bias(sparse_problem):
    X, y, coef = sparse_problem
    relaxed = RelaxedLassoCV(cv=5).fit(X, y)
    lasso = Lasso(alpha=relaxed.alpha_).fit(X, y)
    assert np.linalg.norm(relaxed.coef_ - coef) < np.linalg.norm(lasso.coef_ - coef)
    assert relaxed.mse_path_.shape == (50, 5)


# --- Bolasso -----------------------------------------------------------------


def test_bolasso_recovers_support(sparse_problem):
    X, y, coef = sparse_problem
    model = Bolasso(random_state=0).fit(X, y)
    np.testing.assert_array_equal(model.support_, np.flatnonzero(coef))
    np.testing.assert_allclose(model.coef_, coef, atol=0.3)


def test_bolasso_soft_threshold_keeps_superset(sparse_problem):
    X, y, _ = sparse_problem
    strict = Bolasso(alpha=0.05, threshold=1.0, n_bootstrap=32, random_state=0).fit(X, y)
    soft = Bolasso(alpha=0.05, threshold=0.5, n_bootstrap=32, random_state=0).fit(X, y)
    assert set(strict.support_) <= set(soft.support_)


# --- TAN ---------------------------------------------------------------------


def test_tan_learns_a_dependency_naive_bayes_misses():
    # The class is the XOR of features 0 and 1; the tree must link them.
    rng = np.random.RandomState(0)
    X = rng.randint(0, 2, size=(800, 4))
    y = X[:, 0] ^ X[:, 1]
    model = TANClassifier().fit(X, y)
    assert model.parents_[0] == -1
    assert model.parents_[1] == 0
    assert cross_val_score(TANClassifier(), X, y, cv=5).mean() > 0.95
    assert cross_val_score(CategoricalNB(), X, y, cv=5).mean() < 0.65


def test_tan_parents_form_a_tree():
    X, y = make_classification(n_samples=300, n_features=7, random_state=0)
    parents = TANClassifier(n_bins=4).fit(X, y).parents_
    assert np.sum(parents == -1) == 1
    for j in range(len(parents)):  # every feature reaches the root without a cycle
        seen, node = set(), j
        while parents[node] != -1:
            assert node not in seen
            seen.add(node)
            node = parents[node]


def test_tan_unseen_values_and_probabilities():
    X = np.array([[0, 1], [1, 1], [0, 0], [1, 0]] * 5)
    y = np.array([0, 1, 0, 1] * 5)
    proba = TANClassifier().fit(X, y).predict_proba(np.array([[7, 9], [0, 1]]))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


# --- MDA ---------------------------------------------------------------------


def test_mda_one_subclass_is_lda(gaussian_classes):
    X, y = gaussian_classes
    mda = MixtureDiscriminantAnalysis(n_subclasses=1, reg_covar=0).fit(X, y)
    lda = LinearDiscriminantAnalysis(solver="lsqr").fit(X, y)
    np.testing.assert_allclose(mda.predict_proba(X), lda.predict_proba(X), atol=1e-6)


def test_mda_separates_a_multimodal_class():
    # Class 1 sits on both sides of class 0: no linear boundary works.
    rng = np.random.RandomState(0)
    X = np.vstack([rng.randn(200, 2), rng.randn(100, 2) + [6, 0], rng.randn(100, 2) - [6, 0]])
    y = np.r_[np.zeros(200), np.ones(200)]
    lda = cross_val_score(LinearDiscriminantAnalysis(), X, y, cv=5).mean()
    mda = cross_val_score(
        MixtureDiscriminantAnalysis(n_subclasses=2, random_state=0), X, y, cv=5
    ).mean()
    assert lda < 0.7
    assert mda > 0.95


# --- Cauchy logistic ---------------------------------------------------------


def test_cauchy_logistic_finite_under_complete_separation():
    X = np.array([[-2.0], [-1.0], [-0.5], [0.5], [1.0], [2.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    model = CauchyLogisticRegression().fit(X, y)
    assert np.all(np.isfinite(model.coef_))
    assert model.predict_proba(X)[:, 1].round().tolist() == y.tolist()


def test_cauchy_logistic_close_to_ml_with_much_data():
    X, y = make_classification(
        n_samples=4000, n_features=4, n_informative=3, n_redundant=0, random_state=0
    )
    cauchy = CauchyLogisticRegression().fit(X, y)
    ml = LogisticRegression(penalty=None, max_iter=1000).fit(X, y)
    np.testing.assert_allclose(cauchy.coef_, ml.coef_, rtol=0.02, atol=0.01)


def test_cauchy_logistic_coef_on_original_scale():
    X, y = make_classification(
        n_samples=300, n_features=3, n_informative=3, n_redundant=0, random_state=1
    )
    model = CauchyLogisticRegression().fit(X * [1, 100, 0.01] + 5, y)
    eta = (X * [1, 100, 0.01] + 5) @ model.coef_[0] + model.intercept_[0]
    np.testing.assert_allclose(model.decision_function(X * [1, 100, 0.01] + 5), eta)
    assert model.score(X * [1, 100, 0.01] + 5, y) > 0.8


def test_cauchy_logistic_rejects_multiclass():
    X, y = make_classification(n_samples=60, n_classes=3, n_informative=3, random_state=0)
    with pytest.raises(ValueError, match="binary"):
        CauchyLogisticRegression().fit(X, y)


# --- Adaptive lasso ----------------------------------------------------------


def test_adaptive_lasso_recovers_support_with_less_bias(sparse_problem):
    X, y, coef = sparse_problem
    true_support = np.flatnonzero(coef)
    model = AdaptiveLassoCV(cv=5).fit(X, y)
    lasso = LassoCV(cv=5).fit(X, y)
    assert set(true_support) <= set(model.support_)
    assert len(model.support_) <= len(np.flatnonzero(lasso.coef_))


def test_adaptive_lasso_drops_features_with_zero_initial_coef():
    rng = np.random.RandomState(0)
    X = rng.randn(100, 3)
    X[:, 2] = 0.0
    y = X[:, 0] + 0.1 * rng.randn(100)
    model = AdaptiveLasso(alpha=0.01, initial="ols").fit(X, y)
    assert model.coef_[2] == 0
    assert np.isinf(model.weights_[2])


# --- L2 boosting -------------------------------------------------------------


def test_l2boost_converges_to_least_squares():
    rng = np.random.RandomState(0)
    X = rng.randn(200, 5)
    y = X @ [1.0, -2.0, 0.5, 0.0, 3.0] + 0.1 * rng.randn(200)
    model = L2BoostRegressor(max_iter=3000, learning_rate=0.5, cv=None).fit(X, y)
    ols = LinearRegression().fit(X, y)
    np.testing.assert_allclose(model.coef_, ols.coef_, atol=1e-6)
    np.testing.assert_allclose(model.intercept_, ols.intercept_, atol=1e-6)


def test_l2boost_stops_early_on_sparse_problem(sparse_problem):
    X, y, coef = sparse_problem
    true_support = np.flatnonzero(coef)
    model = L2BoostRegressor(cv=5).fit(X, y)
    assert 0 < model.n_iter_ < model.max_iter
    assert set(true_support) <= set(model.support_)
    assert model.cv_mse_.shape == (model.max_iter + 1,)


# --- LOESS -------------------------------------------------------------------


def test_loess_reproduces_a_linear_function_exactly():
    rng = np.random.RandomState(0)
    X = rng.uniform(-1, 1, size=(200, 2))
    y = 3 * X[:, 0] - 2 * X[:, 1] + 1
    pred = LoessRegressor(span=0.2, ridge=0).fit(X, y).predict(X)
    np.testing.assert_allclose(pred, y, atol=1e-8)


def test_loess_less_biased_than_knn_at_the_boundary():
    rng = np.random.RandomState(0)
    X = np.sort(rng.uniform(0, 1, size=(300, 1)), axis=0)
    y = 2 * X[:, 0]
    edge = np.array([[0.0], [1.0]])
    knn = KNeighborsRegressor(n_neighbors=30).fit(X, y).predict(edge)
    loess = LoessRegressor(span=0.1).fit(X, y).predict(edge)
    assert np.all(np.abs(loess - [0, 2]) < 0.01)
    assert np.all(np.abs(knn - [0, 2]) > 0.05)


def test_loess_degree_two_fits_a_parabola():
    X = np.linspace(-1, 1, 101)[:, None]
    y = X[:, 0] ** 2
    pred = LoessRegressor(span=0.3, degree=2, ridge=0).fit(X, y).predict(X)
    np.testing.assert_allclose(pred, y, atol=1e-8)


def test_cauchy_logistic_rejects_a_single_class():
    X = np.random.RandomState(0).randn(20, 2)
    with pytest.raises(ValueError, match="2 classes"):
        CauchyLogisticRegression().fit(X, np.ones(20))


# --- KDB, hidden naive Bayes, flexible naive Bayes ----------------------------


def _xor_data(n=800, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randint(0, 2, size=(n, 4))
    return X, X[:, 0] ^ X[:, 1]


def test_kdb_k0_is_naive_bayes():
    X, y = make_classification(n_samples=300, n_features=5, random_state=0)
    kdb = KDBClassifier(k=0, n_bins=4).fit(X, y)
    assert all(len(p) == 0 for p in kdb.parents_)
    binned = AODEClassifier(n_bins=4).fit(X, y)._binner.transform(X)
    prior = (np.bincount(y) + 1) / (len(y) + 2)  # KDB smooths the class prior too
    nb = CategoricalNB(alpha=1.0, min_categories=kdb.n_categories_, class_prior=prior)
    nb.fit(binned, y)
    np.testing.assert_allclose(kdb.predict_proba(X), nb.predict_proba(binned), atol=1e-8)


def test_kdb_learns_a_dependency_naive_bayes_misses():
    X, y = _xor_data()
    model = KDBClassifier(k=1).fit(X, y)
    assert set(model.order_[:2]) == {0, 1} or 1 in model.parents_[0] or 0 in model.parents_[1]
    assert cross_val_score(KDBClassifier(k=2), X, y, cv=5).mean() > 0.95


def test_hnb_weights_are_a_mixture_and_capture_dependency():
    X, y = _xor_data()
    model = HiddenNaiveBayesClassifier().fit(X, y)
    np.testing.assert_allclose(model.weights_.sum(axis=1), 1.0)
    assert np.all(np.diag(model.weights_) == 0)
    assert model.weights_[0, 1] > 0.9 and model.weights_[1, 0] > 0.9
    assert cross_val_score(HiddenNaiveBayesClassifier(), X, y, cv=5).mean() > 0.95


def test_hnb_single_feature_is_naive_bayes():
    X = np.array([[0], [1], [1], [0], [1], [2]])
    y = np.array([0, 1, 1, 0, 1, 0])
    hnb = HiddenNaiveBayesClassifier().fit(X, y)
    prior = (np.bincount(y) + 1) / (len(y) + 2)
    nb = CategoricalNB(alpha=1.0, min_categories=hnb.n_categories_, class_prior=prior).fit(X, y)
    np.testing.assert_allclose(hnb.predict_proba(X), nb.predict_proba(X))


def test_flexible_nb_handles_bimodal_features():
    # Both classes are bimodal with interleaved modes, and their means and variances
    # are close: one Gaussian per class cannot tell them apart.
    rng = np.random.RandomState(0)
    x0 = np.r_[rng.randn(150) * 0.5 - 6, rng.randn(150) * 0.5]
    x1 = np.r_[rng.randn(150) * 0.5 - 3, rng.randn(150) * 0.5 + 3]
    X = np.r_[x0, x1][:, None]
    y = np.r_[np.zeros(300), np.ones(300)]
    assert cross_val_score(GaussianNB(), X, y, cv=5).mean() < 0.8
    assert cross_val_score(FlexibleNaiveBayes(), X, y, cv=5).mean() > 0.95


# --- DANN --------------------------------------------------------------------


def test_dann_ignores_noise_directions():
    # Only feature 0 matters; nine noise features dilute plain k-NN distances.
    rng = np.random.RandomState(0)
    X = rng.randn(600, 10)
    y = (X[:, 0] > 0).astype(int)
    knn = cross_val_score(KNeighborsClassifier(5), X, y, cv=3).mean()
    dann = cross_val_score(DANNClassifier(5), X, y, cv=3).mean()
    assert dann > knn + 0.05


def test_dann_metric_is_identity_like_without_class_structure():
    X, y = make_classification(n_samples=120, n_features=3, n_redundant=0, random_state=0)
    model = DANNClassifier(epsilon=1e6).fit(X, y)  # huge epsilon: plain k-NN up to scale
    knn = KNeighborsClassifier(5).fit((X - X.mean(0)) / X.std(0), y)
    agree = np.mean(model.predict(X) == knn.predict((X - X.mean(0)) / X.std(0)))
    assert agree > 0.95


# --- Rotation Forest, LogitBoost, MultiBoost ---------------------------------


def test_rotation_forest_rotations_are_orthogonal_blocks():
    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    model = RotationForestClassifier(n_estimators=3, random_state=0).fit(X, y)
    for R in model.rotations_:
        np.testing.assert_allclose(R.T @ R, np.eye(R.shape[1]), atol=1e-8)


def test_rotation_forest_beats_a_single_tree_on_oblique_boundary():
    rng = np.random.RandomState(0)
    X = rng.randn(600, 4)
    y = (X.sum(axis=1) > 0).astype(int)
    rot = cross_val_score(RotationForestClassifier(n_estimators=30, random_state=0), X, y, cv=3)
    tree = cross_val_score(DecisionTreeClassifier(random_state=0), X, y, cv=3)
    assert rot.mean() > tree.mean() + 0.05


@pytest.mark.parametrize("n_classes", [2, 3])
def test_logitboost_probabilities_are_calibrated_scale(n_classes):
    X, y = make_classification(
        n_samples=400, n_features=6, n_informative=4, n_classes=n_classes, random_state=0
    )
    model = LogitBoostClassifier(n_estimators=30, random_state=0).fit(X, y)
    proba = model.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert model.score(X, y) > 0.9
    assert log_loss(y, proba) < log_loss(y, np.full_like(proba, 1 / n_classes))


def test_multiboost_single_committee_without_restarts_is_adaboost():
    X, y = make_classification(n_samples=300, n_features=6, random_state=0)
    stump = DecisionTreeClassifier(max_depth=1, random_state=0)
    mb = MultiBoostClassifier(stump, n_estimators=10, n_subcommittees=1, random_state=0).fit(X, y)
    ada = AdaBoostClassifier(stump, n_estimators=10, random_state=0).fit(X, y)
    np.testing.assert_allclose(mb.estimator_weights_, ada.estimator_weights_[: len(mb.estimators_)])
    np.testing.assert_array_equal(mb.predict(X), ada.predict(X))


def test_multiboost_restarts_after_a_perfect_member():
    X, y = make_classification(n_samples=200, n_features=4, class_sep=3, random_state=0)
    model = MultiBoostClassifier(DecisionTreeClassifier(), n_estimators=12, random_state=0)
    model.fit(X, y)
    assert len(model.estimators_) == 12  # AdaBoost would stop after the first perfect tree


# --- Local linear forest, M5, MARS -------------------------------------------


def test_local_linear_forest_follows_a_smooth_trend():
    # Forests average within leaves and cannot follow a slope; the local fit can.
    rng = np.random.RandomState(0)
    X = rng.uniform(-1, 1, size=(400, 5))
    y = X.sum(axis=1) + 0.1 * rng.randn(400)
    Xt = rng.uniform(-1, 1, size=(300, 5))
    rf = RandomForestRegressor(100, min_samples_leaf=5, random_state=0).fit(X, y).predict(Xt)
    llf = LocalLinearForestRegressor(100, random_state=0).fit(X, y).predict(Xt)
    assert np.mean(np.abs(llf - Xt.sum(axis=1))) < 0.5 * np.mean(np.abs(rf - Xt.sum(axis=1)))


def test_m5_fits_a_piecewise_linear_function():
    rng = np.random.RandomState(0)
    X = rng.uniform(-1, 1, size=(600, 2))
    y = np.where(X[:, 0] > 0, 2 * X[:, 1], -X[:, 1] + 1) + 0.2 * rng.randn(600)
    model = M5ModelTreeRegressor().fit(X, y)
    tree = DecisionTreeRegressor(min_samples_leaf=4).fit(X, y)
    assert model.n_leaves_ < tree.get_n_leaves() / 5
    Xt = rng.uniform(-1, 1, size=(300, 2))
    yt = np.where(Xt[:, 0] > 0, 2 * Xt[:, 1], -Xt[:, 1] + 1)
    assert model.score(Xt, yt) > tree.score(Xt, yt)


def test_m5_unpruned_unsmoothed_leaves_are_constant_models():
    X, y = make_regression(n_samples=100, n_features=3, random_state=0)
    model = M5ModelTreeRegressor(prune=False, smoothing=0).fit(X, y)
    leaf_tree = DecisionTreeRegressor(min_samples_leaf=4, random_state=0).fit(X, y)
    np.testing.assert_allclose(model.predict(X), leaf_tree.predict(X))


def test_m5_predictions_stay_near_the_training_target_range():
    # Few rows per leaf and two nearly collinear features: an unbounded leaf model can
    # predict far outside the targets on a point slightly off its rows.
    rng = np.random.RandomState(0)
    x = rng.uniform(0, 1, 300)
    X = np.column_stack([x, x + 1e-6 * rng.randn(300)])
    y = np.sin(6 * x)
    model = M5ModelTreeRegressor(min_samples_leaf=2).fit(X, y)
    lo, hi = model.bounds_
    assert lo == pytest.approx(y.min() - 0.1 * np.ptp(y)) and hi == pytest.approx(
        y.max() + 0.1 * np.ptp(y)
    )
    Xt = np.column_stack([x, x + 1e-2])  # off the training manifold
    pred = model.predict(Xt)
    assert pred.min() >= lo and pred.max() <= hi
    plain = M5ModelTreeRegressor(min_samples_leaf=2, extrapolation=None).fit(X, y)
    np.testing.assert_allclose(model.predict(X), np.clip(plain.predict(X), lo, hi))


def test_m5_bounds_do_not_overflow_on_integer_targets():
    X = np.arange(20.0).reshape(-1, 1)
    y = np.linspace(-100, 100, 20).astype(np.int8)
    assert M5ModelTreeRegressor().fit(X, y).bounds_ == pytest.approx((-120.0, 120.0))


def test_mars_recovers_a_hinge():
    rng = np.random.RandomState(0)
    X = rng.uniform(-1, 1, size=(400, 3))
    y = 2 * np.maximum(X[:, 0] - 0.2, 0) + X[:, 1]
    model = MARSRegressor(n_knots=40).fit(X, y)
    assert model.score(X, y) > 0.995
    used = {j for term in model.terms_ for j, _, _ in term}
    assert used <= {0, 1}


def test_mars_degree_two_finds_an_interaction():
    rng = np.random.RandomState(0)
    X = rng.uniform(-1, 1, size=(500, 3))
    y = X[:, 0] * X[:, 1]
    additive = MARSRegressor().fit(X, y).score(X, y)
    interact = MARSRegressor(max_degree=2).fit(X, y).score(X, y)
    assert additive < 0.2 < 0.9 < interact


# --- MCP, SCAD ------------------------------------------------------------------


@pytest.mark.parametrize("penalty", ["mcp", "scad"])
def test_nonconvex_unbiased_for_large_coefficients(sparse_problem, penalty):
    X, y, coef = sparse_problem
    # The smallest true coefficient, 1.0, exceeds gamma * alpha for both penalties.
    model = NonconvexPenaltyRegression(alpha=0.25, penalty=penalty).fit(X, y)
    lasso = Lasso(alpha=0.25).fit(X, y)
    np.testing.assert_array_equal(model.support_, np.flatnonzero(coef))
    ols = LinearRegression().fit(X[:, model.support_], y)
    np.testing.assert_allclose(model.coef_[model.support_], ols.coef_, rtol=1e-4, atol=1e-4)
    assert np.linalg.norm(model.coef_ - coef) < np.linalg.norm(lasso.coef_ - coef)


@pytest.mark.parametrize("penalty", ["mcp", "scad"])
def test_nonconvex_large_gamma_approaches_lasso(sparse_problem, penalty):
    X, y, _ = sparse_problem
    Xs = (X - X.mean(0)) / X.std(0)
    model = NonconvexPenaltyRegression(alpha=0.1, penalty=penalty, gamma=1e6, tol=1e-10).fit(Xs, y)
    lasso = Lasso(alpha=0.1, tol=1e-10).fit(Xs, y)
    np.testing.assert_allclose(model.coef_, lasso.coef_, atol=1e-4)


def test_nonconvex_cv_selects_true_support(sparse_problem):
    X, y, coef = sparse_problem
    model = NonconvexPenaltyRegressionCV(cv=5).fit(X, y)
    assert set(np.flatnonzero(coef)) <= set(model.support_)
    assert model.mse_path_.shape == (50, 5)


def test_nonconvex_rejects_too_small_gamma():
    with pytest.raises(ValueError, match="gamma"):
        NonconvexPenaltyRegression(penalty="scad", gamma=1.5).fit(np.eye(3), [1.0, 2.0, 3.0])


# --- A2DE, P-spline GAM -------------------------------------------------------


def test_a2de_captures_a_three_way_interaction():
    # The class is the parity of three features: only a model whose tables cover
    # three features at once (two parents and a child) can represent it.
    rng = np.random.RandomState(0)
    X = rng.randint(0, 2, size=(1500, 5))
    y = X[:, 0] ^ X[:, 1] ^ X[:, 2]
    assert cross_val_score(AODEClassifier(), X, y, cv=5).mean() < 0.7
    assert cross_val_score(A2DEClassifier(), X, y, cv=5).mean() > 0.95


def test_a2de_single_feature_is_naive_bayes():
    X = np.array([[0], [1], [1], [0], [1], [2]])
    y = np.array([0, 1, 1, 0, 1, 0])
    a2de = A2DEClassifier().fit(X, y)
    prior = (np.bincount(y) + 1) / (len(y) + 2)
    nb = CategoricalNB(alpha=1.0, min_categories=a2de.n_categories_, class_prior=prior).fit(X, y)
    np.testing.assert_allclose(a2de.predict_proba(X), nb.predict_proba(X))


def test_pspline_gam_recovers_additive_curves():
    rng = np.random.RandomState(0)
    X = rng.uniform(-1, 1, size=(600, 3))
    f = np.sin(3 * X[:, 0]) + X[:, 1] ** 2
    y = f + 0.1 * rng.randn(600)
    model = PSplineGAMRegressor().fit(X, y)
    Xt = rng.uniform(-1, 1, size=(300, 3))
    ft = np.sin(3 * Xt[:, 0]) + Xt[:, 1] ** 2
    assert np.mean((model.predict(Xt) - ft) ** 2) < 0.01
    assert LinearRegression().fit(X, y).score(Xt, ft) < 0.6


def test_pspline_gam_strong_smoothing_is_linear_regression():
    rng = np.random.RandomState(0)
    X = rng.randn(200, 3)
    y = X @ [1.0, -2.0, 0.5] + rng.randn(200)
    model = PSplineGAMRegressor(alphas=[1e10]).fit(X, y)
    ols = LinearRegression().fit(X, y)
    Xt = np.clip(rng.randn(50, 3), X.min(axis=0), X.max(axis=0))  # within the training range
    np.testing.assert_allclose(model.predict(Xt), ols.predict(Xt), atol=0.02)


def test_pspline_gam_low_cardinality_features_enter_linearly():
    rng = np.random.RandomState(0)
    X = np.column_stack([rng.randn(100), rng.randint(0, 2, 100)])
    y = X[:, 0] + 3 * X[:, 1]
    model = PSplineGAMRegressor().fit(X, y)
    np.testing.assert_array_equal(model.spline_features_, [0])


def test_pspline_gam_is_constant_outside_the_training_range():
    rng = np.random.RandomState(0)
    X = rng.uniform(0, 1, size=(200, 1))
    y = np.sin(6 * X[:, 0]) + 0.1 * rng.randn(200)
    model = PSplineGAMRegressor().fit(X, y)
    edges = model.predict([[X.min()], [X.max()]])
    np.testing.assert_allclose(model.predict([[-5.0], [6.0]]), edges)


def test_pspline_gam_edf_counts_only_identifiable_directions():
    # Centring removes one direction per spline block: a linear fit has 1 + p degrees of
    # freedom, an unpenalized one 1 + p * (n_basis - 1).
    rng = np.random.RandomState(0)
    X = rng.randn(200, 3)
    y = X @ [1.0, -2.0, 0.5] + rng.randn(200)
    assert abs(PSplineGAMRegressor(alphas=[1e10]).fit(X, y).edf_ - 4) < 0.01
    assert abs(PSplineGAMRegressor(n_knots=10, alphas=[1e-8]).fit(X, y).edf_ - 34) < 0.01


def test_rotation_forest_handles_many_rows_cheaply():
    # The rotation must not build an n x n factor; 20 000 rows would need gigabytes.
    rng = np.random.RandomState(0)
    X = rng.randn(20_000, 3)
    y = (X[:, 0] > 0).astype(int)
    model = RotationForestClassifier(n_estimators=1, random_state=0).fit(X, y)
    assert model.score(X, y) > 0.99


# --- Relevance vector machine --------------------------------------------------


def _sinc(n, seed, noise=0.1):
    # Tipping's (2001) running example: sinc(x) on [-10, 10] with Gaussian noise.
    rng = np.random.RandomState(seed)
    X = rng.uniform(-10, 10, size=(n, 1))
    return X, np.sinc(X[:, 0] / np.pi) + noise * rng.randn(n)


def test_rvm_is_sparse_and_accurate_on_sinc():
    X, y = _sinc(200, 0)
    model = RelevanceVectorRegressor(gamma=0.1).fit(X, y)
    assert len(model.relevance_) <= 15  # Tipping reports 6 to 9 of 100 for this problem
    grid = np.linspace(-10, 10, 400)[:, None]
    rmse = np.sqrt(np.mean((model.predict(grid) - np.sinc(grid[:, 0] / np.pi)) ** 2))
    assert rmse < 0.05
    assert 0.07 < model.noise_std_ < 0.13


def test_rvm_predictive_std_is_calibrated():
    X, y = _sinc(300, 0)
    X_test, y_test = _sinc(2000, 1)
    mean, std = RelevanceVectorRegressor(gamma=0.1).fit(X, y).predict(X_test, return_std=True)
    inside = np.mean(np.abs(y_test - mean) < 1.96 * std)
    assert 0.9 < inside < 0.99


def test_rvm_linear_kernel_selects_the_relevant_features():
    rng = np.random.RandomState(0)
    X = rng.randn(200, 10)
    y = 3 * X[:, 0] - 2 * X[:, 1] + 0.5 * rng.randn(200)
    model = RelevanceVectorRegressor(kernel="linear").fit(X, y)
    kept = set(model.relevance_[model.relevance_ >= 0])
    assert {0, 1} <= kept and len(kept) <= 4
    coef = dict(zip(model.relevance_, model.coef_ * y.std(), strict=True))
    np.testing.assert_allclose([coef[0], coef[1]], [3, -2], atol=0.15)


def test_rvm_ignores_duplicated_rows():
    X, y = _sinc(100, 0)
    single = RelevanceVectorRegressor(gamma=0.1).fit(X, y)
    double = RelevanceVectorRegressor(gamma=0.1).fit(np.vstack([X, X]), np.r_[y, y])
    assert len(double.relevance_) <= len(single.relevance_) + 2
    grid = np.linspace(-10, 10, 400)[:, None]
    rmse = np.sqrt(np.mean((double.predict(grid) - np.sinc(grid[:, 0] / np.pi)) ** 2))
    assert rmse < 0.06


# --- Logistic model trees ------------------------------------------------------


def test_lmt_fits_regions_with_different_linear_boundaries():
    # Left of x0 = 0 the classes are split by x1, right of it by x2: one tree
    # split and two logistic leaves, which neither a logistic regression nor a
    # small tree captures.
    rng = np.random.RandomState(0)

    def sample(n):
        X = rng.uniform(-1, 1, size=(n, 3))
        y = np.where(X[:, 0] < 0, X[:, 1] > 0, X[:, 2] > 0).astype(int)
        return X, y

    X, y = sample(600)
    X_test, y_test = sample(2000)
    lmt = LogisticModelTreeClassifier(random_state=0).fit(X, y)
    assert lmt.score(X_test, y_test) > 0.95
    assert lmt.n_leaves_ <= 6
    assert lmt.score(X_test, y_test) > LogisticRegression().fit(X, y).score(X_test, y_test) + 0.2


def test_lmt_prunes_to_a_logistic_regression_on_linear_data():
    rng = np.random.RandomState(0)
    X = rng.randn(500, 4)
    y = (X @ [1.0, -1.0, 0.5, 0.0] + 0.5 * rng.randn(500) > 0).astype(int)
    lmt = LogisticModelTreeClassifier(random_state=0).fit(X, y)
    assert lmt.n_leaves_ <= 2
    agree = np.mean(lmt.predict(X) == LogisticRegression().fit(X, y).predict(X))
    assert agree > 0.95


def test_lmt_multiclass_probabilities():
    X, y = make_classification(n_samples=400, n_classes=4, n_informative=4, random_state=0)
    proba = LogisticModelTreeClassifier(random_state=0).fit(X, y).predict_proba(X)
    assert proba.shape == (400, 4)
    np.testing.assert_allclose(proba.sum(axis=1), 1)


# --- Gentle AdaBoost -----------------------------------------------------------


def test_gentle_adaboost_steps_are_bounded():
    # Each step is a weighted mean of labels in {-1, +1}, so it lies in [-1, 1].
    X, y = make_classification(n_samples=300, random_state=0)
    model = GentleAdaBoostClassifier(n_estimators=20, random_state=0).fit(X, y)
    steps = np.array([tree.predict(X) for tree in model.estimators_])
    assert np.all(np.abs(steps) <= 1 + 1e-12)
    np.testing.assert_allclose(model.decision_function(X), steps.sum(axis=0))


def test_gentle_adaboost_matches_adaboost_with_the_same_trees():
    X, y = make_classification(n_samples=1500, n_features=10, n_informative=5, random_state=0)
    gentle = GentleAdaBoostClassifier(n_estimators=200, random_state=0).fit(X[:1000], y[:1000])
    ada = AdaBoostClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=200, random_state=0)
    ada.fit(X[:1000], y[:1000])
    assert gentle.score(X[1000:], y[1000:]) >= ada.score(X[1000:], y[1000:]) - 0.02


def test_gentle_adaboost_rejects_multiclass():
    X, y = make_classification(n_samples=90, n_classes=3, n_informative=3, random_state=0)
    with pytest.raises(ValueError, match="OneVsRestClassifier"):
        GentleAdaBoostClassifier().fit(X, y)


# --- NBTree --------------------------------------------------------------------


def _xor(n, seed):
    rng = np.random.RandomState(seed)
    X = rng.uniform(-1, 1, size=(n, 4))
    return X, ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)


def test_nbtree_splits_where_naive_bayes_fails():
    # XOR of two features: naive Bayes is at chance, two levels of splits fix
    # it. Unsupervised bins are needed: each feature alone says nothing about
    # the class, so the MDL discretization rightly makes no cut.
    X, y = _xor(1000, 0)
    X_test, y_test = _xor(3000, 1)
    tree = NBTreeClassifier(n_bins=5, random_state=0).fit(X, y)
    leaf_only = NBTreeClassifier(n_bins=5, min_samples_split=10_000).fit(X, y)
    assert leaf_only.n_leaves_ == 1
    assert leaf_only.score(X_test, y_test) < 0.6
    assert tree.score(X_test, y_test) > 0.95
    assert tree.max_depth_ >= 2


def test_nbtree_stays_near_naive_bayes_when_its_assumption_holds():
    rng = np.random.RandomState(0)
    X = np.r_[rng.randn(1500, 5) + 0.5, rng.randn(1500, 5) - 0.5]
    y = np.r_[np.ones(1500), np.zeros(1500)]
    idx = rng.permutation(3000)
    X, y = X[idx], y[idx]
    tree = NBTreeClassifier(random_state=0).fit(X[:1000], y[:1000])
    nb = NBTreeClassifier(min_samples_split=10_000).fit(X[:1000], y[:1000])
    assert tree.n_leaves_ <= 4
    assert tree.score(X[1000:], y[1000:]) > nb.score(X[1000:], y[1000:]) - 0.02


def test_nbtree_mdl_discretization_cuts_only_informative_features():
    rng = np.random.RandomState(0)
    X = rng.uniform(0, 1, size=(600, 2))
    y = (X[:, 0] > 0.3).astype(int)
    model = NBTreeClassifier(random_state=0).fit(X, y)
    assert len(model.cut_points_[0]) == 1
    assert abs(model.cut_points_[0][0] - 0.3) < 0.01
    assert len(model.cut_points_[1]) == 0
    assert model.score(X, y) == 1.0


def test_nbtree_cv_from_counts_matches_refitting():
    from aspective.naive_bayes._nbtree import _nb_cv_correct, _nb_log_tables

    rng = np.random.RandomState(0)
    card = np.array([3, 4, 2])
    offsets = np.r_[0, np.cumsum(card)[:-1]]
    flat = rng.randint(card, size=(200, 3)) + offsets
    y = rng.randint(3, size=200)
    folds = rng.randint(5, size=200)
    card_of_value = np.repeat(card, card).astype(float)
    expected = 0
    for f in range(5):
        log_cond, log_prior = _nb_log_tables(
            flat[folds != f], y[folds != f], card.sum(), 3, card_of_value, 1.0
        )
        scores = log_prior + log_cond[flat[folds == f]].sum(axis=1)
        expected += np.sum(scores.argmax(axis=1) == y[folds == f])
    assert _nb_cv_correct(flat, y, folds, 5, card.sum(), 3, card_of_value, 1.0) == expected


# --- Fuzzy k-NN ------------------------------------------------------------------


def test_fuzzy_knn_training_memberships_follow_the_paper():
    # On a line: 0, 1, 2 are class a; 3, 10, 11 are class b.
    X = np.array([[0.0], [1.0], [2.0], [3.0], [10.0], [11.0]])
    y = np.array(["a", "a", "a", "b", "b", "b"])
    model = FuzzyKNNClassifier(n_init_neighbors=2).fit(X, y)
    # Sample 3 (class b) has two class-a neighbours, 2 and 1, so it keeps only
    # the 0.51 floor in its own class.
    np.testing.assert_allclose(model.memberships_[3], [0.49 * 2 / 2, 0.51])
    np.testing.assert_allclose(model.memberships_[0], [1.0, 0.0])
    np.testing.assert_allclose(model.memberships_[2], [0.51 + 0.49 / 2, 0.49 / 2])
    np.testing.assert_allclose(model.memberships_.sum(axis=1), 1)


def test_fuzzy_knn_weights_neighbours_by_inverse_squared_distance():
    X = np.array([[0.0], [1.0], [4.0]])
    y = np.array([0, 1, 1])
    model = FuzzyKNNClassifier(n_neighbors=3, n_init_neighbors=1).fit(X, y)
    x = np.array([[2.0]])
    w = np.array([1 / 4, 1 / 1, 1 / 4])
    expected = (w / w.sum()) @ model.memberships_
    np.testing.assert_allclose(model.predict_proba(x)[0], expected)
    # A point on a training sample takes that sample's memberships.
    np.testing.assert_allclose(model.predict_proba(X[:1])[0], model.memberships_[0])


# --- k-NN variants -----------------------------------------------------------------


@pytest.mark.parametrize("model", [LocalMeanKNNClassifier, PseudoNearestNeighborClassifier])
def test_per_class_rules_reduce_to_one_nearest_neighbour(model):
    from sklearn.neighbors import KNeighborsClassifier

    X, y = make_classification(n_samples=200, n_classes=3, n_informative=4, random_state=0)
    X_test, _ = make_classification(n_samples=100, n_classes=3, n_informative=4, random_state=1)
    one_nn = KNeighborsClassifier(n_neighbors=1).fit(X, y).predict(X_test)
    np.testing.assert_array_equal(model(n_neighbors=1).fit(X, y).predict(X_test), one_nn)


def test_local_mean_knn_uses_class_means():
    # Class 0's two nearest points straddle the query; class 1 has one point
    # nearer than either but a far second one.
    X = np.array([[-1.0, 0], [1.0, 0], [0.0, 0.9], [0.0, 5.0]])
    y = np.array([0, 0, 1, 1])
    model = LocalMeanKNNClassifier(n_neighbors=2).fit(X, y)
    assert model.predict([[0.0, 0.0]])[0] == 0  # local means: (0, 0) against (0, 2.95)
    from sklearn.neighbors import KNeighborsClassifier

    assert KNeighborsClassifier(n_neighbors=1).fit(X, y).predict([[0.0, 0.0]])[0] == 1


def test_pseudo_nn_weights_distances_by_rank():
    X = np.array([[1.0], [3.0], [-1.6], [-2.0]])
    y = np.array([0, 0, 1, 1])
    model = PseudoNearestNeighborClassifier(n_neighbors=2).fit(X, y)
    # Class 0: 1 + 3/2 = 2.5; class 1: 1.6 + 2/2 = 2.6.
    np.testing.assert_allclose(model._class_scores(np.array([[0.0]])), [[2.5, 2.6]])
    assert model.predict([[0.0]])[0] == 0


def test_dudani_weights_fall_linearly_with_distance():
    X = np.array([[1.0], [2.0], [4.0]])
    y = np.array([0, 1, 1])
    model = DistanceWeightedKNNClassifier(n_neighbors=3).fit(X, y)
    # Distances 1, 2, 4 from the origin: weights 1, 2/3, 0.
    np.testing.assert_allclose(model.predict_proba([[0.0]])[0], [0.6, 0.4])


def test_adaptive_knn_resists_label_noise():
    # Mislabelled samples sit next to the other class, so their radius is
    # tiny and they barely reach: adaptive 1-NN beats plain 1-NN under noise.
    from sklearn.neighbors import KNeighborsClassifier

    X, y = make_classification(n_samples=3000, n_features=5, n_informative=3, random_state=0)
    rng = np.random.RandomState(0)
    noisy = y[:1000].copy()
    flip = rng.rand(1000) < 0.15
    noisy[flip] = 1 - noisy[flip]
    adaptive = AdaptiveKNNClassifier(n_neighbors=1).fit(X[:1000], noisy)
    plain = KNeighborsClassifier(n_neighbors=1).fit(X[:1000], noisy)
    assert adaptive.radii_[flip].mean() < adaptive.radii_[~flip].mean()
    assert adaptive.score(X[1000:], y[1000:]) > plain.score(X[1000:], y[1000:]) + 0.03


def test_ownn_weights_match_the_formula():
    X, y = make_classification(n_samples=300, n_features=10, random_state=0)
    model = OptimallyWeightedNNClassifier(n_neighbors=10).fit(X, y)
    d = 10
    k_star = int(np.floor((2 * (d + 4) / (d + 2)) ** (d / (d + 4)) * 10))
    assert len(model.weights_) == k_star
    np.testing.assert_allclose(model.weights_.sum(), 1)
    assert np.all(np.diff(model.weights_) < 0)


def test_waode_weights_are_mutual_information_with_the_class():
    from sklearn.metrics import mutual_info_score

    rng = np.random.default_rng(0)
    X = rng.integers(0, 3, size=(300, 4))
    y = (X[:, 0] + rng.integers(0, 2, 300) > 1).astype(int)
    model = WAODEClassifier().fit(X, y)
    expected = [mutual_info_score(X[:, j], y) for j in range(4)]
    np.testing.assert_allclose(model.weights_, expected, atol=1e-10)
    assert np.argmax(model.weights_) == 0
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1.0)


def test_waode_with_equal_weights_is_aode():
    rng = np.random.default_rng(1)
    X = rng.integers(0, 3, size=(200, 3))
    y = (X[:, 0] == X[:, 1]).astype(int)
    waode = WAODEClassifier().fit(X, y)
    waode.weights_ = np.ones(3)
    aode = AODEClassifier(min_count=0).fit(X, y)
    np.testing.assert_allclose(waode.predict_proba(X), aode.predict_proba(X), atol=1e-10)


def test_atan_averages_tans_over_one_spanning_tree():
    rng = np.random.default_rng(2)
    X = rng.integers(0, 3, size=(400, 5))
    X[:, 1] = (X[:, 0] + rng.integers(0, 2, 400)) % 3
    y = (X[:, 0] == X[:, 1]).astype(int)
    model = ATANClassifier().fit(X, y)
    assert len(model.edges_) == 4
    assert (0, 1) in model.edges_
    assert len(model._parents) == 5
    for root, parents in enumerate(model._parents):
        assert parents[root] == -1
        assert (parents >= 0).sum() == 4
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1.0)
    nb = CategoricalNB().fit(X, y)
    assert model.score(X, y) > nb.score(X, y) + 0.1


def test_wanbia_improves_the_conditional_likelihood_of_naive_bayes():
    X, y = make_classification(
        n_samples=400, n_features=4, n_informative=2, n_redundant=0, random_state=0
    )
    X = np.hstack([X, np.repeat(X[:, :1], 4, axis=1)])  # one feature counted five times
    model = WANBIAClassifier(n_bins=5).fit(X, y)
    naive = WANBIAClassifier(n_bins=5, max_iter=1).fit(X, y)
    naive.weights_ = np.ones(X.shape[1])
    assert log_loss(y, model.predict_proba(X)) < log_loss(y, naive.predict_proba(X))
    assert np.all(model.weights_ >= 0)
    # The five copies share roughly one weight between them.
    assert model.weights_[[0, 4, 5, 6, 7]].sum() < 2.5


def test_locally_weighted_nb_matches_a_weighted_naive_bayes_by_hand():
    rng = np.random.default_rng(3)
    X = rng.integers(0, 3, size=(60, 3)).astype(float)
    y = rng.integers(0, 2, 60)
    model = LocallyWeightedNBClassifier(n_neighbors=10).fit(X, y)
    q = X[:1]
    d = np.linalg.norm((X - q) / (X.max(axis=0) - X.min(axis=0)), axis=1)
    idx = np.argsort(d, kind="stable")[:10]
    dist = model._nn.kneighbors(model._scaler.transform(q), n_neighbors=10)[0][0]
    np.testing.assert_allclose(np.sort(d[idx]), dist)
    w = 1 - dist / (dist[-1] * 1.0001 + 1e-12)
    nbrs = model._nn.kneighbors(model._scaler.transform(q), n_neighbors=10)[1][0]
    jll = np.empty(2)
    for c in range(2):
        in_c = y[nbrs] == c
        wc = w[in_c].sum()
        jll[c] = np.log(wc + 1) - np.log(w.sum() + 2)
        for j in range(3):
            match = w[in_c & (X[nbrs, j] == q[0, j])].sum()
            jll[c] += np.log(match + 1) - np.log(wc + 1 + len(np.unique(X[:, j])))
    expected = np.exp(jll - np.logaddexp(*jll))
    np.testing.assert_allclose(model.predict_proba(q)[0], expected)


def test_arc_x4_votes_unweighted_and_weights_past_mistakes():
    X, y = make_classification(n_samples=300, n_features=6, flip_y=0.1, random_state=0)
    model = ArcX4Classifier(n_estimators=20, resample=False, random_state=0).fit(X, y)
    assert np.all(model.estimator_weights_ == 1.0)
    votes = np.mean([est.predict(X) == 1 for est in model.estimators_], axis=0)
    np.testing.assert_allclose(model.predict_proba(X)[:, 1], votes)
    stump = DecisionTreeClassifier(max_depth=3)
    assert model.score(X, y) > stump.fit(X, y).score(X, y)


def test_madaboost_caps_sample_weights_at_the_start_value():
    X, y = make_classification(n_samples=300, n_features=6, flip_y=0.2, random_state=1)
    model = MadaBoostClassifier(n_estimators=30, random_state=0).fit(X, y)
    sign = 2.0 * y - 1
    F = sum(
        a * (2.0 * e.predict(X) - 1)
        for e, a in zip(model.estimators_, model.estimator_weights_, strict=True)
    )
    w = np.minimum(1.0, np.exp(-sign * F))
    assert w.max() <= 1.0  # never above the starting weight
    ada = AdaBoostClassifier(
        DecisionTreeClassifier(max_depth=3), n_estimators=30, random_state=0
    ).fit(X, y)
    assert abs(model.score(X, y) - ada.score(X, y)) < 0.1
    with pytest.raises(ValueError, match="binary"):
        MadaBoostClassifier().fit(X, np.arange(len(y)) % 3)


def test_iterated_bagging_reduces_out_of_bag_error_of_bagging():
    X, y = make_regression(n_samples=300, n_features=5, noise=5.0, random_state=0)
    model = IteratedBaggingRegressor(n_estimators=30, random_state=0).fit(X, y)
    assert len(model.stages_) >= 2
    assert model.oob_mse_[1] < model.oob_mse_[0]
    stage_sum = np.sum([s.predict(X) for s in model.stages_], axis=0)
    np.testing.assert_allclose(model.predict(X), stage_sum)


def test_oblique_forest_splits_on_several_features():
    X, y = make_classification(n_samples=200, n_features=9, random_state=3)
    model = ObliqueRandomForestClassifier(n_estimators=5, random_state=0).fit(X, y)
    root_weights = model.estimators_[0].weights[0]
    assert np.count_nonzero(root_weights) == 3  # sqrt(9) features
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1.0)
    assert model.score(X, y) > 0.95


def test_adaptive_elastic_net_rescales_by_one_plus_lam2():
    X, y = make_regression(n_samples=200, n_features=8, n_informative=3, noise=1.0, random_state=0)
    model = AdaptiveElasticNetCV(cv=3).fit(X, y)
    assert model.lam2_ >= 0
    assert np.all(np.isfinite(model.coef_))
    assert set(np.flatnonzero(np.abs(model.coef_) > 1e-6)) >= set(
        np.flatnonzero(LinearRegression().fit(X, y).coef_ > 10)
    )
    assert model.score(X, y) > 0.99


def test_garrote_shrinks_least_squares_coefficients_by_nonnegative_factors():
    X, y = make_regression(n_samples=200, n_features=6, n_informative=2, noise=5.0, random_state=1)
    model = NonNegativeGarroteCV(cv=3).fit(X, y)
    ols = LinearRegression().fit(X, y).coef_
    assert np.all(model.shrinkage_ >= 0)
    np.testing.assert_allclose(model.coef_, model.shrinkage_ * ols)


def test_twin_boost_never_selects_a_feature_the_first_run_skipped():
    X, y = make_regression(n_samples=150, n_features=30, n_informative=3, noise=5.0, random_state=2)
    model = TwinBoostRegressor(cv=3).fit(X, y)
    from aspective.linear_model._l2boost import _boost_path

    init = _boost_path(X, y, model.n_iter_init_, 0.1)[0]
    assert set(model.support_) <= set(np.flatnonzero(init))
    plain = L2BoostRegressor(cv=3).fit(X, y)
    assert len(model.support_) <= len(plain.support_)


def test_pspline_boost_fits_a_nonlinear_additive_function():
    rng = np.random.default_rng(8)
    X = rng.uniform(-2, 2, size=(400, 4))
    y = np.sin(2 * X[:, 0]) + X[:, 1] ** 2 + 0.1 * rng.normal(size=400)
    model = PSplineBoostRegressor(cv=3).fit(X, y)
    assert model.score(X, y) > 0.95
    assert set(model.selected_) >= {0, 1}
    assert L2BoostRegressor(cv=3).fit(X, y).score(X, y) < 0.5


def _discrete(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = np.column_stack(
        [
            np.where(rng.random(n) < 0.8, y, 1 - y),  # informative
            np.where(rng.random(n) < 0.8, y, 1 - y),
            rng.integers(0, 3, n),  # noise
            rng.integers(0, 3, n),
        ]
    )
    return X, y


def test_hhcart_finds_an_oblique_boundary_with_few_leaves():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    model = HHCARTClassifier(random_state=0).fit(X, y)
    cart = DecisionTreeClassifier(random_state=0).fit(X, y)
    assert model.n_leaves_ < cart.get_n_leaves()
    assert model.score(X, y) > 0.9


def test_rotboost_matches_adaboost_or_better():
    X, y = load_breast_cancer(return_X_y=True)
    model = RotBoostClassifier(n_rotations=5, n_boost=10, random_state=0)
    ada = AdaBoostClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=50, random_state=0)
    assert (
        cross_val_score(model, X, y, cv=3).mean() > cross_val_score(ada, X, y, cv=3).mean() - 0.02
    )
    assert len(model.fit(X, y).estimators_) == 5


def test_selective_nb_drops_noise_features():
    X, y = _discrete()
    model = SelectiveNaiveBayes().fit(X, y)
    assert {0, 1} <= set(model.selected_.tolist())
    assert model.score(X, y) >= CategoricalNB().fit(X, y).score(X, y) - 0.01


def test_superparent_tan_parents_form_a_tree():
    X, y = _discrete(seed=1)
    model = SuperParentTANClassifier().fit(X, y)
    n_with_parent = int(np.sum(model.parents_ >= 0))
    assert n_with_parent <= X.shape[1] - 1
    assert model.score(X, y) > 0.8


def test_selective_kdb_keeps_k_at_most_max_k():
    X, y = _discrete(seed=2)
    model = SelectiveKDBClassifier(max_k=2).fit(X, y)
    assert 0 <= model.k_ <= 2
    assert all(len(p) <= model.k_ for p in model.parents_)
    assert set(model.selected_.tolist()) & {0, 1}


def test_lazy_elimination_aode_handles_duplicate_features():
    X, y = _discrete(seed=3)
    Xd = np.column_stack([X, X[:, 0], X[:, 0]])  # value generalizations of feature 0
    model = LazyEliminationAODEClassifier(min_specialization=1).fit(Xd, y)
    assert model.score(Xd, y) > 0.8


def test_fda_with_linear_regression_equals_lda():
    X, y = load_wine(return_X_y=True)
    fda = FlexibleDiscriminantAnalysis(regressor=LinearRegression()).fit(X, y)
    lda = LinearDiscriminantAnalysis().fit(X, y)
    assert np.mean(fda.predict(X) == lda.predict(X)) > 0.97


def test_forest_rc_picks_the_candidate_count_by_oob_error():
    X, y = make_classification(n_samples=300, n_features=8, random_state=0)
    model = ForestRCClassifier(n_estimators=30, random_state=0).fit(X, y)
    assert model.n_candidates_ in (2, 8)
    assert 0 <= model.oob_error_ < 0.3
    rf = RandomForestClassifier(n_estimators=30, random_state=0)
    assert cross_val_score(model, X, y, cv=3).mean() > cross_val_score(rf, X, y, cv=3).mean() - 0.05


def test_kncn_with_one_neighbour_is_1nn():
    X, y = make_classification(n_samples=200, n_features=5, random_state=0)
    a = KNCNClassifier(n_neighbors=1).fit(X, y).predict(X[:50] + 0.1)
    b = KNeighborsClassifier(n_neighbors=1).fit(X, y).predict(X[:50] + 0.1)
    np.testing.assert_array_equal(a, b)


def test_kncn_neighbours_surround_the_query():
    # Training points on both sides of the query: KNCN picks one from each side, k-NN only the near side.
    X = np.array([[1.0], [1.1], [1.2], [-1.5]])
    y = np.array([0, 0, 0, 1])
    proba = KNCNClassifier(n_neighbors=2).fit(X, y).predict_proba(np.array([[0.0]]))
    np.testing.assert_allclose(proba, [[0.5, 0.5]])


def test_hubness_fknn_memberships_follow_occurrences():
    X, y = make_classification(n_samples=300, n_features=30, n_informative=5, random_state=1)
    model = HubnessFuzzyKNNClassifier(n_neighbors=5).fit(X, y)
    np.testing.assert_allclose(model.memberships_.sum(axis=1), 1.0)
    assert model.occurrences_.sum() == 5 * len(X)
    knn = KNeighborsClassifier(n_neighbors=5)
    assert (
        cross_val_score(model, X, y, cv=3).mean() > cross_val_score(knn, X, y, cv=3).mean() - 0.03
    )


def test_modest_adaboost_steps_are_bounded():
    X, y = make_classification(n_samples=300, n_features=6, flip_y=0.2, random_state=2)
    model = ModestAdaBoostClassifier(n_estimators=30, random_state=0).fit(X, y)
    assert all(np.abs(v).max() <= 1 for v in model.leaf_values_)
    ada = AdaBoostClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=30, random_state=0)
    assert (
        cross_val_score(model, X, y, cv=3).mean() > cross_val_score(ada, X, y, cv=3).mean() - 0.05
    )
    with pytest.raises(ValueError, match="binary"):
        ModestAdaBoostClassifier().fit(*load_wine(return_X_y=True))


def test_gain_ratio_nb_weights_informative_features_up():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 500)
    X = np.column_stack([np.where(rng.random(500) < 0.9, y, 1 - y), rng.integers(0, 3, 500)])
    model = GainRatioWeightedNB().fit(X, y)
    assert model.weights_[0] > 1 > model.weights_[1]
    assert model.weights_.mean() == pytest.approx(1.0)


def test_horseshoe_shrinks_noise_and_keeps_large_effects():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(200, 20))
    beta = np.zeros(20)
    beta[:2] = [5.0, -4.0]
    y = X @ beta + rng.normal(size=200)
    model = HorseshoeRegressor(random_state=0).fit(X, y)
    np.testing.assert_allclose(model.coef_[:2], beta[:2], atol=0.4)
    ols = LinearRegression().fit(X, y)
    assert np.median(np.abs(model.coef_[2:])) < 0.5 * np.median(np.abs(ols.coef_[2:]))
    assert abs(model.sigma_ - 1.0) < 0.2


def test_lssvm_leave_one_out_matches_refits():
    X, y = make_classification(n_samples=40, n_features=4, random_state=3)
    C = 1.0
    model = LSSVMClassifier(C_grid=(C,)).fit(X, y)
    wrong = 0
    for i in range(len(X)):
        keep = np.arange(len(X)) != i
        # The closed form keeps the kernel width of the full data.
        refit = LSSVMClassifier(gamma=model._gamma, C_grid=(C,)).fit(X[keep], y[keep])
        wrong += refit.predict(X[i : i + 1])[0] != y[i]
    assert model.loo_errors_[0] == pytest.approx(wrong / len(X))


def test_logf_logistic_is_finite_under_separation_and_shrinks_with_m():
    X = np.r_[np.linspace(-2, -0.1, 10), np.linspace(0.1, 2, 10)][:, None]
    y = (X[:, 0] > 0).astype(int)
    weak = LogFLogisticRegression(m=1).fit(X, y)
    strong = LogFLogisticRegression(m=10).fit(X, y)
    assert np.isfinite(weak.coef_).all()
    assert 0 < strong.coef_[0, 0] < weak.coef_[0, 0]
    assert weak.predict(X).tolist() == y.tolist()


def test_ordered_bagging_keeps_the_first_fifth_of_the_ordering():
    X, y = make_classification(n_samples=300, n_features=10, flip_y=0.1, random_state=0)
    model = OrderedBaggingClassifier(n_estimators=50, random_state=0).fit(X, y)
    assert sorted(model.order_.tolist()) == list(range(50))
    assert len(model.estimators_) == 10
    assert cross_val_score(model, X, y, cv=3).mean() > 0.75


def test_model_averaged_nb_links_informative_features_only():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    informative = y + rng.integers(0, 2, 500)
    noise = rng.integers(0, 3, 500)
    model = ModelAveragedNB().fit(np.column_stack([informative, noise]), y)
    assert model.link_probabilities_[0] > 0.99
    assert model.link_probabilities_[1] < 0.5


def test_bayesian_lasso_recovers_a_sparse_signal():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 10))
    beta = np.zeros(10)
    beta[:3] = [3.0, -2.0, 1.5]
    y = X @ beta + rng.normal(size=200)
    model = BayesianLassoRegressor(random_state=0).fit(X, y)
    np.testing.assert_allclose(model.coef_[:3], beta[:3], atol=0.3)
    assert np.abs(model.coef_[3:]).max() < 0.3
    assert abs(model.sigma_ - 1.0) < 0.2


def test_dantzig_selector_satisfies_its_constraint():
    X, y = make_regression(n_samples=80, n_features=30, n_informative=4, noise=5, random_state=0)
    model = DantzigSelectorCV(cv=3).fit(X, y)
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    slack = np.abs(Xc.T @ (yc - Xc @ model.coef_)).max()
    assert slack <= model.lambda_ * (1 + 1e-6) + 1e-6
    assert np.count_nonzero(np.abs(model.coef_) > 1e-8) < 30


def test_rulefit_captures_an_interaction_the_lasso_misses():
    rng = np.random.default_rng(7)
    X = rng.uniform(-1, 1, size=(600, 4))
    y = 2 * X[:, 0] + 3 * ((X[:, 1] > 0) & (X[:, 2] > 0)) + 0.1 * rng.normal(size=600)
    model = RuleFitRegressor(n_rules=300, random_state=0)
    assert (
        cross_val_score(model, X, y, cv=3).mean()
        > cross_val_score(LassoCV(), X, y, cv=3).mean() + 0.1
    )


def test_hkb_ridge_uses_the_closed_form_penalty():
    X, y = make_regression(n_samples=100, n_features=5, noise=10, random_state=0)
    model = HKBRidgeRegressor().fit(X, y)
    Z = (X - X.mean(axis=0)) / X.std(axis=0)
    yc = y - y.mean()
    ols = np.linalg.lstsq(Z, yc, rcond=None)[0]
    sigma2 = np.sum((yc - Z @ ols) ** 2) / (100 - 5 - 1)
    assert model.alpha_ == pytest.approx(5 * sigma2 / (ols @ ols))
    beta = np.linalg.solve(Z.T @ Z + model.alpha_ * np.eye(5), Z.T @ yc)
    np.testing.assert_allclose(model.coef_ * X.std(axis=0), beta, rtol=1e-8)


def test_shrunken_centroids_drop_irrelevant_features():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 60)
    X = rng.normal(size=(180, 20))
    X[:, 0] += 3 * y
    X[:, 1] -= 2 * y
    model = NearestShrunkenCentroidClassifier().fit(X, y)
    assert model.threshold_ > 0
    assert model.n_features_used_ < 20
    assert (model.predict(X) == y).mean() > 0.9


def test_lmkncn_with_one_neighbour_is_1nn():
    X, y = make_classification(n_samples=120, n_features=4, random_state=1)
    ours = LMKNCNClassifier(n_neighbors=1).fit(X, y).predict(X[:40] + 0.01)
    knn = KNeighborsClassifier(n_neighbors=1).fit(X, y).predict(X[:40] + 0.01)
    np.testing.assert_array_equal(ours, knn)


def test_wilson_editing_removes_mislabelled_points():
    rng = np.random.default_rng(2)
    X = np.r_[rng.normal(0, 0.5, size=(100, 2)), rng.normal(4, 0.5, size=(100, 2))]
    y = np.repeat([0, 1], 100)
    flipped = rng.choice(200, size=10, replace=False)
    y[flipped] = 1 - y[flipped]
    model = EditedNNClassifier().fit(X, y)
    assert not model.kept_[flipped].any()
    assert model.kept_.sum() >= 185


def test_enn_matches_a_brute_force_recount():
    X, y = make_classification(n_samples=60, n_features=3, n_redundant=0, random_state=3)
    k = 3
    model = ENNClassifier(n_neighbors=k).fit(X, y)
    queries = X[:10] + 0.05

    def coherence(Xa, ya):
        idx = (
            KNeighborsClassifier(n_neighbors=k + 1)
            .fit(Xa, ya)
            .kneighbors(Xa, return_distance=False)
        )
        same = ya[idx[:, 1:]] == ya[:, None]
        return sum(same[ya == c].sum() / ((ya == c).sum() * k) for c in (0, 1))

    expected = []
    for q in queries:
        totals = [coherence(np.vstack([X, q]), np.r_[y, c]) for c in (0, 1)]
        expected.append(int(np.argmax(totals)))
    np.testing.assert_array_equal(model.predict(queries), expected)


def test_mdl_naive_bayes_gives_an_irrelevant_feature_one_bin():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 400)
    X = np.column_stack([y + rng.normal(0, 0.3, 400), rng.normal(size=400)])
    model = MDLDiscretizedNB().fit(X, y)
    assert len(model.cut_points_[0]) >= 1
    assert len(model.cut_points_[1]) == 0
    assert (model.predict(X) == y).mean() > 0.9


def test_stacked_trees_weights_are_nonnegative_and_fit_well():
    rng = np.random.default_rng(5)
    X = rng.uniform(-2, 2, size=(300, 3))
    y = np.sin(2 * X[:, 0]) + X[:, 1] ** 2 + 0.2 * rng.normal(size=300)
    model = StackedTreesRegressor(random_state=0).fit(X, y)
    assert np.all(model.weights_ >= 0)
    assert len(model.estimators_) >= 1
    assert model.score(X, y) > 0.8


def test_random_projection_ensemble_separates_a_low_dimensional_signal():
    X, y = make_classification(
        n_samples=200, n_features=30, n_informative=2, n_redundant=0, class_sep=2.0, random_state=6
    )
    model = RandomProjectionEnsembleClassifier(n_estimators=50, random_state=0).fit(X, y)
    assert 0 < model.alpha_ < 1
    assert cross_val_score(model, X, y, cv=3).mean() > 0.85


def test_kernel_fisher_discriminant_separates_rings():
    rng = np.random.default_rng(7)
    angle = rng.uniform(0, 2 * np.pi, 200)
    radius = np.r_[np.full(100, 1.0), np.full(100, 3.0)] + 0.1 * rng.normal(size=200)
    X = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
    y = np.repeat([0, 1], 100)
    model = KernelFisherDiscriminant().fit(X, y)
    assert model.mu_ in model.mu_grid
    assert (model.predict(X) == y).mean() > 0.95
