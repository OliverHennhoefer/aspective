"""scikit-learn's estimator checks for every supervised estimator."""

from sklearn.utils.estimator_checks import parametrize_with_checks

from aspective.discriminant_analysis import (
    MixtureDiscriminantAnalysis,
    RegularizedDiscriminantAnalysis,
)
from aspective.ensemble import (
    GentleAdaBoostClassifier,
    LocalLinearForestRegressor,
    LogitBoostClassifier,
    MultiBoostClassifier,
    RotationForestClassifier,
)
from aspective.linear_model import (
    AdaptiveLasso,
    AdaptiveLassoCV,
    Bolasso,
    CauchyLogisticRegression,
    FirthLogisticRegression,
    L2BoostRegressor,
    MARSRegressor,
    NonconvexPenaltyRegression,
    NonconvexPenaltyRegressionCV,
    PSplineGAMRegressor,
    RelaxedLasso,
    RelaxedLassoCV,
)
from aspective.naive_bayes import (
    A2DEClassifier,
    AODEClassifier,
    ATANClassifier,
    FlexibleNaiveBayes,
    HiddenNaiveBayesClassifier,
    KDBClassifier,
    LocallyWeightedNBClassifier,
    NBTreeClassifier,
    TANClassifier,
    WANBIAClassifier,
    WAODEClassifier,
)
from aspective.neighbors import (
    AdaptiveKNNClassifier,
    DANNClassifier,
    DistanceWeightedKNNClassifier,
    FuzzyKNNClassifier,
    LocalMeanKNNClassifier,
    LoessRegressor,
    OptimallyWeightedNNClassifier,
    PseudoNearestNeighborClassifier,
)
from aspective.svm import RelevanceVectorRegressor
from aspective.tree import LogisticModelTreeClassifier, M5ModelTreeRegressor

ESTIMATORS = [
    WAODEClassifier(),
    WAODEClassifier(n_bins=5),
    ATANClassifier(),
    ATANClassifier(n_bins=5),
    WANBIAClassifier(n_bins=5),
    LocallyWeightedNBClassifier(n_bins=5),
    RegularizedDiscriminantAnalysis(),
    RegularizedDiscriminantAnalysis(lam=0.0, gamma=0.1),
    AODEClassifier(),
    AODEClassifier(n_bins=5),
    FirthLogisticRegression(),
    FirthLogisticRegression(correction="flic"),
    FirthLogisticRegression(correction="flac"),
    RelaxedLasso(alpha=0.1),
    RelaxedLassoCV(n_alphas=5, cv=3),
    Bolasso(alpha=0.1, n_bootstrap=8, random_state=0),
    TANClassifier(),
    TANClassifier(n_bins=4),
    MixtureDiscriminantAnalysis(random_state=0),
    MixtureDiscriminantAnalysis(n_subclasses=1),
    CauchyLogisticRegression(),
    CauchyLogisticRegression(prior_df=float("inf"), scale_inputs=False),
    AdaptiveLasso(alpha=0.1),
    AdaptiveLassoCV(cv=3),
    L2BoostRegressor(max_iter=200, cv=3),
    LoessRegressor(),
    LoessRegressor(degree=2, span=0.5),
    FuzzyKNNClassifier(),
    LocalMeanKNNClassifier(),
    PseudoNearestNeighborClassifier(),
    DistanceWeightedKNNClassifier(),
    AdaptiveKNNClassifier(),
    OptimallyWeightedNNClassifier(),
    FuzzyKNNClassifier(n_neighbors=1, n_init_neighbors=1, m=1.5),
    KDBClassifier(),
    KDBClassifier(k=1, n_bins=4),
    NBTreeClassifier(random_state=0),
    NBTreeClassifier(n_bins=5, random_state=0),
    NBTreeClassifier(n_bins=None, min_samples_split=10, random_state=0),
    HiddenNaiveBayesClassifier(),
    HiddenNaiveBayesClassifier(n_bins=4),
    FlexibleNaiveBayes(),
    FlexibleNaiveBayes(bandwidth="silverman"),
    DANNClassifier(),
    RotationForestClassifier(n_estimators=5, random_state=0),
    LogitBoostClassifier(n_estimators=10, random_state=0),
    MultiBoostClassifier(n_estimators=10, random_state=0),
    LocalLinearForestRegressor(n_estimators=10, random_state=0),
    M5ModelTreeRegressor(),
    MARSRegressor(),
    MARSRegressor(max_degree=2, max_terms=11),
    NonconvexPenaltyRegression(),
    NonconvexPenaltyRegression(penalty="scad"),
    NonconvexPenaltyRegressionCV(cv=3, n_alphas=10),
    A2DEClassifier(),
    A2DEClassifier(n_bins=4),
    PSplineGAMRegressor(),
    RelevanceVectorRegressor(),
    RelevanceVectorRegressor(kernel="linear"),
    LogisticModelTreeClassifier(max_iter=50, random_state=0),
    GentleAdaBoostClassifier(n_estimators=10, random_state=0),
]


@parametrize_with_checks(ESTIMATORS)
def test_sklearn_compatible(estimator, check):
    check(estimator)
