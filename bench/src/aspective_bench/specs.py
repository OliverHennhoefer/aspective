"""The benchmark every aspective estimator must pass.

To add a model, append a ``Benchmark`` to ``BENCHMARKS``: the candidate, the
vanilla model(s) it improves on, a suite and a metric. Then run

    uv run aspective-bench run <name>
    uv run aspective-bench report

and commit ``bench/results/<name>.json`` and ``bench/RESULTS.md``.
``bench/tests/test_gate.py`` fails while any public estimator has no
benchmark, a stale result, or a failing verdict. See ``bench/README.md``.

Predecessors are configured like the candidate's own building blocks (same
number of trees, same discretization, same bandwidth rule), so a comparison
measures the paper's idea and not a tuning difference.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    BaggingRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, LogisticRegression, RidgeCV
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KernelDensity, KNeighborsClassifier, KNeighborsRegressor, LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.svm import SVC, SVR, OneClassSVM
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from aspective.anomaly import (
    HBOSDetector,
    KNNDistanceDetector,
    FastABODDetector,
    ExtendedIsolationForestDetector,
    LeSiNNDetector,
    RBDADetector,
    RSHashDetector,
)
from aspective.discriminant_analysis import (
    FlexibleDiscriminantAnalysis,
    MixtureDiscriminantAnalysis,
    RegularizedDiscriminantAnalysis,
)
from aspective.ensemble import (
    OutputSmearingRegressor,
    CascadeGeneralizationClassifier,
    IvoteClassifier,
    RandomProjectionEnsembleClassifier,
    RuleFitRegressor,
    OrderedBaggingClassifier,
    ModestAdaBoostClassifier,
    ForestRCClassifier,
    RotBoostClassifier,
    ArcX4Classifier,
    GentleAdaBoostClassifier,
    IteratedBaggingRegressor,
    LocalLinearForestRegressor,
    LogitBoostClassifier,
    MadaBoostClassifier,
    MultiBoostClassifier,
    ObliqueRandomForestClassifier,
    RotationForestClassifier,
)
from aspective.linear_model import (
    AlmostUnbiasedLiuRegressor,
    IterativeHKBRidgeRegressor,
    JackknifedRidgeRegressor,
    RidgeLogisticRegression,
    ELMRegressor,
    LiuRegressor,
    KibriaRidgeRegressor,
    LawlessWangRidgeRegressor,
    HKBRidgeRegressor,
    BayesianLassoRegressor,
    DantzigSelectorCV,
    LogFLogisticRegression,
    HorseshoeRegressor,
    AdaptiveElasticNetCV,
    AdaptiveLassoCV,
    Bolasso,
    CauchyLogisticRegression,
    FirthLogisticRegression,
    L2BoostRegressor,
    MARSRegressor,
    NonconvexPenaltyRegressionCV,
    NonNegativeGarroteCV,
    PSplineBoostRegressor,
    PSplineGAMRegressor,
    RelaxedLassoCV,
    TwinBoostRegressor,
)
from aspective.naive_bayes import (
    TreeWeightedNB,
    DFENaiveBayes,
    MDLDiscretizedNB,
    ModelAveragedNB,
    GainRatioWeightedNB,
    LazyEliminationAODEClassifier,
    SelectiveKDBClassifier,
    SelectiveNaiveBayes,
    SuperParentTANClassifier,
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
    LMKHNCNClassifier,
    LMPNNClassifier,
    CenterBasedNNClassifier,
    DualWeightedKNNClassifier,
    GeneralRegressionNNRegressor,
    ProbabilisticNNClassifier,
    MLMKHNNClassifier,
    EditedNNClassifier,
    LMKNCNClassifier,
    HubnessFuzzyKNNClassifier,
    KNCNClassifier,
    AdaptiveKNNClassifier,
    DANNClassifier,
    DistanceWeightedKNNClassifier,
    FuzzyKNNClassifier,
    LocalMeanKNNClassifier,
    LoessRegressor,
    OptimallyWeightedNNClassifier,
    PseudoNearestNeighborClassifier,
)
from aspective.svm import (
    FuzzySVC,
    WeightedLSSVMRegressor,
    KernelFisherDiscriminant,
    LSSVMClassifier,
    RelevanceVectorRegressor,
)
from aspective.tree import (
    DKMTreeClassifier,
    ProbabilityEstimationTreeClassifier,
    KSTreeClassifier,
    HellingerTreeClassifier,
    HHCARTClassifier,
    LogisticModelTreeClassifier,
    M5ModelTreeRegressor,
    StackedTreesRegressor,
)

from .protocol import Benchmark

N_TREES = 200
N_ROUNDS = 200  # boosting rounds
DEPTH = 3  # depth of boosted trees


def scaled(estimator):
    return make_pipeline(StandardScaler(), estimator)


def ml_logistic():
    return scaled(LogisticRegression(penalty=None, max_iter=10_000))


def binned_nb():
    binner = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile",
                              quantile_method="averaged_inverted_cdf")
    return make_pipeline(binner, CategoricalNB(min_categories=5))


def firth(correction="none"):
    return lambda: scaled(FirthLogisticRegression(correction=correction))


# LOESS and k-NN get five neighbourhood sizes each, so neither is tuned more.
def loess():
    return GridSearchCV(scaled(LoessRegressor()),
                        {"loessregressor__span": [0.02, 0.05, 0.1, 0.25, 0.5]}, cv=3)


def knn_regression():
    return GridSearchCV(scaled(KNeighborsRegressor()),
                        {"kneighborsregressor__n_neighbors": [3, 5, 10, 20, 40]}, cv=3)


# Shared factories, so the same baseline is computed once and reused.
NB_5_BINS = ("Naive Bayes (5 bins)", binned_nb)
ML_LOGISTIC = ("ML logistic", ml_logistic)
ISOLATION_FOREST = ("Isolation Forest", lambda: scaled(IsolationForest(n_estimators=N_TREES, random_state=0)))
LOF = ("LOF", lambda: scaled(LocalOutlierFactor(novelty=True)))
LASSO_CV = ("LassoCV", lambda: scaled(LassoCV(cv=5)))
ADABOOST = ("AdaBoost (depth 3)", lambda: AdaBoostClassifier(
    DecisionTreeClassifier(max_depth=DEPTH), n_estimators=N_ROUNDS, random_state=0))


def cart_regression():
    return GridSearchCV(DecisionTreeRegressor(random_state=0),
                        {"min_samples_leaf": [1, 5, 10, 20, 50]}, cv=3)


CART_TUNED = ("CART (tuned leaf size)", cart_regression)


def svr():
    return TransformedTargetRegressor(scaled(SVR()), transformer=StandardScaler())


SVM_C_GRID = [0.1, 1, 10, 100]

class LaplaceCART(ClassifierMixin, BaseEstimator):
    """Unpruned CART whose leaves give Laplace-smoothed probabilities, like C4.4."""

    def fit(self, X, y):
        self.tree_ = DecisionTreeClassifier(random_state=0).fit(X, y)
        self.classes_ = self.tree_.classes_
        t = self.tree_.tree_
        counts = t.value[:, 0, :] * t.n_node_samples[:, None]
        self._proba = (counts + 1.0) / (t.n_node_samples[:, None] + len(self.classes_))
        return self

    def predict_proba(self, X):
        return self._proba[self.tree_.apply(X)]

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def binned_nb_10():
    binner = KBinsDiscretizer(n_bins=10, encode="ordinal", strategy="quantile",
                              quantile_method="averaged_inverted_cdf")
    return make_pipeline(binner, CategoricalNB(min_categories=10))


def knn_classification():
    return GridSearchCV(scaled(KNeighborsClassifier()),
                        {"kneighborsclassifier__n_neighbors": [1, 3, 5, 10, 20, 40]}, cv=3)


def tuned_svr():
    return TransformedTargetRegressor(
        GridSearchCV(scaled(SVR()), {"svr__C": SVM_C_GRID}, cv=3), transformer=StandardScaler())


BENCHMARKS = [
    Benchmark(
        name="rda",
        candidate=("RDA (tuned)", lambda: GridSearchCV(
            RegularizedDiscriminantAnalysis(),
            {"lam": [0, 0.25, 0.5, 0.75, 1], "gamma": [0, 0.05, 0.25, 0.5]}, cv=3)),
        predecessors={"LDA": LinearDiscriminantAnalysis, "QDA": QuadraticDiscriminantAnalysis},
        references={"LDA (Ledoit-Wolf)": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")},
        suite="pmlb-classification",
        metric="accuracy",
        notes="RDA picks (lambda, gamma) by inner 3-fold CV, as in Friedman (1989); lambda=1, "
              "gamma=0 is LDA and lambda=0, gamma=0 is QDA.",
    ),
    Benchmark(
        name="aode",
        candidate=("AODE (5 bins)", lambda: AODEClassifier(n_bins=5)),
        predecessors=dict([NB_5_BINS]),
        references={"Gaussian NB": GaussianNB},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Both use the same 5-bin quantile discretization, as in Webb et al. (2005).",
    ),
    Benchmark(
        name="firth",
        candidate=("Firth", firth()),
        predecessors=dict([ML_LOGISTIC]),
        suite="pmlb-binary",
        metric="brier",
        notes="Full-size training folds; features standardized for every model.",
    ),
    Benchmark(
        name="relaxed-lasso",
        candidate=("Relaxed LassoCV", lambda: scaled(RelaxedLassoCV(cv=5))),
        predecessors=dict([LASSO_CV]),
        suite="pmlb-ctr23-regression",
        metric="r2",
    ),
    Benchmark(
        name="bolasso",
        candidate=("Bolasso", lambda: scaled(Bolasso(random_state=0))),
        predecessors=dict([LASSO_CV]),
        references={"Bolasso-S (0.9)": lambda: scaled(Bolasso(threshold=0.9, random_state=0))},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="Bolasso is mainly a variable-selection method; this checks that its predictions "
              "keep up with the lasso.",
    ),
    Benchmark(
        name="rshash",
        candidate=("RS-Hash", lambda: scaled(RSHashDetector(random_state=0))),
        predecessors=dict([ISOLATION_FOREST]),
        references=dict([LOF]),
        suite="adbench-classical",
        metric="roc_auc",
    ),
    Benchmark(
        name="tan",
        candidate=("TAN (5 bins)", lambda: TANClassifier(n_bins=5)),
        predecessors=dict([NB_5_BINS]),
        references={"AODE (5 bins)": lambda: AODEClassifier(n_bins=5)},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Both use the same 5-bin quantile discretization and Laplace smoothing.",
    ),
    Benchmark(
        name="mda",
        candidate=("MDA (tuned)", lambda: GridSearchCV(
            MixtureDiscriminantAnalysis(random_state=0), {"n_subclasses": [1, 2, 3, 5]}, cv=3)),
        predecessors={"LDA": LinearDiscriminantAnalysis},
        references={"QDA": QuadraticDiscriminantAnalysis},
        suite="pmlb-classification",
        metric="accuracy",
        notes="MDA picks the number of subclasses per class by inner 3-fold CV from 1 to 5, as "
              "Hastie & Tibshirani (1996) did; one subclass is LDA.",
    ),
    Benchmark(
        name="cauchy-logistic",
        candidate=("Cauchy prior", CauchyLogisticRegression),
        predecessors=dict([ML_LOGISTIC]),
        references={"Ridge logistic (C=1)": lambda: scaled(LogisticRegression(max_iter=10_000)),
                    "Firth": firth()},
        suite="pmlb-binary",
        metric="brier",
        notes="The Cauchy model applies the paper's own input scaling (sd 0.5, binary inputs "
              "centred); the other models get standardized inputs.",
    ),
    Benchmark(
        name="adaptive-lasso",
        candidate=("Adaptive LassoCV", lambda: scaled(AdaptiveLassoCV(cv=5))),
        predecessors=dict([LASSO_CV]),
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="gamma in {0.5, 1, 2} and alpha chosen by 5-fold CV; ridge initial estimator.",
    ),
    Benchmark(
        name="l2boost",
        candidate=("L2Boost (CV)", lambda: scaled(L2BoostRegressor(cv=5))),
        predecessors=dict([LASSO_CV]),
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="Componentwise linear least squares, learning rate 0.1, number of steps (up to "
              "2000) by 5-fold CV, as in mboost.",
    ),
    Benchmark(
        name="loess",
        candidate=("LOESS (tuned span)", loess),
        predecessors={"k-NN (tuned k)": knn_regression},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="Local linear fits with tricube weights. Both tune their neighbourhood size over "
              "five values by inner 3-fold CV on standardized inputs.",
    ),
    Benchmark(
        name="lesinn",
        candidate=("LeSiNN", lambda: scaled(LeSiNNDetector(random_state=0))),
        predecessors=dict([ISOLATION_FOREST]),
        references=dict([LOF]),
        suite="adbench-classical",
        metric="roc_auc",
        notes="The paper's defaults: 50 subsamples of 8 points.",
    ),
    # --- third wave -----------------------------------------------------------
    Benchmark(
        name="kdb",
        candidate=("KDB k=2 (5 bins)", lambda: KDBClassifier(k=2, n_bins=5)),
        predecessors=dict([NB_5_BINS]),
        references={"TAN (5 bins)": lambda: TANClassifier(n_bins=5)},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Both use the same 5-bin quantile discretization and Laplace smoothing.",
    ),
    Benchmark(
        name="hnb",
        candidate=("Hidden NB (5 bins)", lambda: HiddenNaiveBayesClassifier(n_bins=5)),
        predecessors=dict([NB_5_BINS]),
        references={"AODE (5 bins)": lambda: AODEClassifier(n_bins=5)},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Both use the same 5-bin quantile discretization and Laplace smoothing.",
    ),
    Benchmark(
        name="a2de",
        candidate=("A2DE (5 bins)", lambda: A2DEClassifier(n_bins=5)),
        predecessors=dict([NB_5_BINS]),
        references={"AODE (5 bins)": lambda: AODEClassifier(n_bins=5)},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Both use the same 5-bin quantile discretization and Laplace smoothing.",
    ),
    Benchmark(
        name="flexible-nb",
        candidate=("Flexible NB", FlexibleNaiveBayes),
        predecessors={"Gaussian NB": GaussianNB},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Kernel width 1/sqrt(n_c) on standardized features, the paper's rule.",
    ),
    Benchmark(
        name="dann",
        candidate=("DANN (k=5)", lambda: DANNClassifier(n_neighbors=5)),
        predecessors={"k-NN (k=5)": lambda: scaled(KNeighborsClassifier(n_neighbors=5))},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Both vote with 5 neighbours on standardized inputs; DANN estimates its metric "
              "from max(n/5, 50) neighbours with epsilon = 1, as in the paper.",
    ),
    Benchmark(
        name="rotation-forest",
        candidate=("Rotation Forest", lambda: RotationForestClassifier(n_estimators=N_TREES,
                                                                       random_state=0)),
        predecessors={"Random forest": lambda: RandomForestClassifier(n_estimators=N_TREES,
                                                                       random_state=0)},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Both grow 200 unpruned trees; groups of 3 features, as in the paper.",
    ),
    Benchmark(
        name="logitboost",
        candidate=("LogitBoost (depth 3)", lambda: LogitBoostClassifier(
            n_estimators=N_ROUNDS, max_depth=DEPTH, random_state=0)),
        predecessors=dict([ADABOOST]),
        references={"Gradient boosting (depth 3)": lambda: GradientBoostingClassifier(
            n_estimators=N_ROUNDS, max_depth=DEPTH, random_state=0)},
        suite="pmlb-classification",
        metric="accuracy",
        notes="200 rounds of depth-3 trees for every model, no shrinkage for LogitBoost and "
              "AdaBoost (SAMME), as in the paper.",
    ),
    Benchmark(
        name="multiboost",
        candidate=("MultiBoost (depth 3)", lambda: MultiBoostClassifier(
            DecisionTreeClassifier(max_depth=DEPTH), n_estimators=N_ROUNDS, random_state=0)),
        predecessors=dict([ADABOOST]),
        suite="pmlb-classification",
        metric="accuracy",
        notes="Same depth-3 trees and SAMME weights; MultiBoost restarts with wagging weights "
              "about every sqrt(200) = 14 members.",
    ),
    Benchmark(
        name="local-linear-forest",
        candidate=("Local linear forest", lambda: LocalLinearForestRegressor(
            n_estimators=N_TREES, min_samples_leaf=5, random_state=0)),
        predecessors={"Random forest (leaf 5)": lambda: RandomForestRegressor(
            n_estimators=N_TREES, min_samples_leaf=5, random_state=0)},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="The same forest (200 trees, leaves of at least 5) supplies the weights; ridge "
              "penalty 0.1 on the local slopes, grf's default.",
    ),
    Benchmark(
        name="m5",
        candidate=("M5 model tree", M5ModelTreeRegressor),
        predecessors=dict([CART_TUNED]),
        references=dict([LASSO_CV]),
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="M5 with its defaults (leaves of 4, pruning, smoothing k = 15). CART picks its "
              "minimum leaf size from five values by inner 3-fold CV.",
    ),
    Benchmark(
        name="mars",
        candidate=("MARS (additive)", MARSRegressor),
        predecessors=dict([LASSO_CV, CART_TUNED]),
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="Degree 1 (earth's default), terms pruned by GCV with penalty 2. MARS generalizes "
              "both stepwise linear regression and recursive partitioning, so it must keep up "
              "with both.",
    ),
    Benchmark(
        name="pspline-gam",
        candidate=("P-spline GAM", PSplineGAMRegressor),
        predecessors=dict([LASSO_CV]),
        references={"MARS (additive)": MARSRegressor},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="Cubic P-splines on 10 equally spaced knots per feature, one smoothing "
              "parameter chosen by GCV; the strongest smoothing is linear regression.",
    ),
    Benchmark(
        name="mcp",
        candidate=("MCP (CV)", lambda: NonconvexPenaltyRegressionCV(penalty="mcp", cv=5)),
        predecessors=dict([LASSO_CV]),
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="gamma = 3, penalty chosen by 5-fold CV from 50 values, as ncvreg does.",
    ),
    Benchmark(
        name="scad",
        candidate=("SCAD (CV)", lambda: NonconvexPenaltyRegressionCV(penalty="scad", cv=5)),
        predecessors=dict([LASSO_CV]),
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="gamma = 3.7, penalty chosen by 5-fold CV from 50 values, as ncvreg does.",
    ),
    Benchmark(
        name="extended-iforest",
        candidate=("Extended IF", lambda: scaled(ExtendedIsolationForestDetector(
            n_estimators=N_TREES, random_state=0))),
        predecessors=dict([ISOLATION_FOREST]),
        suite="adbench-classical",
        metric="roc_auc",
        notes="Fully extended cuts, 200 trees of 256 points like the Isolation Forest.",
    ),
    Benchmark(
        name="rvm-regression",
        candidate=("RVM", lambda: scaled(RelevanceVectorRegressor())),
        predecessors={"SVR (tuned C)": lambda: TransformedTargetRegressor(
            GridSearchCV(scaled(SVR()), {"svr__C": SVM_C_GRID}, cv=3), transformer=StandardScaler())},
        references={"SVR (RBF)": svr},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="Both use the RBF kernel with gamma = 1 / (n_features * Var(X)) on standardized inputs "
              "and a standardized target. The RVM has no C or epsilon: its weight precisions and "
              "noise level are set by the marginal likelihood (Tipping & Faul's fast algorithm); "
              "the SVR picks C by inner 3-fold CV and keeps epsilon = 0.1.",
    ),
    Benchmark(
        name="lmt",
        candidate=("LMT", lambda: LogisticModelTreeClassifier(random_state=0)),
        predecessors={
            "CART (tuned leaf size)": lambda: GridSearchCV(
                DecisionTreeClassifier(random_state=0), {"min_samples_leaf": [1, 5, 10, 20, 50]}, cv=3),
            "Ridge logistic (C=1)": lambda: scaled(LogisticRegression(max_iter=10_000)),
        },
        suite="pmlb-classification",
        metric="accuracy",
        notes="The paper's settings: LogitBoost iterations chosen by 5-fold CV at the root (up to 500, "
              "stopping after 50 without improvement) and reused at every node, C4.5 splits, no split "
              "below 15 samples, and CART cost-complexity pruning chosen by 5-fold CV. CART gets its "
              "leaf size from the same five values as the regression benchmarks.",
    ),
    Benchmark(
        name="nbtree",
        candidate=("NBTree (MDL bins)", lambda: NBTreeClassifier(random_state=0)),
        predecessors={
            "Naive Bayes (5 bins)": binned_nb,
            "CART (tuned leaf size)": lambda: GridSearchCV(
                DecisionTreeClassifier(random_state=0), {"min_samples_leaf": [1, 5, 10, 20, 50]}, cv=3),
        },
        suite="pmlb-classification",
        metric="accuracy",
        notes="The paper's settings: 5-fold CV accuracy of naive Bayes as the split utility, a split "
              "kept only if it cuts the node's error by more than 5% (relative) with at least 30 "
              "samples, entropy thresholds for numeric features, and features pre-discretized by "
              "Fayyad and Irani's entropy/MDL method for the naive Bayes models in the leaves (Laplace "
              "smoothing added). Plain naive Bayes keeps the 5 quantile bins of the other naive Bayes "
              "benchmarks; CART gets its leaf size as in the LMT benchmark. The first run, with 5 "
              "quantile bins in NBTree too, was superior to naive Bayes but inconclusive against CART.",
    ),
    Benchmark(
        name="fuzzy-knn",
        candidate=("Fuzzy k-NN (k=5)", lambda: scaled(FuzzyKNNClassifier(n_neighbors=5))),
        predecessors={"k-NN (k=5)": lambda: scaled(KNeighborsClassifier(n_neighbors=5))},
        references={"k-NN (k=5, distance-weighted)": lambda: scaled(
            KNeighborsClassifier(n_neighbors=5, weights="distance"))},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Both use 5 neighbours on standardized inputs, as in the DANN benchmark. Fuzzy k-NN "
              "uses the paper's best setting: training memberships from 3 neighbours and m = 2.",
    ),
    Benchmark(
        name="local-mean-knn",
        candidate=("Local mean k-NN (k=5)", lambda: scaled(LocalMeanKNNClassifier(n_neighbors=5))),
        predecessors={"k-NN (k=5)": lambda: scaled(KNeighborsClassifier(n_neighbors=5))},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Standardized inputs and 5 neighbours, as in the DANN benchmark. 5 neighbours per class for the local means.",
    ),
    Benchmark(
        name="pseudo-nn",
        candidate=("Pseudo NN (k=5)", lambda: scaled(PseudoNearestNeighborClassifier(n_neighbors=5))),
        predecessors={"k-NN (k=5)": lambda: scaled(KNeighborsClassifier(n_neighbors=5))},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Standardized inputs and 5 neighbours, as in the DANN benchmark. 5 neighbours per class, weighted 1/i, as in the paper.",
    ),
    Benchmark(
        name="dudani-knn",
        candidate=("Dudani-weighted k-NN (k=5)", lambda: scaled(DistanceWeightedKNNClassifier(n_neighbors=5))),
        predecessors={"k-NN (k=5)": lambda: scaled(KNeighborsClassifier(n_neighbors=5))},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Standardized inputs and 5 neighbours, as in the DANN benchmark. Dudani's linear distance weights over the 5 nearest neighbours.",
    ),
    Benchmark(
        name="adaptive-knn",
        candidate=("Adaptive k-NN (k=5)", lambda: scaled(AdaptiveKNNClassifier(n_neighbors=5))),
        predecessors={"k-NN (k=5)": lambda: scaled(KNeighborsClassifier(n_neighbors=5))},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Standardized inputs and 5 neighbours, as in the DANN benchmark. Distances divided by each training sample's distance to the nearest other-class sample.",
    ),
    Benchmark(
        name="ownn",
        candidate=("OWNN (k=5)", lambda: scaled(OptimallyWeightedNNClassifier(n_neighbors=5))),
        predecessors={"k-NN (k=5)": lambda: scaled(KNeighborsClassifier(n_neighbors=5))},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Standardized inputs and 5 neighbours, as in the DANN benchmark. Samworth's optimal weights over k* neighbours, k* chosen to match the variance of 5-NN.",
    ),
    Benchmark(
        name="rbda",
        candidate=("RBDA (k=20)", lambda: scaled(RBDADetector())),
        predecessors=dict([LOF]),
        suite="adbench-classical",
        metric="roc_auc",
        notes="Standardized inputs; LOF with its default 20 neighbours. 20 neighbours; ranks counted among each point's 1000 nearest.",
    ),
    Benchmark(
        name="waode",
        candidate=("WAODE (5 bins)", lambda: WAODEClassifier(n_bins=5)),
        predecessors={"AODE (5 bins)": lambda: AODEClassifier(n_bins=5)},
        references=dict([NB_5_BINS]),
        suite="pmlb-classification",
        metric="accuracy",
        notes="Both use the same 5-bin quantile discretization and Laplace smoothing. Super-parents "
              "weighted by their mutual information with the class, as in the paper.",
    ),
    Benchmark(
        name="atan",
        candidate=("ATAN (5 bins)", lambda: ATANClassifier(n_bins=5)),
        predecessors={"TAN (5 bins)": lambda: TANClassifier(n_bins=5)},
        references=dict([NB_5_BINS]),
        suite="pmlb-classification",
        metric="accuracy",
        notes="Both use the same 5-bin quantile discretization and Laplace smoothing. ATAN averages "
              "the TANs rooted at every feature of the same dependence tree.",
    ),
    Benchmark(
        name="wanbia",
        candidate=("WANBIA (5 bins)", lambda: WANBIAClassifier(n_bins=5)),
        predecessors=dict([NB_5_BINS]),
        suite="pmlb-classification",
        metric="accuracy",
        notes="Both use the same 5-bin quantile discretization and Laplace smoothing. Feature "
              "weights fitted to the conditional log-likelihood, as in the paper.",
    ),
    Benchmark(
        name="lwnb",
        candidate=("Locally weighted NB (5 bins)", lambda: LocallyWeightedNBClassifier(n_bins=5)),
        predecessors=dict([NB_5_BINS]),
        references={"k-NN (k=5)": lambda: scaled(KNeighborsClassifier(n_neighbors=5))},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Both use the same 5-bin quantile discretization. 50 neighbours with linear distance "
              "weights on [0, 1]-scaled features, as in the paper.",
    ),
    Benchmark(
        name="arc-x4",
        candidate=("Arc-x4 (depth 3)", lambda: ArcX4Classifier(
            DecisionTreeClassifier(max_depth=DEPTH), n_estimators=N_ROUNDS, random_state=0)),
        predecessors=dict([ADABOOST]),
        suite="pmlb-classification",
        metric="accuracy",
        notes="200 depth-3 trees for both. Arc-x4 resamples with probabilities 1 + m^4 and votes "
              "unweighted, as in the paper.",
    ),
    Benchmark(
        name="madaboost",
        candidate=("MadaBoost (depth 3)", lambda: MadaBoostClassifier(
            DecisionTreeClassifier(max_depth=DEPTH), n_estimators=N_ROUNDS, random_state=0)),
        predecessors=dict([ADABOOST]),
        suite="pmlb-binary",
        metric="accuracy",
        notes="200 rounds of depth-3 trees for both. MadaBoost is binary, as in the paper, so it runs "
              "on the binary suite.",
    ),
    Benchmark(
        name="iterated-bagging",
        candidate=("Iterated bagging", lambda: IteratedBaggingRegressor(n_estimators=50, random_state=0)),
        predecessors={"Bagging (200 trees)": lambda: BaggingRegressor(
            DecisionTreeRegressor(), n_estimators=N_TREES, random_state=0)},
        references={"Random forest": lambda: RandomForestRegressor(n_estimators=N_TREES, random_state=0)},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="Unpruned regression trees. Iterated bagging grows 50 trees per stage and stops when "
              "the out-of-bag error rises 10% above its minimum, as in the paper.",
    ),
    Benchmark(
        name="oblique-rf",
        candidate=("Oblique RF (ridge)", lambda: ObliqueRandomForestClassifier(n_estimators=N_TREES,
                                                                              random_state=0)),
        predecessors={"Random forest": lambda: RandomForestClassifier(n_estimators=N_TREES,
                                                                       random_state=0)},
        suite="pmlb-binary",
        metric="accuracy",
        notes="Both grow 200 trees to purity with sqrt(p) features per split. The oblique forest "
              "splits on a ridge regression of the class on those features, penalty chosen by GCV, as "
              "in the paper; the paper studies two classes, so it runs on the binary suite.",
    ),
    Benchmark(
        name="adaptive-enet",
        candidate=("Adaptive elastic net (CV)", lambda: scaled(AdaptiveElasticNetCV(cv=5))),
        predecessors={"ElasticNetCV": lambda: scaled(ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0], cv=5, max_iter=10_000))},
        references={"Adaptive LassoCV": lambda: scaled(AdaptiveLassoCV(cv=5))},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="Both pick the elastic net mixing and penalty by 5-fold CV from the same seven mixings; "
              "the adaptive elastic net then keeps that ridge penalty, picks gamma in {0.5, 1, 2} and the "
              "weighted L1 penalty by 5-fold CV, and rescales by (1 + lam2), as in the paper.",
    ),
    Benchmark(
        name="garrote",
        candidate=("Non-negative garrote (CV)", lambda: scaled(NonNegativeGarroteCV(cv=5))),
        predecessors=dict([LASSO_CV]),
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="Least-squares initial estimates, as in the paper; the garrote budget is chosen by 5-fold CV.",
    ),
    Benchmark(
        name="twin-boost",
        candidate=("Twin boosting (CV)", lambda: scaled(TwinBoostRegressor(cv=5))),
        predecessors={"L2Boost (CV)": lambda: scaled(L2BoostRegressor(cv=5))},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="Componentwise linear least squares, learning rate 0.1, up to 2000 steps; both runs of twin "
              "boosting stopped by 5-fold CV, one after the other, as in the paper.",
    ),
    Benchmark(
        name="pspline-boost",
        candidate=("P-spline boosting (CV)", lambda: scaled(PSplineBoostRegressor(cv=5))),
        predecessors={"P-spline GAM": PSplineGAMRegressor},
        references={"L2Boost (CV)": lambda: scaled(L2BoostRegressor(cv=5))},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="mboost's bbs defaults: cubic P-splines with 20 interior knots and 4 degrees of freedom, "
              "learning rate 0.1; the number of steps (up to 1000) by 5-fold CV.",
    ),
    Benchmark(
        name="gentle-adaboost",
        candidate=("Gentle AdaBoost (depth 3)", lambda: GentleAdaBoostClassifier(
            n_estimators=N_ROUNDS, max_depth=DEPTH, random_state=0)),
        predecessors=dict([ADABOOST]),
        suite="pmlb-binary",
        metric="accuracy",
        notes="200 rounds of depth-3 trees for both, no shrinkage, as in the paper. Gentle AdaBoost is "
              "binary, as in the paper, so it runs on the binary suite.",
    ),
    Benchmark(
        name="hhcart",
        candidate=("HHCART(D)", lambda: HHCARTClassifier(random_state=0)),
        predecessors={"CART (tuned leaf size)": lambda: GridSearchCV(
            DecisionTreeClassifier(random_state=0), {"min_samples_leaf": [1, 5, 10, 20, 50]}, cv=3)},
        suite="pmlb-classification",
        metric="accuracy",
        notes="HHCART reflects along each class's dominant eigenvector, grows on 90% of the training data "
              "and prunes by cost complexity on the other 10% with the 0-SE rule, as in the paper. CART "
              "picks its minimum leaf size by inner 3-fold CV, as in the OC1 benchmark.",
    ),
    Benchmark(
        name="rotboost",
        candidate=("RotBoost (20 x 10, depth 3)", lambda: RotBoostClassifier(
            n_rotations=20, n_boost=10, max_depth=DEPTH, random_state=0)),
        predecessors=dict([ADABOOST]),
        references={"Rotation Forest": lambda: RotationForestClassifier(n_estimators=N_TREES, random_state=0)},
        suite="pmlb-classification",
        metric="accuracy",
        notes="200 depth-3 trees for both: 20 rotations with 10 AdaBoost rounds each for RotBoost, groups "
              "of 3 features as in Rotation Forest.",
    ),
    Benchmark(
        name="selective-nb",
        candidate=("Selective NB (5 bins)", lambda: SelectiveNaiveBayes(n_bins=5)),
        predecessors=dict([NB_5_BINS]),
        suite="pmlb-classification",
        metric="accuracy",
        notes="Same 5-bin discretization. Forward selection by training-set accuracy, as in the paper.",
    ),
    Benchmark(
        name="superparent-tan",
        candidate=("SuperParent TAN (5 bins)", lambda: SuperParentTANClassifier(n_bins=5)),
        predecessors={"TAN (5 bins)": lambda: TANClassifier(n_bins=5)},
        references=dict([NB_5_BINS]),
        suite="pmlb-classification",
        metric="accuracy",
        notes="Same 5-bin discretization and Laplace smoothing; arcs added by leave-one-out accuracy, as "
              "in the paper.",
    ),
    Benchmark(
        name="selective-kdb",
        candidate=("Selective KDB (5 bins)", lambda: SelectiveKDBClassifier(n_bins=5)),
        predecessors={"KDB k=2 (5 bins)": lambda: KDBClassifier(k=2, n_bins=5)},
        references=dict([NB_5_BINS]),
        suite="pmlb-classification",
        metric="accuracy",
        notes="Same 5-bin discretization and Laplace smoothing. k up to 5 and the features chosen by "
              "leave-one-out RMSE, as in the paper; KDB uses k = 2 as in its benchmark.",
    ),
    Benchmark(
        name="aode-le",
        candidate=("AODE-LE (5 bins)", lambda: LazyEliminationAODEClassifier(n_bins=5)),
        predecessors={"AODE (5 bins)": lambda: AODEClassifier(n_bins=5)},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Same 5-bin discretization and Laplace smoothing; specializations trusted from 50 training "
              "samples, the default of the authors' Weka implementation.",
    ),
    Benchmark(
        name="fda",
        candidate=("FDA/MARS", FlexibleDiscriminantAnalysis),
        predecessors={"LDA": LinearDiscriminantAnalysis},
        references={"MDA (tuned)": lambda: GridSearchCV(
            MixtureDiscriminantAnalysis(random_state=0), {"n_subclasses": [1, 2, 3, 5]}, cv=3)},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Additive MARS fitted to each class indicator with its GCV pruning, then optimal scoring, "
              "as in the paper's FDA/MARS.",
    ),
    Benchmark(
        name="forest-rc",
        candidate=("Forest-RC", lambda: ForestRCClassifier(n_estimators=N_TREES, random_state=0)),
        predecessors={"Random forest": lambda: RandomForestClassifier(n_estimators=N_TREES, random_state=0)},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Both grow 200 trees to purity on bootstrap samples. Forest-RC splits on the best of F random "
              "combinations of 3 features, F in {2, 8} chosen by out-of-bag error, as in the paper.",
    ),
    Benchmark(
        name="kncn",
        candidate=("KNCN (k=5)", lambda: scaled(KNCNClassifier(n_neighbors=5))),
        predecessors={"k-NN (k=5)": lambda: scaled(KNeighborsClassifier(n_neighbors=5))},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Standardized inputs and 5 neighbours for both, as in the other k-NN benchmarks.",
    ),
    Benchmark(
        name="hubness-fknn",
        candidate=("h-FNN (k=5)", lambda: scaled(HubnessFuzzyKNNClassifier(n_neighbors=5))),
        predecessors={"k-NN (k=5)": lambda: scaled(KNeighborsClassifier(n_neighbors=5))},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Standardized inputs and 5 neighbours for both. Occurrences counted among the 5 nearest "
              "neighbours, Laplace smoothing 1, and points occurring at most once take their class's "
              "average membership (the paper's global anti-hub estimate).",
    ),
    Benchmark(
        name="modest-adaboost",
        candidate=("Modest AdaBoost (depth 3)", lambda: ModestAdaBoostClassifier(
            n_estimators=N_ROUNDS, max_depth=DEPTH, random_state=0)),
        predecessors=dict([ADABOOST]),
        suite="pmlb-binary",
        metric="accuracy",
        notes="200 rounds of depth-3 trees for both, no shrinkage. Modest AdaBoost is binary, as in "
              "the paper, so it runs on the binary suite, like Gentle AdaBoost.",
    ),
    Benchmark(
        name="gain-ratio-nb",
        candidate=("Gain-ratio weighted NB (5 bins)", lambda: GainRatioWeightedNB(n_bins=5)),
        predecessors=dict([NB_5_BINS]),
        suite="pmlb-classification",
        metric="accuracy",
        notes="Both use the same 5-bin quantile discretization and Laplace smoothing.",
    ),
    Benchmark(
        name="horseshoe",
        candidate=("Horseshoe (posterior mean)", lambda: scaled(HorseshoeRegressor(random_state=0))),
        predecessors=dict([LASSO_CV]),
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="Standardized inputs. 500 burn-in and 1000 kept Gibbs draws; no tuning.",
    ),
    Benchmark(
        name="fastabod",
        candidate=("FastABOD (k=10)", lambda: scaled(FastABODDetector())),
        predecessors=dict([LOF]),
        suite="adbench-classical",
        metric="roc_auc",
        notes="Standardized inputs; FastABOD with 10 neighbours, PyOD's default; LOF with its default 20.",
    ),
    Benchmark(
        name="lssvm",
        candidate=("LS-SVM (LOO C)", lambda: scaled(LSSVMClassifier())),
        predecessors={"SVM (RBF, tuned C)": lambda: GridSearchCV(
            scaled(SVC()), {"svc__C": SVM_C_GRID}, cv=3)},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Standardized inputs and the RBF kernel with gamma = 1 / (n_features * Var(X)) for both. "
              "The SVM picks C from 0.1 to 100 by inner 3-fold CV; the LS-SVM picks its C from 11 "
              "values between 0.01 and 1000 by exact leave-one-out error. Multiclass: one versus one "
              "for the SVM, one versus rest for the LS-SVM.",
    ),
    Benchmark(
        name="logf-logistic",
        candidate=("log-F(1,1) logistic", lambda: scaled(LogFLogisticRegression())),
        predecessors=dict([ML_LOGISTIC]),
        references={"Firth": firth()},
        suite="pmlb-binary",
        metric="brier",
        notes="Features standardized for every model; log-F(1,1) priors on every coefficient "
              "but the intercept, the paper's default.",
    ),
    Benchmark(
        name="ordered-bagging",
        candidate=("Ordered bagging (40 of 200)", lambda: OrderedBaggingClassifier(
            n_estimators=N_TREES, keep_fraction=0.2, random_state=0)),
        predecessors={"Bagging (200 trees)": lambda: BaggingClassifier(
            DecisionTreeClassifier(), n_estimators=N_TREES, random_state=0)},
        suite="pmlb-classification",
        metric="accuracy",
        notes="The same pool of 200 bagged unpruned trees; orientation ordering on the training "
              "data keeps the first 20%, as in the paper.",
    ),
    Benchmark(
        name="model-averaged-nb",
        candidate=("Model-averaged NB (5 bins)", lambda: ModelAveragedNB(n_bins=5)),
        predecessors=dict([NB_5_BINS]),
        references={"Selective NB (5 bins)": lambda: SelectiveNaiveBayes(n_bins=5)},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Both use the same 5-bin quantile discretization and Laplace smoothing; uniform "
              "Dirichlet priors and a prior link probability of 0.5, as in the paper.",
    ),
    Benchmark(
        name="bayesian-lasso",
        candidate=("Bayesian lasso (posterior mean)", lambda: scaled(BayesianLassoRegressor(random_state=0))),
        predecessors=dict([LASSO_CV]),
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="Standardized inputs. 500 burn-in and 1000 kept Gibbs draws; Gamma(1, 1.78) "
              "hyperprior on lambda^2, the paper's.",
    ),
    Benchmark(
        name="dantzig-selector",
        candidate=("Dantzig selector (CV)", lambda: scaled(DantzigSelectorCV(cv=5))),
        predecessors=dict([LASSO_CV]),
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="Standardized inputs; both pick their bound by 5-fold CV over a geometric grid.",
    ),
    Benchmark(
        name="knn-outlier",
        candidate=("k-th NN distance (k=5)", lambda: scaled(KNNDistanceDetector(n_neighbors=5))),
        predecessors=dict([LOF]),
        suite="adbench-classical",
        metric="roc_auc",
        notes="Standardized inputs; distance to the 5th neighbour as the score, PyOD's default k; "
              "LOF with its default 20.",
    ),
    Benchmark(
        name="hbos",
        candidate=("HBOS", lambda: scaled(HBOSDetector())),
        predecessors=dict([LOF]),
        suite="adbench-classical",
        metric="roc_auc",
        notes="Standardized inputs; static histograms with sqrt(n) bins per feature, as in the paper.",
    ),
    Benchmark(
        name="rulefit",
        candidate=("RuleFit", lambda: RuleFitRegressor(random_state=0)),
        predecessors={"Gradient boosting": lambda: GradientBoostingRegressor(random_state=0)},
        references=dict([LASSO_CV]),
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="RuleFit at the paper's defaults: about 2000 rules from boosted trees with 4 leaves on "
              "average, learning rate 0.01 and subsamples of min(n/2, 100 + 6 sqrt(n)); linear terms "
              "winsorized at 2.5%; lasso penalty by 5-fold CV. Gradient boosting at scikit-learn's "
              "defaults (100 depth-3 trees, learning rate 0.1).",
    ),
    Benchmark(
        name="lmkncn",
        candidate=("LMKNCN (k=5)", lambda: scaled(LMKNCNClassifier(n_neighbors=5))),
        predecessors={"k-NN (k=5)": lambda: scaled(KNeighborsClassifier(n_neighbors=5))},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Standardized inputs and 5 neighbours for both, as in the other k-NN benchmarks.",
    ),
    Benchmark(
        name="wilson-editing",
        candidate=("Edited 1-NN (Wilson)", lambda: scaled(EditedNNClassifier())),
        predecessors={"1-NN": lambda: scaled(KNeighborsClassifier(n_neighbors=1))},
        references={"k-NN (k=5)": lambda: scaled(KNeighborsClassifier(n_neighbors=5))},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Standardized inputs. The training set is edited with 3 neighbours and new points are "
              "classified by 1-NN on what remains, as in the paper.",
    ),
    Benchmark(
        name="kernel-fisher",
        candidate=("Kernel Fisher discriminant", lambda: scaled(KernelFisherDiscriminant())),
        predecessors={"SVM (RBF, tuned C)": lambda: GridSearchCV(
            scaled(SVC()), {"svc__C": SVM_C_GRID}, cv=3)},
        suite="pmlb-binary",
        metric="accuracy",
        notes="Standardized inputs and the RBF kernel with gamma = 1 / (n_features * Var(X)) for both. "
              "The SVM picks C from 0.1 to 100 and KFD its ridge from six values by inner 3-fold CV.",
    ),
    Benchmark(
        name="rp-ensemble",
        candidate=("Random projection ensemble (LDA)", lambda: scaled(
            RandomProjectionEnsembleClassifier(random_state=0))),
        predecessors={"LDA": LinearDiscriminantAnalysis},
        suite="pmlb-binary",
        metric="accuracy",
        notes="The paper's settings: 2-dimensional Haar projections, B1 = 500 members each chosen "
              "from B2 = 50 by LDA training error, and the voting threshold fitted on the training data. "
              "Inputs standardized for the ensemble; LDA is invariant to scaling.",
    ),
    Benchmark(
        name="mdl-nb",
        candidate=("Naive Bayes (MDL bins)", MDLDiscretizedNB),
        predecessors=dict([NB_5_BINS]),
        suite="pmlb-classification",
        metric="accuracy",
        notes="Both use Laplace smoothing; only the discretization differs.",
    ),
    Benchmark(
        name="hkb-ridge",
        candidate=("Ridge (HKB penalty)", HKBRidgeRegressor),
        predecessors={"RidgeCV": lambda: scaled(RidgeCV())},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="HKB standardizes the features itself; RidgeCV at scikit-learn's defaults (efficient "
              "leave-one-out over penalties 0.1, 1 and 10) on standardized features.",
    ),
    Benchmark(
        name="stacked-trees",
        candidate=("Stacked regression trees", lambda: StackedTreesRegressor(random_state=0)),
        predecessors=dict([CART_TUNED]),
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="Up to 30 subtrees of one cost-complexity pruning sequence, combined by nonnegative "
              "least squares on 10-fold CV predictions, as in the paper.",
    ),
    Benchmark(
        name="dfe-nb",
        candidate=("DFE naive Bayes (10 bins)", lambda: DFENaiveBayes(n_bins=10)),
        predecessors={"Naive Bayes (10 bins)": binned_nb_10},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Both use the same 10-bin quantile discretization (the paper's 10 bins) and Laplace "
              "smoothing. DFE makes the paper's 4 passes over the training data.",
    ),
    Benchmark(
        name="mlm-khnn",
        candidate=("MLM-KHNN (k=5)", lambda: scaled(MLMKHNNClassifier(n_neighbors=5))),
        predecessors={"k-NN (k=5)": lambda: scaled(KNeighborsClassifier(n_neighbors=5))},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Standardized inputs and 5 neighbours for both, as in the other k-NN benchmarks.",
    ),
    Benchmark(
        name="hellinger-tree",
        candidate=("Hellinger distance tree", HellingerTreeClassifier),
        predecessors={"CART (unpruned, Laplace leaves)": LaplaceCART},
        suite="pmlb-binary",
        metric="auc",
        notes="Both trees are unpruned with Laplace-smoothed leaf probabilities, as in the paper, "
              "which compares with C4.4; only the split criterion differs. ROC AUC of the "
              "predicted probability, the paper's measure.",
    ),
    Benchmark(
        name="fuzzy-svm",
        candidate=("Fuzzy SVM (RBF, tuned C)", lambda: GridSearchCV(
            scaled(FuzzySVC()), {"fuzzysvc__C": SVM_C_GRID}, cv=3)),
        predecessors={"SVM (RBF, tuned C)": lambda: GridSearchCV(
            scaled(SVC()), {"svc__C": SVM_C_GRID}, cv=3)},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Standardized inputs, gamma = 1 / (n_features * Var(X)) and C from 0.1 to 100 by "
              "inner 3-fold CV for both. Memberships fall linearly with the distance to the class "
              "mean, with delta 0.1% of the class radius.",
    ),
    Benchmark(
        name="lawless-wang-ridge",
        candidate=("Ridge (Lawless-Wang penalty)", LawlessWangRidgeRegressor),
        predecessors={"RidgeCV": lambda: scaled(RidgeCV())},
        references={"Ridge (HKB penalty)": HKBRidgeRegressor},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="The closed-form rule scales the features to unit length itself; RidgeCV at "
              "scikit-learn's defaults on standardized features, as for HKB.",
    ),
    Benchmark(
        name="kibria-ridge",
        candidate=("Ridge (Kibria GM penalty)", KibriaRidgeRegressor),
        predecessors={"RidgeCV": lambda: scaled(RidgeCV())},
        references={"Ridge (HKB penalty)": HKBRidgeRegressor},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="The closed-form rule scales the features to unit length itself; RidgeCV at "
              "scikit-learn's defaults on standardized features, as for HKB.",
    ),
    Benchmark(
        name="ivote",
        candidate=("Ivote (bites of 200)", lambda: IvoteClassifier(random_state=0)),
        predecessors={"Bagging (200 trees)": lambda: BaggingClassifier(
            DecisionTreeClassifier(), n_estimators=N_TREES, random_state=0)},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Unpruned trees for both. Ivote uses bites of 200 (the paper's range is 100 to 800), "
              "p = 0.75, and stops when the smoothed out-of-bag error has made no new minimum in "
              "50 trees, keeping the trees up to that minimum (at most 1000).",
    ),
    Benchmark(
        name="weighted-lssvm",
        candidate=("Weighted LS-SVM (LOO C)", lambda: scaled(WeightedLSSVMRegressor())),
        predecessors={"SVR (tuned C)": tuned_svr},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="Standardized inputs and target, RBF kernel with gamma = 1 / (n_features * Var(X)) "
              "for both. The SVR picks C from 0.1 to 100 by inner 3-fold CV; the LS-SVM picks "
              "its C from 0.01 to 1000 by exact leave-one-out error, then reweights once with "
              "Hampel weights (c1 = 2.5, c2 = 3).",
    ),
    Benchmark(
        name="center-based-nn",
        candidate=("Center-based NN", lambda: scaled(CenterBasedNNClassifier())),
        predecessors={"1-NN": lambda: scaled(KNeighborsClassifier(n_neighbors=1))},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Standardized inputs for both; the rule has no parameters, like 1-NN.",
    ),
    Benchmark(
        name="dual-weighted-knn",
        candidate=("Dual-weighted k-NN (k=5)", lambda: scaled(DualWeightedKNNClassifier(n_neighbors=5))),
        predecessors={"k-NN (k=5)": lambda: scaled(KNeighborsClassifier(n_neighbors=5))},
        references={"Dudani-weighted k-NN (k=5)": lambda: scaled(DistanceWeightedKNNClassifier(n_neighbors=5))},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Standardized inputs and 5 neighbours for all, as in the other k-NN benchmarks.",
    ),
    Benchmark(
        name="pnn",
        candidate=("Probabilistic NN (LOO sigma)", lambda: scaled(ProbabilisticNNClassifier())),
        predecessors={"k-NN (tuned k)": knn_classification},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Standardized inputs. The PNN picks its kernel width from 7 multiples (1/8 to 8) of the "
              "mean nearest-neighbour distance by leave-one-out accuracy; k-NN picks k from 1 to 40 "
              "by inner 3-fold CV.",
    ),
    Benchmark(
        name="grnn",
        candidate=("General regression NN (LOO sigma)", lambda: scaled(GeneralRegressionNNRegressor())),
        predecessors={"k-NN (tuned k)": knn_regression},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="Standardized inputs. The GRNN picks its kernel width from 7 multiples (1/8 to 8) of the "
              "mean nearest-neighbour distance by leave-one-out error; k-NN picks k from 3 to 40 by "
              "inner 3-fold CV.",
    ),
    Benchmark(
        name="ks-tree",
        candidate=("Kolmogorov-Smirnov tree", KSTreeClassifier),
        predecessors={"CART (unpruned, Laplace leaves)": LaplaceCART},
        references={"Hellinger distance tree": HellingerTreeClassifier},
        suite="pmlb-binary",
        metric="auc",
        notes="Both trees are unpruned with Laplace-smoothed leaf probabilities; only the split "
              "criterion differs. ROC AUC of the predicted probability.",
    ),
    Benchmark(
        name="cascade",
        candidate=("Cascade (tree over NB)", CascadeGeneralizationClassifier),
        predecessors={"CART (2 per leaf)": lambda: DecisionTreeClassifier(min_samples_leaf=2, random_state=0)},
        references={"Gaussian NB": GaussianNB},
        suite="pmlb-classification",
        metric="accuracy",
        notes="The same tree (at least 2 samples per leaf, as C4.5) for both; the cascade adds the "
              "Gaussian naive Bayes class probabilities as features, as in the paper's C4.5 over "
              "naive Bayes.",
    ),
    Benchmark(
        name="liu",
        candidate=("Liu estimator", LiuRegressor),
        predecessors={"RidgeCV": lambda: scaled(RidgeCV())},
        references={"Ridge (HKB penalty)": HKBRidgeRegressor},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="The Liu estimator scales the features to unit length itself and estimates d in closed "
              "form; RidgeCV at scikit-learn's defaults on standardized features.",
    ),
    Benchmark(
        name="elm-regression",
        candidate=("Regularized ELM (1000 nodes)", lambda: scaled(ELMRegressor(random_state=0))),
        predecessors={"SVR (tuned C)": tuned_svr},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="Standardized inputs and target. The ELM has the paper's 1000 sigmoid nodes and picks C "
              "from 2^-24 to 2^25 by exact leave-one-out error; the SVR picks C from 0.1 to 100 by "
              "inner 3-fold CV.",
    ),
    Benchmark(
        name="output-smearing",
        candidate=("Output smearing (100 trees)", lambda: OutputSmearingRegressor(random_state=0)),
        predecessors={"Bagging (100 trees)": lambda: BaggingRegressor(
            DecisionTreeRegressor(), n_estimators=100, random_state=0)},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="100 maximal trees for both, as in the paper; smearing adds noise with the targets' "
              "standard deviation (outliers beyond 2.5 sd left out of it), bagging resamples.",
    ),
    Benchmark(
        name="dkm-tree",
        candidate=("DKM tree", DKMTreeClassifier),
        predecessors={"CART (entropy, unpruned)": lambda: DecisionTreeClassifier(
            criterion="entropy", random_state=0)},
        suite="pmlb-binary",
        metric="accuracy",
        notes="Both trees grow to pure leaves, as in the paper's C4.5 runs; only the split criterion "
              "differs.",
    ),
    Benchmark(
        name="pet",
        candidate=("C4.4 probability estimation tree", ProbabilityEstimationTreeClassifier),
        predecessors={"CART (tuned leaf size)": lambda: GridSearchCV(
            DecisionTreeClassifier(random_state=0), {"min_samples_leaf": [1, 5, 10, 20, 50]}, cv=3)},
        suite="pmlb-binary",
        metric="auc",
        notes="The paper compares C4.4 with C4.5, which prunes and gives raw leaf frequencies; here the "
              "baseline is CART with its leaf size tuned by inner 3-fold CV, with raw frequencies.",
    ),
    Benchmark(
        name="jackknifed-ridge",
        candidate=("Jackknifed ridge (HKB k)", JackknifedRidgeRegressor),
        predecessors={"RidgeCV": lambda: scaled(RidgeCV())},
        references={"Ridge (HKB penalty)": HKBRidgeRegressor},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="The rule scales the features to unit length itself; RidgeCV at scikit-learn's defaults on standardized features.",
    ),
    Benchmark(
        name="iterative-hkb-ridge",
        candidate=("Ridge (iterated HKB penalty)", IterativeHKBRidgeRegressor),
        predecessors={"RidgeCV": lambda: scaled(RidgeCV())},
        references={"Ridge (HKB penalty)": HKBRidgeRegressor},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="The rule scales the features to unit length itself; RidgeCV at scikit-learn's defaults on standardized features.",
    ),
    Benchmark(
        name="almost-unbiased-liu",
        candidate=("Almost unbiased Liu", AlmostUnbiasedLiuRegressor),
        predecessors={"RidgeCV": lambda: scaled(RidgeCV())},
        references={"Liu estimator": LiuRegressor},
        suite="pmlb-ctr23-regression",
        metric="r2",
        notes="The rule scales the features to unit length itself; RidgeCV at scikit-learn's defaults on standardized features.",
    ),
    Benchmark(
        name="lmpnn",
        candidate=("LMPNN (k=5)", lambda: scaled(LMPNNClassifier(n_neighbors=5))),
        predecessors={"k-NN (k=5)": lambda: scaled(KNeighborsClassifier(n_neighbors=5))},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Standardized inputs and 5 neighbours for both, as in the other k-NN benchmarks.",
    ),
    Benchmark(
        name="lmkhncn",
        candidate=("LMKHNCN (k=5)", lambda: scaled(LMKHNCNClassifier(n_neighbors=5))),
        predecessors={"k-NN (k=5)": lambda: scaled(KNeighborsClassifier(n_neighbors=5))},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Standardized inputs and 5 neighbours for both, as in the other k-NN benchmarks.",
    ),
    Benchmark(
        name="tree-weighted-nb",
        candidate=("Tree-weighted Gaussian NB", lambda: TreeWeightedNB(random_state=0)),
        predecessors={"Gaussian NB": GaussianNB},
        suite="pmlb-classification",
        metric="accuracy",
        notes="Gaussian densities for both, as the paper's naive Bayes uses for numeric features; "
              "weights from 10 unpruned trees on 50% bootstrap samples, the paper's defaults.",
    ),
    Benchmark(
        name="ridge-logistic",
        candidate=("Ridge logistic (Schaefer k)", lambda: scaled(RidgeLogisticRegression())),
        predecessors=dict([ML_LOGISTIC]),
        suite="pmlb-binary",
        metric="brier",
        notes="Features standardized for both; the ridge step uses k = p / ||beta_ML||^2 and leaves "
              "the intercept unpenalized.",
    ),
]


BY_NAME = {b.name: b for b in BENCHMARKS}

# Public estimators whose benchmark is another estimator's, with the reason.
COVERED_BY = {
    "RelaxedLasso": "relaxed-lasso: RelaxedLassoCV is RelaxedLasso with (alpha, phi) chosen by CV",
    "AdaptiveLasso": "adaptive-lasso: AdaptiveLassoCV is AdaptiveLasso with (alpha, gamma) chosen by CV",
    "NonconvexPenaltyRegression": "mcp, scad: NonconvexPenaltyRegressionCV is it with alpha chosen by CV",
}


# Standard methods, for the leaderboards only. They are what a practitioner
# would reach for first, with scikit-learn's defaults (200 trees for the
# forests, like the benchmarks above); none of them affects the gate. Labels
# and settings shared with a benchmark's baseline are reused, so those
# scores come from the cache and the model appears once in a leaderboard.
def standards(suite, metric, models):
    (first, *rest) = models.items()
    return Benchmark(name=f"standards-{suite}", candidate=first, predecessors={}, references=dict(rest),
                     suite=suite, metric=metric,
                     notes="Standard methods with default settings, shown in the leaderboards only.")


STANDARDS = [
    standards("pmlb-ctr23-regression", "r2", {
        "Linear regression": lambda: scaled(LinearRegression()),
        "RidgeCV": lambda: scaled(RidgeCV()),
        "CART": lambda: DecisionTreeRegressor(random_state=0),
        "k-NN (k=5)": lambda: scaled(KNeighborsRegressor()),
        "SVR (RBF)": svr,
        "Random forest": lambda: RandomForestRegressor(n_estimators=N_TREES, random_state=0),
        "Extra trees": lambda: ExtraTreesRegressor(n_estimators=N_TREES, random_state=0),
        "Gradient boosting": lambda: GradientBoostingRegressor(random_state=0),
        "Histogram gradient boosting": lambda: HistGradientBoostingRegressor(random_state=0),
    }),
    standards("pmlb-classification", "accuracy", {
        "Ridge logistic (C=1)": lambda: scaled(LogisticRegression(max_iter=10_000)),
        "LDA": LinearDiscriminantAnalysis,
        "Gaussian NB": GaussianNB,
        "CART": lambda: DecisionTreeClassifier(random_state=0),
        "k-NN (k=5)": lambda: scaled(KNeighborsClassifier(n_neighbors=5)),
        "SVM (RBF)": lambda: scaled(SVC()),
        "Random forest": lambda: RandomForestClassifier(n_estimators=N_TREES, random_state=0),
        "Extra trees": lambda: ExtraTreesClassifier(n_estimators=N_TREES, random_state=0),
        "Gradient boosting (depth 3)": lambda: GradientBoostingClassifier(
            n_estimators=N_ROUNDS, max_depth=DEPTH, random_state=0),
        "Histogram gradient boosting": lambda: HistGradientBoostingClassifier(random_state=0),
    }),
    standards("pmlb-binary", "brier", {
        "Ridge logistic (C=1)": lambda: scaled(LogisticRegression(max_iter=10_000)),
        "Gaussian NB": GaussianNB,
        "CART": lambda: DecisionTreeClassifier(random_state=0),
        "k-NN (k=5)": lambda: scaled(KNeighborsClassifier(n_neighbors=5)),
        "Random forest": lambda: RandomForestClassifier(n_estimators=N_TREES, random_state=0),
        "Extra trees": lambda: ExtraTreesClassifier(n_estimators=N_TREES, random_state=0),
        "Gradient boosting (depth 3)": lambda: GradientBoostingClassifier(
            n_estimators=N_ROUNDS, max_depth=DEPTH, random_state=0),
        "Histogram gradient boosting": lambda: HistGradientBoostingClassifier(random_state=0),
    }),
    standards("adbench-classical", "roc_auc", {
        "Isolation Forest": ISOLATION_FOREST[1],
        "LOF": LOF[1],
        "One-class SVM": lambda: scaled(OneClassSVM()),
        "KDE (Scott)": lambda: scaled(KernelDensity(bandwidth="scott")),
    }),
]
