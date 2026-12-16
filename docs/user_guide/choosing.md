# Choosing an estimator

Start from the model you would use anyway, then look up its aspective
variants. Every variant here was shown on public benchmarks to be at least
as good as the vanilla model (see [Benchmarks](../benchmarks.md)); the
*Verdict* column says whether it was also significantly better.

## Classification

| If you would use | Try | When it helps | Verdict |
|---|---|---|---|
| LDA or QDA | [`RegularizedDiscriminantAnalysis`][aspective.discriminant_analysis.RegularizedDiscriminantAnalysis] | Few samples per class relative to the number of features; tune `lam` and `gamma` between LDA, QDA and a ridge-like identity | non-inferior |
| LDA | [`MixtureDiscriminantAnalysis`][aspective.discriminant_analysis.MixtureDiscriminantAnalysis] | Classes made of several clusters, so a single centroid per class is too coarse | non-inferior |
| LDA | [`FlexibleDiscriminantAnalysis`][aspective.discriminant_analysis.FlexibleDiscriminantAnalysis] | Class boundaries that bend: LDA's optimal scoring with an additive MARS fit in place of linear regression | superior |
| Naive Bayes | [`AODEClassifier`][aspective.naive_bayes.AODEClassifier] | The default upgrade: no structure search, no tuning, and much of the bias of the independence assumption removed | superior |
| Naive Bayes | [`A2DEClassifier`][aspective.naive_bayes.A2DEClassifier] | Thousands of rows or more; lower bias than AODE, at a cost that grows with the square of the number of features | superior |
| Naive Bayes | [`TANClassifier`][aspective.naive_bayes.TANClassifier], [`KDBClassifier`][aspective.naive_bayes.KDBClassifier] | Correlated features and one readable dependency structure rather than an average of many; KDB's `k` sets how many parents each feature may have and needs more data | superior |
| KDB | [`SelectiveKDBClassifier`][aspective.naive_bayes.SelectiveKDBClassifier] | No good choice of `k` or of the features to use: both are picked by leave-one-out error in one extra pass | superior |
| AODE | [`WAODEClassifier`][aspective.naive_bayes.WAODEClassifier] | Features that differ much in how much they say about the class: each one-dependence model is weighted by its super-parent's mutual information with the class | non-inferior |
| AODE | [`LazyEliminationAODEClassifier`][aspective.naive_bayes.LazyEliminationAODEClassifier] | Redundant or derived features: at prediction time, a value that generalizes another value of the query is dropped | non-inferior |
| TAN | [`ATANClassifier`][aspective.naive_bayes.ATANClassifier] | You need class probabilities: the TANs rooted at every feature are averaged, so no arbitrary root changes the model | superior |
| TAN | [`SuperParentTANClassifier`][aspective.naive_bayes.SuperParentTANClassifier] | Only the dependencies that improve accuracy should be kept: arcs are added greedily by leave-one-out accuracy | non-inferior |
| Naive Bayes | [`WANBIAClassifier`][aspective.naive_bayes.WANBIAClassifier] | Redundant or irrelevant features: one weight per feature, fitted to the conditional likelihood, stops correlated features from being counted several times | superior |
| Naive Bayes | [`LocallyWeightedNBClassifier`][aspective.naive_bayes.LocallyWeightedNBClassifier] | Larger data where the dependence between features changes across the feature space: a naive Bayes model is fitted to each query's 50 nearest neighbours | superior |
| Naive Bayes | [`GainRatioWeightedNB`][aspective.naive_bayes.GainRatioWeightedNB] | Features that differ much in relevance: each is weighted by its gain ratio, in closed form | non-inferior |
| Naive Bayes | [`ModelAveragedNB`][aspective.naive_bayes.ModelAveragedNB] | Irrelevant features without a search: the exact average over all 2^p feature subsets, in closed form at the cost of one naive Bayes | non-inferior |
| Naive Bayes | [`MDLDiscretizedNB`][aspective.naive_bayes.MDLDiscretizedNB] | Numeric features that separate the classes at different places: bins follow the class boundaries, and uninformative features get one bin | superior |
| Naive Bayes | [`DFENaiveBayes`][aspective.naive_bayes.DFENaiveBayes] | Redundant or dependent features: counts are learned by adding each training instance only as much as the model still misclassifies it | superior |
| Gaussian naive Bayes | [`TreeWeightedNB`][aspective.naive_bayes.TreeWeightedNB] | Redundant or irrelevant features: each feature's density is weighted by how high bagged trees test it | superior |
| Naive Bayes | [`SelectiveNaiveBayes`][aspective.naive_bayes.SelectiveNaiveBayes] | Redundant or irrelevant features: forward selection keeps only the features that improve accuracy | superior |
| Naive Bayes | [`HiddenNaiveBayesClassifier`][aspective.naive_bayes.HiddenNaiveBayesClassifier] | Correlated features and one model with AODE's table sizes; each feature's hidden parent weights the others by conditional mutual information | superior |
| Naive Bayes or CART | [`NBTreeClassifier`][aspective.naive_bayes.NBTreeClassifier] | Larger data where naive Bayes stops improving: a tree splits only where that helps naive Bayes, and every leaf still uses all features | superior to naive Bayes, non-inferior to CART |
| Gaussian naive Bayes | [`FlexibleNaiveBayes`][aspective.naive_bayes.FlexibleNaiveBayes] | Continuous features that are skewed or multimodal, which a single Gaussian per class fits badly | superior |
| k-NN | [`DANNClassifier`][aspective.neighbors.DANNClassifier] | Irrelevant or noisy directions near the class boundary that a round neighbourhood wastes neighbours on | non-inferior |
| k-NN | [`FuzzyKNNClassifier`][aspective.neighbors.FuzzyKNNClassifier] | Overlapping classes or noisy labels: a training sample surrounded by another class counts less for its own, and the output is a graded class membership | non-inferior |
| k-NN | [`LocalMeanKNNClassifier`][aspective.neighbors.LocalMeanKNNClassifier] | Few training samples or outliers among them: each class votes with the mean of its own k nearest samples | superior |
| k-NN | [`PseudoNearestNeighborClassifier`][aspective.neighbors.PseudoNearestNeighborClassifier] | Imbalanced classes: every class contributes k neighbours, weighted by rank | superior |
| k-NN | [`DistanceWeightedKNNClassifier`][aspective.neighbors.DistanceWeightedKNNClassifier] | Nearer neighbours should count more, with weights falling linearly to the k-th | non-inferior |
| k-NN | [`AdaptiveKNNClassifier`][aspective.neighbors.AdaptiveKNNClassifier] | Noisy labels or varying class density: distances are scaled by each sample's distance to the other class | non-inferior |
| k-NN | [`OptimallyWeightedNNClassifier`][aspective.neighbors.OptimallyWeightedNNClassifier] | The same neighbourhood as k-NN with the asymptotically optimal vote weights | non-inferior |
| k-NN | [`KNCNClassifier`][aspective.neighbors.KNCNClassifier] | Small training sets or interleaved classes: neighbours are chosen so their centroid is nearest the query, so they surround it instead of crowding on one side | superior |
| k-NN | [`HubnessFuzzyKNNClassifier`][aspective.neighbors.HubnessFuzzyKNNClassifier] | Many features, where a few training points are among almost everyone's neighbours: each votes with the class shares it showed as a neighbour in training | non-inferior |
| 1-NN | [`EditedNNClassifier`][aspective.neighbors.EditedNNClassifier] | Noisy labels or overlapping classes: training points that their 3 neighbours misclassify are removed before 1-NN | non-inferior |
| k-NN | [`LMKNCNClassifier`][aspective.neighbors.LMKNCNClassifier] | Small training sets or interleaved classes: each class votes with the mean of its k nearest centroid neighbours, which surround the query | superior |
| k-NN | [`MLMKHNNClassifier`][aspective.neighbors.MLMKHNNClassifier] | Small training sets or an uncertain k: each class is scored by the harmonic mean of the distances to its local means of 1 to k neighbours | superior |
| k-NN regression | [`GeneralRegressionNNRegressor`][aspective.neighbors.GeneralRegressionNNRegressor] | A smooth kernel-weighted mean of all targets, with the one kernel width chosen by leave-one-out error | non-inferior |
| k-NN | [`ProbabilisticNNClassifier`][aspective.neighbors.ProbabilisticNNClassifier] | Class probabilities from Gaussian Parzen densities, with the one kernel width chosen by leave-one-out accuracy | superior |
| k-NN | [`DualWeightedKNNClassifier`][aspective.neighbors.DualWeightedKNNClassifier] | Large or untuned k: neighbours vote with dual distance weights that fall faster than Dudani's | non-inferior |
| 1-NN | [`CenterBasedNNClassifier`][aspective.neighbors.CenterBasedNNClassifier] | Few samples per class: the nearest line through a training sample and its class centre decides, which fills in each class around its centre | non-inferior |
| k-NN | [`LMKHNCNClassifier`][aspective.neighbors.LMKHNCNClassifier] | Interleaved classes or an uncertain k: harmonic mean of distances to local means of centroid neighbours | superior |
| k-NN | [`LMPNNClassifier`][aspective.neighbors.LMPNNClassifier] | Small training sets or outlying neighbours: weighted distances to the local means of 1 to k neighbours | non-inferior |
| Random forest | [`RotationForestClassifier`][aspective.ensemble.RotationForestClassifier] | Continuous features with informative linear combinations, where axis-parallel splits need many cuts | non-inferior |
| Random forest (binary) | [`ObliqueRandomForestClassifier`][aspective.ensemble.ObliqueRandomForestClassifier] | Correlated features whose combinations separate the classes: each split is a ridge regression on the node's random feature subset, not a single feature | non-inferior |
| Random forest | [`ForestRCClassifier`][aspective.ensemble.ForestRCClassifier] | Few informative features, each weak alone: splits on random linear combinations of three features give the forest more diverse trees | non-inferior |
| Bagging | [`OrderedBaggingClassifier`][aspective.ensemble.OrderedBaggingClassifier] | A smaller, faster bagging ensemble: the fifth of a 200-tree pool whose trees best complement each other on the training data | non-inferior |
| LDA | [`RandomProjectionEnsembleClassifier`][aspective.ensemble.RandomProjectionEnsembleClassifier] | Many features or non-Gaussian classes: LDA in 500 two-dimensional projections, each the best of 50 random ones, with a fitted voting threshold | non-inferior |
| Bagging | [`IvoteClassifier`][aspective.ensemble.IvoteClassifier] | Large data sets: unpruned trees on small importance-sampled bites, stopped by the out-of-bag error | non-inferior |
| CART | [`CascadeGeneralizationClassifier`][aspective.ensemble.CascadeGeneralizationClassifier] | Many weakly informative features: a tree that can also split on the naive Bayes class probabilities | non-inferior |
| AdaBoost | [`LogitBoostClassifier`][aspective.ensemble.LogitBoostClassifier] | Noisy labels, or when you need class probabilities; AdaBoost's exponential loss overreacts to misclassified points | non-inferior |
| AdaBoost | [`GentleAdaBoostClassifier`][aspective.ensemble.GentleAdaBoostClassifier] | Two classes, when you want bounded, stable boosting steps and a score that estimates half the log-odds | non-inferior |
| AdaBoost (binary) | [`ModestAdaBoostClassifier`][aspective.ensemble.ModestAdaBoostClassifier] | Noisy labels: each tree's leaf votes are discounted where the ensemble already classifies well, so late rounds make small corrections | non-inferior |
| AdaBoost | [`MultiBoostClassifier`][aspective.ensemble.MultiBoostClassifier] | AdaBoost's variance is the problem; MultiBoost adds wagging to cut it while keeping boosting's bias reduction | non-inferior |
| AdaBoost | [`ArcX4Classifier`][aspective.ensemble.ArcX4Classifier] | A simpler reweighting: resample with probability growing in each point's past mistakes and take an unweighted vote | non-inferior |
| AdaBoost (binary) | [`MadaBoostClassifier`][aspective.ensemble.MadaBoostClassifier] | Label noise: sample weights are capped at their starting value, so mislabeled points cannot take over | non-inferior |
| AdaBoost | [`RotBoostClassifier`][aspective.ensemble.RotBoostClassifier] | Correlated features: each AdaBoost run sees the data through a different random PCA rotation, and their probabilities are averaged | superior |
| CART or logistic regression | [`LogisticModelTreeClassifier`][aspective.tree.LogisticModelTreeClassifier] | Classes separated by different linear boundaries in different regions; one readable tree with a logistic model in each leaf | superior |
| CART | [`HHCARTClassifier`][aspective.tree.HHCARTClassifier] | Class boundaries along feature combinations: each split is axis-parallel after a Householder reflection onto a class's main direction | non-inferior |
| Logistic regression | [`FirthLogisticRegression`][aspective.linear_model.FirthLogisticRegression] | Small samples, rare events or complete separation, where maximum likelihood is biased or diverges | non-inferior |
| Logistic regression | [`CauchyLogisticRegression`][aspective.linear_model.CauchyLogisticRegression] | A default weakly informative prior that keeps coefficients finite under separation and stabilizes small samples | superior |
| Logistic regression | [`LogFLogisticRegression`][aspective.linear_model.LogFLogisticRegression] | Sparse data or separation with the intercept left unpenalized: log-F(1,1) priors, fitted as maximum likelihood on one pseudo-record per coefficient | superior |
| SVM (RBF) | [`LSSVMClassifier`][aspective.svm.LSSVMClassifier] | Small and medium data where C should be chosen exactly: one linear solve per C and closed-form leave-one-out error, instead of refits | non-inferior |
| SVM | [`KernelFisherDiscriminant`][aspective.svm.KernelFisherDiscriminant] | A closed-form kernel classifier: Fisher's discriminant in the RBF feature space, with its ridge chosen by CV | non-inferior |
| SVR | [`WeightedLSSVMRegressor`][aspective.svm.WeightedLSSVMRegressor] | Outlying targets: an LS-SVM fit reweighted once with Hampel weights of its residuals | superior |
| SVM | [`FuzzySVC`][aspective.svm.FuzzySVC] | Outliers or label noise far from the class centres: each point's penalty C is scaled down with its distance to its class mean | non-inferior |

## Regression

| If you would use | Try | When it helps | Verdict |
|---|---|---|---|
| Lasso | [`RelaxedLasso`][aspective.linear_model.RelaxedLasso], [`RelaxedLassoCV`][aspective.linear_model.RelaxedLassoCV] | You need a sparse model whose selected coefficients are not over-shrunk | non-inferior |
| Lasso | [`AdaptiveLasso`][aspective.linear_model.AdaptiveLasso], [`AdaptiveLassoCV`][aspective.linear_model.AdaptiveLassoCV] | Consistent variable selection with less shrinkage of large effects (the oracle property) | non-inferior |
| Elastic net | [`AdaptiveElasticNetCV`][aspective.linear_model.AdaptiveElasticNetCV] | Correlated features and a sparse truth: the elastic net's grouping with the adaptive lasso's oracle weights | non-inferior |
| Lasso | [`NonNegativeGarroteCV`][aspective.linear_model.NonNegativeGarroteCV] | Shrink least-squares coefficients toward zero without changing their signs, when n is well above p | non-inferior |
| Lasso | [`NonconvexPenaltyRegression`][aspective.linear_model.NonconvexPenaltyRegression], [`NonconvexPenaltyRegressionCV`][aspective.linear_model.NonconvexPenaltyRegressionCV] | MCP or SCAD: nearly unbiased estimates of large coefficients and fewer noise variables | non-inferior |
| Lasso | [`Bolasso`][aspective.linear_model.Bolasso] | Variable selection that holds up under correlated features, by keeping only variables chosen on every bootstrap replicate | non-inferior |
| Lasso | [`HorseshoeRegressor`][aspective.linear_model.HorseshoeRegressor] | A few large effects among many negligible ones and no penalty to tune: the horseshoe prior shrinks noise to zero and leaves large effects nearly untouched | non-inferior |
| Lasso | [`BayesianLassoRegressor`][aspective.linear_model.BayesianLassoRegressor] | The lasso's Laplace prior with no penalty to tune: the posterior is sampled by Gibbs and the penalty gets a hyperprior | non-inferior |
| Lasso | [`DantzigSelectorCV`][aspective.linear_model.DantzigSelectorCV] | Many features relative to samples: the smallest l1 norm whose residual is nearly uncorrelated with every feature, a linear program | non-inferior |
| Ridge regression | [`HKBRidgeRegressor`][aspective.linear_model.HKBRidgeRegressor] | A ridge penalty in closed form from the least-squares fit, with no grid or cross-validation | non-inferior |
| Ridge regression | [`KibriaRidgeRegressor`][aspective.linear_model.KibriaRidgeRegressor] | A ridge penalty in closed form from the geometric mean of the per-component optimal penalties | non-inferior |
| SVR | [`ELMRegressor`][aspective.linear_model.ELMRegressor] | Larger data sets: ridge regression on 1000 random sigmoid features, no n x n kernel matrix | superior |
| Ridge regression | [`LiuRegressor`][aspective.linear_model.LiuRegressor] | A closed-form shrinkage linear in its parameter, for strongly correlated features | non-inferior |
| Ridge regression | [`AlmostUnbiasedLiuRegressor`][aspective.linear_model.AlmostUnbiasedLiuRegressor] | Liu's shrinkage with most of its bias removed, in closed form | non-inferior |
| Ridge regression | [`IterativeHKBRidgeRegressor`][aspective.linear_model.IterativeHKBRidgeRegressor] | The HKB ridge penalty iterated to a fixed point, for strong collinearity | superior |
| Ridge regression | [`JackknifedRidgeRegressor`][aspective.linear_model.JackknifedRidgeRegressor] | A ridge with most of its bias removed by the jackknife, with the HKB penalty | non-inferior |
| Ridge regression | [`LawlessWangRidgeRegressor`][aspective.linear_model.LawlessWangRidgeRegressor] | A ridge penalty in closed form that weights each canonical coefficient by its eigenvalue, for strongly correlated features | non-inferior |
| Lasso | [`L2BoostRegressor`][aspective.linear_model.L2BoostRegressor] | Smoother coefficient paths than the lasso when features are strongly correlated | non-inferior |
| L2 boosting | [`TwinBoostRegressor`][aspective.linear_model.TwinBoostRegressor] | Sparse signals: a second boosting run, steered by the first, selects fewer noise features | non-inferior |
| Linear regression or CART | [`MARSRegressor`][aspective.linear_model.MARSRegressor] | Nonlinear effects and interactions, with a model you can still read term by term | superior |
| Linear regression | [`PSplineGAMRegressor`][aspective.linear_model.PSplineGAMRegressor] | Smooth nonlinear effects, one readable curve per feature | non-inferior |
| P-spline GAM | [`PSplineBoostRegressor`][aspective.linear_model.PSplineBoostRegressor] | Many features of which only some matter: component-wise boosting selects and smooths them at once | non-inferior |
| CART | [`M5ModelTreeRegressor`][aspective.tree.M5ModelTreeRegressor] | Piecewise-linear trends that a constant-leaf tree approximates by a staircase | superior |
| CART | [`StackedTreesRegressor`][aspective.tree.StackedTreesRegressor] | Instead of the one pruned subtree CART keeps, a nonnegative combination of the subtrees of different sizes, fitted on CV predictions | non-inferior |
| CART | [`HellingerTreeClassifier`][aspective.tree.HellingerTreeClassifier] | Imbalanced binary classes ranked by ROC AUC: splits on the Hellinger distance, which ignores the class priors | superior |
| CART | [`KSTreeClassifier`][aspective.tree.KSTreeClassifier] | Imbalanced binary classes ranked by ROC AUC: splits where the two class distributions differ most (Kolmogorov-Smirnov) | non-inferior |
| CART | [`ProbabilityEstimationTreeClassifier`][aspective.tree.ProbabilityEstimationTreeClassifier] | Ranking by a single tree's probabilities: unpruned, with Laplace-corrected leaves (C4.4) | non-inferior |
| CART | [`DKMTreeClassifier`][aspective.tree.DKMTreeClassifier] | Binary problems: splits by the impurity 2 sqrt(q(1 - q)), which boosting theory favours over entropy | non-inferior |
| k-NN regression | [`LoessRegressor`][aspective.neighbors.LoessRegressor] | Smooth signals, especially near the edges of the data where neighbour averages are biased | superior |
| Random forest | [`LocalLinearForestRegressor`][aspective.ensemble.LocalLinearForestRegressor] | Smooth signals and extrapolation toward the edges of the data, where averaging forests are biased | non-inferior |
| Bagging | [`IteratedBaggingRegressor`][aspective.ensemble.IteratedBaggingRegressor] | Bagged trees that are biased: later stages fit the out-of-bag residuals of earlier ones, and stop once out-of-bag error rises | non-inferior |
| Gradient boosting | [`RuleFitRegressor`][aspective.ensemble.RuleFitRegressor] | A model you can read: a sparse set of if-then rules from boosted trees plus linear terms, selected by the lasso | superior |
| Support vector regression | [`RelevanceVectorRegressor`][aspective.svm.RelevanceVectorRegressor] | A sparse kernel model with no `C` or `epsilon` to tune, and a predictive standard deviation for every prediction | non-inferior |

## Anomaly detection

| If you would use | Try | When it helps | Verdict |
|---|---|---|---|
| Isolation Forest | [`ExtendedIsolationForestDetector`][aspective.anomaly.ExtendedIsolationForestDetector] | Clusters that are not axis-aligned, where axis-parallel cuts leave "ghost" regions of low scores | non-inferior |
| Isolation Forest or the k-NN detector | [`LeSiNNDetector`][aspective.anomaly.LeSiNNDetector] | Large data or clustered outliers that mask each other; tiny random subsamples make it fast and robust | non-inferior |
| LOF | [`RBDADetector`][aspective.anomaly.RBDADetector] | Clusters of different density next to each other: ranks among the neighbours' lists replace distances | non-inferior |
| LOF | [`FastABODDetector`][aspective.anomaly.FastABODDetector] | Many features, where distances lose contrast: angles to the nearest neighbours vary little for an outlier | non-inferior |
| LOF | [`KNNDistanceDetector`][aspective.anomaly.KNNDistanceDetector] | A simple, strong default for global outliers: the score is the distance to the k-th nearest neighbour | superior |
| LOF | [`HBOSDetector`][aspective.anomaly.HBOSDetector] | Large data where speed matters: one histogram per feature, so fitting and scoring take linear time; features are treated as independent | superior |
| Isolation Forest or subspace detectors | [`RSHashDetector`][aspective.anomaly.RSHashDetector] | Outliers that show up only in some feature subsets; linear time with randomized subspace grids | non-inferior |
