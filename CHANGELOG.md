# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- 28 estimators across `discriminant_analysis`, `naive_bayes`, `neighbors`,
  `ensemble`, `tree`, `linear_model` and `anomaly`, each with the paper it
  comes from and each passing the benchmark gate in `bench/`.
- Ruff lint and format checks, test coverage reported to Codecov, CI on
  Python 3.10 to 3.14 with and without PyOD, and a wheel build check.
- Documentation site at https://oliverhennhoefer.github.io/aspective/ with a
  quickstart, a guide to choosing an estimator, the benchmark protocol and an
  API reference built from the docstrings. Every Python example in the docs
  and the README runs as a test.
- Release workflow: pushing a `v*` tag checks, builds and publishes to PyPI
  through trusted publishing. The version now lives only in
  `aspective.__version__`.
- Contributor guide, citation file, security policy, and issue and pull
  request templates.
- The regression benchmarks now run on 52 datasets: the 31 from PMLB plus
  the 21 OpenML-CTR23 datasets that meet the suite rule. `RESULTS.md` has
  per-suite leaderboards that rank every model, including standard methods
  with default settings (`uv run aspective-bench standards`).
- `svm.RelevanceVectorRegressor`, the relevance vector machine (Tipping,
  JMLR 2001) fitted with Tipping and Faul's fast marginal likelihood
  algorithm. It is non-inferior to an RBF SVR with tuned C on the 52
  regression datasets, with no C or epsilon to tune, and gives a predictive
  standard deviation.
- `ensemble.GentleAdaBoostClassifier`, Gentle AdaBoost (Friedman, Hastie
  and Tibshirani, Annals of Statistics 2000), whose bounded Newton steps
  are non-inferior to AdaBoost on the 31 binary datasets.
- `tree.LogisticModelTreeClassifier`, logistic model trees (Landwehr, Hall
  and Frank, Machine Learning 2005): one pruned tree with a LogitBoost
  logistic model in each leaf. It is significantly better than both tuned
  CART and logistic regression on the 68 classification datasets.
- `naive_bayes.NBTreeClassifier`, NBTree (Kohavi, KDD 1996): a decision tree
  that splits only where it improves the cross-validated accuracy of the
  naive Bayes classifiers in its leaves. It is significantly better than
  naive Bayes and non-inferior to tuned CART on the 68 classification
  datasets.
- `neighbors.FuzzyKNNClassifier`, fuzzy k-NN (Keller, Gray & Givens, IEEE
  TSMC 1985): neighbours vote with class memberships learned from their own
  neighbourhoods, weighted by inverse squared distance. It is non-inferior
  to k-NN with the same 5 neighbours on the 68 classification datasets and
  gives graded class memberships.
- Five k-NN classifiers, each compared with k-NN at the same 5 neighbours
  on the 68 classification datasets: `neighbors.LocalMeanKNNClassifier`
  (Mitani & Hamamoto 2006) and `neighbors.PseudoNearestNeighborClassifier`
  (Zeng, Yang & Zhao 2009) are significantly better;
  `neighbors.DistanceWeightedKNNClassifier` (Dudani 1976),
  `neighbors.AdaptiveKNNClassifier` (Wang, Neskovic & Cooper 2007) and
  `neighbors.OptimallyWeightedNNClassifier` (Samworth 2012) are
  non-inferior.
- `anomaly.RBDADetector`, rank-based outlier detection (Huang, Mehrotra &
  Mohan 2013), non-inferior to LOF on the 46 anomaly datasets.
- Four naive Bayes variants on the 68 classification datasets, all with
  5-bin discretization: `naive_bayes.WANBIAClassifier` (Zaidi et al., JMLR
  2013) and `naive_bayes.LocallyWeightedNBClassifier` (Frank, Hall &
  Pfahringer, UAI 2003) are significantly better than naive Bayes;
  `naive_bayes.ATANClassifier` (Jiang et al. 2012) is significantly better
  than TAN; `naive_bayes.WAODEClassifier` (Jiang & Zhang 2006) is
  non-inferior to AODE.
- Three ensembles: `ensemble.ArcX4Classifier` (Breiman, Annals of
  Statistics 1998) and `ensemble.MadaBoostClassifier` (Domingo & Watanabe,
  COLT 2000) are non-inferior to AdaBoost with depth-3 trees;
  `ensemble.ObliqueRandomForestClassifier` (Menze et al., ECML PKDD 2011)
  with ridge splits is non-inferior to a random forest on the 31 binary
  datasets; `ensemble.IteratedBaggingRegressor` (Breiman, Machine Learning
  2001) is non-inferior to bagging on the 52 regression datasets.
- Three sparse linear models on the 52 regression datasets:
  `linear_model.AdaptiveElasticNetCV` (Zou & Zhang, Annals of Statistics
  2009) is non-inferior to the elastic net, `linear_model.NonNegativeGarroteCV`
  (Breiman, Technometrics 1995) to the lasso, and
  `linear_model.TwinBoostRegressor` (Bühlmann & Hothorn, Statistics and
  Computing 2010) to L2 boosting.
- `linear_model.PSplineBoostRegressor`, component-wise P-spline boosting
  (Schmid & Hothorn, CSDA 2008), non-inferior to the P-spline GAM on the 52
  regression datasets.
- Seventh wave, on the 68 classification datasets. Significantly better
  than their baselines: `discriminant_analysis.FlexibleDiscriminantAnalysis`
  (FDA/MARS, Hastie, Tibshirani & Buja, JASA 1994) than LDA,
  `naive_bayes.SelectiveNaiveBayes` (Langley & Sage, UAI 1994) than naive
  Bayes, `naive_bayes.SelectiveKDBClassifier` (Martínez et al., JMLR 2016)
  than KDB, and `ensemble.RotBoostClassifier` (Zhang & Zhang, Pattern
  Recognition Letters 2008) than AdaBoost. Non-inferior:
  `naive_bayes.SuperParentTANClassifier` (Keogh & Pazzani 2002) to TAN,
  `naive_bayes.LazyEliminationAODEClassifier` (Zheng & Webb, ICML 2006) to
  AODE, `tree.HHCARTClassifier` (Wickramarachchi et al., CSDA 2016) to
  tuned CART, and `ensemble.ForestRCClassifier` (Breiman's Forest-RC,
  Machine Learning 2001) to a random forest.
- Eighth wave. `neighbors.KNCNClassifier`, k-nearest centroid neighbours
  (Sánchez, Pla & Ferri 1997), is significantly better than k-NN on the 68
  classification datasets. Non-inferior to their baselines:
  `neighbors.HubnessFuzzyKNNClassifier` (Tomašev et al. 2014) to k-NN,
  `naive_bayes.GainRatioWeightedNB` (Zhang & Sheng 2004) to naive Bayes,
  `ensemble.ModestAdaBoostClassifier` (Vezhnevets & Vezhnevets 2005) to
  AdaBoost on the 31 binary datasets, `linear_model.HorseshoeRegressor`
  (Carvalho, Polson & Scott 2010) to the lasso on the 52 regression
  datasets, and `anomaly.FastABODDetector` (Kriegel, Schubert & Zimek 2008)
  to LOF on the 46 anomaly datasets. `svm.LSSVMClassifier`, the
  least-squares SVM (Suykens & Vandewalle 1999) with C chosen by exact
  leave-one-out error, is non-inferior to an RBF SVM with C tuned by
  3-fold CV on the 68 classification datasets. `ensemble.RuleFitRegressor`
  (Friedman & Popescu, Annals of Applied Statistics 2008), a lasso over
  rules from boosted trees and linear terms, is significantly better than
  gradient boosting on the 52 regression datasets.
- Ninth wave. `linear_model.LogFLogisticRegression`, logistic regression
  with log-F(1,1) priors (Greenland & Mansournia, Statistics in Medicine
  2015), has a significantly lower Brier score than maximum likelihood on
  the 31 binary datasets. Two simple detectors are significantly better
  than LOF on the 46 anomaly datasets: `anomaly.KNNDistanceDetector`, the
  distance to the k-th nearest neighbour (Ramaswamy, Rastogi & Shim, SIGMOD
  2000), and `anomaly.HBOSDetector`, histogram-based outlier scores
  (Goldstein & Dengel 2012). Non-inferior to their baselines:
  `naive_bayes.ModelAveragedNB`, exact model averaging over selective naive
  Bayes models (Dash & Cooper, ICML 2002), to naive Bayes;
  `ensemble.OrderedBaggingClassifier` (Martínez-Muñoz & Suárez, ICML 2006),
  which keeps 40 of 200 bagged trees, to the full bagging ensemble; and
  `linear_model.DantzigSelectorCV` (Candès & Tao 2007) and
  `linear_model.BayesianLassoRegressor` (Park & Casella, JASA 2008) to the
  lasso on the 52 regression datasets.
- Tenth wave. `neighbors.LMKNCNClassifier`, the local mean-based k-nearest
  centroid neighbour rule (Gou, Yi, Du & Xiong, The Computer Journal 2012),
  is significantly better than k-NN, and `naive_bayes.MDLDiscretizedNB`,
  naive Bayes on features discretized by Fayyad and Irani's MDL criterion
  (IJCAI 1993), than naive Bayes with 5 quantile bins, both on the 68
  classification datasets. Non-inferior to their baselines:
  `neighbors.EditedNNClassifier` (Wilson, IEEE TSMC 1972) to 1-NN;
  `svm.KernelFisherDiscriminant` (Mika et al., NNSP 1999) to an RBF SVM
  with tuned C and `ensemble.RandomProjectionEnsembleClassifier` (Cannings &
  Samworth, JRSS-B 2017) to LDA, both on the 31 binary datasets; and
  `linear_model.HKBRidgeRegressor` (Hoerl, Kennard & Baldwin 1975) to ridge
  regression with CV and `tree.StackedTreesRegressor` (Breiman, Machine
  Learning 1996) to CART with a tuned leaf size, on the 52 regression
  datasets.
- Eleventh wave. Significantly better than their baselines:
  `naive_bayes.DFENaiveBayes`, naive Bayes with discriminative frequency
  estimates (Su, Zhang, Ling & Matwin, ICML 2008), than naive Bayes on the
  same 10 bins, and `neighbors.MLMKHNNClassifier`, the multi-local means
  k-harmonic nearest neighbour rule (Pan, Wang & Ku, ESWA 2017), than
  k-NN, both on the 68 classification datasets;
  `tree.HellingerTreeClassifier` (Cieslak et al., DMKD 2012) than an
  unpruned CART with the same Laplace leaves, by ROC AUC on the 31 binary
  datasets; and `svm.WeightedLSSVMRegressor` (Suykens et al.,
  Neurocomputing 2002) than an RBF SVR with tuned C on the 52 regression
  datasets. Non-inferior to their baselines: `svm.FuzzySVC` (Lin & Wang,
  IEEE TNN 2002) to an RBF SVM with tuned C and `ensemble.IvoteClassifier`
  (Breiman, Machine Learning 1999) to bagging, on the 68 classification
  datasets; and `linear_model.LawlessWangRidgeRegressor` (Lawless & Wang
  1976) and `linear_model.KibriaRidgeRegressor` (Kibria 2003) to ridge
  regression with CV.
- The benchmark has an `auc` metric: ROC AUC of a binary classifier's
  predicted probability.
- Twelfth wave, of less common methods. Significantly better than their
  baselines: `neighbors.ProbabilisticNNClassifier`, Specht's probabilistic
  neural network (Neural Networks 1990), than k-NN with tuned k on the 68
  classification datasets, and `linear_model.ELMRegressor`, the regularized
  extreme learning machine (Huang, Zhou, Ding & Zhang, IEEE TSMC-B 2012),
  than an RBF SVR with tuned C on the 52 regression datasets. Non-inferior
  to their baselines: `neighbors.CenterBasedNNClassifier` (Gao & Wang,
  Pattern Recognition 2007) to 1-NN, `neighbors.DualWeightedKNNClassifier`
  (Gou, Luo & Xiong 2011) to k-NN, and
  `ensemble.CascadeGeneralizationClassifier` (Gama & Brazdil, Machine
  Learning 2000) to CART, on the classification datasets;
  `tree.KSTreeClassifier`, Friedman's Kolmogorov-Smirnov tree (IEEE
  Transactions on Computers 1977), to an unpruned CART with Laplace leaves
  by ROC AUC on the 31 binary datasets; and
  `neighbors.GeneralRegressionNNRegressor` (Specht, IEEE TNN 1991) to k-NN
  regression and `linear_model.LiuRegressor` (Liu 1993) to ridge regression
  with CV, on the regression datasets.
- Thirteenth wave. Significantly better than their baselines:
  `neighbors.LMKHNCNClassifier` (Mehta, Shen, Gou & Niu, Information 2018)
  than k-NN, and `naive_bayes.TreeWeightedNB`, Hall's decision tree-based
  feature weighting (Knowledge-Based Systems 2007), than Gaussian naive
  Bayes, on the 68 classification datasets; and
  `linear_model.IterativeHKBRidgeRegressor` (Hoerl & Kennard 1976) than
  ridge regression with CV. Non-inferior to their baselines:
  `neighbors.LMPNNClassifier` (Gou et al., Knowledge-Based Systems 2014) to
  k-NN; `tree.DKMTreeClassifier` (Dietterich, Kearns & Mansour, ICML 1996)
  to an unpruned entropy tree and
  `tree.ProbabilityEstimationTreeClassifier`, C4.4 (Provost & Domingos,
  Machine Learning 2003), to CART with a tuned leaf size by ROC AUC, on the
  binary datasets; and `linear_model.JackknifedRidgeRegressor` (Singh,
  Chaubey & Dwivedi 1986) and `linear_model.AlmostUnbiasedLiuRegressor`
  (Akdeniz & Kaçıranlar 1995) to ridge regression with CV.

### Fixed

- `M5ModelTreeRegressor` bounds its predictions to the training target
  range widened by 10% (new `extrapolation` parameter, as in Cubist). A leaf
  model fitted on few, nearly collinear rows had predicted R² −234 on one
  fold of superconductivity.
- `PSplineGAMRegressor` keeps each curve constant outside the training
  range instead of extrapolating it linearly, which had produced R² −46 on
  one fold of socmob.
