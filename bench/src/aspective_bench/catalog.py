"""Every model aspective has considered, and what became of it.

This is the source of ``docs/models.md`` (written by ``aspective-bench
report``). It records the estimators in the package, those the benchmark
gate removed, those dropped before a benchmark could run, shortlisted ones
not built yet, and those left out because they already have a maintained
home or are out of scope. Results of included models are read from the
committed benchmark results, so the page never disagrees with the gate.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Entry:
    name: str
    task: str  # "classification", "regression" or "anomaly detection"
    paper: str
    improves_on: str
    status: str  # key of STATUSES
    benchmark: str = ""  # included models: name of their benchmark
    note: str = ""  # everything else: result or reason, and where the code is


STATUSES = {
    "included": "In aspective",
    "removed": "Removed by the benchmark gate",
    "dropped": "Dropped before benchmarking",
    "not built": "Shortlisted, not built yet",
    "left out": "Left out: a maintained home exists, or out of scope",
}

CLF, REG, AD = "classification", "regression", "anomaly detection"

ENTRIES = [
    # In the package. Results come from bench/results/<benchmark>.json.
    Entry("RegularizedDiscriminantAnalysis", CLF, "Friedman, JASA 1989", "LDA, QDA", "included", "rda"),
    Entry("MixtureDiscriminantAnalysis", CLF, "Hastie & Tibshirani, JRSS-B 1996", "LDA", "included", "mda"),
    Entry("FlexibleDiscriminantAnalysis", CLF, "Hastie, Tibshirani & Buja, JASA 1994", "LDA", "included", "fda"),
    Entry("AODEClassifier", CLF, "Webb, Boughton & Wang, Machine Learning 2005", "Naive Bayes", "included", "aode"),
    Entry("A2DEClassifier", CLF, "Webb, Boughton, Zheng, Ting & Salem, Machine Learning 2012", "Naive Bayes",
          "included", "a2de"),
    Entry("WAODEClassifier", CLF, "Jiang & Zhang, PRICAI 2006", "AODE", "included", "waode"),
    Entry("ATANClassifier", CLF, "Jiang, Cai, Wang & Zhang, Knowledge-Based Systems 2012", "TAN", "included", "atan"),
    Entry("WANBIAClassifier", CLF, "Zaidi, Cerquides, Carman & Webb, JMLR 2013", "Naive Bayes", "included", "wanbia"),
    Entry("LocallyWeightedNBClassifier", CLF, "Frank, Hall & Pfahringer, UAI 2003", "Naive Bayes", "included", "lwnb"),
    Entry("GainRatioWeightedNB", CLF, "Zhang & Sheng, ICDM 2004", "Naive Bayes", "included", "gain-ratio-nb"),
    Entry("ModelAveragedNB", CLF, "Dash & Cooper, ICML 2002", "Naive Bayes", "included", "model-averaged-nb"),
    Entry("SelectiveNaiveBayes", CLF, "Langley & Sage, UAI 1994", "Naive Bayes", "included", "selective-nb"),
    Entry("SuperParentTANClassifier", CLF, "Keogh & Pazzani, Int. J. on AI Tools 2002", "TAN", "included",
          "superparent-tan"),
    Entry("SelectiveKDBClassifier", CLF, "Martínez, Webb, Chen & Zaidi, JMLR 2016", "KDB", "included", "selective-kdb"),
    Entry("LazyEliminationAODEClassifier", CLF, "Zheng & Webb, ICML 2006", "AODE", "included", "aode-le"),
    Entry("PenalizedLDA", CLF, "Witten & Tibshirani, JRSS-B 2011", "LDA", "removed",
          note="Inferior to LDA: median accuracy −0.012, worse on 37 of 68, 10 severe losses, with the penalty "
               "and the number of discriminant vectors tuned as in the paper (−0.011 with the number fixed). "
               "Code: `27c3722`."),
    Entry("TANClassifier", CLF, "Friedman, Geiger & Goldszmidt, Machine Learning 1997", "Naive Bayes",
          "included", "tan"),
    Entry("KDBClassifier", CLF, "Sahami, KDD 1996", "Naive Bayes", "included", "kdb"),
    Entry("NBTreeClassifier", CLF, "Kohavi, KDD 1996", "Naive Bayes, CART", "included", "nbtree"),
    Entry("HiddenNaiveBayesClassifier", CLF, "Zhang, Jiang & Su, AAAI 2005", "Naive Bayes", "included", "hnb"),
    Entry("FlexibleNaiveBayes", CLF, "John & Langley, UAI 1995", "Gaussian naive Bayes", "included", "flexible-nb"),
    Entry("DANNClassifier", CLF, "Hastie & Tibshirani, IEEE TPAMI 1996", "k-NN", "included", "dann"),
    Entry("RotationForestClassifier", CLF, "Rodríguez, Kuncheva & Alonso, IEEE TPAMI 2006", "Random forest",
          "included", "rotation-forest"),
    Entry("LogitBoostClassifier", CLF, "Friedman, Hastie & Tibshirani, Annals of Statistics 2000", "AdaBoost",
          "included", "logitboost"),
    Entry("MultiBoostClassifier", CLF, "Webb, Machine Learning 2000", "AdaBoost", "included", "multiboost"),
    Entry("ArcX4Classifier", CLF, "Breiman, Annals of Statistics 1998", "AdaBoost", "included", "arc-x4"),
    Entry("MadaBoostClassifier", CLF, "Domingo & Watanabe, COLT 2000", "AdaBoost", "included", "madaboost"),
    Entry("RotBoostClassifier", CLF, "Zhang & Zhang, Pattern Recognition Letters 2008", "AdaBoost, Rotation Forest",
          "included", "rotboost"),
    Entry("ObliqueRandomForestClassifier", CLF, "Menze, Kelm, Splitthoff, Koethe & Hamprecht, ECML PKDD 2011",
          "Random forest", "included", "oblique-rf"),
    Entry("ForestRCClassifier", CLF, "Breiman, Machine Learning 2001", "Random forest", "included", "forest-rc"),
    Entry("OrderedBaggingClassifier", CLF, "Martínez-Muñoz & Suárez, ICML 2006", "Bagging", "included", "ordered-bagging"),
    Entry("GentleAdaBoostClassifier", CLF, "Friedman, Hastie & Tibshirani, Annals of Statistics 2000",
          "AdaBoost", "included", "gentle-adaboost"),
    Entry("ModestAdaBoostClassifier", CLF, "Vezhnevets & Vezhnevets, GraphiCon 2005", "AdaBoost", "included",
          "modest-adaboost"),
    Entry("RealAdaBoostClassifier", CLF, "Schapire & Singer, Machine Learning 1999; Zhu, Zou, Rosset & Hastie, "
          "Statistics and Its Interface 2009", "AdaBoost", "removed",
          note="Inferior to AdaBoost (depth 3): median accuracy −0.014, worse on 37 of 68, 11 severe losses "
               "and no severe win, mostly on many-class datasets (letter 0.45 against 0.68), at the "
               "paper's settings (200 depth-3 trees, no shrinkage). Code: `93a6e75`."),
    Entry("LogisticModelTreeClassifier", CLF, "Landwehr, Hall & Frank, Machine Learning 2005",
          "CART, logistic regression", "included", "lmt"),
    Entry("HHCARTClassifier", CLF, "Wickramarachchi, Robertson, Reale, Price & Brown, CSDA 2016", "CART",
          "included", "hhcart"),
    Entry("RelevanceVectorClassifier", CLF, "Tipping, JMLR 2001; Tipping & Faul, AISTATS 2003", "SVM",
          "removed",
          note="Inconclusive against an RBF SVM with tuned C on the binary suite: median accuracy −0.005, "
               "worse on 12 of 31, 4 severe losses against 1 severe win, at the paper's settings (same "
               "RBF kernel, no C, Laplace approximation in the fast algorithm). Code: `93a6e75`."),
    Entry("FirthLogisticRegression", CLF, "Firth, Biometrika 1993; Puhr et al., Statistics in Medicine 2017",
          "Logistic regression", "included", "firth"),
    Entry("CauchyLogisticRegression", CLF, "Gelman, Jakulin, Pittau & Su, Annals of Applied Statistics 2008",
          "Logistic regression", "included", "cauchy-logistic"),
    Entry("LogFLogisticRegression", CLF, "Greenland & Mansournia, Statistics in Medicine 2015", "Logistic regression", "included", "logf-logistic"),
    Entry("FuzzyKNNClassifier", CLF, "Keller, Gray & Givens, IEEE TSMC 1985", "k-NN", "included", "fuzzy-knn"),
    Entry("LocalMeanKNNClassifier", CLF, "Mitani & Hamamoto, Pattern Recognition Letters 2006", "k-NN", "included", "local-mean-knn"),
    Entry("PseudoNearestNeighborClassifier", CLF, "Zeng, Yang & Zhao, Expert Systems with Applications 2009", "k-NN", "included", "pseudo-nn"),
    Entry("DistanceWeightedKNNClassifier", CLF, "Dudani, IEEE TSMC 1976", "k-NN", "included", "dudani-knn"),
    Entry("AdaptiveKNNClassifier", CLF, "Wang, Neskovic & Cooper, Pattern Recognition Letters 2007", "k-NN", "included", "adaptive-knn"),
    Entry("OptimallyWeightedNNClassifier", CLF, "Samworth, Annals of Statistics 2012", "k-NN", "included", "ownn"),
    Entry("KNCNClassifier", CLF, "Sánchez, Pla & Ferri, Pattern Recognition Letters 1997", "k-NN", "included",
          "kncn"),
    Entry("HubnessFuzzyKNNClassifier", CLF, "Tomašev, Radovanović, Mladenić & Ivanović, IJMLC 2014", "k-NN",
          "included", "hubness-fknn"),
    Entry("RBDADetector", AD, "Huang, Mehrotra & Mohan, J. Statistical Computation and Simulation 2013", "LOF",
          "included", "rbda"),
    Entry("FastABODDetector", AD, "Kriegel, Schubert & Zimek, KDD 2008", "LOF", "included", "fastabod"),
    Entry("KNNDistanceDetector", AD, "Ramaswamy, Rastogi & Shim, SIGMOD 2000", "LOF", "included", "knn-outlier"),
    Entry("HBOSDetector", AD, "Goldstein & Dengel, KI 2012", "LOF", "included", "hbos"),
    Entry("ODINDetector", AD, "Hautamäki, Kärkkäinen & Fränti, ICPR 2004", "LOF", "removed",
          note="Inferior to LOF: median ROC AUC −0.034, worse on 28 of 46, 18 severe losses. Code: `90c0152`."),
    Entry("LDFDetector", AD, "Latecki, Lazarevic & Pokrajac, MLDM 2007", "LOF", "removed",
          note="Inconclusive against LOF: median ROC AUC +0.002, 21 better and 18 worse of 46, 9 severe losses against 12 severe wins. Code: `90c0152`."),
    Entry("SimplifiedLOFDetector", AD, "Schubert, Zimek & Kriegel, Data Mining and Knowledge Discovery 2014", "LOF", "removed",
          note="Inferior to LOF: median ROC AUC −0.007, worse on 19 of 46. Code: `90c0152`."),
    Entry("NOFDetector", AD, "Huang, Zhu, Yang & Feng, Knowledge-Based Systems 2016", "LOF", "removed",
          note="Inferior to LOF: median ROC AUC −0.020, worse on 27 of 46, 16 severe losses. Code: `90c0152`."),
    Entry("LoessRegressor", REG, "Cleveland & Devlin, JASA 1988", "k-NN regression", "included", "loess"),
    Entry("LocalLinearForestRegressor", REG, "Friedberg, Tibshirani, Athey & Wager, JCGS 2020", "Random forest",
          "included", "local-linear-forest"),
    Entry("IteratedBaggingRegressor", REG, "Breiman, Machine Learning 2001", "Bagging", "included",
          "iterated-bagging"),
    Entry("RuleFitRegressor", REG, "Friedman & Popescu, Annals of Applied Statistics 2008",
          "Gradient boosting, lasso", "included", "rulefit"),
    Entry("M5ModelTreeRegressor", REG, "Quinlan 1992; Wang & Witten, ECML 1997", "CART", "included", "m5"),
    Entry("RelaxedLasso, RelaxedLassoCV", REG, "Meinshausen, CSDA 2007", "Lasso", "included", "relaxed-lasso"),
    Entry("AdaptiveLasso, AdaptiveLassoCV", REG, "Zou, JASA 2006", "Lasso", "included", "adaptive-lasso"),
    Entry("NonconvexPenaltyRegressionCV (MCP)", REG, "Zhang, Annals of Statistics 2010", "Lasso", "included", "mcp"),
    Entry("NonconvexPenaltyRegressionCV (SCAD)", REG, "Fan & Li, JASA 2001", "Lasso", "included", "scad"),
    Entry("Bolasso", REG, "Bach, ICML 2008", "Lasso", "included", "bolasso"),
    Entry("HorseshoeRegressor", REG, "Carvalho, Polson & Scott, Biometrika 2010", "Lasso", "included", "horseshoe"),
    Entry("BayesianLassoRegressor", REG, "Park & Casella, JASA 2008", "Lasso", "included", "bayesian-lasso"),
    Entry("DantzigSelectorCV", REG, "Candès & Tao, Annals of Statistics 2007", "Lasso", "included", "dantzig-selector"),
    Entry("L2BoostRegressor", REG, "Bühlmann & Yu, JASA 2003; Bühlmann, Annals of Statistics 2006", "Lasso",
          "included", "l2boost"),
    Entry("TwinBoostRegressor", REG, "Bühlmann & Hothorn, Statistics and Computing 2010", "L2 boosting",
          "included", "twin-boost"),
    Entry("AdaptiveElasticNetCV", REG, "Zou & Zhang, Annals of Statistics 2009", "Elastic net", "included",
          "adaptive-enet"),
    Entry("NonNegativeGarroteCV", REG, "Breiman, Technometrics 1995", "Lasso", "included", "garrote"),
    Entry("MARSRegressor", REG, "Friedman, Annals of Statistics 1991", "Linear regression, CART", "included", "mars"),
    Entry("PSplineGAMRegressor", REG, "Hastie & Tibshirani, Statistical Science 1986; Eilers & Marx, "
          "Statistical Science 1996", "Linear regression", "included", "pspline-gam"),
    Entry("PSplineBoostRegressor", REG, "Schmid & Hothorn, CSDA 2008", "P-spline GAM", "included",
          "pspline-boost"),
    Entry("RelevanceVectorRegressor", REG, "Tipping, JMLR 2001; Tipping & Faul, AISTATS 2003", "SVR",
          "included", "rvm-regression"),
    Entry("LSSVMClassifier", CLF, "Suykens & Vandewalle, Neural Processing Letters 1999", "SVM", "included",
          "lssvm"),
    Entry("TreeWeightedNB", CLF, "Hall, Knowledge-Based Systems 2007", "Gaussian naive Bayes", "included", "tree-weighted-nb"),
    Entry("LMKHNCNClassifier", CLF, "Mehta, Shen, Gou & Niu, Information 2018", "k-NN", "included", "lmkhncn"),
    Entry("LMPNNClassifier", CLF, "Gou, Zhan, Rao, Shen, Wang & He, Knowledge-Based Systems 2014", "k-NN", "included", "lmpnn"),
    Entry("AlmostUnbiasedLiuRegressor", REG, "Akdeniz & Kaçıranlar, Communications in Statistics 1995", "Ridge regression", "included", "almost-unbiased-liu"),
    Entry("IterativeHKBRidgeRegressor", REG, "Hoerl & Kennard, Communications in Statistics 1976", "Ridge regression", "included", "iterative-hkb-ridge"),
    Entry("JackknifedRidgeRegressor", REG, "Singh, Chaubey & Dwivedi, Sankhya B 1986", "Ridge regression", "included", "jackknifed-ridge"),
    Entry("ProbabilityEstimationTreeClassifier", CLF, "Provost & Domingos, Machine Learning 2003", "CART", "included", "pet"),
    Entry("DKMTreeClassifier", CLF, "Dietterich, Kearns & Mansour, ICML 1996", "CART", "included", "dkm-tree"),
    Entry("ELMRegressor", REG, "Huang, Zhou, Ding & Zhang, IEEE TSMC-B 2012", "SVR", "included", "elm-regression"),
    Entry("LiuRegressor", REG, "Liu, Communications in Statistics 1993", "Ridge regression", "included", "liu"),
    Entry("CascadeGeneralizationClassifier", CLF, "Gama & Brazdil, Machine Learning 2000", "CART", "included", "cascade"),
    Entry("KSTreeClassifier", CLF, "Friedman, IEEE Transactions on Computers 1977", "CART", "included", "ks-tree"),
    Entry("GeneralRegressionNNRegressor", REG, "Specht, IEEE Transactions on Neural Networks 1991", "k-NN regression", "included", "grnn"),
    Entry("ProbabilisticNNClassifier", CLF, "Specht, Neural Networks 1990", "k-NN", "included", "pnn"),
    Entry("DualWeightedKNNClassifier", CLF, "Gou, Luo & Xiong, CSEEE 2011", "k-NN", "included", "dual-weighted-knn"),
    Entry("CenterBasedNNClassifier", CLF, "Gao & Wang, Pattern Recognition 2007", "1-NN", "included", "center-based-nn"),
    Entry("WeightedLSSVMRegressor", REG, "Suykens, De Brabanter, Lukas & Vandewalle, Neurocomputing 2002", "SVR", "included", "weighted-lssvm"),
    Entry("IvoteClassifier", CLF, "Breiman, Machine Learning 1999", "Bagging", "included", "ivote"),
    Entry("KibriaRidgeRegressor", REG, "Kibria, Communications in Statistics 2003", "Ridge regression", "included", "kibria-ridge"),
    Entry("LawlessWangRidgeRegressor", REG, "Lawless & Wang, Communications in Statistics 1976", "Ridge regression", "included", "lawless-wang-ridge"),
    Entry("FuzzySVC", CLF, "Lin & Wang, IEEE Transactions on Neural Networks 2002", "SVM", "included", "fuzzy-svm"),
    Entry("HellingerTreeClassifier", CLF, "Cieslak, Hoens, Chawla & Kegelmeyer, Data Mining and Knowledge Discovery 2012", "CART", "included", "hellinger-tree"),
    Entry("MLMKHNNClassifier", CLF, "Pan, Wang & Ku, Expert Systems with Applications 2017", "k-NN", "included", "mlm-khnn"),
    Entry("DFENaiveBayes", CLF, "Su, Zhang, Ling & Matwin, ICML 2008", "Naive Bayes", "included", "dfe-nb"),
    Entry("StackedTreesRegressor", REG, "Breiman, Machine Learning 1996", "CART", "included", "stacked-trees"),
    Entry("RandomProjectionEnsembleClassifier", CLF, "Cannings & Samworth, JRSS-B 2017", "LDA", "included", "rp-ensemble"),
    Entry("KernelFisherDiscriminant", CLF, "Mika, Rätsch, Weston, Schölkopf & Müller, NNSP 1999", "SVM", "included", "kernel-fisher"),
    Entry("MDLDiscretizedNB", CLF, "Fayyad & Irani, IJCAI 1993; Dougherty, Kohavi & Sahami, ICML 1995", "Naive Bayes", "included", "mdl-nb"),
    Entry("EditedNNClassifier", CLF, "Wilson, IEEE TSMC 1972", "1-NN", "included", "wilson-editing"),
    Entry("HKBRidgeRegressor", REG, "Hoerl, Kennard & Baldwin, Communications in Statistics 1975", "Ridge regression", "included", "hkb-ridge"),
    Entry("LMKNCNClassifier", CLF, "Gou, Yi, Du & Xiong, The Computer Journal 2012", "k-NN", "included", "lmkncn"),
    Entry("RSHashDetector", AD, "Sathe & Aggarwal, ICDM 2016", "Isolation Forest", "included", "rshash"),
    Entry("LeSiNNDetector", AD, "Pang, Ting & Albrecht, ICDM Workshops 2015", "Isolation Forest", "included",
          "lesinn"),
    Entry("ExtendedIsolationForestDetector", AD, "Hariri, Carrasco Kind & Brunner, IEEE TKDE 2021",
          "Isolation Forest", "included", "extended-iforest"),

    # Removed by the gate. The code is in the git history at the commit named.
    Entry("COFDetector", AD, "Tang, Chen, Fu & Cheung, PAKDD 2002", "LOF", "removed",
          note="Inferior to LOF: median ROC AUC −0.014, worse on 27 of 46, 10 severe losses, with 20 "
               "neighbours for both. Code: `a23fca1`."),
    Entry("StabilitySelectionRegressor", REG, "Meinshausen & Bühlmann, JRSS-B 2010", "Lasso", "removed",
          note="Inferior to the lasso with CV: median R² −0.224, worse on 46 of 52, at the paper's settings "
               "(threshold 0.6, E[V] = 1, weakness 0.5) with an OLS refit. It controls false selections "
               "and keeps only a few variables, which costs much prediction accuracy. Code: `a23fca1`."),
    Entry("DiagonalLDA", CLF, "Dudoit, Fridlyand & Speed, JASA 2002", "LDA", "removed",
          note="Inferior to LDA: median accuracy −0.016, worse on 42 of 68, 15 severe losses. Diagonal LDA was "
               "proposed for far more features than samples, where a full covariance cannot be estimated. "
               "Code: `fa4334a`."),
    Entry("GLVQClassifier", CLF, "Sato & Yamada, NeurIPS 1995", "k-NN", "removed",
          note="Inconclusive against k-NN with 5 neighbours: median accuracy −0.009, worse on 31 of 68, better "
               "on 23, with 5 prototypes per class and the sigmoid cost minimized by L-BFGS. Code: `fa4334a`."),
    Entry("CBLOFDetector", AD, "He, Xu & Deng, Pattern Recognition Letters 2003", "LOF", "removed",
          note="Inferior to LOF: median ROC AUC −0.126, worse on 34 of 46, with k-means (8 clusters), "
               "alpha = 0.9 and beta = 5. The paper multiplies distances by cluster size, which ranks points "
               "in small outlying clusters low. Code: `fa4334a`."),
    Entry("ENNClassifier", CLF, "Tang & He, IEEE Computational Intelligence Magazine 2015", "k-NN", "removed",
          note="Fails on severe losses against k-NN: 8 severe losses (median accuracy +0.001, mean −0.015, "
               "worse on 22 of 68), with k chosen from 3 to 11 by inner CV for both, as the paper chooses k. "
               "The first run, with k = 5 for both, had 10 severe losses. Code: `8f55c67`."),
    Entry("NearestShrunkenCentroidClassifier", CLF, "Tibshirani, Hastie, Narasimhan & Chu, PNAS 2002",
          "Gaussian naive Bayes", "removed",
          note="Inconclusive against Gaussian naive Bayes: median accuracy −0.003, worse on 28 of 68, better on "
               "25, with the threshold chosen by 10-fold CV as in pamr. It was proposed for far more features "
               "than samples. Code: `8f55c67`."),
    Entry("AveBoost2Classifier", CLF, "Oza, MCS 2003", "AdaBoost", "removed",
          note="Inferior to AdaBoost with the same 100 decision stumps: median accuracy −0.024, worse on 22 "
               "of 31, at the paper's settings (its largest ensemble, stumps as one of its base learners). "
               "The paper's gains were on data with 10% of the labels flipped. Code: `b6b755a`."),
    Entry("ProximalSVC", CLF, "Fung & Mangasarian, KDD 2001", "Linear SVM", "removed",
          note="Inconclusive against a linear SVM with tuned C: median accuracy −0.001, mean −0.011, worse on "
               "10 of 31, better on 4, with nu tuned by inner CV as the paper tunes it. Code: `b6b755a`."),
    Entry("ELMClassifier", CLF, "Huang, Zhou, Ding & Zhang, IEEE TSMC-B 2012", "SVM", "removed",
          note="Fails on severe losses against an RBF SVM with tuned C: 7 severe losses (median accuracy −0.003, "
               "worse on 23 of 68), with the paper's 1000 sigmoid nodes, C from 2^-24 to 2^25 and inputs scaled "
               "to [-1, 1]. The first run, with standardized inputs, had 5. Code: `1ed1c60`."),
    Entry("HalfSpaceTreesDetector", AD, "Tan, Ting & Liu, IJCAI 2011", "Isolation Forest", "removed",
          note="Inconclusive against Isolation Forest: median ROC AUC −0.006, worse on 20 of 46, 9 severe "
               "losses, at the paper's settings (25 trees of depth 15, a 250-point window, size limit 10%). "
               "It was proposed for streams. Code: `1ed1c60`."),
    Entry("OutputSmearingRegressor", REG, "Breiman, Machine Learning 2000", "Bagging", "removed",
          note="Inferior to bagging with the same 100 maximal trees: median R² −0.007, worse on 21 of 52, 8 severe "
               "losses, at the paper's settings (noise with the targets' standard deviation). Code: `6ac129d`."),
    Entry("RidgeLogisticRegression", CLF, "Schaefer, Roi & Wolfe, Communications in Statistics 1984",
          "ML logistic", "removed",
          note="Inconclusive against maximum-likelihood logistic regression: median Brier score 0.000, mean worse "
               "by 0.042, worse on 9 of 31, 8 severe losses, with the paper's k = p / ||beta_ML||^2. The ridge "
               "step starts from the maximum-likelihood fit, which does not exist on separable data sets. "
               "Code: `6ac129d`."),
    Entry("ArcGVClassifier", CLF, "Breiman, Neural Computation 1999", "AdaBoost", "removed",
          note="Inferior to AdaBoost with the same depth-3 trees: median accuracy −0.015, worse on 18 of 31 "
               "binary datasets and better on none. Arc-gv maximizes the minimum margin, which Breiman found "
               "does not improve test error. Code: `92f6a53`."),
    Entry("HuberAdaptiveLassoCV", REG, "Lambert-Lacroix & Zwald, Electronic Journal of Statistics 2011", "Lasso",
          "removed",
          note="Inferior to the lasso with CV: median R² −0.006, worse on 16 of 52, 7 severe losses, with "
               "Huber's M = 1.345, a concomitant scale and the penalty chosen by 5-fold CV. Code: `92f6a53`."),
    Entry("ProjectionPursuitRegressor", REG, "Friedman & Stuetzle, JASA 1981", "P-spline GAM", "removed",
          note="Inferior to the P-spline GAM: median R² −0.028, worse on 31 of 52, 22 severe losses, with the "
               "number of ridge functions tuned by CV. The ridge functions are GCV-tuned P-splines rather "
               "than the paper's supersmoother. Code: `2ebc37e`."),
    Entry("GUIDERegressor", REG, "Loh, Statistica Sinica 2002", "CART", "removed",
          note="Inferior to CART with its leaf size tuned: median R² −0.013, worse on 29 of 52, 8 severe "
               "losses, with curvature and interaction tests and 10-fold CV pruning at the 0.5-SE rule as "
               "in the paper. Code: `ea6e213`."),
    Entry("ScaledLasso", REG, "Sun & Zhang, Biometrika 2012", "Lasso", "removed",
          note="Inferior to the lasso with CV: median R² −0.006, worse on 20 of 52, at the paper's universal "
               "penalty. Its gain, a noise-level estimate without CV, is not what the gate measures. "
               "Code: `ea6e213`."),
    Entry("LADLasso", REG, "Wang, Li & Jiang, JBES 2007", "Lasso", "removed",
          note="Inferior to the lasso with CV: median R² −0.017, worse on 30 of 52, 7 severe losses, with the "
               "paper's BIC-type adaptive weights. Code: `ea6e213`."),
    Entry("SpikeSlabLasso", REG, "Ročková & George, JASA 2018", "Lasso", "removed",
          note="Inferior to the lasso with CV: median R² −0.002, worse on 17 of 52, 10 severe losses, with the "
               "paper's λ1 = 1, λ0 ladder to 100 and Beta(1, p) prior on θ. The noise variance is re-estimated "
               "each sweep, the paper's unknown-σ variant. Code: `ea6e213`."),
    Entry("RandomRotationClassifier", CLF, "Blaser & Fryzlewicz, JMLR 2016", "Random forest", "removed",
          note="Inferior on the larger suites: median accuracy −0.006, 11 severe losses against 1 severe "
               "win (earlier inconclusive with min-max and rank scaling). Code: `2fecda7`."),
    Entry("RandomRotationRegressor", REG, "Blaser & Fryzlewicz, JMLR 2016", "Random forest", "removed",
          note="Inferior: median R² −0.023, worse on 15 of 25 datasets. Code: `2fecda7`."),
    Entry("IDKDetector (Isolation Distributional Kernel)", AD, "Ting, Xu, Washio & Zhou, KDD 2020",
          "Gaussian KDE, one-class SVM", "removed",
          note="Inconclusive on the larger suites vs Gaussian KDE (median ROC AUC −0.012) and one-class SVM "
               "(−0.003); the hypersphere kernel was inconclusive or worse at ψ = 16, 64, 256. Code: `2fecda7`."),
    Entry("RobustKDEDetector", AD, "Kim & Scott, JMLR 2012", "Gaussian KDE", "removed",
          note="Inconclusive on the larger suites: median ROC AUC +0.000, p = 0.08; also with the paper's "
               "median nearest-neighbour bandwidth. Code: `2fecda7`."),
    Entry("SupervisedPCARegressor", REG, "Bair, Hastie, Paul & Tibshirani, JASA 2006", "PCR", "removed",
          note="Inferior: median R² −0.010, worse on 13 of 25; built for many more features than samples. "
               "Code: `2aa9e33`."),
    Entry("LoOPDetector", AD, "Kriegel, Kröger, Schubert & Zimek, CIKM 2009", "LOF", "removed",
          note="Inconclusive on the larger suites: median ROC AUC −0.012, worse on 25 of 46. Code: `2aa9e33`."),
    Entry("DARTClassifier", CLF, "Rashmi & Gilad-Bachrach, AISTATS 2015", "Gradient boosting", "removed",
          note="Inferior on the larger suites: median accuracy −0.005, worse on 28 of 68. Code: `b2bf66c`."),
    Entry("DARTRegressor", REG, "Rashmi & Gilad-Bachrach, AISTATS 2015", "Gradient boosting", "removed",
          note="Inconclusive on the larger suites: median R² −0.001, worse on 12 of 31. Code: `b2bf66c`."),
    Entry("SqrtLasso", REG, "Belloni, Chernozhukov & Wang, Biometrika 2011", "LassoCV", "removed",
          note="Inferior: the pivotal penalty over-shrinks, median R² −0.012, worse on 14 of 25. Code: `b2bf66c`."),
    Entry("SCiForestDetector", AD, "Liu, Ting & Zhou, ECML PKDD 2010", "Isolation Forest", "removed",
          note="Inconclusive on the larger suites: median ROC AUC −0.002, worse on 20 of 46. Code: `b2bf66c`."),
    Entry("INFLODetector", AD, "Jin, Tung, Han & Wang, PAKDD 2006", "LOF", "removed",
          note="Inferior: median ROC AUC −0.019, worse on 21 of 37. Code: `b2bf66c`."),
    Entry("AntiHubDetector (AntiHub2)", AD, "Radovanović, Nanopoulos & Ivanović, IEEE TKDE 2015",
          "k-NN distance detector", "removed",
          note="Inferior: median ROC AUC −0.078, worse on 28 of 37; built for very high-dimensional data. "
               "Code: `b2bf66c`."),
    Entry("LDOFDetector", AD, "Zhang, Hutter & Jin, PAKDD 2009", "k-NN distance detector", "removed",
          note="Inferior: median ROC AUC −0.121, worse on 27 of 37. Code: `b2bf66c`."),
    Entry("Model-adjusted nearest neighbours (M5 + instances)", REG,
          "Quinlan, ICML 1993", "M5, k-NN regression", "removed",
          note="Inferior to M5: median R² −0.019, worse on 29 of 52, 18 severe losses against 2 severe "
               "wins, at the paper's settings (M5 as the model, 3 neighbours, Manhattan distance on "
               "range-scaled features); non-inferior to k-NN with tuned k. Code: `bfa2e46`."),
    Entry("TwinSVC", CLF, "Jayadeva, Khemchandani & Chandra, IEEE TPAMI 2007", "SVM", "removed",
          note="Inferior to an RBF SVM with tuned C on the binary suite: median accuracy −0.019, worse on "
               "21 of 31, 8 severe losses and no severe win, with c1 and c2 tuned separately as in the "
               "paper (the first run, c1 = c2, gave −0.017). Code: `c0d0193`."),
    Entry("AlternatingDecisionTreeClassifier", CLF, "Freund & Mason, ICML 1999", "AdaBoost, CART", "removed",
          note="Inferior to AdaBoost with 200 depth-3 trees on the binary suite: median accuracy −0.011, "
               "worse on 17 of 31, with the rounds chosen by inner CV from 10, 50 and 100 (the first run, "
               "10 to 50 rounds, gave −0.014); non-inferior to tuned CART. Code: `a5e693a`."),
    Entry("PIDForestDetector", AD, "Gopalan, Sharan & Wieder, NeurIPS 2019", "Isolation Forest", "removed",
          note="Inferior: median ROC AUC −0.022, worse on 29 of 46, at the paper's settings (50 trees of 100 "
               "points, depth 10, k = 3); the retry that scores held-out points outside the training range "
               "by widening their edge leaf changed nothing. Code: `bace773`."),

    # Dropped before a benchmark ran.
    Entry("OC1Classifier", CLF, "Murthy, Kasif & Salzberg, JAIR 1994", "CART", "dropped",
          note="Dropped in the sixth wave during its benchmark: with the paper's 20 restarts and 5 random "
               "jumps per node, one fit takes minutes on a few thousand rows, about ten hours for the "
               "68-dataset suite. Code: `ea6e213`."),
    Entry("LPBoost", CLF, "Demiriz, Bennett & Shawe-Taylor, Machine Learning 2002", "AdaBoost", "dropped",
          note="Dropped in the sixth wave before its benchmark: each column-generation step solves a linear "
               "program over all training points, about 1–2 s per step at 200 rounds on a 2,700-row set, "
               "too slow for the 68-dataset suite."),
    Entry("KDEOS", AD, "Schubert, Zimek & Kriegel, SDM 2014", "LOF", "dropped",
          note="The exact definition could not be checked against the paper, and the version built from "
               "secondary descriptions lost to LOF on a planted-outlier sanity check."),
    Entry("HiCS", AD, "Keller, Müller & Böhm, ICDE 2012", "LOF, feature bagging", "dropped",
          note="Its subspace search starts from every pair of features, with 50 statistical tests each: "
               "1.2 million pairs on InternetAds (1555 features) in every split, out of reach for a gate "
               "that needs every dataset of the suite."),
    Entry("MM robust regression", REG, "Yohai, Annals of Statistics 1987", "Least squares", "dropped",
          note="Dropped at the design stage of the second wave, before any code or benchmark."),

    # Shortlisted in the first research pass, not built yet.
    Entry("Conditional inference forests", f"{CLF}, {REG}", "Hothorn, Hornik & Zeileis, JCGS 2006",
          "CART, random forest", "removed",
          note="Inferior to a random forest with 200 trees at party's cforest defaults: median accuracy "
               "−0.017 (worse on 38 of 68) and median R² −0.024 (worse on 32 of 52). Its gain, unbiased "
               "variable selection, holds (see the tests at the add commit) but is not what the gate "
               "measures. Code: `156a1b5`."),
    Entry("Distributional random forests", REG, "Ćevid, Michel, Näf, Bühlmann & Meinshausen, JMLR 2022",
          "Random forest, quantile regression forest", "removed",
          note="Inferior on CRPS to a random forest with a constant out-of-fold sd, at drf's defaults: "
               "median −0.014 target sds, worse on 27 of 52, though its spread tracks the noise level "
               "on heteroscedastic data. Code: `156a1b5`."),

    # Left out.
    Entry("NGBoost", f"{CLF}, {REG}", "Duan et al., ICML 2020", "Gradient boosting", "left out",
          note="Maintained in `ngboost`. Its strength is predictive distributions, which the probabilistic "
               "track (CRPS, NLL, log loss) can now score if it is ever reconsidered."),
    Entry("Sparse projection oblique forests (SPORF)", f"{CLF}, {REG}", "Tomita et al., JMLR 2020",
          "Random forest", "left out", note="Maintained in `treeple`."),
    Entry("Quantile regression forests", REG, "Meinshausen, JMLR 2006", "Random forest", "left out",
          note="Maintained in `quantile-forest`."),
    Entry("Generalized and causal random forests", REG, "Athey, Tibshirani & Wager, Annals of Statistics 2019",
          "Random forest", "left out", note="Maintained in `EconML`."),
    Entry("Hierarchical shrinkage, FIGS, GOSDT", f"{CLF}, {REG}", "ICML 2022; PNAS; ICML 2020", "CART",
          "left out", note="Maintained in `imodels`."),
    Entry("BART", REG, "Chipman, George & McCulloch, Annals of Applied Statistics 2010", "Tree ensembles",
          "left out", note="Maintained in `stochtree` and `pymc-bart`."),
    Entry("Large-margin nearest neighbours (LMNN)", CLF, "Weinberger & Saul, JMLR 2009", "k-NN", "left out",
          note="Maintained in `metric-learn` (scikit-learn-contrib)."),
    Entry("Regularized greedy forest", f"{CLF}, {REG}", "Johnson & Zhang, IEEE TPAMI 2014", "Gradient boosting",
          "left out", note="Maintained in `rgf-python`."),
    Entry("Deep Isolation Forest, iNNE, LODA, ECOD, COPOD, GLOSH", AD, "IEEE TKDE, Machine Learning, ICDM, TKDD",
          "Isolation Forest, LOF", "left out", note="Maintained in PyOD."),
    Entry("Aggregated Mondrian forests", f"{CLF}, {REG}", "Mourtada, Gaïffas & Scornet, JRSS-B 2021",
          "Random forest", "left out", note="Online learning, out of scope."),
    Entry("Robust random cut forest", AD, "Guha, Mishra, Roy & Schrijvers, ICML 2016", "Isolation Forest",
          "left out", note="Streaming, out of scope."),
    Entry("xStream", AD, "Manzoor, Lamba & Akoglu, KDD 2018", "Isolation Forest", "left out",
          note="Streaming, out of scope."),
    Entry("Online Isolation Forest", AD, "Leveni, Weigert Cassales, Pfahringer, Bifet & Boracchi, ICML 2024",
          "Isolation Forest", "left out", note="Online learning, out of scope."),
]
