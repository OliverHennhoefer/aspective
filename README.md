<h1 align="center">
  <a href="https://oliverhennhoefer.github.io/aspective/">
    <img src="docs/img/aspective.png" alt="aspective" width="600">
  </a>
</h1>

<p align="center">
  <strong>Peer-reviewed variants of classic estimators that never made it into scikit-learn,<br>
  with the scikit-learn API and a public benchmark gate.</strong>
</p>

<p align="center">
  <a href="https://github.com/OliverHennhoefer/aspective/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/OliverHennhoefer/aspective/tests.yml?branch=main&label=tests" alt="Tests"></a>
  <a href="https://codecov.io/gh/OliverHennhoefer/aspective"><img src="https://codecov.io/gh/OliverHennhoefer/aspective/graph/badge.svg" alt="Coverage"></a>
  <a href="https://oliverhennhoefer.github.io/aspective/"><img src="https://img.shields.io/github/actions/workflow/status/OliverHennhoefer/aspective/docs.yml?branch=main&label=docs" alt="Documentation"></a>
  <a href="https://github.com/OliverHennhoefer/aspective/blob/main/bench/RESULTS.md"><img src="https://img.shields.io/badge/benchmark-gated-success" alt="Benchmark gate"></a>
  <a href="https://github.com/OliverHennhoefer/aspective/blob/main/pyproject.toml"><img src="https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FOliverHennhoefer%2Faspective%2Fmain%2Fpyproject.toml" alt="Python versions"></a>
  <a href="https://github.com/OliverHennhoefer/aspective/blob/main/LICENSE"><img src="https://img.shields.io/github/license/OliverHennhoefer/aspective" alt="MIT license"></a>
</p>

<p align="center">
  <a href="https://oliverhennhoefer.github.io/aspective/"><b>Documentation</b></a> ·
  <a href="https://oliverhennhoefer.github.io/aspective/quickstart/">Quickstart</a> ·
  <a href="https://oliverhennhoefer.github.io/aspective/user_guide/choosing/">Choosing an estimator</a> ·
  <a href="https://oliverhennhoefer.github.io/aspective/api/">API reference</a> ·
  <a href="bench/RESULTS.md">Benchmark results</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

Naive Bayes, LDA, k-NN, CART, random forests, AdaBoost, the lasso, logistic
regression and Isolation Forest are the workhorses of applied machine
learning. The literature has published variants of each that fix a known
weakness and compared them carefully with the original, but most never
reached a mainstream Python library. aspective collects them.

## Why aspective?

- **From the literature.** Every estimator comes from a paper in a strong
  venue that compared it with its vanilla version in a principled way. Its
  docstring cites that paper and says when to prefer it.
- **Benchmark-gated.** On dozens of public datasets, every estimator is
  statistically non-inferior to the vanilla model it improves on
  ([protocol](bench/README.md), [results](bench/RESULTS.md)). Candidates that
  fail the gate are removed, and the benchmark README says which.
- **Drop-in.** Supervised estimators pass scikit-learn's `check_estimator`,
  so pipelines, grid search and cross-validation just work. Anomaly
  detectors follow PyOD's `BaseDetector` contract.

## Installation

```bash
pip install aspective          # classifiers and regressors
pip install "aspective[pyod]"  # detectors then subclass PyOD's BaseDetector
```

The anomaly detectors work without PyOD through a small stand-in base class
with the same contract. With PyOD installed they are genuine PyOD detectors
and work inside PyOD's ensembles (LSCP, SUOD), thresholding and benchmarks.

## Quickstart

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import GridSearchCV
from aspective.discriminant_analysis import RegularizedDiscriminantAnalysis

X, y = load_wine(return_X_y=True)
search = GridSearchCV(
    RegularizedDiscriminantAnalysis(),
    {"lam": [0, 0.25, 0.5, 0.75, 1], "gamma": [0, 0.1, 0.5]},
).fit(X, y)
```

```python
from aspective.anomaly import RSHashDetector

detector = RSHashDetector(contamination=0.05, random_state=0).fit(X)
detector.decision_scores_  # higher means more anomalous
detector.predict(X)  # 0 inlier, 1 outlier, as in PyOD
```

## Estimators

Start from the model you already use; the
[guide](https://oliverhennhoefer.github.io/aspective/user_guide/choosing/)
says which variant helps when.

| Estimator | Improves on | Paper |
|---|---|---|
| `discriminant_analysis.RegularizedDiscriminantAnalysis` | LDA, QDA | Friedman, JASA 1989 |
| `discriminant_analysis.MixtureDiscriminantAnalysis` | LDA | Hastie & Tibshirani, JRSS-B 1996 |
| `discriminant_analysis.FlexibleDiscriminantAnalysis` | LDA | Hastie, Tibshirani & Buja, JASA 1994 |
| `naive_bayes.AODEClassifier` | Naive Bayes | Webb, Boughton & Wang, Machine Learning 2005 |
| `naive_bayes.A2DEClassifier` | Naive Bayes | Webb, Boughton, Zheng, Ting & Salem, Machine Learning 2012 |
| `naive_bayes.TANClassifier` | Naive Bayes | Friedman, Geiger & Goldszmidt, Machine Learning 1997 |
| `naive_bayes.WAODEClassifier` | AODE | Jiang & Zhang, PRICAI 2006 |
| `naive_bayes.ATANClassifier` | TAN | Jiang, Cai, Wang & Zhang, Knowledge-Based Systems 2012 |
| `naive_bayes.WANBIAClassifier` | Naive Bayes | Zaidi, Cerquides, Carman & Webb, JMLR 2013 |
| `naive_bayes.SelectiveNaiveBayes` | Naive Bayes | Langley & Sage, UAI 1994 |
| `naive_bayes.SuperParentTANClassifier` | TAN | Keogh & Pazzani, Int. J. on AI Tools 2002 |
| `naive_bayes.SelectiveKDBClassifier` | KDB | Martínez, Webb, Chen & Zaidi, JMLR 2016 |
| `naive_bayes.LazyEliminationAODEClassifier` | AODE | Zheng & Webb, ICML 2006 |
| `naive_bayes.GainRatioWeightedNB` | Naive Bayes | Zhang & Sheng, ICDM 2004 |
| `naive_bayes.ModelAveragedNB` | Naive Bayes | Dash & Cooper, ICML 2002 |
| `naive_bayes.MDLDiscretizedNB` | Naive Bayes | Fayyad & Irani, IJCAI 1993; Dougherty, Kohavi & Sahami, ICML 1995 |
| `naive_bayes.DFENaiveBayes` | Naive Bayes | Su, Zhang, Ling & Matwin, ICML 2008 |
| `naive_bayes.TreeWeightedNB` | Gaussian naive Bayes | Hall, Knowledge-Based Systems 2007 |
| `naive_bayes.LocallyWeightedNBClassifier` | Naive Bayes | Frank, Hall & Pfahringer, UAI 2003 |
| `naive_bayes.KDBClassifier` | Naive Bayes | Sahami, KDD 1996 |
| `naive_bayes.NBTreeClassifier` | Naive Bayes, C4.5 / CART | Kohavi, KDD 1996 |
| `naive_bayes.HiddenNaiveBayesClassifier` | Naive Bayes | Zhang, Jiang & Su, AAAI 2005 |
| `naive_bayes.FlexibleNaiveBayes` | Gaussian naive Bayes | John & Langley, UAI 1995 |
| `neighbors.DANNClassifier` | k-NN classification | Hastie & Tibshirani, IEEE TPAMI 1996 |
| `neighbors.LoessRegressor` | k-NN regression | Cleveland & Devlin, JASA 1988 |
| `neighbors.FuzzyKNNClassifier` | k-NN | Keller, Gray & Givens, IEEE TSMC 1985 |
| `neighbors.LocalMeanKNNClassifier` | k-NN | Mitani & Hamamoto, Pattern Recognition Letters 2006 |
| `neighbors.PseudoNearestNeighborClassifier` | k-NN | Zeng, Yang & Zhao, Expert Systems with Applications 2009 |
| `neighbors.DistanceWeightedKNNClassifier` | k-NN | Dudani, IEEE TSMC 1976 |
| `neighbors.AdaptiveKNNClassifier` | k-NN | Wang, Neskovic & Cooper, Pattern Recognition Letters 2007 |
| `neighbors.OptimallyWeightedNNClassifier` | k-NN | Samworth, Annals of Statistics 2012 |
| `neighbors.KNCNClassifier` | k-NN | Sánchez, Pla & Ferri, Pattern Recognition Letters 1997 |
| `neighbors.HubnessFuzzyKNNClassifier` | k-NN | Tomašev, Radovanović, Mladenić & Ivanović, IJMLC 2014 |
| `neighbors.EditedNNClassifier` | 1-NN | Wilson, IEEE TSMC 1972 |
| `neighbors.LMKNCNClassifier` | k-NN | Gou, Yi, Du & Xiong, The Computer Journal 2012 |
| `neighbors.MLMKHNNClassifier` | k-NN | Pan, Wang & Ku, Expert Systems with Applications 2017 |
| `neighbors.GeneralRegressionNNRegressor` | k-NN regression | Specht, IEEE Transactions on Neural Networks 1991 |
| `neighbors.ProbabilisticNNClassifier` | k-NN | Specht, Neural Networks 1990 |
| `neighbors.DualWeightedKNNClassifier` | k-NN | Gou, Luo & Xiong, CSEEE 2011 |
| `neighbors.CenterBasedNNClassifier` | 1-NN | Gao & Wang, Pattern Recognition 2007 |
| `neighbors.LMKHNCNClassifier` | k-NN | Mehta, Shen, Gou & Niu, Information 2018 |
| `neighbors.LMPNNClassifier` | k-NN | Gou, Zhan, Rao, Shen, Wang & He, Knowledge-Based Systems 2014 |
| `anomaly.RBDADetector` | LOF | Huang, Mehrotra & Mohan, J. Statistical Computation and Simulation 2013 |
| `anomaly.FastABODDetector` | LOF | Kriegel, Schubert & Zimek, KDD 2008 |
| `anomaly.KNNDistanceDetector` | LOF | Ramaswamy, Rastogi & Shim, SIGMOD 2000 |
| `anomaly.HBOSDetector` | LOF | Goldstein & Dengel, KI 2012 |
| `ensemble.RotationForestClassifier` | Random forest | Rodríguez, Kuncheva & Alonso, IEEE TPAMI 2006 |
| `ensemble.RotBoostClassifier` | AdaBoost, Rotation Forest | Zhang & Zhang, Pattern Recognition Letters 2008 |
| `ensemble.LogitBoostClassifier` | AdaBoost | Friedman, Hastie & Tibshirani, Annals of Statistics 2000 |
| `ensemble.GentleAdaBoostClassifier` | AdaBoost | Friedman, Hastie & Tibshirani, Annals of Statistics 2000 |
| `ensemble.ModestAdaBoostClassifier` | AdaBoost | Vezhnevets & Vezhnevets, GraphiCon 2005 |
| `ensemble.MultiBoostClassifier` | AdaBoost | Webb, Machine Learning 2000 |
| `ensemble.LocalLinearForestRegressor` | Random forest | Friedberg, Tibshirani, Athey & Wager, JCGS 2020 |
| `ensemble.ArcX4Classifier` | AdaBoost | Breiman, Annals of Statistics 1998 |
| `ensemble.MadaBoostClassifier` | AdaBoost | Domingo & Watanabe, COLT 2000 |
| `ensemble.ObliqueRandomForestClassifier` | Random forest | Menze, Kelm, Splitthoff, Koethe & Hamprecht, ECML PKDD 2011 |
| `ensemble.ForestRCClassifier` | Random forest | Breiman, Machine Learning 2001 |
| `ensemble.OrderedBaggingClassifier` | Bagging | Martínez-Muñoz & Suárez, ICML 2006 |
| `ensemble.RandomProjectionEnsembleClassifier` | LDA | Cannings & Samworth, JRSS-B 2017 |
| `ensemble.IvoteClassifier` | Bagging | Breiman, Machine Learning 1999 |
| `ensemble.CascadeGeneralizationClassifier` | CART | Gama & Brazdil, Machine Learning 2000 |
| `ensemble.IteratedBaggingRegressor` | Bagging | Breiman, Machine Learning 2001 |
| `ensemble.RuleFitRegressor` | Gradient boosting, lasso | Friedman & Popescu, Annals of Applied Statistics 2008 |
| `svm.RelevanceVectorRegressor` | Support vector regression | Tipping, JMLR 2001; Tipping & Faul, AISTATS 2003 |
| `svm.LSSVMClassifier` | SVM | Suykens & Vandewalle, Neural Processing Letters 1999 |
| `svm.KernelFisherDiscriminant` | SVM | Mika, Rätsch, Weston, Schölkopf & Müller, NNSP 1999 |
| `svm.WeightedLSSVMRegressor` | SVR | Suykens, De Brabanter, Lukas & Vandewalle, Neurocomputing 2002 |
| `svm.FuzzySVC` | SVM | Lin & Wang, IEEE Transactions on Neural Networks 2002 |
| `tree.LogisticModelTreeClassifier` | C4.5 / CART, logistic regression | Landwehr, Hall & Frank, Machine Learning 2005 |
| `tree.M5ModelTreeRegressor` | Regression tree (CART) | Quinlan 1992; Wang & Witten, ECML 1997 |
| `tree.StackedTreesRegressor` | CART | Breiman, Machine Learning 1996 |
| `tree.HellingerTreeClassifier` | CART | Cieslak, Hoens, Chawla & Kegelmeyer, Data Mining and Knowledge Discovery 2012 |
| `tree.KSTreeClassifier` | CART | Friedman, IEEE Transactions on Computers 1977 |
| `tree.ProbabilityEstimationTreeClassifier` | CART | Provost & Domingos, Machine Learning 2003 |
| `tree.DKMTreeClassifier` | CART | Dietterich, Kearns & Mansour, ICML 1996 |
| `tree.HHCARTClassifier` | CART | Wickramarachchi, Robertson, Reale, Price & Brown, CSDA 2016 |
| `linear_model.FirthLogisticRegression` | Logistic regression | Firth, Biometrika 1993; Puhr et al., Statistics in Medicine 2017 (FLIC/FLAC) |
| `linear_model.CauchyLogisticRegression` | Logistic regression | Gelman, Jakulin, Pittau & Su, Annals of Applied Statistics 2008 |
| `linear_model.LogFLogisticRegression` | Logistic regression | Greenland & Mansournia, Statistics in Medicine 2015 |
| `linear_model.RelaxedLasso`, `RelaxedLassoCV` | Lasso | Meinshausen, CSDA 2007 |
| `linear_model.AdaptiveLasso`, `AdaptiveLassoCV` | Lasso | Zou, JASA 2006 |
| `linear_model.NonconvexPenaltyRegression`, `NonconvexPenaltyRegressionCV` (MCP, SCAD) | Lasso | Zhang, Annals of Statistics 2010; Fan & Li, JASA 2001 |
| `linear_model.Bolasso` | Lasso (variable selection) | Bach, ICML 2008 |
| `linear_model.HorseshoeRegressor` | Lasso | Carvalho, Polson & Scott, Biometrika 2010 |
| `linear_model.BayesianLassoRegressor` | Lasso | Park & Casella, JASA 2008 |
| `linear_model.DantzigSelectorCV` | Lasso | Candès & Tao, Annals of Statistics 2007 |
| `linear_model.HKBRidgeRegressor` | Ridge regression | Hoerl, Kennard & Baldwin, Communications in Statistics 1975 |
| `linear_model.KibriaRidgeRegressor` | Ridge regression | Kibria, Communications in Statistics 2003 |
| `linear_model.ELMRegressor` | SVR | Huang, Zhou, Ding & Zhang, IEEE TSMC-B 2012 |
| `linear_model.LiuRegressor` | Ridge regression | Liu, Communications in Statistics 1993 |
| `linear_model.AlmostUnbiasedLiuRegressor` | Ridge regression | Akdeniz & Kaçıranlar, Communications in Statistics 1995 |
| `linear_model.IterativeHKBRidgeRegressor` | Ridge regression | Hoerl & Kennard, Communications in Statistics 1976 |
| `linear_model.JackknifedRidgeRegressor` | Ridge regression | Singh, Chaubey & Dwivedi, Sankhya B 1986 |
| `linear_model.LawlessWangRidgeRegressor` | Ridge regression | Lawless & Wang, Communications in Statistics 1976 |
| `linear_model.L2BoostRegressor` | Lasso | Bühlmann & Yu, JASA 2003; Bühlmann, Annals of Statistics 2006 |
| `linear_model.MARSRegressor` | Linear regression, CART | Friedman, Annals of Statistics 1991 |
| `linear_model.PSplineGAMRegressor` | Linear regression | Hastie & Tibshirani, Statistical Science 1986; Eilers & Marx, Statistical Science 1996 |
| `linear_model.AdaptiveElasticNetCV` | Elastic net | Zou & Zhang, Annals of Statistics 2009 |
| `linear_model.NonNegativeGarroteCV` | Lasso | Breiman, Technometrics 1995 |
| `linear_model.TwinBoostRegressor` | L2 boosting | Bühlmann & Hothorn, Statistics and Computing 2010 |
| `linear_model.PSplineBoostRegressor` | P-spline GAM | Schmid & Hothorn, CSDA 2008 |
| `anomaly.RSHashDetector` | Isolation Forest, subspace detectors | Sathe & Aggarwal, ICDM 2016 |
| `anomaly.LeSiNNDetector` | Isolation Forest, k-NN detector | Pang, Ting & Albrecht, ICDM Workshops 2015 |
| `anomaly.ExtendedIsolationForestDetector` | Isolation Forest | Hariri, Carrasco Kind & Brunner, IEEE TKDE 2021 |

## Citing

If you use aspective, please cite it via [`CITATION.cff`](CITATION.cff) (or
GitHub's "Cite this repository" button) and the original paper of each
estimator you use.

## Contributing

Proposals for new estimators are welcome: open an
[estimator proposal](https://github.com/OliverHennhoefer/aspective/issues/new?template=estimator_proposal.md).
See [CONTRIBUTING.md](CONTRIBUTING.md) for the bar an estimator has to clear
and the development setup:

```bash
uv sync --extra pyod                 # package, tests and the bench/ testbed
uv run pytest                        # unit tests and the benchmark gate check
uv run aspective-bench run my-model  # benchmark a model, see bench/README.md
```
