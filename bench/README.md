# Benchmarks

Every estimator in aspective has to show that it is at least competitive with
the vanilla model it claims to improve on. It does not have to win
everywhere. This folder holds the harness that checks that, and its results
are in [`RESULTS.md`](RESULTS.md).

## Protocol

**Suites.** Fixed lists of public datasets, in [`suites.py`](src/aspective_bench/suites.py):

| Suite | Datasets | Source |
|---|---|---|
| `pmlb-classification` | 68 (31 binary, 37 multiclass) | [PMLB](https://github.com/EpistasisLab/pmlb) (Olson et al. 2017; Romano et al. 2022) |
| `pmlb-binary` | the 31 binary ones | PMLB |
| `pmlb-regression` | 31 | PMLB |
| `pmlb-ctr23-regression` | 52 (31 PMLB, 21 OpenML-CTR23) | PMLB and [OpenML-CTR23](https://www.openml.org/search?type=study&study_type=task&id=353) (Fischer, Feurer & Bischl 2023) |
| `adbench-classical` | 46 | [ADBench](https://github.com/Minqi824/ADBench) Classical, which includes ODDS (Han et al. 2022) |

Only real-world datasets are used, without missing values, and duplicates
of the same underlying data are removed. Classification datasets need at
least 10 rows in the smallest class and are dropped when a default decision
tree already reaches 99.5% accuracy, since every model ties on them. The
full rule is in `suites.py`; it was fixed before the added datasets were
run, and the suites change only on purpose, never to rescue a model.
PMLB has no more real regression datasets that meet the rule, so the
regression benchmarks run on `pmlb-ctr23-regression`, which adds the 21
OpenML-CTR23 datasets that meet it. Of CTR23's 35, six were produced by a
simulator, four are already in PMLB, two have missing values and two have
more than 60k rows; `suites.py` names them. OpenML files are pinned by data
id, file id and MD5, categorical features are coded as integers as in PMLB,
and the attributes OpenML marks to ignore are dropped. Datasets above 5000 rows are
subsampled once with a fixed seed, stratified by class. Files are downloaded
from GitHub or openml.org on first use and cached in `$ASPECTIVE_BENCH_CACHE` (default
`~/.cache/aspective-bench`) with a SHA-256 check.

**Evaluation.** 2x repeated 5-fold cross-validation, stratified for
classification. Anomaly detectors are fitted without labels on a
contaminated 70% split and scored on the held-out 30%, over 10 stratified
random splits (the ADBench protocol). Small-sample benchmarks (for example
Firth regression) use 10 stratified splits with a fixed number of training
rows. Every model of a benchmark sees exactly the same splits.

**Statistics.** Each model gets one score per dataset, the mean over its
folds. Datasets, not folds, are the unit of replication (Demšar 2006), so
all tests run on the per-dataset scores:

- **Non-inferiority (the gate):** a one-sided Wilcoxon signed-rank test of
  H0 "the candidate is typically worse than the predecessor by more than the
  margin". "Typically" is the pseudo-median of the per-dataset differences
  (their Hodges-Lehmann location), which is what the signed-rank test
  measures. The margin is 0.01 for accuracy, R² and ROC AUC and 0.005 for
  the Brier score.
- **Severe losses (tail guard):** a rank test barely notices a few very
  large losses. Among the datasets where the two models differ by more than
  five margins, a one-sided exact sign test asks whether the candidate loses
  significantly more often than it wins. Severe losses balanced by severe
  wins are a trade-off the docstring can state; severe losses with nothing
  in return fail the gate.
- **Two-sided Wilcoxon** for superiority or inferiority.
- **Friedman test with Nemenyi critical difference** over all models of a
  benchmark, including references, for the average-rank summary.

**Probabilistic track.** Point metrics cannot see what a probabilistic
model is good at, so three proper scoring rules are available as benchmark
metrics ([`probabilistic.py`](src/aspective_bench/probabilistic.py)):

| Metric | Scores | Model must provide | Margin |
|---|---|---|---|
| `crps` | Gaussian predictive distribution (Gneiting & Raftery 2007) | `predict(X, return_std=True)` | 0.01 |
| `nll` | the same, by negative log likelihood | `predict(X, return_std=True)` | 0.05 |
| `log_loss` | class probabilities over all classes | `predict_proba` | 0.02 |

CRPS and NLL are computed after dividing the target, mean and standard
deviation by the training target's standard deviation, so scores are in the
same units on every dataset and one margin fits all. CRPS is the metric of
choice for a gate; NLL punishes overconfidence without bound and is better
as a second look. The vanilla baseline for a probabilistic regressor is
`ResidualGaussianRegressor`: any point regressor plus one constant spread,
the root mean squared error of its out-of-fold predictions. A probabilistic
method has to beat it to show that its spread carries information.

```python
Benchmark(
    name="my-distributional-model",
    candidate=("My model", lambda: MyModel(random_state=0)),
    predecessors={"GB + residual Gaussian": lambda: ResidualGaussianRegressor(
        GradientBoostingRegressor(random_state=0), random_state=0)},
    suite="pmlb-regression",
    metric="crps",
)
```

**Verdicts.** `superior` (non-inferior and significantly better),
`non-inferior`, `severe losses` (non-inferior in the typical case, but
severe losses significantly outnumber severe wins), `inconclusive` (neither
shown non-inferior nor significantly worse), `inferior` (significantly worse
by more than the margin), and `too few datasets` (fewer than 10 usable).

**Gate.** A benchmark passes when the candidate runs without error on every
dataset of its suite and is `superior` or `non-inferior` against every
predecessor. References are shown for context only. `inconclusive` fails,
because "not shown to be worse" is not evidence of being competitive.
Verdicts are never read from the committed files: `check`, the tests and the
report recompute them from the committed per-dataset scores, so a change to
the statistics applies to every result without rerunning a model.

**Leaderboards.** `RESULTS.md` also ranks every model run on a suite
together: the candidates, their predecessors and references, and a fixed
set of standard methods with default settings (linear and ridge models,
CART, k-NN, SVMs, random forest, extra trees, gradient boosting and
histogram gradient boosting; Isolation Forest, LOF, one-class SVM and KDE for
anomaly detection; an elliptic envelope did not finish on InternetAds, whose
1555 features make its robust covariance fit impractical). The standards are defined in
`specs.py`, saved under `results/standards/` and never affect the gate.

**How reliable the gate is.** `RESULTS.md` has a table of the gate's pass
rate for a candidate whose true typical difference is known, simulated per
suite from the committed comparisons (their per-dataset differences,
centred at zero and resampled, so the real spread and tails between
datasets are kept). At one margin worse the gate passes about 6% of
candidates, close to the 5% it is designed for. An exactly equivalent
candidate, though, is still missed about a third of the time (33% on
classification, 30% on regression, 41% on anomaly detection; almost never
on the binary Brier suite). Most of the spread is genuine variation between
datasets, not fold noise (fold noise is 15 to 50% of it), so more CV
repeats do not help; only more datasets do. Growing the suites from
43/25/37 to 68/31/46 datasets lowered the miss rate less than hoped,
because the added datasets also widened the spread. Adding the 21
OpenML-CTR23 datasets to the 31 PMLB ones lowered the regression miss rate
from 34% to 30% and raised the pass rate at half a margin better from 70% to
78%; no regression verdict changed. A candidate that is genuinely better by
half a margin passes 78 to 85% of the time.

## Adding a model

1. Add a `Benchmark` to [`specs.py`](src/aspective_bench/specs.py): the candidate, its
   predecessor(s), a suite and a metric. Configure the predecessor like the
   candidate's building blocks (same trees, same binning, same bandwidth),
   so the comparison measures the paper's idea and not a tuning difference.
   ```python
   Benchmark(
       name="my-model",
       candidate=("My model", lambda: MyModel(random_state=0)),
       predecessors={"Vanilla": lambda: Vanilla(random_state=0)},
       suite="pmlb-classification",
       metric="accuracy",
   )
   ```
2. Check that it runs: `uv run aspective-bench run my-model --quick`
   (4 datasets, 3 folds, nothing saved).
3. Run it for real: `uv run aspective-bench run my-model`. Baselines that
   other benchmarks already use come from the score cache. This writes
   `results/my-model.json` and regenerates `RESULTS.md`.
4. Commit both.

The benchmark is a local testbed that lives next to the package: the heavy
runs happen only on your machine, never in CI.
`bench/tests/test_gate.py` runs with the normal test suite (`uv run pytest`,
locally and in CI). It fails if
a public estimator has no benchmark, if a committed result is stale (the spec,
the suite or the candidate's source file changed since it was run), or if a
benchmark does not pass. It reads the committed JSON only, so it is fast.

## Models removed by the gate

The first wave had nine estimators. These failed and were removed after one
retry with the setting their paper recommends, fixed before the retry ran:

| Estimator | Paper | Result |
|---|---|---|
| `RandomRotationRegressor` | Blaser & Fryzlewicz, JMLR 2016 | inferior to random forest: median R² −0.023, worse on 15 of 25 datasets |
| `RandomRotationClassifier` | Blaser & Fryzlewicz, JMLR 2016 | inconclusive vs random forest with min-max scaling (median −0.001) and with rank scaling (median −0.005) |
| `IDKDetector` | Ting et al., KDD 2020 | inconclusive vs Gaussian KDE and one-class SVM with Voronoi cells; the paper's hypersphere kernel was inconclusive at ψ = 16 and worse at ψ = 64 and 256 |
| `RobustKDEDetector` | Kim & Scott, JMLR 2012 | inconclusive vs plain KDE with Scott's bandwidth and with the paper's median nearest-neighbour bandwidth (median difference +0.000 both times) |

The second wave added nine candidates and removed these two, which failed
at the settings their paper recommends:

| Estimator | Paper | Result |
|---|---|---|
| `SupervisedPCARegressor` | Bair, Hastie, Paul & Tibshirani, JASA 2006 | inferior to PCR with CV-chosen components: median R² −0.010, worse on 13 of 25 datasets; it is built for many more features than samples, which PMLB does not have |
| `LoOPDetector` | Kriegel, Kröger, Schubert & Zimek, CIKM 2009 | inconclusive vs LOF at the same 20 neighbours (median ROC AUC −0.013, worse on 20 of 37): turning scores into probabilities with `erf` ties many points at 0 and near 1, which costs ranking quality |

The third wave added twenty-two candidates. Fifteen pass; these seven failed
at the settings their paper recommends, fixed before the run:

| Estimator | Paper | Result |
|---|---|---|
| `DARTClassifier` | Rashmi & Gilad-Bachrach, AISTATS 2015 | inconclusive vs gradient boosting with the same 200 depth-3 trees and learning rate 0.1 (median accuracy −0.006, worse on 16 of 43) |
| `DARTRegressor` | Rashmi & Gilad-Bachrach, AISTATS 2015 | inconclusive vs gradient boosting (median R² −0.001, worse on 11 of 25) |
| `SqrtLasso` | Belloni, Chernozhukov & Wang, Biometrika 2011 | inferior to LassoCV: the pivotal penalty over-shrinks, median R² −0.012, worse on 14 of 25 |
| `SCiForestDetector` | Liu, Ting & Zhou, ECML PKDD 2010 | inconclusive vs Isolation Forest (median ROC AUC −0.001, worse on 16 of 37) |
| `INFLODetector` | Jin, Tung, Han & Wang, PAKDD 2006 | inferior to LOF at the same 20 neighbours (median ROC AUC −0.019, worse on 21 of 37) |
| `AntiHubDetector` (AntiHub2) | Radovanović, Nanopoulos & Ivanović, IEEE TKDE 2015 | inferior to the k-NN distance detector (median ROC AUC −0.078, worse on 28 of 37); built for very high-dimensional data, which ADBench Classical mostly is not |
| `LDOFDetector` | Zhang, Hutter & Jin, PAKDD 2009 | inferior to the k-NN distance detector (median ROC AUC −0.121, worse on 27 of 37) |

SCiForest's range check at test time and AntiHub2's choice of the mixing
weight follow secondary descriptions; the full papers could not be checked.

KDEOS (Schubert, Zimek & Kriegel, SDM 2014) was written but not benchmarked:
the exact definition could not be checked against the paper, and the version
built from the description lost to LOF on a planted-outlier sanity check.

Firth's FLIC/FLAC corrections stay as options of `FirthLogisticRegression`,
which passes; at 100 training rows they were not shown better than maximum
likelihood, which the docstring states. The code is in the git history
(commit `aa38a9b` and earlier for the first wave, commit `2aa9e33` for the second, commit `b2bf66c` for the third) if a better configuration turns up.

### Re-test on the larger suites

The smaller suites missed a truly equivalent model a third of the time or
more, so the seven that had come out inconclusive were re-tested once on
the larger suites: restored from git history exactly as last tested, with
no retuning, and the result declared final in advance. All seven fail
again. `DARTClassifier` and `RandomRotationClassifier` are now inferior;
`DARTRegressor`, `SCiForestDetector`, `RobustKDEDetector`, `IDKDetector`
and `LoOPDetector` stay inconclusive. The six that were clearly inferior
were not re-tested.

### Fourth wave

The fourth wave built the shortlisted models not reached before.
`RelevanceVectorRegressor`, `GentleAdaBoostClassifier`,
`LogisticModelTreeClassifier`, `NBTreeClassifier` and `FuzzyKNNClassifier`
pass; logistic model
trees are significantly better than both tuned CART and logistic regression.
NBTree passed on its one retry: with the 5 quantile bins of the other naive
Bayes benchmarks it was superior to naive Bayes but inconclusive against
tuned CART (median accuracy −0.001, 10 severe losses against 5 severe wins);
with the paper's entropy/MDL discretization it is superior to naive Bayes
and non-inferior to CART. These failed at the
settings their papers recommend and were removed; PIDForest, Twin SVM and
the ADTree each failed again on one retry fixed before it ran:

| Estimator | Paper | Result |
|---|---|---|
| `PIDForestDetector` | Gopalan, Sharan & Wieder, NeurIPS 2019 | inferior to Isolation Forest (median ROC AUC −0.022, worse on 29 of 46); the retry scored held-out points outside the training range by widening their edge leaf instead of clipping them, and changed nothing (code at `bace773`) |
| `ModelAdjustedNeighborsRegressor` | Quinlan, ICML 1993 | inferior to M5 (median R² −0.019, worse on 29 of 52, 18 severe losses), though non-inferior to k-NN with tuned k (code at `bfa2e46`) |
| `TwinSVC` | Jayadeva, Khemchandani & Chandra, IEEE TPAMI 2007 | inferior to an RBF SVM with tuned C (median accuracy −0.019, worse on 21 of 31, 8 severe losses); the retry tuned c1 and c2 separately, as in the paper, instead of tying them, and changed nothing (code at `c0d0193`) |
| `AlternatingDecisionTreeClassifier` | Freund & Mason, ICML 1999 | inferior to AdaBoost with 200 depth-3 trees (median accuracy −0.011, worse on 17 of 31), non-inferior to tuned CART; the retry allowed up to 100 rounds instead of 50 and changed nothing (code at `a5e693a`) |
| `RealAdaBoostClassifier` | Schapire & Singer, Machine Learning 1999; Zhu, Zou, Rosset & Hastie, Statistics and Its Interface 2009 | inferior to AdaBoost (median accuracy −0.014, worse on 37 of 68, 11 severe losses, mostly on many-class datasets) (code at `93a6e75`) |
| `RelevanceVectorClassifier` | Tipping, JMLR 2001; Tipping & Faul, AISTATS 2003 | inconclusive against an RBF SVM with tuned C (median accuracy −0.005, worse on 12 of 31, 4 severe losses against 1 severe win) (code at `93a6e75`) |

HiCS (Keller, Müller & Böhm, ICDE 2012) was dropped before benchmarking: its
subspace search starts from every pair of features, 1.2 million on
InternetAds, with 50 statistical tests each in every split.

### Fifth wave

The fifth wave built the two large shortlisted forests. Both failed at
their reference packages' defaults and were removed (code at `156a1b5`):

| Estimator | Paper | Result |
|---|---|---|
| `ConditionalInferenceForestClassifier`, `ConditionalInferenceForestRegressor` | Hothorn, Hornik & Zeileis, JCGS 2006 | inferior to a random forest with 200 trees: median accuracy −0.017 (worse on 38 of 68), median R² −0.024 (worse on 32 of 52) |
| `DistributionalRandomForestRegressor` | Ćevid, Michel, Näf, Bühlmann & Meinshausen, JMLR 2022 | inferior on CRPS to a random forest with a constant out-of-fold sd (median −0.014 target sds, worse on 27 of 52) |

### Sixth wave

The sixth wave works through a shortlist of 30 further candidates in four
batches. Batch A: the five k-NN classifiers pass against k-NN with the same
5 neighbours (`LocalMeanKNNClassifier` and `PseudoNearestNeighborClassifier`
are significantly better), and `RBDADetector` passes against LOF. These
failed at their papers' settings and were removed (code at `90c0152`):

| Estimator | Paper | Result |
|---|---|---|
| `ODINDetector` | Hautamäki, Kärkkäinen & Fränti, ICPR 2004 | inferior to LOF (median ROC AUC −0.034, worse on 28 of 46) |
| `LDFDetector` | Latecki, Lazarevic & Pokrajac, MLDM 2007 | inconclusive against LOF (median +0.002, 9 severe losses) |
| `SimplifiedLOFDetector` | Schubert, Zimek & Kriegel, DMKD 2014 | inferior to LOF (median −0.007, worse on 19 of 46) |
| `NOFDetector` | Huang, Zhu, Yang & Feng, Knowledge-Based Systems 2016 | inferior to LOF (median −0.020, worse on 27 of 46) |

Batch B: four naive Bayes variants pass on the 68 classification datasets.
`WANBIAClassifier` and `LocallyWeightedNBClassifier` are significantly
better than naive Bayes, `ATANClassifier` than TAN, and `WAODEClassifier`
is non-inferior to AODE. Penalized LDA failed and was removed (code at
`27c3722`):

| Estimator | Paper | Result |
|---|---|---|
| `PenalizedLDA` | Witten & Tibshirani, JRSS-B 2011 | inferior to LDA (median accuracy −0.012, worse on 37 of 68), also on a retry that tuned the number of discriminant vectors as the paper does |

Batch C, ensembles and trees: `ArcX4Classifier` and `MadaBoostClassifier`
are non-inferior to AdaBoost with depth-3 trees on the 31 binary datasets,
`ObliqueRandomForestClassifier` to a random forest there, and
`IteratedBaggingRegressor` to bagging on the 52 regression datasets.
LPBoost and OC1 were dropped as too slow for the suite: LPBoost's linear
programs before its benchmark, OC1's randomized hill climbing during it. Batch D, linear models: `AdaptiveElasticNetCV` is
non-inferior to the elastic net, `NonNegativeGarroteCV` to the lasso,
`TwinBoostRegressor` to L2 boosting and `PSplineBoostRegressor` to the
P-spline GAM. These failed at their papers' settings
and were removed (code at `ea6e213`):

| Estimator | Paper | Result |
|---|---|---|
| `GUIDERegressor` | Loh, Statistica Sinica 2002 | inferior to tuned CART (median R² −0.013, worse on 29 of 52) |
| `ScaledLasso` | Sun & Zhang, Biometrika 2012 | inferior to the lasso (median R² −0.006, worse on 20 of 52) |
| `LADLasso` | Wang, Li & Jiang, JBES 2007 | inferior to the lasso (median R² −0.017, worse on 30 of 52) |
| `SpikeSlabLasso` | Ročková & George, JASA 2018 | inferior to the lasso (median R² −0.002, worse on 17 of 52, 10 severe losses) |
| `ProjectionPursuitRegressor` | Friedman & Stuetzle, JASA 1981 | inferior to the P-spline GAM (median R² −0.028, worse on 31 of 52, 22 severe losses); code at `2ebc37e` |

### Seventh wave

Ten further candidates, found by a second, deeper search of the
literature. On the 68 classification datasets, `FlexibleDiscriminantAnalysis`
(FDA with additive MARS) is significantly better than LDA,
`SelectiveNaiveBayes` than naive Bayes, `SelectiveKDBClassifier` than KDB
and `RotBoostClassifier` than AdaBoost; `SuperParentTANClassifier` is
non-inferior to TAN, `LazyEliminationAODEClassifier` to AODE,
`HHCARTClassifier` to tuned CART and `ForestRCClassifier` to a random
forest. These failed at their papers' settings and were removed (code at
`92f6a53`):

| Estimator | Paper | Result |
|---|---|---|
| `ArcGVClassifier` | Breiman, Neural Computation 1999 | inferior to AdaBoost on the 31 binary datasets (median accuracy −0.015, worse on 18, better on none) |
| `HuberAdaptiveLassoCV` | Lambert-Lacroix & Zwald, EJS 2011 | inferior to the lasso (median R² −0.006, worse on 16 of 52) |

### Eighth wave

Ten more candidates. `KNCNClassifier` is significantly better than k-NN
with the same 5 neighbours. `HubnessFuzzyKNNClassifier` is non-inferior to
k-NN, `GainRatioWeightedNB` to naive Bayes, `ModestAdaBoostClassifier` to
AdaBoost, `HorseshoeRegressor` to the lasso, `FastABODDetector` to LOF and
`LSSVMClassifier` to an RBF SVM with tuned C. `RuleFitRegressor` is
significantly better than gradient boosting at scikit-learn's defaults.
These failed at their papers' settings and were removed (code at
`a23fca1`):

| Estimator | Paper | Result |
|---|---|---|
| `COFDetector` | Tang, Chen, Fu & Cheung, PAKDD 2002 | inferior to LOF (median ROC AUC −0.014, worse on 27 of 46) |
| `StabilitySelectionRegressor` | Meinshausen & Bühlmann, JRSS-B 2010 | inferior to the lasso (median R² −0.224, worse on 46 of 52); it selects for error control, not prediction |

### Ninth wave

Ten more candidates. `LogFLogisticRegression` is significantly better than
maximum-likelihood logistic regression (Brier score), and
`KNNDistanceDetector` and `HBOSDetector` are significantly better than LOF.
`ModelAveragedNB` is non-inferior to naive Bayes, `OrderedBaggingClassifier`
to bagging with five times as many trees, and `DantzigSelectorCV` and
`BayesianLassoRegressor` to the lasso.
These failed at their papers' settings and were removed (code at
`fa4334a`):

| Estimator | Paper | Result |
|---|---|---|
| `DiagonalLDA` | Dudoit, Fridlyand & Speed, JASA 2002 | inferior to LDA (median accuracy −0.016, worse on 42 of 68); it was proposed for far more features than samples |
| `GLVQClassifier` | Sato & Yamada, NeurIPS 1995 | inconclusive against k-NN (median accuracy −0.009, worse on 31 of 68) |
| `CBLOFDetector` | He, Xu & Deng, Pattern Recognition Letters 2003 | inferior to LOF (median ROC AUC −0.126, worse on 34 of 46); the paper's size weighting ranks small outlying clusters low |

### Tenth wave

Nine more candidates. `LMKNCNClassifier` is significantly better than k-NN,
and `MDLDiscretizedNB` than naive Bayes with 5 quantile bins.
`EditedNNClassifier` is non-inferior to 1-NN, `KernelFisherDiscriminant` to
an RBF SVM with tuned C, `RandomProjectionEnsembleClassifier` to LDA,
`HKBRidgeRegressor` to ridge regression with CV, and
`StackedTreesRegressor` to CART with a tuned leaf size.
These failed at their papers' settings and were removed (code at
`8f55c67`):

| Estimator | Paper | Result |
|---|---|---|
| `ENNClassifier` | Tang & He, IEEE Computational Intelligence Magazine 2015 | 8 severe losses against k-NN, both with k tuned by CV as in the paper (median accuracy +0.001, mean −0.015, worse on 22 of 68); the first run with k = 5 had 10 |
| `NearestShrunkenCentroidClassifier` | Tibshirani, Hastie, Narasimhan & Chu, PNAS 2002 | inconclusive against Gaussian naive Bayes (median accuracy −0.003, worse on 28 of 68, better on 25); it was proposed for far more features than samples |

### Eleventh wave

Ten more candidates. `DFENaiveBayes` is significantly better than naive
Bayes on the same 10 bins, `MLMKHNNClassifier` than k-NN,
`HellingerTreeClassifier` than an unpruned CART with Laplace leaves (ROC
AUC), and `WeightedLSSVMRegressor` than an RBF SVR with tuned C.
`FuzzySVC` is non-inferior to an RBF SVM with tuned C, `IvoteClassifier` to
bagging, and `LawlessWangRidgeRegressor` and `KibriaRidgeRegressor` to
ridge regression with CV.
These failed at their papers' settings and were removed (code at
`b6b755a`):

| Estimator | Paper | Result |
|---|---|---|
| `AveBoost2Classifier` | Oza, MCS 2003 | inferior to AdaBoost with the same 100 stumps (median accuracy −0.024, worse on 22 of 31); the paper's gains were on data with 10% of the labels flipped |
| `ProximalSVC` | Fung & Mangasarian, KDD 2001 | inconclusive against a linear SVM with tuned C (median accuracy −0.001, mean −0.011, worse on 10 of 31, better on 4) |

### Twelfth wave

Ten less common methods. `ProbabilisticNNClassifier` is significantly
better than k-NN with tuned k, and `ELMRegressor` than an RBF SVR with
tuned C. `CenterBasedNNClassifier` is non-inferior to 1-NN,
`DualWeightedKNNClassifier` to k-NN, `CascadeGeneralizationClassifier` to
CART, `KSTreeClassifier` to an unpruned CART with Laplace leaves (ROC AUC),
`GeneralRegressionNNRegressor` to k-NN regression with tuned k, and
`LiuRegressor` to ridge regression with CV.
These failed at their papers' settings and were removed (code at
`1ed1c60`):

| Estimator | Paper | Result |
|---|---|---|
| `ELMClassifier` | Huang, Zhou, Ding & Zhang, IEEE TSMC-B 2012 | 7 severe losses against an RBF SVM with tuned C, with inputs scaled to [-1, 1] as in the paper (median accuracy −0.003, worse on 23 of 68); the first run, with standardized inputs, had 5 |
| `HalfSpaceTreesDetector` | Tan, Ting & Liu, IJCAI 2011 | inconclusive against Isolation Forest (median ROC AUC −0.006, worse on 20 of 46, 9 severe losses); it was proposed for streams, with a reference window of 250 points |

### Thirteenth wave

Ten more candidates, mostly close variants of families already in the
package. `LMKHNCNClassifier` is significantly better than k-NN,
`TreeWeightedNB` than Gaussian naive Bayes, and
`IterativeHKBRidgeRegressor` than ridge regression with CV.
`LMPNNClassifier` is non-inferior to k-NN, `DKMTreeClassifier` to an
unpruned entropy tree, `ProbabilityEstimationTreeClassifier` to CART with a
tuned leaf size (ROC AUC), and `JackknifedRidgeRegressor` and
`AlmostUnbiasedLiuRegressor` to ridge regression with CV.
These failed at their papers' settings and were removed (code at
`6ac129d`):

| Estimator | Paper | Result |
|---|---|---|
| `OutputSmearingRegressor` | Breiman, Machine Learning 2000 | inferior to bagging with the same 100 trees (median R² −0.007, worse on 21 of 52, 8 severe losses) |
| `RidgeLogisticRegression` | Schaefer, Roi & Wolfe, Communications in Statistics 1984 | inconclusive against maximum-likelihood logistic regression (median Brier score 0.000, mean worse by 0.042, worse on 9 of 31, 8 severe losses); the ridge step starts from the maximum-likelihood fit, which does not exist on separable data sets |

Every model ever considered, including those dropped before benchmarking
and those left out, is listed with its paper and outcome in
[`docs/models.md`](../docs/models.md), generated from
[`catalog.py`](src/aspective_bench/catalog.py).

## Commands

```bash
uv run aspective-bench list            # benchmarks and suites
uv run aspective-bench fetch           # download all datasets
uv run aspective-bench run [names]     # run (all by default), save, report
uv run aspective-bench run name --quick
uv run aspective-bench standards [suites]  # run the standard methods for the leaderboards
uv run aspective-bench report          # rebuild RESULTS.md
uv run aspective-bench check           # exit 1 unless the gate passes
```

A full run of all benchmarks takes roughly two to three hours on four cores.
