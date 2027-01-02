# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

First release.

### Added

- 107 estimators in eight modules that mirror scikit-learn's layout:
  `discriminant_analysis`, `naive_bayes`, `neighbors`, `ensemble`, `tree`,
  `svm`, `linear_model` and `anomaly`. Each implements a peer-reviewed
  paper and passes the benchmark gate.
- Supervised estimators pass scikit-learn's `check_estimator`; anomaly
  detectors follow PyOD's `BaseDetector` contract and subclass it when
  PyOD is installed (`aspective[pyod]`).
- Every docstring describes all parameters and attributes, names the
  vanilla model it is benchmarked against, cites its paper and has an
  example that runs as a doctest.
- Documentation site with a guide to choosing an estimator, the benchmark
  protocol, a catalog of every model considered and an API reference.
- Benchmark testbed in `bench/` (`aspective-bench`): fixed public suites
  (PMLB, OpenML-CTR23, ADBench), a non-inferiority gate checked in CI,
  leaderboards, a probabilistic track, and `verify`, which replays an
  estimator after a refactor and re-stamps its result only when every fold
  score reproduces.
- CI on Python 3.10 to 3.14 with and without PyOD, Ruff, coverage, docs
  build and trusted publishing to PyPI on `v*` tags.

### Changed

- `LoessRegressor` replaces `PolynomialFeatures` and `einsum` Gram assembly
  with contiguous broadcast feature construction and block-intercept matrix
  multiplies while keeping `NearestNeighbors` for exact tie-breaking.
- `ArrayTree.apply` traverses nodes actively instead of projecting all rows
  against all hyperplanes, `StackedTreesRegressor` reuses full trees with
  nested cost-complexity pruning and `ccp_pruning_path`, and
  `M5ModelTreeRegressor` aggregates disjoint child SSEs instead of copying
  residuals, computes feature standard deviations once per node, skips
  internal linear fits when pruning and smoothing are off, and caches leaf
  slices during prediction.
- `KernelFisherDiscriminant`, `LSSVC`, and `WeightedLSSVR` reduce linear
  algebra overhead via centered scatter with Cholesky solves (and `eigh`
  fallback) in KFD, single-column binary solves and `eigh(..., driver="evd")`
  in LS-SVM, and vectorized `Cs` evaluation plus a Cholesky Schur-complement
  reweighting step in Weighted LS-SVM.
- Anomaly detectors (`ExtendedIsolationForestDetector`, `FastABODDetector`,
  `LeSiNNDetector`, `RBDADetector`, `RSHashDetector`, and
  `KNNDistanceDetector`) reduce overhead with pre-allocated tree arrays and
  DFS `path_length`, batched `cdist` scoring in LeSiNN, packed integer cell
  keys with a `log2` lookup table in RS-Hash, division-free angle factors in
  FastABOD, vectorized binary-search rank lookup in RBDA, and avoiding
  brute-force OpenMP overhead on small inputs.
- `MixtureDiscriminantAnalysis` avoids repeated Cholesky solves and SciPy
  `logsumexp` overhead by whitening samples once per EM iteration with
  `solve_triangular`, using a NumPy log-sum-exp helper, grouping classes into
  contiguous slices with a stable sort, and caching log weights/priors and
  whitened subclass means.

### Fixed

- `FuzzyKNNClassifier.predict_proba` scales non-exact neighbour rows by each
  row's minimum distance before raising to `2 / (m - 1)`, preventing
  overflow/underflow (`NaN`) when `m` is close to `1` or distances are very
  large.
- `AdaptiveKNNClassifier.predict_proba` searches all training samples with
  chunked `cdist` instead of truncating to the `max(10 * k, 50)` Euclidean
  neighbours, matching Wang, Neskovic & Cooper (2007). Its benchmark was
  rerun (`passed: true`, verdict `non-inferior` to `k-NN (k=5)` across 68
  datasets).
- `LSSVC` now accepts positive integer `gamma` values and rejects
  non-positive values (`Interval(Real, 0, None, closed="neither")`), matching
  the other kernel estimators.
- `RelevanceVectorRegressor` checks `abs(col[active])` in its collinearity
  guard so negated duplicate features (e.g. `-x` alongside `x` for
  `kernel="linear"`) are skipped.
- `RBDADetector` clipped `self._sorted` to `max(max_rank, n_neighbors)` instead
  of `max_rank`, so ranks could exceed `max_rank + 1` when
  `max_rank < n_neighbors`. It now keeps at most `max_rank` distances (behavior
  with the default `max_rank >= n_neighbors` is unchanged).
- `PNNClassifier` and `GRNNRegressor` set the unit of their kernel-width
  grid from distances with rounding noise, so a sample could count as its
  own nearest neighbour and the chosen width depended on the BLAS. The
  scale is now computed exactly; both benchmarks were rerun with unchanged
  verdicts (superior and non-inferior to tuned k-NN).
