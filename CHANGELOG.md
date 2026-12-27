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

- `ArrayTree.apply` traverses nodes actively instead of projecting all rows
  against all hyperplanes, `StackedTreesRegressor` reuses full trees with
  nested cost-complexity pruning and `ccp_pruning_path`, and
  `M5ModelTreeRegressor` aggregates disjoint child SSEs instead of copying
  residuals, computes feature standard deviations once per node, skips
  internal linear fits when pruning and smoothing are off, and caches leaf
  slices during prediction.

### Fixed

- `PNNClassifier` and `GRNNRegressor` set the unit of their kernel-width
  grid from distances with rounding noise, so a sample could count as its
  own nearest neighbour and the chosen width depended on the BLAS. The
  scale is now computed exactly; both benchmarks were rerun with unchanged
  verdicts (superior and non-inferior to tuned k-NN).
