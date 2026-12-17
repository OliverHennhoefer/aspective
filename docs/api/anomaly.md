# Anomaly detection

Unsupervised outlier detectors with PyOD's `BaseDetector` contract: after
`fit(X)` they expose `decision_scores_` (higher is more anomalous),
`threshold_` and `labels_` (0 inlier, 1 outlier), and `decision_function`,
`predict` and `predict_proba` score new data. With `pip install
"aspective[pyod]"` they subclass PyOD's own base class and work inside PyOD's
ensembles and thresholding.

| Estimator | Variant of | Paper |
|---|---|---|
| [`RSHashDetector`][aspective.anomaly.RSHashDetector] | Isolation Forest | Sathe & Aggarwal, ICDM 2016 |
| [`LeSiNNDetector`][aspective.anomaly.LeSiNNDetector] | Isolation Forest | Pang, Ting & Albrecht, ICDM Workshops 2015 |
| [`RBDADetector`][aspective.anomaly.RBDADetector] | LOF | Huang, Mehrotra & Mohan, J. Statistical Computation and Simulation 2013 |
| [`FastABODDetector`][aspective.anomaly.FastABODDetector] | LOF | Kriegel, Schubert & Zimek, KDD 2008 |
| [`KNNDistanceDetector`][aspective.anomaly.KNNDistanceDetector] | LOF | Ramaswamy, Rastogi & Shim, SIGMOD 2000 |
| [`HBOSDetector`][aspective.anomaly.HBOSDetector] | LOF | Goldstein & Dengel, KI 2012 |
| [`ExtendedIsolationForestDetector`][aspective.anomaly.ExtendedIsolationForestDetector] | Isolation Forest | Hariri, Carrasco Kind & Brunner, IEEE TKDE 2021 |

::: aspective.anomaly.RSHashDetector

::: aspective.anomaly.LeSiNNDetector

::: aspective.anomaly.RBDADetector

::: aspective.anomaly.FastABODDetector

::: aspective.anomaly.KNNDistanceDetector

::: aspective.anomaly.HBOSDetector

::: aspective.anomaly.ExtendedIsolationForestDetector
