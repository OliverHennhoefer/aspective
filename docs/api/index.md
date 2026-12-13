# API reference

aspective follows scikit-learn's module layout, so each estimator lives where
its vanilla version lives in scikit-learn (or, for anomaly detectors, in
PyOD).

| Module | Estimators |
|---|---|
| [`aspective.discriminant_analysis`](discriminant_analysis.md) | Regularized and mixture discriminant analysis |
| [`aspective.naive_bayes`](naive_bayes.md) | Semi-naive Bayes: AODE, WAODE, A2DE, TAN, ATAN, KDB, hidden naive Bayes, WANBIA, locally weighted naive Bayes, flexible naive Bayes, NBTree |
| [`aspective.neighbors`](neighbors.md) | Adaptive-metric k-NN (DANN), fuzzy, local mean, pseudo, distance-weighted, adaptive and optimally weighted k-NN, and LOESS |
| [`aspective.ensemble`](ensemble.md) | Rotation Forest, oblique random forests, LogitBoost, Gentle AdaBoost, MultiBoost, Arc-x4, MadaBoost, iterated bagging, local linear forests |
| [`aspective.tree`](tree.md) | M5 model trees, logistic model trees |
| [`aspective.svm`](svm.md) | Relevance vector machine regression |
| [`aspective.linear_model`](linear_model.md) | Firth and Cauchy-prior logistic regression, relaxed, adaptive and nonconvex lasso, adaptive elastic net, non-negative garrote, Bolasso, L2Boost, twin boosting, P-spline boosting, MARS, P-spline GAMs |
| [`aspective.anomaly`](anomaly.md) | RS-Hash, LeSiNN, Extended Isolation Forest, RBDA |

Every supervised estimator passes scikit-learn's `check_estimator`, so it
works with pipelines, `GridSearchCV`, `cross_val_score`, `clone` and the rest
of scikit-learn. Every anomaly detector follows PyOD's `BaseDetector`
contract, and *is* a PyOD detector when PyOD is installed.
