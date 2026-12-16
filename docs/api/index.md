# API reference

aspective follows scikit-learn's module layout, so each estimator lives where
its vanilla version lives in scikit-learn (or, for anomaly detectors, in
PyOD).

| Module | Estimators |
|---|---|
| [`aspective.discriminant_analysis`](discriminant_analysis.md) | Regularized, mixture and flexible discriminant analysis |
| [`aspective.naive_bayes`](naive_bayes.md) | Semi-naive Bayes: AODE, WAODE, lazy-elimination AODE, A2DE, TAN, ATAN, SuperParent TAN, KDB, selective KDB, hidden naive Bayes, WANBIA, locally weighted, selective, model-averaged and gain-ratio weighted naive Bayes, naive Bayes on MDL-discretized features, flexible naive Bayes, NBTree |
| [`aspective.neighbors`](neighbors.md) | Adaptive-metric k-NN (DANN), fuzzy, hubness-aware fuzzy, local mean, pseudo, k-nearest centroid, local mean k-nearest centroid, Wilson-edited, distance-weighted, adaptive and optimally weighted k-NN, and LOESS |
| [`aspective.ensemble`](ensemble.md) | Rotation Forest, RotBoost, oblique random forests, Forest-RC, LogitBoost, Gentle AdaBoost, MultiBoost, Modest AdaBoost, Arc-x4, MadaBoost, random projection ensembles, ordered bagging, iterated bagging, RuleFit, local linear forests |
| [`aspective.tree`](tree.md) | HHCART oblique trees, M5 model trees, logistic model trees, stacked regression trees |
| [`aspective.svm`](svm.md) | Least-squares SVM classification, kernel Fisher discriminant, relevance vector machine regression |
| [`aspective.linear_model`](linear_model.md) | Hoerl–Kennard–Baldwin ridge, Firth, Cauchy-prior and log-F logistic regression, relaxed, adaptive and nonconvex lasso, Dantzig selector, adaptive elastic net, non-negative garrote, Bolasso, horseshoe regression, Bayesian lasso, L2Boost, twin boosting, P-spline boosting, MARS, P-spline GAMs |
| [`aspective.anomaly`](anomaly.md) | RS-Hash, LeSiNN, Extended Isolation Forest, RBDA, FastABOD, k-th nearest neighbour distance, HBOS |

Every supervised estimator passes scikit-learn's `check_estimator`, so it
works with pipelines, `GridSearchCV`, `cross_val_score`, `clone` and the rest
of scikit-learn. Every anomaly detector follows PyOD's `BaseDetector`
contract, and *is* a PyOD detector when PyOD is installed.
