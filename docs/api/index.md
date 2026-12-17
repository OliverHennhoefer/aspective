# API reference

aspective mirrors scikit-learn's module layout: each estimator lives where
its vanilla model lives in scikit-learn, and anomaly detectors in
`aspective.anomaly`.

| Module | Variants of | Estimators |
|---|---|---|
| [`aspective.discriminant_analysis`](discriminant_analysis.md) | LDA, QDA | 3 |
| [`aspective.naive_bayes`](naive_bayes.md) | Naive Bayes | 20 |
| [`aspective.neighbors`](neighbors.md) | k-NN | 19 |
| [`aspective.ensemble`](ensemble.md) | Random forests, bagging, AdaBoost | 17 |
| [`aspective.tree`](tree.md) | CART | 8 |
| [`aspective.svm`](svm.md) | SVM, SVR | 5 |
| [`aspective.linear_model`](linear_model.md) | Ridge, lasso, logistic regression | 28 |
| [`aspective.anomaly`](anomaly.md) | LOF, Isolation Forest | 7 |

**Conventions.** Supervised estimators pass scikit-learn's
`check_estimator` and work with pipelines, `GridSearchCV`, `clone` and
stacking. Hyperparameters chosen internally by cross-validation or
leave-one-out are searched over a plural parameter (`alphas`, `Cs`,
`sigmas`) and reported with a trailing underscore (`alpha_`, `C_`,
`sigma_`). Anomaly detectors follow PyOD's `BaseDetector` contract: higher
`decision_function` scores are more anomalous, `predict` returns 0 for
inliers and 1 for outliers, and with PyOD installed they *are* PyOD
detectors.
