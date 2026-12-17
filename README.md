<p align="center">
  <a href="https://oliverhennhoefer.github.io/aspective/">
    <img src="https://raw.githubusercontent.com/OliverHennhoefer/aspective/main/docs/img/aspective.png" alt="aspective" width="440">
  </a>
</p>

<p align="center">
  Variants of classic estimators from the literature, each benchmarked<br>
  against the model it improves on, with the scikit-learn API.
</p>

<p align="center">
  <a href="https://github.com/OliverHennhoefer/aspective/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/OliverHennhoefer/aspective/tests.yml?branch=main&label=tests" alt="Tests"></a>
  <a href="https://codecov.io/gh/OliverHennhoefer/aspective"><img src="https://codecov.io/gh/OliverHennhoefer/aspective/graph/badge.svg" alt="Coverage"></a>
  <a href="https://oliverhennhoefer.github.io/aspective/"><img src="https://img.shields.io/badge/docs-online-black" alt="Documentation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/OliverHennhoefer/aspective?color=black" alt="MIT license"></a>
</p>

---

Naive Bayes, LDA, k-NN, CART, random forests, AdaBoost, ridge, the lasso,
logistic regression and Isolation Forest are the workhorses of applied
machine learning. The literature has published variants of each that fix a
known weakness. aspective implements 107 of them, and keeps only those that
are statistically non-inferior to their vanilla model on dozens of public
datasets ([results](bench/RESULTS.md)).

```bash
pip install aspective          # add [pyod] to make the detectors PyOD detectors
```

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
from aspective.naive_bayes import AODEClassifier

X, y = load_wine(return_X_y=True)
cross_val_score(AODEClassifier(n_bins=5), X, y).mean()
```

Every supervised estimator passes scikit-learn's `check_estimator`, so
pipelines, grid search and cross-validation work as usual.

| Module | Variants of | Estimators |
|---|---|---|
| `discriminant_analysis` | LDA, QDA | 3 |
| `naive_bayes` | Naive Bayes | 20 |
| `neighbors` | k-NN | 19 |
| `ensemble` | Random forests, bagging, AdaBoost | 17 |
| `tree` | CART | 8 |
| `svm` | SVM, SVR | 5 |
| `linear_model` | Ridge, lasso, logistic regression | 28 |
| `anomaly` | LOF, Isolation Forest | 7 |

**[Documentation](https://oliverhennhoefer.github.io/aspective/)** ·
[Choosing an estimator](https://oliverhennhoefer.github.io/aspective/user_guide/choosing/) ·
[API](https://oliverhennhoefer.github.io/aspective/api/) ·
[Benchmarks](bench/README.md) ·
[Contributing](CONTRIBUTING.md)

If you use aspective, please cite it ([`CITATION.cff`](CITATION.cff)) and
the paper of each estimator you use.
