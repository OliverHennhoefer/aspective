---
hide:
  - navigation
  - toc
---

# aspective { .asp-sr-only }

<div class="asp-hero" markdown>

![aspective](img/aspective.png)

<p class="asp-tagline">Variants of classic estimators from the literature, each benchmarked against the model it improves on, with the scikit-learn API.</p>

[Get started](getting-started/quickstart.md){ .md-button .md-button--primary }
[Choose an estimator](user_guide/choosing.md){ .md-button }

</div>

Naive Bayes, LDA, k-NN, CART, random forests, AdaBoost, the lasso, ridge,
logistic regression and Isolation Forest are the workhorses of applied
machine learning. The literature has published variants of each that fix a
known weakness. aspective collects the ones that hold up.

<div class="grid cards" markdown>

-   **From the literature**

    ---

    Each estimator implements a peer-reviewed paper that compared it with
    the vanilla model. Its docstring cites the paper and says when to use it.

-   **Benchmark-gated**

    ---

    On dozens of public datasets, each estimator is statistically
    non-inferior to its vanilla model. Those that fail are
    [removed](models.md).

-   **Drop-in**

    ---

    Supervised estimators pass `check_estimator`, so pipelines, grid search
    and cross-validation work. Detectors follow PyOD's API.

</div>

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
from aspective.naive_bayes import AODEClassifier

X, y = load_wine(return_X_y=True)
cross_val_score(AODEClassifier(n_bins=5), X, y).mean()
```

| Module | Variants of | Estimators |
|---|---|---|
| [`discriminant_analysis`](api/discriminant_analysis.md) | LDA, QDA | 3 |
| [`naive_bayes`](api/naive_bayes.md) | Naive Bayes | 20 |
| [`neighbors`](api/neighbors.md) | k-NN | 19 |
| [`ensemble`](api/ensemble.md) | Random forests, bagging, AdaBoost | 17 |
| [`tree`](api/tree.md) | CART | 8 |
| [`svm`](api/svm.md) | SVM, SVR | 5 |
| [`linear_model`](api/linear_model.md) | Ridge, lasso, logistic regression | 28 |
| [`anomaly`](api/anomaly.md) | LOF, Isolation Forest | 7 |
