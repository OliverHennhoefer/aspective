# Naive Bayes

Semi-naive Bayes classifiers relax the independence assumption of naive Bayes
while keeping its speed and its robustness on small samples. The discrete
ones (AODE, WAODE, lazy-elimination AODE, A2DE, TAN, ATAN, SuperParent TAN,
KDB, selective KDB, HNB, WANBIA, locally weighted, selective and gain-ratio weighted naive Bayes)
treat every distinct value as a category, or
cut continuous features into `n_bins` quantile bins; `NBTreeClassifier` cuts
them by Fayyad and Irani's entropy method by default, and `FlexibleNB`
keeps them continuous.

| Estimator | Variant of | Paper |
|---|---|---|
| [`AODEClassifier`][aspective.naive_bayes.AODEClassifier] | Naive Bayes | Webb, Boughton & Wang, Machine Learning 2005 |
| [`A2DEClassifier`][aspective.naive_bayes.A2DEClassifier] | Naive Bayes | Webb, Boughton, Zheng, Ting & Salem, Machine Learning 2012 |
| [`TANClassifier`][aspective.naive_bayes.TANClassifier] | Naive Bayes | Friedman, Geiger & Goldszmidt, Machine Learning 1997 |
| [`WAODEClassifier`][aspective.naive_bayes.WAODEClassifier] | AODE | Jiang & Zhang, PRICAI 2006 |
| [`ATANClassifier`][aspective.naive_bayes.ATANClassifier] | TAN | Jiang, Cai, Wang & Zhang, Knowledge-Based Systems 2012 |
| [`WANBIAClassifier`][aspective.naive_bayes.WANBIAClassifier] | Naive Bayes | Zaidi, Cerquides, Carman & Webb, JMLR 2013 |
| [`LocallyWeightedNB`][aspective.naive_bayes.LocallyWeightedNB] | Naive Bayes | Frank, Hall & Pfahringer, UAI 2003 |
| [`KDBClassifier`][aspective.naive_bayes.KDBClassifier] | Naive Bayes | Sahami, KDD 1996 |
| [`HiddenNB`][aspective.naive_bayes.HiddenNB] | Naive Bayes | Zhang, Jiang & Su, AAAI 2005 |
| [`NBTreeClassifier`][aspective.naive_bayes.NBTreeClassifier] | Naive Bayes, CART | Kohavi, KDD 1996 |
| [`FlexibleNB`][aspective.naive_bayes.FlexibleNB] | Gaussian naive Bayes | John & Langley, UAI 1995 |
| [`SelectiveNB`][aspective.naive_bayes.SelectiveNB] | Naive Bayes | Langley & Sage, UAI 1994 |
| [`SuperParentTANClassifier`][aspective.naive_bayes.SuperParentTANClassifier] | TAN | Keogh & Pazzani, Int. J. on AI Tools 2002 |
| [`SelectiveKDBClassifier`][aspective.naive_bayes.SelectiveKDBClassifier] | KDB | Martínez, Webb, Chen & Zaidi, JMLR 2016 |
| [`LazyEliminationAODEClassifier`][aspective.naive_bayes.LazyEliminationAODEClassifier] | AODE | Zheng & Webb, ICML 2006 |
| [`GainRatioWeightedNB`][aspective.naive_bayes.GainRatioWeightedNB] | Naive Bayes | Zhang & Sheng, ICDM 2004 |
| [`ModelAveragedNB`][aspective.naive_bayes.ModelAveragedNB] | Naive Bayes | Dash & Cooper, ICML 2002 |
| [`MDLDiscretizedNB`][aspective.naive_bayes.MDLDiscretizedNB] | Naive Bayes | Fayyad & Irani, IJCAI 1993; Dougherty, Kohavi & Sahami, ICML 1995 |
| [`DiscriminativeFrequencyNB`][aspective.naive_bayes.DiscriminativeFrequencyNB] | Naive Bayes | Su, Zhang, Ling & Matwin, ICML 2008 |
| [`TreeWeightedNB`][aspective.naive_bayes.TreeWeightedNB] | Gaussian naive Bayes | Hall, Knowledge-Based Systems 2007 |

::: aspective.naive_bayes.AODEClassifier

::: aspective.naive_bayes.A2DEClassifier

::: aspective.naive_bayes.TANClassifier

::: aspective.naive_bayes.WAODEClassifier

::: aspective.naive_bayes.ATANClassifier

::: aspective.naive_bayes.WANBIAClassifier

::: aspective.naive_bayes.LocallyWeightedNB

::: aspective.naive_bayes.KDBClassifier

::: aspective.naive_bayes.HiddenNB

::: aspective.naive_bayes.NBTreeClassifier

::: aspective.naive_bayes.FlexibleNB

::: aspective.naive_bayes.SelectiveNB

::: aspective.naive_bayes.SuperParentTANClassifier

::: aspective.naive_bayes.SelectiveKDBClassifier

::: aspective.naive_bayes.LazyEliminationAODEClassifier

::: aspective.naive_bayes.GainRatioWeightedNB

::: aspective.naive_bayes.ModelAveragedNB

::: aspective.naive_bayes.MDLDiscretizedNB

::: aspective.naive_bayes.DiscriminativeFrequencyNB

::: aspective.naive_bayes.TreeWeightedNB
