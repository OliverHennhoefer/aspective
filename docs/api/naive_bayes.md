# Naive Bayes

Semi-naive Bayes classifiers relax the independence assumption of naive Bayes
while keeping its speed and its robustness on small samples. The discrete
ones (AODE, WAODE, A2DE, TAN, ATAN, KDB, HNB, WANBIA, locally weighted naive Bayes) treat every distinct value as a category, or
cut continuous features into `n_bins` quantile bins; `NBTreeClassifier` cuts
them by Fayyad and Irani's entropy method by default, and `FlexibleNaiveBayes`
keeps them continuous.

::: aspective.naive_bayes.AODEClassifier

::: aspective.naive_bayes.A2DEClassifier

::: aspective.naive_bayes.TANClassifier

::: aspective.naive_bayes.WAODEClassifier

::: aspective.naive_bayes.ATANClassifier

::: aspective.naive_bayes.WANBIAClassifier

::: aspective.naive_bayes.LocallyWeightedNBClassifier

::: aspective.naive_bayes.KDBClassifier

::: aspective.naive_bayes.HiddenNaiveBayesClassifier

::: aspective.naive_bayes.NBTreeClassifier

::: aspective.naive_bayes.FlexibleNaiveBayes
