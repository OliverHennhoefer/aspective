# Linear models

Bias-reduced and Bayesian logistic regression, lasso variants that select
variables more reliably or shrink large effects less, and flexible additive
regression.

| Estimator | Variant of | Paper |
|---|---|---|
| [`FirthLogisticRegression`][aspective.linear_model.FirthLogisticRegression] | Logistic regression | Firth, Biometrika 1993; Puhr et al., Statistics in Medicine 2017 |
| [`CauchyLogisticRegression`][aspective.linear_model.CauchyLogisticRegression] | Logistic regression | Gelman, Jakulin, Pittau & Su, Annals of Applied Statistics 2008 |
| [`LogFLogisticRegression`][aspective.linear_model.LogFLogisticRegression] | Logistic regression | Greenland & Mansournia, Statistics in Medicine 2015 |
| [`RelaxedLasso`][aspective.linear_model.RelaxedLasso] |  |  |
| [`RelaxedLassoCV`][aspective.linear_model.RelaxedLassoCV] |  |  |
| [`AdaptiveLasso`][aspective.linear_model.AdaptiveLasso] |  |  |
| [`AdaptiveLassoCV`][aspective.linear_model.AdaptiveLassoCV] |  |  |
| [`NonconvexPenaltyRegression`][aspective.linear_model.NonconvexPenaltyRegression] |  |  |
| [`NonconvexPenaltyRegressionCV`][aspective.linear_model.NonconvexPenaltyRegressionCV] |  |  |
| [`Bolasso`][aspective.linear_model.Bolasso] | Lasso | Bach, ICML 2008 |
| [`L2BoostRegressor`][aspective.linear_model.L2BoostRegressor] | Lasso | Bühlmann & Yu, JASA 2003; Bühlmann, Annals of Statistics 2006 |
| [`MARSRegressor`][aspective.linear_model.MARSRegressor] | Linear regression, CART | Friedman, Annals of Statistics 1991 |
| [`PSplineGAMRegressor`][aspective.linear_model.PSplineGAMRegressor] | Linear regression | Hastie & Tibshirani, Statistical Science 1986; Eilers & Marx, Statistical Science 1996 |
| [`AdaptiveElasticNetCV`][aspective.linear_model.AdaptiveElasticNetCV] | Elastic net | Zou & Zhang, Annals of Statistics 2009 |
| [`NonNegativeGarroteCV`][aspective.linear_model.NonNegativeGarroteCV] | Lasso | Breiman, Technometrics 1995 |
| [`TwinBoostRegressor`][aspective.linear_model.TwinBoostRegressor] | L2 boosting | Bühlmann & Hothorn, Statistics and Computing 2010 |
| [`PSplineBoostRegressor`][aspective.linear_model.PSplineBoostRegressor] | P-spline GAM | Schmid & Hothorn, CSDA 2008 |
| [`HorseshoeRegressor`][aspective.linear_model.HorseshoeRegressor] | Lasso | Carvalho, Polson & Scott, Biometrika 2010 |
| [`BayesianLasso`][aspective.linear_model.BayesianLasso] | Lasso | Park & Casella, JASA 2008 |
| [`DantzigSelectorCV`][aspective.linear_model.DantzigSelectorCV] | Lasso | Candès & Tao, Annals of Statistics 2007 |
| [`HKBRidge`][aspective.linear_model.HKBRidge] | Ridge regression | Hoerl, Kennard & Baldwin, Communications in Statistics 1975 |
| [`KibriaRidge`][aspective.linear_model.KibriaRidge] | Ridge regression | Kibria, Communications in Statistics 2003 |
| [`ELMRegressor`][aspective.linear_model.ELMRegressor] | SVR | Huang, Zhou, Ding & Zhang, IEEE TSMC-B 2012 |
| [`LiuRegressor`][aspective.linear_model.LiuRegressor] | Ridge regression | Liu, Communications in Statistics 1993 |
| [`AlmostUnbiasedLiuRegressor`][aspective.linear_model.AlmostUnbiasedLiuRegressor] | Ridge regression | Akdeniz & Kaçıranlar, Communications in Statistics 1995 |
| [`IterativeHKBRidge`][aspective.linear_model.IterativeHKBRidge] | Ridge regression | Hoerl & Kennard, Communications in Statistics 1976 |
| [`JackknifedRidge`][aspective.linear_model.JackknifedRidge] | Ridge regression | Singh, Chaubey & Dwivedi, Sankhya B 1986 |
| [`LawlessWangRidge`][aspective.linear_model.LawlessWangRidge] | Ridge regression | Lawless & Wang, Communications in Statistics 1976 |

::: aspective.linear_model.FirthLogisticRegression

::: aspective.linear_model.CauchyLogisticRegression

::: aspective.linear_model.LogFLogisticRegression

::: aspective.linear_model.RelaxedLasso

::: aspective.linear_model.RelaxedLassoCV

::: aspective.linear_model.AdaptiveLasso

::: aspective.linear_model.AdaptiveLassoCV

::: aspective.linear_model.NonconvexPenaltyRegression

::: aspective.linear_model.NonconvexPenaltyRegressionCV

::: aspective.linear_model.Bolasso

::: aspective.linear_model.L2BoostRegressor

::: aspective.linear_model.MARSRegressor

::: aspective.linear_model.PSplineGAMRegressor

::: aspective.linear_model.AdaptiveElasticNetCV

::: aspective.linear_model.NonNegativeGarroteCV

::: aspective.linear_model.TwinBoostRegressor

::: aspective.linear_model.PSplineBoostRegressor

::: aspective.linear_model.HorseshoeRegressor

::: aspective.linear_model.BayesianLasso

::: aspective.linear_model.DantzigSelectorCV

::: aspective.linear_model.HKBRidge

::: aspective.linear_model.KibriaRidge

::: aspective.linear_model.ELMRegressor

::: aspective.linear_model.LiuRegressor

::: aspective.linear_model.AlmostUnbiasedLiuRegressor

::: aspective.linear_model.IterativeHKBRidge

::: aspective.linear_model.JackknifedRidge

::: aspective.linear_model.LawlessWangRidge
