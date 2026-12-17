# References

`checkmodel` implements established methods from the statistical literature
and introduces none of its own. Each function ports the R package
[`performance`](https://easystats.github.io/performance/) (Lüdecke et al.,
2021a), which is the reference implementation: the test suite compares every
statistic with R to a tolerance of 1e-4 (see
[Comparison with R](comparison-with-r.md)). This page lists the papers behind
each method, the R packages whose results `checkmodel` reproduces, and the
Python libraries it builds on.

When you report a result obtained with `checkmodel`, cite the paper of the
method you used, together with the version of `checkmodel`.

## Methods by function

| Function | Method | References |
|---|---|---|
| `check_model()` | Runs the checks below that apply to the model and draws them in one panel, as `performance::check_model()` and `see` | Lüdecke et al. (2021a, 2021b) |
| `check_predictions()` | Posterior predictive check; for frequentist models the replications are simulated from the fitted distribution | Gabry et al. (2019); Gelman & Hill (2007) |
| `check_normality()` | Shapiro–Wilk test of the studentized residuals (Kolmogorov–Smirnov from 5000 residuals); also of the random effects | Shapiro & Wilk (1965) |
| `check_heteroscedasticity()` | Breusch–Pagan / Cook–Weisberg score test, as `car::ncvTest()` | Breusch & Pagan (1979); Cook & Weisberg (1983); Fox & Weisberg (2019) |
| `check_collinearity()` | Variance inflation factors, generalized for terms with several columns, with confidence intervals | Fox & Monette (1992); Marcoulides & Raykov (2019) |
| `check_outliers()` | Cook's distance, with a threshold at the median of an F distribution | Cook (1977) |
| `check_autocorrelation()` | Durbin–Watson test, with an exact p-value (Imhof's method) or a normal approximation, as `lmtest::dwtest()` | Durbin & Watson (1950, 1951); Imhof (1961); Zeileis & Hothorn (2002) |
| `binned_residuals()` | Binned residuals for binary outcomes | Gelman & Hill (2007) |
| `simulate_residuals()`, `check_residuals()` | Randomized quantile residuals from simulations of the fitted model, and a test of their uniformity, as DHARMa | Dunn & Smyth (1996); Hartig (DHARMa) |
| `check_overdispersion()` | Pearson chi-squared dispersion ratio for Poisson models; DHARMa's dispersion test on simulated residuals otherwise | Gelman & Hill (2007); Hartig (DHARMa) |
| `check_zeroinflation()` | Observed against predicted zeros; a simulation-based test for negative binomial models, as DHARMa | Hartig (DHARMa) |
| `check_singularity()` | Random-effects variances at zero or correlations at ±1 in mixed models | Bates et al. (2015a, 2015b) |
| `check_convergence()` | Rank-normalized R-hat and effective sample size for Bayesian models; relative gradient at the optimum for mixed models, as `lme4` | Vehtari et al. (2021); Geyer (1992); Bates et al. (2015b) |
| `icc()`, `variance_components()` | Adjusted and unadjusted intraclass correlation, from the variance decomposition of mixed models | Nakagawa et al. (2017); Johnson (2014) |
| `r2_nakagawa()` | Marginal and conditional R² of mixed models, including random slopes | Nakagawa & Schielzeth (2013); Johnson (2014); Nakagawa et al. (2017) |
| `r2_tjur()` | Coefficient of discrimination for binary outcomes | Tjur (2009) |
| `r2_coxsnell()` | Cox & Snell's pseudo-R² | Cox & Snell (1989) |
| `r2_nagelkerke()` | Cox & Snell's pseudo-R² rescaled to a maximum of 1 | Nagelkerke (1991) |
| `r2_mcfadden()` | McFadden's pseudo-R² and its adjusted version | McFadden (1974) |
| `r2_bayes()` | Bayesian R², with highest density intervals | Gelman et al. (2019); Makowski et al. (2019) |
| `looic()` | Leave-one-out cross-validation by Pareto-smoothed importance sampling (PSIS-LOO) | Vehtari, Gelman & Gabry (2017); Vehtari et al. (2024); Zhang & Stephens (2009) |
| `model_performance()` | AIC, AICc and BIC; for transformed responses, the likelihood includes the Jacobian of the transformation; percentage of correct predictions (PCP); logarithmic and spherical scoring rules; WAIC for Bayesian models | Akaike (1974); Hurvich & Tsai (1989); Schwarz (1978); Box & Cox (1964); Herron (1999); Gneiting & Raftery (2007); Carvalho (2016); Watanabe (2010) |
| `compare_performance()` | Akaike weights of AIC, AICc and BIC | Burnham & Anderson (2002); Wagenmakers & Farrell (2004) |

## Bibliography

Akaike, H. (1974). A new look at the statistical model identification.
*IEEE Transactions on Automatic Control*, 19(6), 716–723.
<https://doi.org/10.1109/TAC.1974.1100705>

Bates, D., Kliegl, R., Vasishth, S., & Baayen, H. (2015a). Parsimonious
mixed models. *arXiv*, 1506.04967. <https://arxiv.org/abs/1506.04967>

Bates, D., Mächler, M., Bolker, B., & Walker, S. (2015b). Fitting linear
mixed-effects models using lme4. *Journal of Statistical Software*, 67(1),
1–48. <https://doi.org/10.18637/jss.v067.i01>

Box, G. E. P., & Cox, D. R. (1964). An analysis of transformations.
*Journal of the Royal Statistical Society: Series B (Methodological)*, 26(2),
211–243. <https://doi.org/10.1111/j.2517-6161.1964.tb00553.x>

Breusch, T. S., & Pagan, A. R. (1979). A simple test for heteroscedasticity
and random coefficient variation. *Econometrica*, 47(5), 1287–1294.
<https://doi.org/10.2307/1911963>

Burnham, K. P., & Anderson, D. R. (2002). *Model selection and multimodel
inference: A practical information-theoretic approach* (2nd ed.). Springer.
<https://doi.org/10.1007/b97636>

Carvalho, A. (2016). An overview of applications of proper scoring rules.
*Decision Analysis*, 13(4), 223–242.
<https://doi.org/10.1287/deca.2016.0337>

Cook, R. D. (1977). Detection of influential observation in linear
regression. *Technometrics*, 19(1), 15–18.
<https://doi.org/10.1080/00401706.1977.10489493>

Cook, R. D., & Weisberg, S. (1983). Diagnostics for heteroscedasticity in
regression. *Biometrika*, 70(1), 1–10. <https://doi.org/10.1093/biomet/70.1.1>

Cox, D. R., & Snell, E. J. (1989). *Analysis of binary data* (2nd ed.).
Chapman and Hall.

Dunn, P. K., & Smyth, G. K. (1996). Randomized quantile residuals. *Journal
of Computational and Graphical Statistics*, 5(3), 236–244.
<https://doi.org/10.1080/10618600.1996.10474708>

Durbin, J., & Watson, G. S. (1950). Testing for serial correlation in least
squares regression. I. *Biometrika*, 37(3–4), 409–428.
<https://doi.org/10.1093/biomet/37.3-4.409>

Durbin, J., & Watson, G. S. (1951). Testing for serial correlation in least
squares regression. II. *Biometrika*, 38(1–2), 159–178.
<https://doi.org/10.1093/biomet/38.1-2.159>

Fox, J., & Monette, G. (1992). Generalized collinearity diagnostics.
*Journal of the American Statistical Association*, 87(417), 178–183.
<https://doi.org/10.1080/01621459.1992.10475190>

Fox, J., & Weisberg, S. (2019). *An R companion to applied regression*
(3rd ed.). Sage.

Gabry, J., Simpson, D., Vehtari, A., Betancourt, M., & Gelman, A. (2019).
Visualization in Bayesian workflow. *Journal of the Royal Statistical
Society: Series A (Statistics in Society)*, 182(2), 389–402.
<https://doi.org/10.1111/rssa.12378>

Gelman, A., Goodrich, B., Gabry, J., & Vehtari, A. (2019). R-squared for
Bayesian regression models. *The American Statistician*, 73(3), 307–309.
<https://doi.org/10.1080/00031305.2018.1549100>

Gelman, A., & Hill, J. (2007). *Data analysis using regression and
multilevel/hierarchical models*. Cambridge University Press.
<https://doi.org/10.1017/CBO9780511790942>

Geyer, C. J. (1992). Practical Markov chain Monte Carlo. *Statistical
Science*, 7(4), 473–483. <https://doi.org/10.1214/ss/1177011137>

Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules,
prediction, and estimation. *Journal of the American Statistical
Association*, 102(477), 359–378.
<https://doi.org/10.1198/016214506000001437>

Hartig, F. *DHARMa: Residual diagnostics for hierarchical (multi-level /
mixed) regression models*. R package.
<https://CRAN.R-project.org/package=DHARMa>

Herron, M. C. (1999). Postestimation uncertainty in limited dependent
variable models. *Political Analysis*, 8(1), 83–98.
<https://doi.org/10.1093/oxfordjournals.pan.a029806>

Hurvich, C. M., & Tsai, C.-L. (1989). Regression and time series model
selection in small samples. *Biometrika*, 76(2), 297–307.
<https://doi.org/10.1093/biomet/76.2.297>

Imhof, J. P. (1961). Computing the distribution of quadratic forms in normal
variables. *Biometrika*, 48(3–4), 419–426.
<https://doi.org/10.1093/biomet/48.3-4.419>

Johnson, P. C. D. (2014). Extension of Nakagawa & Schielzeth's R²GLMM to
random slopes models. *Methods in Ecology and Evolution*, 5(9), 944–946.
<https://doi.org/10.1111/2041-210X.12225>

Lüdecke, D., Ben-Shachar, M. S., Patil, I., Waggoner, P., & Makowski, D.
(2021a). performance: An R package for assessment, comparison and testing of
statistical models. *Journal of Open Source Software*, 6(60), 3139.
<https://doi.org/10.21105/joss.03139>

Lüdecke, D., Patil, I., Ben-Shachar, M. S., Wiernik, B. M., Waggoner, P., &
Makowski, D. (2021b). see: An R package for visualizing statistical models.
*Journal of Open Source Software*, 6(64), 3393.
<https://doi.org/10.21105/joss.03393>

Lüdecke, D., Waggoner, P., & Makowski, D. (2019). insight: A unified
interface to access information from model objects in R. *Journal of Open
Source Software*, 4(38), 1412. <https://doi.org/10.21105/joss.01412>

Makowski, D., Ben-Shachar, M. S., & Lüdecke, D. (2019). bayestestR:
Describing effects and their uncertainty, existence and significance within
the Bayesian framework. *Journal of Open Source Software*, 4(40), 1541.
<https://doi.org/10.21105/joss.01541>

Marcoulides, K. M., & Raykov, T. (2019). Evaluation of variance inflation
factors in regression models using latent variable modeling methods.
*Educational and Psychological Measurement*, 79(5), 874–882.
<https://doi.org/10.1177/0013164418817803>

McFadden, D. (1974). Conditional logit analysis of qualitative choice
behavior. In P. Zarembka (Ed.), *Frontiers in econometrics* (pp. 105–142).
Academic Press.

Nagelkerke, N. J. D. (1991). A note on a general definition of the
coefficient of determination. *Biometrika*, 78(3), 691–692.
<https://doi.org/10.1093/biomet/78.3.691>

Nakagawa, S., Johnson, P. C. D., & Schielzeth, H. (2017). The coefficient of
determination R² and intra-class correlation coefficient from generalized
linear mixed-effects models revisited and expanded. *Journal of the Royal
Society Interface*, 14(134), 20170213.
<https://doi.org/10.1098/rsif.2017.0213>

Nakagawa, S., & Schielzeth, H. (2013). A general and simple method for
obtaining R² from generalized linear mixed-effects models. *Methods in
Ecology and Evolution*, 4(2), 133–142.
<https://doi.org/10.1111/j.2041-210x.2012.00261.x>

Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of
Statistics*, 6(2), 461–464. <https://doi.org/10.1214/aos/1176344136>

Shapiro, S. S., & Wilk, M. B. (1965). An analysis of variance test for
normality (complete samples). *Biometrika*, 52(3–4), 591–611.
<https://doi.org/10.1093/biomet/52.3-4.591>

Tjur, T. (2009). Coefficients of determination in logistic regression
models—A new proposal: The coefficient of discrimination. *The American
Statistician*, 63(4), 366–372. <https://doi.org/10.1198/tast.2009.08210>

Vehtari, A., Gelman, A., & Gabry, J. (2017). Practical Bayesian model
evaluation using leave-one-out cross-validation and WAIC. *Statistics and
Computing*, 27(5), 1413–1432. <https://doi.org/10.1007/s11222-016-9696-4>

Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C. (2021).
Rank-normalization, folding, and localization: An improved R-hat for
assessing convergence of MCMC (with discussion). *Bayesian Analysis*, 16(2),
667–718. <https://doi.org/10.1214/20-BA1221>

Vehtari, A., Simpson, D., Gelman, A., Yao, Y., & Gabry, J. (2024). Pareto
smoothed importance sampling. *Journal of Machine Learning Research*,
25(72), 1–58. <https://jmlr.org/papers/v25/19-556.html>

Venables, W. N., & Ripley, B. D. (2002). *Modern applied statistics with S*
(4th ed.). Springer. <https://doi.org/10.1007/978-0-387-21706-2>

Wagenmakers, E.-J., & Farrell, S. (2004). AIC model selection using Akaike
weights. *Psychonomic Bulletin & Review*, 11(1), 192–196.
<https://doi.org/10.3758/BF03206482>

Watanabe, S. (2010). Asymptotic equivalence of Bayes cross validation and
widely applicable information criterion in singular learning theory.
*Journal of Machine Learning Research*, 11(116), 3571–3594.
<https://jmlr.org/papers/v11/watanabe10a.html>

Zeileis, A., & Hothorn, T. (2002). Diagnostic checking in regression
relationships. *R News*, 2(3), 7–10.

Zhang, J., & Stephens, M. A. (2009). A new and efficient estimation method
for the generalized Pareto distribution. *Technometrics*, 51(3), 316–325.
<https://doi.org/10.1198/tech.2009.08017>

## R packages reproduced

The test suite compares `checkmodel` with these packages. The reference
values in `tests/r_reference/` were generated with R 4.6.1, `performance`
0.18.2, `insight` 1.6.0, `lmtest` 0.9.40, `rstanarm` 2.32.2, `loo` 2.10.1
and `posterior` 1.7.0.

| Package | What `checkmodel` follows | Cite |
|---|---|---|
| `performance` | Every check and metric | Lüdecke et al. (2021a) |
| `insight` | Model information, variance components, log-likelihoods of transformed responses | Lüdecke, Waggoner & Makowski (2019) |
| `see` | Layout of the diagnostic plots | Lüdecke et al. (2021b) |
| `lme4` | Leverage, residuals, singularity and convergence of mixed models | Bates et al. (2015b) |
| `lmtest` | Durbin–Watson test | Zeileis & Hothorn (2002) |
| `car` | Score test for heteroscedasticity | Fox & Weisberg (2019) |
| `MASS` | Negative binomial GLMs (`glm.nb()`) | Venables & Ripley (2002) |
| `DHARMa` | Simulated residuals and their tests | Hartig (DHARMa) |
| `loo` | PSIS-LOO and WAIC | Vehtari, Gelman & Gabry (2017) |
| `posterior` | R-hat and effective sample size | Bürkner, P.-C., Gabry, J., Kay, M., & Vehtari, A. *posterior: Tools for working with posterior distributions*. R package. <https://CRAN.R-project.org/package=posterior> |
| `bayestestR` | Highest density intervals | Makowski et al. (2019) |
| `rstanarm` | Bayesian models fitted for the reference values | Goodrich, B., Gabry, J., Ali, I., & Brilleman, S. *rstanarm: Bayesian applied regression modeling via Stan*. R package. <https://CRAN.R-project.org/package=rstanarm> |

## Python libraries

`checkmodel` builds on these libraries. The statistics it reports are
computed with them.

Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*,
585(7825), 357–362. <https://doi.org/10.1038/s41586-020-2649-2>

Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in
Science & Engineering*, 9(3), 90–95. <https://doi.org/10.1109/MCSE.2007.55>

McKinney, W. (2010). Data structures for statistical computing in Python.
*Proceedings of the 9th Python in Science Conference*, 56–61.
<https://doi.org/10.25080/Majora-92bf1922-00a>

Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python.
*Journal of Machine Learning Research*, 12(85), 2825–2830.
<https://jmlr.org/papers/v12/pedregosa11a.html>

Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical
modeling with Python. *Proceedings of the 9th Python in Science
Conference*, 92–96. <https://doi.org/10.25080/Majora-92bf1922-011>

Virtanen, P., et al. (2020). SciPy 1.0: Fundamental algorithms for
scientific computing in Python. *Nature Methods*, 17(3), 261–272.
<https://doi.org/10.1038/s41592-019-0686-2>

For Bayesian models (`pip install "checkmodel[bayes]"`):

Abril-Pla, O., et al. (2023). PyMC: A modern, and comprehensive
probabilistic programming framework in Python. *PeerJ Computer Science*, 9,
e1516. <https://doi.org/10.7717/peerj-cs.1516>

Capretto, T., Piho, C., Kumar, R., Westfall, J., Yarkoni, T., & Martin,
O. A. (2022). Bambi: A simple interface for fitting Bayesian linear models in
Python. *Journal of Statistical Software*, 103(15), 1–29.
<https://doi.org/10.18637/jss.v103.i15>

Kumar, R., Carroll, C., Hartikainen, A., & Martin, O. A. (2019). ArviZ a
unified library for exploratory analysis of Bayesian models in Python.
*Journal of Open Source Software*, 4(33), 1143.
<https://doi.org/10.21105/joss.01143>
