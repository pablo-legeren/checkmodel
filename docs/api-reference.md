# API reference

## API stability

From 1.0.0, `checkmodel` follows [semantic versioning](https://semver.org/).
Anything listed below as stable changes incompatibly only in a new major
version. Before that, it is deprecated with a `FutureWarning` for at least
one minor release.

**Stable:**

- Every name on this page, imported from `checkmodel` or `checkmodel.plotting`:
  function names, parameter names and positions, default values, return
  types and the documented attributes of result objects.
- The keys of a `check_model()` report and the column names of the tables
  returned by `model_performance()`, `compare_performance()` and
  `to_dataframe()`.
- The extension interface: the five `ModelAdapter` methods, `ModelType`,
  `register_adapter()` and `as_adapter()`, and these `BaseAdapter` members,
  which subclasses may override: `column_names`, `terms`, `prior_weights`,
  `index`, `simulate`, `negbin_theta`, `hat`, `pearson_residuals`,
  `deviance_residuals`, `scale`, `vcov_unscaled`, `loglik`, `loglik_null`,
  `deviance` and `null_deviance`.

**Not covered:**

- Numerical results. A statistic that changes to match R's `performance` (or
  `lme4`, `car`, `lmtest`, `loo`) is a bug fix and can come in any release,
  listed under "Fixed" in the changelog.
- The wording of messages, warnings and printed reports, and how plots look.
- Other `BaseAdapter` members, and anything whose name or module starts with
  an underscore. Import public names from `checkmodel`, not from its modules.

## Model checks

::: checkmodel.check_model

::: checkmodel.ModelCheckReport

::: checkmodel.check_normality

::: checkmodel.check_heteroscedasticity

::: checkmodel.check_collinearity

::: checkmodel.check_outliers

::: checkmodel.check_autocorrelation

::: checkmodel.binned_residuals

::: checkmodel.check_overdispersion

::: checkmodel.check_zeroinflation

::: checkmodel.check_singularity

::: checkmodel.check_convergence

::: checkmodel.check_predictions

::: checkmodel.check_residuals

## Simulated residuals

::: checkmodel.simulate_residuals

::: checkmodel.SimulatedResiduals

## Result types

::: checkmodel.CheckResult

::: checkmodel.NormalityResult

::: checkmodel.HeteroscedasticityResult

::: checkmodel.CollinearityResult

::: checkmodel.OutliersResult

::: checkmodel.AutocorrelationResult

::: checkmodel.BinnedResidualsResult

::: checkmodel.RandomEffectsNormalityResult

::: checkmodel.OverdispersionResult

::: checkmodel.ZeroInflationResult

::: checkmodel.SingularityResult

::: checkmodel.ConvergenceResult

::: checkmodel.PredictionsResult

::: checkmodel.ResidualsResult

## Performance metrics

::: checkmodel.r2

::: checkmodel.R2Result

::: checkmodel.r2_tjur

::: checkmodel.r2_coxsnell

::: checkmodel.r2_nagelkerke

::: checkmodel.r2_mcfadden

::: checkmodel.r2_nakagawa

::: checkmodel.model_performance

::: checkmodel.compare_performance

## Mixed models

::: checkmodel.icc

::: checkmodel.ICCResult

::: checkmodel.variance_components

::: checkmodel.VarianceComponents

## Bayesian models

::: checkmodel.bayesian

::: checkmodel.BayesianModel
    options:
      members: false

::: checkmodel.r2_bayes

::: checkmodel.BayesR2Result

::: checkmodel.looic

::: checkmodel.LooResult

## Plotting

::: checkmodel.plotting.plot_model_check

::: checkmodel.plotting.plot_uniformity

## Extending checkmodel

::: checkmodel.ModelAdapter

::: checkmodel.ModelType

::: checkmodel.BaseAdapter
    options:
      members: false

::: checkmodel.register_adapter

::: checkmodel.as_adapter

## Errors

::: checkmodel.CheckNotApplicableError

::: checkmodel.UnsupportedModelError
