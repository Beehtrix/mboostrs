# `GLMBoostModel`

Defined in `mboostrs.glmboost`; exported as `mboostrs.GLMBoostModel`.


*Class*

```python
GLMBoostModel(
    formula: str,
    family,
    control: mboostrs._control.BoostControl,
    response_name: str | tuple[str, ...],
    learner_names: list[str],
    fitted: numpy.ndarray,
    risk: numpy.ndarray,
    selected: list[int],
    coefficients: list[numpy.ndarray],
    offset: float,
    nu: float,
    data=None,
    weights: numpy.ndarray | None = None,
    predictor_names: list[str] | None = None,
    centering_means: list[float] | None = None,
    nuisance_vec: list[float] | None = None,
    nuisance_vec_path: list[list[float]] | None = None,
    learner_store=None,
    execution_report: dict | mboostrs.report.ExecutionReport | None = None
)
```

Fitted gradient boosting model with one linear learner per design column.

A `GAMBoostModel` whose learners are the columns of the `glmboost`
design matrix. The methods it overrides report what R's `glmboost`
reports, which differs from `gamboost` where the intercept is a learner
of its own (`coef`, `predict_path`).

Source: [`python/mboostrs/glmboost.py` lines 67-876](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/glmboost.py#L67-L876)

## Members

| Member | Kind | Summary |
|---|---|---|
| `coefficients_` | Property | The summed coefficient of each selected predictor, without the |
| `predict_path` | Method | Predicted values at every `mstop` in `grid`, in one pass. |
| `coef` | Method | Extract coefficients per predictor. |
| `coef_path` | Method | Compute cumulative coefficient paths over boosting iterations. |
| `plot_coef_path` | Method | Plot coefficient paths. |
| `confint` | Method | Bootstrap confidence intervals for coefficients. |
| `summary` | Method | Summarise the fitted model. |
| `extract` | Method | Extract model components, matching R's extract.glmboost. |
| `extrapolation_report` | Method | Predictors with rows of `newdata` outside their training range. |
| `varimp` | Method | Variable importance based on in-bag risk reduction per predictor. |
| `model_matrix` | Method | Return the design matrix (n × p) for the specified predictors. |

(glmboostmodel-coefficients_)=
## `GLMBoostModel.coefficients_`

*Property* of `GLMBoostModel`

```python
GLMBoostModel.coefficients_  # -> dict[str, float]
```

The summed coefficient of each selected predictor, without the
centering correction of `coef`.

For `Binomial` the values are on mboost's half log-odds scale (its
-1/+1 coding of the response): twice a value is the log-odds ratio.
The first read of a model's coefficients, here, in `coef` or in
`coef_path`, says so in a `UserWarning`.

Source: [`python/mboostrs/glmboost.py` lines 164-183](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/glmboost.py#L164-L183)

(glmboostmodel-predict_path)=
## `GLMBoostModel.predict_path`

*Method* of `GLMBoostModel`

```python
GLMBoostModel.predict_path(grid, *, newdata=None, type='link')
```

Predicted values at every `mstop` in `grid`, in one pass.

Equivalent to ``[self.predict(newdata=newdata, mstop=k, type=type)
for k in grid]`` but shares one incremental sweep over the boosting
path instead of redoing the full design-application loop per grid
point — the difference matters for sweeps with many grid points
(path plots, manual early-stopping inspection) on models with many
candidate predictors. Only the `aggregate="sum"`/no-`which`
case is supported; use `predict()` per grid point for per-learner
contributions.

**Parameters**

- `grid` (sequence of int): `mstop` values to evaluate. Need not be sorted; values above
  `self.mstop` are clamped to the full path.
- `newdata` (dict or DataFrame, optional): New observations. If None, predicts on the training data.
- `type` ({"link", "response"}): Link-scale or response-scale predictions.

**Returns**

np.ndarray of shape (len(grid), n)

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/glmboost.py` lines 187-236](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/glmboost.py#L187-L236)

(glmboostmodel-coef)=
## `GLMBoostModel.coef`

*Method* of `GLMBoostModel`

```python
GLMBoostModel.coef(which=None, off2int=False, aggregate='sum')
```

Extract coefficients per predictor.

which: predictor name(s) or index/indices. None = all non-zero.
off2int: if True, add offset to intercept coefficient.
aggregate: "sum" (default) sums per-step coefs; "none" returns raw per-step list.
Returns dict mapping predictor name -> coefficient value.

For `Binomial` the coefficients are on mboost's half log-odds scale
(its -1/+1 coding of the response): twice a coefficient is the
log-odds ratio. The first call on such a model says so in a
`UserWarning`.

Source: [`python/mboostrs/glmboost.py` lines 244-260](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/glmboost.py#L244-L260)

(glmboostmodel-coef_path)=
## `GLMBoostModel.coef_path`

*Method* of `GLMBoostModel`

```python
GLMBoostModel.coef_path(which=None)
```

Compute cumulative coefficient paths over boosting iterations.

**Parameters**

- `which` (list of str, optional): Predictor names. If None, includes all non-zero predictors.

**Returns**

dict
    Mapping predictor name -> 1D array of cumulative coefficients
    over iterations 0..mstop.

For `Binomial` the paths are on mboost's half log-odds scale, as
`coef` is: twice a value is the log-odds ratio. The first read
of a model's coefficients says so in a `UserWarning`.

Source: [`python/mboostrs/glmboost.py` lines 334-373](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/glmboost.py#L334-L373)

(glmboostmodel-plot_coef_path)=
## `GLMBoostModel.plot_coef_path`

*Method* of `GLMBoostModel`

```python
GLMBoostModel.plot_coef_path(which=None)
```

Plot coefficient paths.

**Parameters**

- `which` (list of str, optional): Which predictors to plot.

**Returns**

alt.Chart

Source: [`python/mboostrs/glmboost.py` lines 375-389](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/glmboost.py#L375-L389)

(glmboostmodel-confint)=
## `GLMBoostModel.confint`

*Method* of `GLMBoostModel`

```python
GLMBoostModel.confint(
    parm=None,
    level=0.95,
    B=1000,
    B_mstop=25,
    seed=None,
    n_jobs=1,
    groups=None,
    method='bootstrap'
)
```

Bootstrap confidence intervals for coefficients.

The cost is `B * (B_mstop + 1)` boosted fits, 26,000 with the
defaults; pass a smaller `B` or `B_mstop=0` for a quick look. For a
Cox model with linear terms, `mboostrs.cause_specific_cox` gives
hazard ratios with partial-likelihood standard errors from one
unpenalized fit.

parm: predictor name(s) to compute CIs for. None = all used.
level: confidence level (default 0.95).
B: number of bootstrap replications.
B_mstop: number of inner CV folds for mstop selection (0 = skip).
seed: random seed for reproducibility.
method: "bootstrap". "refit" intervals are currently available through
    GAMBoostModel.confint on a gamboost fit; glmboost names this limit.
n_jobs: bootstrap worker threads (1 = sequential, -1 = all CPUs). Results
    are independent of n_jobs (each replicate has its own seeded RNG).
    Most effective with B_mstop=0; when B_mstop>0 the inner CV is already
    parallel (rayon), so n_jobs>1 mainly contends and adds little.
groups: a column name or one label per row. When given, every
    bootstrap sample (and every inner fold of the `B_mstop` tuning)
    draws whole groups with replacement instead of single rows, and a
    row's weight in a sample is its group's draw count times its
    model weight. Use it when rows are repeated measurements of a
    unit, since resampling such rows separately treats them as
    independent and gives intervals that are too narrow.
Returns a dict with 'lower', 'upper', 'level', 'boot_coefs', and
'resampled' ('rows' or 'groups').

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`
- `NotImplementedError`

Source: [`python/mboostrs/glmboost.py` lines 391-554](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/glmboost.py#L391-L554)

(glmboostmodel-summary)=
## `GLMBoostModel.summary`

*Method* of `GLMBoostModel`

```python
GLMBoostModel.summary(as_dict=False, cv=None)
```

Summarise the fitted model.

Returns a `mboostrs.summary.Summary`, which prints as
fixed-width text and renders as a table in a notebook. Use
`as_dict=True` for the machine-readable form.

**Parameters**

- `as_dict` (bool): If True, return a JSON-serializable dict instead of the Summary.
- `cv` (CvRiskResult, optional): The cross-validation result for this model. Supplying it adds a
  block comparing the iteration the model stopped at with the one
  cross-validation prefers. A model keeps no record of how it was
  tuned, so this is not inferred.

Source: [`python/mboostrs/glmboost.py` lines 598-659](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/glmboost.py#L598-L659)

(glmboostmodel-extract)=
## `GLMBoostModel.extract`

*Method* of `GLMBoostModel`

```python
GLMBoostModel.extract(what, which=None)
```

Extract model components, matching R's extract.glmboost.

what: one of "design", "coefficients", "residuals", "variable.names",
      "offset", "nuisance", "weights", "control".
      Aliases accepted: "coef", "coefs", "coefficient" -> "coefficients";
      "x", "model_matrix" -> "design"; "w" -> "weights".
which: learner name(s) or zero-based index, including the intercept.
       None selects the used learners, plus the intercept when centered.
"design" returns a dict of the fitted design columns, centered using
the training means when center=True, with a column of ones for the
intercept. "variable.names" returns their names in design order.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/glmboost.py` lines 661-724](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/glmboost.py#L661-L724)

(glmboostmodel-extrapolation_report)=
## `GLMBoostModel.extrapolation_report`

*Method* of `GLMBoostModel`

```python
GLMBoostModel.extrapolation_report(newdata, output='auto')
```

Predictors with rows of `newdata` outside their training range.

A GLM has no spline learners, so every term is linear. One row per
predictor with values outside its training range, with the columns of
`GAMBoostModel.extrapolation_report`; `kind` is `"linear"`. A
linear term continues the fitted line. `predict()` does not clip it, so
this report is the only check that the line is being used where the
data supports it. `worst_distance` is in training ranges.

Needs the training data the model stores; a model restored from a
pickle carries none and raises here.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/glmboost.py` lines 726-757](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/glmboost.py#L726-L757)

(glmboostmodel-varimp)=
## `GLMBoostModel.varimp`

*Method* of `GLMBoostModel`

```python
GLMBoostModel.varimp(percent=True)
```

Variable importance based on in-bag risk reduction per predictor.

Returns a dict with keys:
  reduction: dict of predictor_name -> risk reduction
  selfreq: dict of predictor_name -> selection frequency
With `percent=True` (the default) each reduction is divided by the
sum of their absolute values, so the reductions are shares summing
to 1. `percent=False` returns the in-bag risk reduction per
observation, which is what mboost's `varimp()` returns.

When several learners share a name, their reductions and selection
frequencies are summed under that name; the value is the predictor's
total, not one learner's.

Source: [`python/mboostrs/glmboost.py` lines 759-785](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/glmboost.py#L759-L785)

(glmboostmodel-model_matrix)=
## `GLMBoostModel.model_matrix`

*Method* of `GLMBoostModel`

```python
GLMBoostModel.model_matrix(which=None)
```

Return the design matrix (n × p) for the specified predictors.

**Parameters**

- `which` (str, int, or list thereof, optional): Predictor name(s) or index. None = all predictors.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/glmboost.py` lines 787-804](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/glmboost.py#L787-L804)
