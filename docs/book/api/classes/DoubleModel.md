# `DoubleModel`

Defined in `mboostrs.double_model`; exported as `mboostrs.DoubleModel`.


*Class*

```python
DoubleModel(
    family: 'Any',
    target: 'str',
    mean_model: 'StagedBoostModel',
    spread_model: 'StagedBoostModel',
    rounds: 'list[dict[str, Any]]',
    converged: 'bool',
    weighted: 'bool'
) -> None
```

A distributional fit from two staged models and an optional joint refit.

`mean_model` predicts `mu`; `spread_model` predicts the variance
(`GaussianLSS`) or the dispersion `phi` (`GammaLSS`). `params`
returns them on the family's scale: `sigma` is the standard deviation
for `GaussianLSS` and the shape `1 / phi` for `GammaLSS`.
`rounds` records the terms each round selected; `converged` says
whether the last two rounds selected the same terms. For log-normal
responses these staged models fit location and variance on the log scale.
With NBinomialLSS, `sigma` is the size and the spread model fits
relative variance, including the Poisson component. StudentTLSS adds
constant degrees of freedom and returns the t scale as `sigma`.

`joint_refit` records the paired held-out scores and selected method.
Predictions use `joint_model` when the comparison selected one.

Source: [`python/mboostrs/double_model.py` lines 288-481](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L288-L481)

## Members

| Member | Kind | Summary |
|---|---|---|
| `joint_model` | Property | The fitted joint model when cross-validation selected it. |
| `joint_formulas` | Property | The parameter formulas used by the accepted joint fit. |
| `recipe` | Method | Export the final staged and joint fit calls for independent replay. |
| `family_name` | Property |  |
| `formulas` | Property | The kept stages' right-hand sides, joined, for ``mu`` and ``sigma``. |
| `params` | Method | Distribution parameters per row of ``newdata``, on the family's scale. |
| `predict` | Method | One distribution parameter per row, by default ``"mu"``. |
| `quantile` | Method | The ``p`` quantile per row; ``p`` is one probability or one per row. |
| `prediction_interval` | Method | The central ``level`` interval and the median per row, as LSSModel gives it. |
| `log_density` | Method | Log density per row on the original response scale. |
| `summary` | Method |  |

(doublemodel-joint_model)=
## `DoubleModel.joint_model`

*Property* of `DoubleModel`

```python
DoubleModel.joint_model
```

The fitted joint model when cross-validation selected it.

Source: [`python/mboostrs/double_model.py` lines 327-330](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L327-L330)

(doublemodel-joint_formulas)=
## `DoubleModel.joint_formulas`

*Property* of `DoubleModel`

```python
DoubleModel.joint_formulas  # -> dict[str, str] | None
```

The parameter formulas used by the accepted joint fit.

Source: [`python/mboostrs/double_model.py` lines 332-335](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L332-L335)

(doublemodel-recipe)=
## `DoubleModel.recipe`

*Method* of `DoubleModel`

```python
DoubleModel.recipe()
```

Export the final staged and joint fit calls for independent replay.

Source: [`python/mboostrs/double_model.py` lines 337-349](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L337-L349)

(doublemodel-family_name)=
## `DoubleModel.family_name`

*Property* of `DoubleModel`

```python
DoubleModel.family_name  # -> str
```

*No description in the docstring.*

Source: [`python/mboostrs/double_model.py` lines 351-353](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L351-L353)

(doublemodel-formulas)=
## `DoubleModel.formulas`

*Property* of `DoubleModel`

```python
DoubleModel.formulas  # -> dict[str, str]
```

The kept stages' right-hand sides, joined, for `mu` and `sigma`.

Source: [`python/mboostrs/double_model.py` lines 355-360](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L355-L360)

(doublemodel-params)=
## `DoubleModel.params`

*Method* of `DoubleModel`

```python
DoubleModel.params(newdata: Any) -> dict[str, numpy.ndarray]
```

Distribution parameters per row of `newdata`, on the family's scale.

Source: [`python/mboostrs/double_model.py` lines 362-373](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L362-L373)

(doublemodel-predict)=
## `DoubleModel.predict`

*Method* of `DoubleModel`

```python
DoubleModel.predict(newdata: Any, *, parameter: str = 'mu') -> ndarray
```

One distribution parameter per row, by default `"mu"`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/double_model.py` lines 387-401](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L387-L401)

(doublemodel-quantile)=
## `DoubleModel.quantile`

*Method* of `DoubleModel`

```python
DoubleModel.quantile(newdata: Any, p: float | numpy.ndarray) -> ndarray
```

The `p` quantile per row; `p` is one probability or one per row.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/double_model.py` lines 403-409](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L403-L409)

(doublemodel-prediction_interval)=
## `DoubleModel.prediction_interval`

*Method* of `DoubleModel`

```python
DoubleModel.prediction_interval(newdata: Any, level: float = 0.9) -> DataFrame
```

The central `level` interval and the median per row, as LSSModel gives it.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/double_model.py` lines 411-428](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L411-L428)

(doublemodel-log_density)=
## `DoubleModel.log_density`

*Method* of `DoubleModel`

```python
DoubleModel.log_density(newdata: Any, y: Any = None) -> ndarray
```

Log density per row on the original response scale.

`y` defaults to the response column of `newdata`.

Source: [`python/mboostrs/double_model.py` lines 430-440](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L430-L440)

(doublemodel-summary)=
## `DoubleModel.summary`

*Method* of `DoubleModel`

```python
DoubleModel.summary() -> str
```

*No description in the docstring.*

Source: [`python/mboostrs/double_model.py` lines 442-477](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L442-L477)
