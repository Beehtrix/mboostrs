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

Source: [`python/mboostrs/double_model.py` lines 289-484](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L289-L484)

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

Source: [`python/mboostrs/double_model.py` lines 328-331](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L328-L331)

(doublemodel-joint_formulas)=
## `DoubleModel.joint_formulas`

*Property* of `DoubleModel`

```python
DoubleModel.joint_formulas  # -> dict[str, str] | None
```

The parameter formulas used by the accepted joint fit.

Source: [`python/mboostrs/double_model.py` lines 333-336](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L333-L336)

(doublemodel-recipe)=
## `DoubleModel.recipe`

*Method* of `DoubleModel`

```python
DoubleModel.recipe()
```

Export the final staged and joint fit calls for independent replay.

Source: [`python/mboostrs/double_model.py` lines 338-350](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L338-L350)

(doublemodel-family_name)=
## `DoubleModel.family_name`

*Property* of `DoubleModel`

```python
DoubleModel.family_name  # -> str
```

*No description in the docstring.*

Source: [`python/mboostrs/double_model.py` lines 352-354](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L352-L354)

(doublemodel-formulas)=
## `DoubleModel.formulas`

*Property* of `DoubleModel`

```python
DoubleModel.formulas  # -> dict[str, str]
```

The kept stages' right-hand sides, joined, for `mu` and `sigma`.

Source: [`python/mboostrs/double_model.py` lines 356-361](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L356-L361)

(doublemodel-params)=
## `DoubleModel.params`

*Method* of `DoubleModel`

```python
DoubleModel.params(newdata: Any) -> dict[str, numpy.ndarray]
```

Distribution parameters per row of `newdata`, on the family's scale.

Source: [`python/mboostrs/double_model.py` lines 363-375](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L363-L375)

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

Source: [`python/mboostrs/double_model.py` lines 389-404](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L389-L404)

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

Source: [`python/mboostrs/double_model.py` lines 406-412](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L406-L412)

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

Source: [`python/mboostrs/double_model.py` lines 414-431](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L414-L431)

(doublemodel-log_density)=
## `DoubleModel.log_density`

*Method* of `DoubleModel`

```python
DoubleModel.log_density(newdata: Any, y: Any = None) -> ndarray
```

Log density per row on the original response scale.

`y` defaults to the response column of `newdata`.

Source: [`python/mboostrs/double_model.py` lines 433-443](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L433-L443)

(doublemodel-summary)=
## `DoubleModel.summary`

*Method* of `DoubleModel`

```python
DoubleModel.summary() -> str
```

*No description in the docstring.*

Source: [`python/mboostrs/double_model.py` lines 445-480](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/double_model.py#L445-L480)
