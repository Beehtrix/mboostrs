# `StagedBoostModel`

Defined in `mboostrs.staged`; exported as `mboostrs.StagedBoostModel`.


*Class*

```python
StagedBoostModel(
    target: str,
    family: Any,
    folds: int,
    seed: int,
    na_action: str,
    extrapolation: str,
    unseen_levels: str,
    null_offset: float,
    null_cv_risk: float,
    stages: tuple[mboostrs.staged.FittedStage, ...],
    transform: collections.abc.Callable[[polars.dataframe.frame.DataFrame], polars.dataframe.frame.DataFrame] | None = None,
    positive_label: str | None = None,
    surrogate_used: str | None = None,
    surrogate_spec: Any = None,
    groups: tuple[str, ...] = (),
    time: str | None = None,
    fold_scheme: mboostrs.folds.FoldScheme | None = None,
    fold_label: str | None = None,
    family_evidence: mboostrs.staged.FamilySelectionEvidence | None = None,
    retain_fold_models: bool = False,
    copula_warp: typing.Any | None = None,
    copula: bool = False,
    folds_supplied: bool = False,
    weighted: bool | None = None,
    _raw_data: polars.dataframe.frame.DataFrame | None = None,
    _data: polars.dataframe.frame.DataFrame | None = None,
    _y: numpy.ndarray | None = None,
    _y_raw: numpy.ndarray | None = None,
    _fold_y: numpy.ndarray | None = None,
    _fold_warps: tuple[typing.Any, ...] | None = None,
    _weights: numpy.ndarray | None = None,
    _fold_splits: tuple[tuple[numpy.ndarray, numpy.ndarray], ...] | None = None,
    _eta_full: numpy.ndarray | None = None,
    _fold_eta: numpy.ndarray | None = None,
    _fold_null_offsets: numpy.ndarray | None = None,
    _frozen: bool = False
) -> None
```

Immutable multi-stage boosted model with exact fold-local OOF CV.

Every `boost` call returns a new `StagedBoostModel` leaving the
receiver unchanged, so branching and notebook re-runs are safe.

Source: [`python/mboostrs/staged.py` lines 969-2176](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L969-L2176)

## Members

| Member | Kind | Summary |
|---|---|---|
| `stage_names` | Property |  |
| `active_stages` | Property |  |
| `cv_risk` | Property |  |
| `cv_risk_note` | Property | What the rows behind ``cv_risk`` also chose, or None. |
| `recipe` | Property | Pure declarative stage specs reusable across datasets or CV splits. |
| `refit_recipe` | Method | Export the fitted stages, preprocessing, weights and fold design. |
| `drop` | Method | Return a model with the named stage removed. |
| `freeze` | Method | Return a copy for prediction that leaves out the training response. |
| `refit` | Method | Replay this model's stage recipe cleanly on a new training dataset. |
| `boost` | Method | Add one boosting stage on top of the current model's fold-local OOF offsets. |
| `decompose` | Method | Per-row link contribution of intercept and each stage, plus total eta & response. |
| `predict` | Method | Predict on ``newdata`` (automatically replaying ``transform=`` if attached). |
| `predict_uncertainty` | Method | Separate epistemic (reducible) and aleatoric (irreducible) predictive uncertainty. |
| `prediction_interval` | Method | Central ``level`` prediction interval per row, as ``DoubleModel`` gives it. |
| `predict_cov` | Method | Joint ``(n_new, n_new)`` link/latent predictive covariance matrix. |
| `oof_predictions` | Method | Out-of-fold training predictions from the active stage chain. |
| `residuals` | Method | Residuals ``y - pred`` on training data (in-sample or OOF) or ``newdata``. |
| `stage_shares` | Method | Each stage's share of the sum of the stage-wise link variances. |
| `fidelity` | Method | Kumo's specification fidelity or the staged search's fitted and CV gains. |
| `summary_frame` | Method |  |
| `summary` | Method |  |
| `digest` | Method |  |

(stagedboostmodel-stage_names)=
## `StagedBoostModel.stage_names`

*Property* of `StagedBoostModel`

```python
StagedBoostModel.stage_names  # -> list[str]
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 1090-1092](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1090-L1092)

(stagedboostmodel-active_stages)=
## `StagedBoostModel.active_stages`

*Property* of `StagedBoostModel`

```python
StagedBoostModel.active_stages  # -> list[FittedStage]
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 1094-1096](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1094-L1096)

(stagedboostmodel-cv_risk)=
## `StagedBoostModel.cv_risk`

*Property* of `StagedBoostModel`

```python
StagedBoostModel.cv_risk  # -> float
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 1098-1103](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1098-L1103)

(stagedboostmodel-cv_risk_note)=
## `StagedBoostModel.cv_risk_note`

*Property* of `StagedBoostModel`

```python
StagedBoostModel.cv_risk_note  # -> str | None
```

What the rows behind `cv_risk` also chose, or None.

Every stage's CV risk is computed on the same held-out fold rows
that chose its stopping iteration and its gate decision, and in
`autofit` also the choices in `selection_choices`. Each such
choice favours what scores well on those rows, so `cv_risk`,
`oof_predictions()` and `residuals(oof=True)` are optimistic and
are selection diagnostics. For a held-out estimate, refit on training
rows (`m.refit(train)`) and score rows that took no part in the fit.

Source: [`python/mboostrs/staged.py` lines 1105-1129](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1105-L1129)

(stagedboostmodel-recipe)=
## `StagedBoostModel.recipe`

*Property* of `StagedBoostModel`

```python
StagedBoostModel.recipe  # -> list[StageSpec]
```

Pure declarative stage specs reusable across datasets or CV splits.

Source: [`python/mboostrs/staged.py` lines 1139-1142](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1139-L1142)

(stagedboostmodel-refit_recipe)=
## `StagedBoostModel.refit_recipe`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.refit_recipe()
```

Export the fitted stages, preprocessing, weights and fold design.

Call `recipe.build(data=train)` with the original rows in order.
The stage formulas and their fitted step counts are editable.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/staged.py` lines 1144-1165](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1144-L1165)

(stagedboostmodel-drop)=
## `StagedBoostModel.drop`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.drop(name: str) -> StagedBoostModel
```

Return a model with the named stage removed.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `KeyError`
- `RuntimeError`

Source: [`python/mboostrs/staged.py` lines 1186-1234](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1186-L1234)

(stagedboostmodel-freeze)=
## `StagedBoostModel.freeze`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.freeze() -> StagedBoostModel
```

Return a copy for prediction that leaves out the training response.

The copy drops the training frame, the response, the weights, the
out-of-fold predictions and the fold models. Each stage model is
reduced to what `mb.save_model(..., scoring_only=True)` keeps: the
response leaves its stored columns, and its refit record is removed,
so `frozen["main"].continue_to(...)`, `cvrisk()` and the other
refits raise the retention error.
`frozen.refit(new_data)` still works, because it fits the stage
formulas again on the rows it is given. Predictions on new rows are
the same as the original model's.

Row-level training information remains. Each stage model keeps the
training predictor columns its learners are rebuilt from, its
observation weights and its in-sample fitted values, and a model
fitted with `copula=True` keeps the sorted distinct training
response values its warp inverts. A model frozen by mboostrs 0.3.0 or
earlier also kept the response in every stage model. Treat a frozen
model as containing training data when deciding where to share it.

Source: [`python/mboostrs/staged.py` lines 1291-1357](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1291-L1357)

(stagedboostmodel-refit)=
## `StagedBoostModel.refit`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.refit(
    new_data: Any,
    weights: numpy.ndarray | None = <object object>,
    folds: int | mboostrs.folds.FoldScheme = <object object>
) -> StagedBoostModel
```

Replay this model's stage recipe cleanly on a new training dataset.

Folds built by the model (k-fold, `groups=`, `time=`) are rebuilt
from `new_data`'s rows and columns. A `FoldScheme` supplied at fit
time and row weights are tied to the original rows, so a model fitted
with either needs `folds=` or `weights=` for the new rows; pass
`weights=None` to refit unweighted.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/staged.py` lines 1359-1389](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1359-L1389)

(stagedboostmodel-boost)=
## `StagedBoostModel.boost`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.boost(
    formula: str,
    name: str | None = None,
    mstop: int | None = None,
    start_mstop: int = 200,
    max_mstop: int = 2000,
    nu: float = 0.1,
    gate: str | float | None = 'cv',
    env: dict[str, typing.Any] | None = None,
    optional: bool = False
) -> StagedBoostModel
```

Add one boosting stage on top of the current model's fold-local OOF offsets.

Returns a new `StagedBoostModel`; the receiver is not mutated.

With `optional=True`, a stage whose models cannot be fitted (the
engine raises `ValueError`, `RuntimeError`, an arithmetic or a
linear-algebra error) is recorded with status `"failed"` and the
error in its note, and the chain continues without it. A stage the CV
gate rejects is `"skipped"`. Any other exception is raised, with a
note naming the stage.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `RuntimeError`
- `ValueError`

Source: [`python/mboostrs/staged.py` lines 1442-1521](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1442-L1521)

(stagedboostmodel-decompose)=
## `StagedBoostModel.decompose`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.decompose(newdata: Any) -> DataFrame
```

Per-row link contribution of intercept and each stage, plus total eta & response.

Source: [`python/mboostrs/staged.py` lines 1847-1879](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1847-L1879)

(stagedboostmodel-predict)=
## `StagedBoostModel.predict`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.predict(newdata: Any, *, type: str = 'response') -> ndarray
```

Predict on `newdata` (automatically replaying `transform=` if attached).

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/staged.py` lines 1881-1886](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1881-L1886)

(stagedboostmodel-predict_uncertainty)=
## `StagedBoostModel.predict_uncertainty`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.predict_uncertainty(
    newdata: Any,
    level: float = 0.9,
    method: str = 'auto',
    aleatoric: str = 'homoscedastic',
    corrected: bool = True,
    distribution: str = 't',
    conformal: bool = True,
    decompose_epistemic: bool = False,
    check_misspecification: bool = False,
    output: str = 'auto'
) -> Any
```

Separate epistemic (reducible) and aleatoric (irreducible) predictive uncertainty.

Returns a frame with `mean`, `std`, `epistemic`, `aleatoric`,
`epistemic_share`, `mean_lower`, `mean_upper`, `pred_lower`,
`pred_upper`, and `outside_range`, satisfying the exact variance
identity `std**2 == epistemic**2 + aleatoric**2`.

- `method="reml"` computes the Bayesian penalized-spline / `brad`
  GP posterior covariance over active smooth stages.
- `method="fold_ensemble"` (requires `retain_fold_models=True`)
  computes the jackknife-corrected epistemic variance across the `K`
  retained fold models, capturing variable-selection and tree-split
  uncertainty when Stage-4 `btree` is active.
- `method="auto"` picks `"fold_ensemble"` when fold models are
  retained and a tree stage is active, and `"reml"` otherwise.
- `conformal=True` (default) applies locally weighted (studentized)
  OOF conformal calibration to `pred_lower` / `pred_upper`.
- `decompose_epistemic=True` appends per-stage epistemic variance
  columns (`epi_var::stage_<name>`).

Source: [`python/mboostrs/staged.py` lines 1888-1936](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1888-L1936)

(stagedboostmodel-prediction_interval)=
## `StagedBoostModel.prediction_interval`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.prediction_interval(newdata: Any, level: float = 0.9) -> DataFrame
```

Central `level` prediction interval per row, as `DoubleModel` gives it.

Delegates to `predict_uncertainty` with its conformal
calibration, so the interval is the staged Gaussian model's
interval widened to its out-of-fold coverage. It is not a
shape-model interval: on strongly skewed or heteroscedastic
residuals (see `shape_note`) a distributional fit
(`autofit(..., family="auto_lss")` or `gamboostLSS` with
`JSULSS()`) models the shape this interval assumes away.
Columns are `index`, `lower`, `mean`, `upper`, `level`,
`lower_prob` and `upper_prob`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/staged.py` lines 1938-1964](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1938-L1964)

(stagedboostmodel-predict_cov)=
## `StagedBoostModel.predict_cov`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.predict_cov(
    newdata: Any,
    method: str = 'auto',
    corrected: bool = True,
    include_aleatoric: bool = False,
    aleatoric: str = 'homoscedastic'
) -> ndarray
```

Joint `(n_new, n_new)` link/latent predictive covariance matrix.

Source: [`python/mboostrs/staged.py` lines 1966-1985](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1966-L1985)

(stagedboostmodel-oof_predictions)=
## `StagedBoostModel.oof_predictions`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.oof_predictions(*, type: str = 'response') -> ndarray
```

Out-of-fold training predictions from the active stage chain.

For rolling-origin folds (`time=`), rows in the initial training
window that were never held out carry `NaN`. The held-out rows also
chose the stopping iterations and gates (and, in `autofit`, the
choices in `selection_choices`), so these predictions are a
selection diagnostic; see `cv_risk_note`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`
- `RuntimeError`

Source: [`python/mboostrs/staged.py` lines 1987-2020](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1987-L2020)

(stagedboostmodel-residuals)=
## `StagedBoostModel.residuals`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.residuals(
    newdata: typing.Any | None = None,
    type: str = 'response',
    oof: bool = False
) -> ndarray
```

Residuals `y - pred` on training data (in-sample or OOF) or `newdata`.

`type="response"` subtracts the prediction from the observed target.
`type="link"` subtracts the linear predictor; under a copula warp it
is the residual in latent normal space (for out-of-fold rows, the
latent space of the warp fitted on that fold's training rows).

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`
- `RuntimeError`

Source: [`python/mboostrs/staged.py` lines 2042-2083](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L2042-L2083)

(stagedboostmodel-stage_shares)=
## `StagedBoostModel.stage_shares`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.stage_shares(newdata: typing.Any | None = None) -> dict[str, float]
```

Each stage's share of the sum of the stage-wise link variances.

Source: [`python/mboostrs/staged.py` lines 2085-2095](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L2085-L2095)

(stagedboostmodel-fidelity)=
## `StagedBoostModel.fidelity`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.fidelity() -> dict[str, Any]
```

Kumo's specification fidelity or the staged search's fitted and CV gains.

Source: [`python/mboostrs/staged.py` lines 2097-2110](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L2097-L2110)

(stagedboostmodel-summary_frame)=
## `StagedBoostModel.summary_frame`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.summary_frame() -> DataFrame
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 2112-2130](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L2112-L2130)

(stagedboostmodel-summary)=
## `StagedBoostModel.summary`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.summary() -> str
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 2132-2170](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L2132-L2170)

(stagedboostmodel-digest)=
## `StagedBoostModel.digest`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.digest() -> str
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 2172-2173](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L2172-L2173)
