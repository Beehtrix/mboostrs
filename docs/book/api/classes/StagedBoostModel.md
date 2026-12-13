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
    _raw_data: polars.dataframe.frame.DataFrame | None = None,
    _data: polars.dataframe.frame.DataFrame | None = None,
    _y: numpy.ndarray | None = None,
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

Source: [`python/mboostrs/staged.py` lines 858-1728](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L858-L1728)

## Members

| Member | Kind | Summary |
|---|---|---|
| `stage_names` | Property |  |
| `active_stages` | Property |  |
| `cv_risk` | Property |  |
| `recipe` | Property | Pure declarative stage specs reusable across datasets or CV splits. |
| `drop` | Method | Return a model with the named stage removed. |
| `freeze` | Method | Drop training data and fold offset caches for lightweight inference/storage. |
| `refit` | Method | Replay this model's stage recipe cleanly on a new training dataset. |
| `boost` | Method | Add one boosting stage on top of the current model's fold-local OOF offsets. |
| `decompose` | Method | Per-row link contribution of intercept and each stage, plus total eta & response. |
| `predict` | Method | Predict on ``newdata`` (automatically replaying ``transform=`` if attached). |
| `predict_uncertainty` | Method | Separate epistemic (reducible) and aleatoric (irreducible) predictive uncertainty. |
| `predict_cov` | Method | Joint ``(n_new, n_new)`` link/latent predictive covariance matrix. |
| `oof_predictions` | Method | Out-of-fold training predictions from the active stage chain. |
| `residuals` | Method | Residuals ``y - pred`` on training data (in-sample or OOF) or ``newdata``. |
| `stage_shares` | Method | Fraction of total link-predictor variance contributed by each stage. |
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

Source: [`python/mboostrs/staged.py` lines 931-933](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L931-L933)

(stagedboostmodel-active_stages)=
## `StagedBoostModel.active_stages`

*Property* of `StagedBoostModel`

```python
StagedBoostModel.active_stages  # -> list[FittedStage]
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 935-937](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L935-L937)

(stagedboostmodel-cv_risk)=
## `StagedBoostModel.cv_risk`

*Property* of `StagedBoostModel`

```python
StagedBoostModel.cv_risk  # -> float
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 939-944](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L939-L944)

(stagedboostmodel-recipe)=
## `StagedBoostModel.recipe`

*Property* of `StagedBoostModel`

```python
StagedBoostModel.recipe  # -> list[StageSpec]
```

Pure declarative stage specs reusable across datasets or CV splits.

Source: [`python/mboostrs/staged.py` lines 946-949](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L946-L949)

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

Source: [`python/mboostrs/staged.py` lines 970-1015](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L970-L1015)

(stagedboostmodel-freeze)=
## `StagedBoostModel.freeze`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.freeze() -> StagedBoostModel
```

Drop training data and fold offset caches for lightweight inference/storage.

Source: [`python/mboostrs/staged.py` lines 1066-1107](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1066-L1107)

(stagedboostmodel-refit)=
## `StagedBoostModel.refit`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.refit(
    new_data: Any,
    weights: numpy.ndarray | None = None
) -> StagedBoostModel
```

Replay this model's stage recipe cleanly on a new training dataset.

Source: [`python/mboostrs/staged.py` lines 1109-1148](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1109-L1148)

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
    env: dict[str, typing.Any] | None = None
) -> StagedBoostModel
```

Add one boosting stage on top of the current model's fold-local OOF offsets.

Returns a new `StagedBoostModel`; the receiver is not mutated.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `RuntimeError`
- `ValueError`

Source: [`python/mboostrs/staged.py` lines 1150-1446](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1150-L1446)

(stagedboostmodel-decompose)=
## `StagedBoostModel.decompose`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.decompose(newdata: Any) -> DataFrame
```

Per-row link contribution of intercept and each stage, plus total eta & response.

Source: [`python/mboostrs/staged.py` lines 1495-1527](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1495-L1527)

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

Source: [`python/mboostrs/staged.py` lines 1529-1534](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1529-L1534)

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

Source: [`python/mboostrs/staged.py` lines 1536-1584](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1536-L1584)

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

Source: [`python/mboostrs/staged.py` lines 1586-1605](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1586-L1605)

(stagedboostmodel-oof_predictions)=
## `StagedBoostModel.oof_predictions`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.oof_predictions(*, type: str = 'response') -> ndarray
```

Out-of-fold training predictions from the active stage chain.

For rolling-origin folds (`time=`), rows in the initial training
window that were never held out carry `NaN`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`
- `RuntimeError`

Source: [`python/mboostrs/staged.py` lines 1607-1627](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1607-L1627)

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

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`
- `RuntimeError`

Source: [`python/mboostrs/staged.py` lines 1629-1656](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1629-L1656)

(stagedboostmodel-stage_shares)=
## `StagedBoostModel.stage_shares`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.stage_shares(newdata: typing.Any | None = None) -> dict[str, float]
```

Fraction of total link-predictor variance contributed by each stage.

Source: [`python/mboostrs/staged.py` lines 1658-1668](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1658-L1668)

(stagedboostmodel-summary_frame)=
## `StagedBoostModel.summary_frame`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.summary_frame() -> DataFrame
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 1670-1688](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1670-L1688)

(stagedboostmodel-summary)=
## `StagedBoostModel.summary`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.summary() -> str
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 1690-1722](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1690-L1722)

(stagedboostmodel-digest)=
## `StagedBoostModel.digest`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.digest() -> str
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 1724-1725](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1724-L1725)
