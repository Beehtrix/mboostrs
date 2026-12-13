# `StabSelResult`

Defined in `mboostrs.stabsel`; exported as `mboostrs.results.StabSelResult`.


*Class*

```python
StabSelResult(
    phat: numpy.ndarray,
    selected: list[int],
    max_: numpy.ndarray,
    cutoff: float,
    q: int,
    PFER: float,
    p: int,
    B: int,
    sampling_type: str,
    assumption: str,
    learner_names: list[str],
    n_fits: int = 0,
    provenance: object = None,
    data_fingerprint: str = '',
    fit_selected: tuple = ()
) -> None
```

Stability-selection frequencies, selected learners, and error bound.

`B` is the number of initial subsamples (or complementary pairs under
`sampling_type="SS"`); `n_fits` is the number of models actually fit.
`PFER` is an upper bound on the expected number of falsely selected
learners, not a probability attached to any one learner.

Source: [`python/mboostrs/stabsel.py` lines 127-242](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/stabsel.py#L127-L242)

## Members

| Member | Kind | Summary |
|---|---|---|
| `max` | Property | Each learner's largest ``phat``, keyed by name. |
| `names` | Property |  |
| `selected_names` | Property | The selected learners by name (``selected`` holds their indices). |
| `variables` | Property | The data columns the selected learners read, in learner order. |
| `to_dict` | Method | A JSON-safe record; the selection-probability paths only on request. |
| `plot` | Method |  |
| `to_frame` | Method | One row per candidate learner: name, max selection probability |

(stabselresult-max)=
## `StabSelResult.max`

*Property* of `StabSelResult`

```python
StabSelResult.max
```

Each learner's largest `phat`, keyed by name.

Source: [`python/mboostrs/stabsel.py` lines 182-187](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/stabsel.py#L182-L187)

(stabselresult-names)=
## `StabSelResult.names`

*Property* of `StabSelResult`

```python
StabSelResult.names
```

*No description in the docstring.*

Source: [`python/mboostrs/stabsel.py` lines 189-191](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/stabsel.py#L189-L191)

(stabselresult-selected_names)=
## `StabSelResult.selected_names`

*Property* of `StabSelResult`

```python
StabSelResult.selected_names
```

The selected learners by name (`selected` holds their indices).

Source: [`python/mboostrs/stabsel.py` lines 193-196](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/stabsel.py#L193-L196)

(stabselresult-variables)=
## `StabSelResult.variables`

*Property* of `StabSelResult`

```python
StabSelResult.variables
```

The data columns the selected learners read, in learner order.

Source: [`python/mboostrs/stabsel.py` lines 198-203](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/stabsel.py#L198-L203)

(stabselresult-to_dict)=
## `StabSelResult.to_dict`

*Method* of `StabSelResult`

```python
StabSelResult.to_dict(*, include_arrays=False)
```

A JSON-safe record; the selection-probability paths only on request.

Source: [`python/mboostrs/stabsel.py` lines 212-220](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/stabsel.py#L212-L220)

(stabselresult-plot)=
## `StabSelResult.plot`

*Method* of `StabSelResult`

```python
StabSelResult.plot()
```

*No description in the docstring.*

Source: [`python/mboostrs/stabsel.py` lines 222-224](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/stabsel.py#L222-L224)

(stabselresult-to_frame)=
## `StabSelResult.to_frame`

*Method* of `StabSelResult`

```python
StabSelResult.to_frame(output='auto')
```

One row per candidate learner: name, max selection probability
over the subsampling path, and whether it was selected.

Source: [`python/mboostrs/stabsel.py` lines 226-242](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/stabsel.py#L226-L242)
