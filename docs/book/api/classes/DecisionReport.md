# `DecisionReport`

Defined in `mboostrs.decision`; exported as `mboostrs.DecisionReport`.


*Class*

```python
DecisionReport(
    underage_cost: float,
    overage_cost: float,
    critical_fractile: float,
    quantity: numpy.ndarray,
    mean: numpy.ndarray,
    median: numpy.ndarray,
    expected_loss: numpy.ndarray,
    expected_loss_at_mean: numpy.ndarray,
    expected_loss_at_median: numpy.ndarray,
    unit: str | None = None,
    source_kind: str = 'distribution',
    realized_loss: numpy.ndarray | None = None,
    realized_loss_at_mean: numpy.ndarray | None = None,
    realized_exceedance_rate: float | None = None,
    subgroup_summary: polars.dataframe.frame.DataFrame | None = None,
    warnings: tuple[str, ...] = ()
) -> None
```

Result of `decision_from_distribution`.

Source: [`python/mboostrs/decision.py` lines 83-154](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/decision.py#L83-L154)

## Members

| Member | Kind | Summary |
|---|---|---|
| `to_frame` | Method |  |
| `digest` | Method |  |

(decisionreport-to_frame)=
## `DecisionReport.to_frame`

*Method* of `DecisionReport`

```python
DecisionReport.to_frame(output: str = 'polars') -> Any
```

*No description in the docstring.*

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/decision.py` lines 104-124](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/decision.py#L104-L124)

(decisionreport-digest)=
## `DecisionReport.digest`

*Method* of `DecisionReport`

```python
DecisionReport.digest() -> str
```

*No description in the docstring.*

Source: [`python/mboostrs/decision.py` lines 126-154](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/decision.py#L126-L154)
