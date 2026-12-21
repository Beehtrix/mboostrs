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

Source: [`python/mboostrs/decision.py` lines 83-157](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/decision.py#L83-L157)

## Members

| Member | Kind | Summary |
|---|---|---|
| `to_frame` | Method | Per-row decision table; ``output`` is ``"auto"`` (the default, |
| `digest` | Method |  |

(decisionreport-to_frame)=
## `DecisionReport.to_frame`

*Method* of `DecisionReport`

```python
DecisionReport.to_frame(output: str = 'auto') -> Any
```

Per-row decision table; `output` is `"auto"` (the default,
polars when available), `"polars"`, `"pandas"`, or `"records"`,
matching the other result classes.

Source: [`python/mboostrs/decision.py` lines 104-127](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/decision.py#L104-L127)

(decisionreport-digest)=
## `DecisionReport.digest`

*Method* of `DecisionReport`

```python
DecisionReport.digest() -> str
```

*No description in the docstring.*

Source: [`python/mboostrs/decision.py` lines 129-157](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/decision.py#L129-L157)
