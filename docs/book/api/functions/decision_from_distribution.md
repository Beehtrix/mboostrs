# `decision_from_distribution`

Defined in `mboostrs.decision`; exported as `mboostrs.decision_from_distribution`.


*Function*

```python
decision_from_distribution(
    source: Any,
    newdata: Any = None,
    underage_cost: float,
    overage_cost: float,
    actual: Any = None,
    groups: Any = None,
    unit: str | None = None,
    n_quad: int = 199,
    exceedance_alert_tol: float = 0.08,
    unseen_levels: str | None = None
) -> DecisionReport
```

Compute optimal asymmetric-loss commitments from a predictive distribution.

The cost-minimizing commitment under linear underage cost `c_u` per unit
of `max(0, actual - commit)` and overage cost `c_o` per unit of
`max(0, commit - actual)` is the `q* = c_u / (c_u + c_o)` predictive
quantile.

Supported `source` types:
- Fitted `DoubleModel` or `LSSModel` (pass `newdata`).
- Mapping `{prob: array_like}` of predicted quantiles spanning `q*` and `0.5`.
- Tuple `(mean, std)` for a Gaussian predictive distribution.
- Polars/pandas DataFrame containing `mean` and `std` columns (such as
  `StagedBoostModel.predict_uncertainty` output).

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/decision.py` lines 196-350](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/decision.py#L196-L350)
