# `OverlapRanking`

Defined in `mboostrs.causal`; exported as `mboostrs.causal.OverlapRanking`.


*Class*

```python
OverlapRanking(
    chosen: tuple,
    outside: tuple,
    gain: float,
    gain_interval: tuple | None,
    level: float | None,
    share: float,
    bounds: tuple,
    shortfall: int,
    rows: tuple,
    tied_rows: int = 0,
    tie_break: str = 'row order'
) -> None
```

The top group of rows by estimated effect, ranked inside the overlap region.

`chosen` holds the positions in `newdata` of the top group, best first.
`outside` holds the positions whose propensity lies outside `bounds`;
they are listed here and are never in `chosen`. `gain` is the mean
estimated effect over the chosen rows. `gain_interval` is its interval at
`level`, computed from the covariance of the fitted effect model; it is
`None` when the effect has no coefficient covariance (a boosted
candidate, or a plain frame of estimates). `shortfall` counts the places
the top group could not fill because fewer rows lie inside the overlap
than `share` asks for. `rows` holds one record per row of `newdata`
with its estimate, interval, propensity, overlap flag, rank among the
overlap rows and whether it is chosen.

Source: [`python/mboostrs/causal.py` lines 5197-5260](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/causal.py#L5197-L5260)

## Members

| Member | Kind | Summary |
|---|---|---|
| `table` | Method | One row per row of ``newdata``; see the ``rows`` field. The |
| `to_dict` | Method | A JSON-safe record; the per-row records only on request. |
| `describe` | Method | The top group, its gain, and the rows left out for lack of overlap. |

(overlapranking-table)=
## `OverlapRanking.table`

*Method* of `OverlapRanking`

```python
OverlapRanking.table(output='auto')
```

One row per row of `newdata`; see the `rows` field. The
`tied_at_boundary` column marks the tied rows.

Source: [`python/mboostrs/causal.py` lines 5230-5233](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/causal.py#L5230-L5233)

(overlapranking-to_dict)=
## `OverlapRanking.to_dict`

*Method* of `OverlapRanking`

```python
OverlapRanking.to_dict(*, include_arrays=False)
```

A JSON-safe record; the per-row records only on request.

Source: [`python/mboostrs/causal.py` lines 5235-5239](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/causal.py#L5235-L5239)

(overlapranking-describe)=
## `OverlapRanking.describe`

*Method* of `OverlapRanking`

```python
OverlapRanking.describe() -> str
```

The top group, its gain, and the rows left out for lack of overlap.

Source: [`python/mboostrs/causal.py` lines 5241-5260](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/causal.py#L5241-L5260)
