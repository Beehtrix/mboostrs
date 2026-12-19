# `BunchingResult`

Defined in `mboostrs._bunching`; exported as `mboostrs.causal.BunchingResult`.


*Class*

```python
BunchingResult(
    column: str,
    threshold: float,
    kind: str,
    bin_width: float,
    excluded: tuple[float, float],
    excess: dict,
    missing: dict | None,
    excess_ratio: dict,
    shifted_share: dict | None,
    degree: int,
    bins: tuple[dict, ...],
    n: int,
    level: float,
    n_boot: int,
    notes: tuple[str, ...] = <factory>
) -> None
```

Excess and missing mass at a threshold, with the counterfactual.

`excess` is the number of units above the counterfactual in the
excluded bins below the threshold (around it, for a kink) and
`missing` the number below it in the excluded bins above the threshold
(notch only). `excess_ratio` is the excess divided by the
counterfactual count of one bin at the threshold: how many bins' worth
of units bunch. `shifted_share` is the excess as a share of the
counterfactual count in the excluded region above the threshold: the
share of units there that moved (notch only). `excluded` is the
region left out of the counterfactual fit, and `bins` the counts and
the counterfactual of every bin.

Source: [`python/mboostrs/_bunching.py` lines 39-112](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_bunching.py#L39-L112)

## Members

| Member | Kind | Summary |
|---|---|---|
| `to_frame` | Method | The bins with their counts and the counterfactual. |
| `to_dict` | Method | A JSON-safe record of the estimates and the bins. |
| `describe` | Method | The findings in plain text. |

(bunchingresult-to_frame)=
## `BunchingResult.to_frame`

*Method* of `BunchingResult`

```python
BunchingResult.to_frame(output='auto')
```

The bins with their counts and the counterfactual.

Source: [`python/mboostrs/_bunching.py` lines 75-77](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_bunching.py#L75-L77)

(bunchingresult-to_dict)=
## `BunchingResult.to_dict`

*Method* of `BunchingResult`

```python
BunchingResult.to_dict(*, include_arrays=False)
```

A JSON-safe record of the estimates and the bins.

Source: [`python/mboostrs/_bunching.py` lines 79-81](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_bunching.py#L79-L81)

(bunchingresult-describe)=
## `BunchingResult.describe`

*Method* of `BunchingResult`

```python
BunchingResult.describe() -> str
```

The findings in plain text.

Source: [`python/mboostrs/_bunching.py` lines 87-112](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_bunching.py#L87-L112)
