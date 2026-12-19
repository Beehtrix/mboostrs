# `ShrunkEffects`

Defined in `mboostrs.shrinkage`; exported as `mboostrs.results.ShrunkEffects`.


*Class*

```python
ShrunkEffects(
    null: float,
    table: tuple[dict, ...],
    prior: dict,
    count: dict,
    level: float,
    notes: tuple[str, ...] = <factory>
) -> None
```

Shrunk effects, the probability of each being real, and the count.

`table` has one row per unit: the estimate and standard error as
given, the two-sided p-value against `null` and the Benjamini-Hochberg
q-value over all units, the posterior probability `p_real` that the
true effect differs from `null`, and the posterior mean `shrunk`
with an equal-tailed posterior interval. `prior` holds the fitted
two-groups model. `count` is the number of real effects: the
estimate, the posterior expected count, and a profile-likelihood
interval. `expected_gain` gives the expected total effect of the
top units.

Source: [`python/mboostrs/shrinkage.py` lines 44-133](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/shrinkage.py#L44-L133)

## Members

| Member | Kind | Summary |
|---|---|---|
| `to_frame` | Method | The per-unit table as a frame. |
| `to_dict` | Method | A JSON-safe record of the table, the prior and the count. |
| `expected_gain` | Method | The expected total effect of the ``k`` units ranked highest. |
| `describe` | Method | The findings in plain text. |

(shrunkeffects-to_frame)=
## `ShrunkEffects.to_frame`

*Method* of `ShrunkEffects`

```python
ShrunkEffects.to_frame(output='auto')
```

The per-unit table as a frame.

Source: [`python/mboostrs/shrinkage.py` lines 66-68](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/shrinkage.py#L66-L68)

(shrunkeffects-to_dict)=
## `ShrunkEffects.to_dict`

*Method* of `ShrunkEffects`

```python
ShrunkEffects.to_dict(*, include_arrays=False)
```

A JSON-safe record of the table, the prior and the count.

Source: [`python/mboostrs/shrinkage.py` lines 70-72](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/shrinkage.py#L70-L72)

(shrunkeffects-expected_gain)=
## `ShrunkEffects.expected_gain`

*Method* of `ShrunkEffects`

```python
ShrunkEffects.expected_gain(k: int, *, rank_by: str = 'estimate') -> dict
```

The expected total effect of the `k` units ranked highest.

`rank_by="estimate"` selects by the raw estimate, as a naive
reading would; `"shrunk"` selects by the posterior mean, which
is the better selection under the fitted prior. Returns the selected
labels, the sum of their raw estimates, the expected total (the sum
of their posterior means) with its posterior standard deviation, and
the expected number of real effects among them.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/shrinkage.py` lines 79-109](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/shrinkage.py#L79-L109)

(shrunkeffects-describe)=
## `ShrunkEffects.describe`

*Method* of `ShrunkEffects`

```python
ShrunkEffects.describe() -> str
```

The findings in plain text.

Source: [`python/mboostrs/shrinkage.py` lines 111-133](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/shrinkage.py#L111-L133)
