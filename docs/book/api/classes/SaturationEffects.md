# `SaturationEffects`

Defined in `mboostrs._saturation`; exported as `mboostrs.causal.SaturationEffects`.


*Class*

```python
SaturationEffects(
    outcome: str,
    treated: str,
    group: str,
    share: str,
    by_share: tuple[dict, ...],
    effects: tuple[dict, ...],
    naive: dict,
    n: int,
    n_groups: int,
    level: float,
    notes: tuple[str, ...] = <factory>
) -> None
```

Direct, spillover and total effects by treated share.

`by_share` has one row per share in the design: the number of groups and
of treated and untreated units, their mean outcomes, the direct effect
(treated minus untreated at that share), the spillover on the untreated
(untreated at that share minus pure control) and the total effect of
treating a group at that share, each with a standard error clustered by
group. `effects` holds the summaries from a line in the share: the
direct effect at the mean share, the spillover on the untreated at full
saturation, and the rollout effect of treating everyone against no one,
each flagged when it lies beyond the largest share in the design.
`naive` is the treated-minus-untreated difference over all groups.

Source: [`python/mboostrs/_saturation.py` lines 45-121](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_saturation.py#L45-L121)

## Members

| Member | Kind | Summary |
|---|---|---|
| `to_frame` | Method | ``"effects"`` (the line-based summaries) or ``"by_share"``. |
| `to_dict` | Method | A JSON-safe record of the tables. |
| `effect` | Method | One row of ``effects``: ``"direct"``, ``"spillover"`` or ``"rollout"``. |
| `describe` | Method | The findings in plain text. |

(saturationeffects-to_frame)=
## `SaturationEffects.to_frame`

*Method* of `SaturationEffects`

```python
SaturationEffects.to_frame(what: str = 'effects', output='auto')
```

`"effects"` (the line-based summaries) or `"by_share"`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/_saturation.py` lines 73-79](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_saturation.py#L73-L79)

(saturationeffects-to_dict)=
## `SaturationEffects.to_dict`

*Method* of `SaturationEffects`

```python
SaturationEffects.to_dict(*, include_arrays=False)
```

A JSON-safe record of the tables.

Source: [`python/mboostrs/_saturation.py` lines 81-83](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_saturation.py#L81-L83)

(saturationeffects-effect)=
## `SaturationEffects.effect`

*Method* of `SaturationEffects`

```python
SaturationEffects.effect(name: str) -> dict
```

One row of `effects`: `"direct"`, `"spillover"` or `"rollout"`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `KeyError`

Source: [`python/mboostrs/_saturation.py` lines 85-91](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_saturation.py#L85-L91)

(saturationeffects-describe)=
## `SaturationEffects.describe`

*Method* of `SaturationEffects`

```python
SaturationEffects.describe() -> str
```

The findings in plain text.

Source: [`python/mboostrs/_saturation.py` lines 97-121](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_saturation.py#L97-L121)
