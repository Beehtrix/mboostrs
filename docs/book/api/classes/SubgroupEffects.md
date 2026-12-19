# `SubgroupEffects`

Defined in `mboostrs._subgroups`; exported as `mboostrs.causal.SubgroupEffects`.


*Class*

```python
SubgroupEffects(
    outcome: str,
    treatment: str,
    by: str,
    prior: str,
    table: tuple[dict, ...],
    heterogeneity: dict,
    prior_fit: dict,
    selected: dict,
    level: float,
    n: int,
    notes: tuple[str, ...] = <factory>
) -> None
```

Per-subgroup effects, a heterogeneity test, and shrunk estimates.

`table` has one row per subgroup: the raw effect (regression of the
outcome on the treatment, and the covariates, within the subgroup) with
its HC2 standard error and p-value, the Holm-adjusted p-value and the
Benjamini-Hochberg q-value over the subgroups, the shrunk estimate under
`prior` with its posterior interval, and for the sparse prior the
posterior probability `departs` that the subgroup's effect differs from
the common one. `shrunk_normal` is the normal-prior estimate, for
comparison. `heterogeneity` is Cochran's Q test of equal effects.
`selected` is the subgroup with the largest raw estimate, and its
`expected_effect` the posterior mean, which corrects the selection.

Source: [`python/mboostrs/_subgroups.py` lines 39-113](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_subgroups.py#L39-L113)

## Members

| Member | Kind | Summary |
|---|---|---|
| `to_frame` | Method | The per-subgroup table as a frame. |
| `to_dict` | Method | A JSON-safe record of the tables and the prior. |
| `describe` | Method | The findings in plain text. |

(subgroupeffects-to_frame)=
## `SubgroupEffects.to_frame`

*Method* of `SubgroupEffects`

```python
SubgroupEffects.to_frame(output='auto')
```

The per-subgroup table as a frame.

Source: [`python/mboostrs/_subgroups.py` lines 67-69](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_subgroups.py#L67-L69)

(subgroupeffects-to_dict)=
## `SubgroupEffects.to_dict`

*Method* of `SubgroupEffects`

```python
SubgroupEffects.to_dict(*, include_arrays=False)
```

A JSON-safe record of the tables and the prior.

Source: [`python/mboostrs/_subgroups.py` lines 71-73](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_subgroups.py#L71-L73)

(subgroupeffects-describe)=
## `SubgroupEffects.describe`

*Method* of `SubgroupEffects`

```python
SubgroupEffects.describe() -> str
```

The findings in plain text.

Source: [`python/mboostrs/_subgroups.py` lines 79-113](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_subgroups.py#L79-L113)
