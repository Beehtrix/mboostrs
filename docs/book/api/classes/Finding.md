# `Finding`

Defined in `mboostrs.insights`; exported as `mboostrs.results.Finding`.


*Class*

```python
Finding(
    finding: str,
    effect_size: float,
    uncertainty: float | None = None,
    basis: str = 'measured',
    evidence: dict = <factory>,
    next_action: str = ''
) -> None
```

One thing the discovery pipeline found, and what to do about it.

`basis` says what kind of number `effect_size` is, following the
`mboostrs.explore.Suggestion` convention: `"measured"` means the
effect was fitted and scored on held-out folds; `"detected"` means
structure was found in a residual without any model of it fitted. A
detected signal says something is there; it does not say which learner
will capture it.

`uncertainty` is the standard error of `effect_size` where one was
measured, and None where none was: a detection, a spread or dispersion
check, or a fold set too small to give one.

`basis="design"` marks a finding about the rows' structure (a panel,
a treatment adopted over time); it comes first, because it changes how
the findings after it read.

Source: [`python/mboostrs/insights.py` lines 62-97](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/insights.py#L62-L97)

## Members

| Member | Kind | Summary |
|---|---|---|
| `to_dict` | Method | A JSON-safe record of the finding and its evidence. |

(finding-to_dict)=
## `Finding.to_dict`

*Method* of `Finding`

```python
Finding.to_dict(*, include_arrays=False)
```

A JSON-safe record of the finding and its evidence.

Source: [`python/mboostrs/insights.py` lines 95-97](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/insights.py#L95-L97)
