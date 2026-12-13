# `TrapReport`

Defined in `mboostrs.causal`; exported as `mboostrs.causal.TrapReport`.


*Class*

```python
TrapReport(
    findings: tuple[mboostrs.causal.TrapFinding, ...] = (),
    spec: dict = <factory>
) -> None
```

Findings from checking a declared causal design against the supplied data.

Source: [`python/mboostrs/causal.py` lines 108-148](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/causal.py#L108-L148)

## Members

| Member | Kind | Summary |
|---|---|---|
| `blocking` | Property | Findings that leave the estimand unidentified. |
| `advisory` | Property | Findings that change which population the estimate describes. |
| `clean` | Property | True when the design raises no finding at all. |
| `to_dict` | Method | A JSON-safe record of the findings. |

(trapreport-blocking)=
## `TrapReport.blocking`

*Property* of `TrapReport`

```python
TrapReport.blocking
```

Findings that leave the estimand unidentified.

Source: [`python/mboostrs/causal.py` lines 115-118](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/causal.py#L115-L118)

(trapreport-advisory)=
## `TrapReport.advisory`

*Property* of `TrapReport`

```python
TrapReport.advisory
```

Findings that change which population the estimate describes.

Source: [`python/mboostrs/causal.py` lines 120-123](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/causal.py#L120-L123)

(trapreport-clean)=
## `TrapReport.clean`

*Property* of `TrapReport`

```python
TrapReport.clean
```

True when the design raises no finding at all.

Source: [`python/mboostrs/causal.py` lines 125-128](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/causal.py#L125-L128)

(trapreport-to_dict)=
## `TrapReport.to_dict`

*Method* of `TrapReport`

```python
TrapReport.to_dict(*, include_arrays=False)
```

A JSON-safe record of the findings.

Source: [`python/mboostrs/causal.py` lines 130-143](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/causal.py#L130-L143)
