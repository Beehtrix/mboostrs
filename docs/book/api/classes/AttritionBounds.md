# `AttritionBounds`

Defined in `mboostrs._attrition`; exported as `mboostrs.causal.AttritionBounds`.


*Class*

```python
AttritionBounds(
    outcome: str,
    treatment: str,
    response: tuple[dict, ...],
    naive: dict,
    lee: dict,
    manski: dict,
    support: tuple[float, float],
    tipping: dict,
    n: int,
    level: float,
    n_boot: int,
    notes: tuple[str, ...] = <factory>
) -> None
```

Responder difference, Lee and Manski bounds, and the tipping point.

`response` gives each arm's size, responders and response rate.
`naive` is the difference in mean outcome between responders, which
is the effect only if outcomes are missing completely at random. `lee`
bounds the effect among units who would respond in either arm, under
monotonicity; `trimmed_arm` and `trimmed_share` say which arm was
trimmed and by how much. `manski` bounds the average effect over every
unit, given only that outcomes lie in `support`. Each bound carries an
interval that covers the whole identified set with probability at least
`level`. `tipping` gives, for each arm, the shift of its missing
outcomes away from its responders' mean that would make the effect zero.

Source: [`python/mboostrs/_attrition.py` lines 40-130](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_attrition.py#L40-L130)

## Members

| Member | Kind | Summary |
|---|---|---|
| `to_frame` | Method | The two bounds as a frame, one row each. |
| `to_dict` | Method | A JSON-safe record of the bounds. |
| `shift` | Method | The effect if the missing outcomes of each arm sit ``treated`` and |
| `describe` | Method | The findings in plain text. |

(attritionbounds-to_frame)=
## `AttritionBounds.to_frame`

*Method* of `AttritionBounds`

```python
AttritionBounds.to_frame(output='auto')
```

The two bounds as a frame, one row each.

Source: [`python/mboostrs/_attrition.py` lines 79-84](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_attrition.py#L79-L84)

(attritionbounds-to_dict)=
## `AttritionBounds.to_dict`

*Method* of `AttritionBounds`

```python
AttritionBounds.to_dict(*, include_arrays=False)
```

A JSON-safe record of the bounds.

Source: [`python/mboostrs/_attrition.py` lines 86-88](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_attrition.py#L86-L88)

(attritionbounds-shift)=
## `AttritionBounds.shift`

*Method* of `AttritionBounds`

```python
AttritionBounds.shift(treated: float = 0.0, control: float = 0.0) -> float
```

The effect if the missing outcomes of each arm sit `treated` and
`control` away from that arm's responders' mean.

Source: [`python/mboostrs/_attrition.py` lines 90-95](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_attrition.py#L90-L95)

(attritionbounds-describe)=
## `AttritionBounds.describe`

*Method* of `AttritionBounds`

```python
AttritionBounds.describe() -> str
```

The findings in plain text.

Source: [`python/mboostrs/_attrition.py` lines 101-130](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_attrition.py#L101-L130)
