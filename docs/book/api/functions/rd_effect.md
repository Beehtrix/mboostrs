# `rd_effect`

Defined in `mboostrs._rd`; exported as `mboostrs.causal.rd_effect`.


*Function*

```python
rd_effect(
    data,
    outcome,
    running,
    cutoff,
    treatment=None,
    bandwidth=None,
    covariates=(),
    level=0.95
)
```

Effect at a cutoff of a running variable (sharp or fuzzy RD).

**Parameters**

- `data` (frame with one row per unit.)
- `outcome` (name of the numeric outcome column.)
- `running` (name of the running variable; units at or above ``cutoff``): are on the treated side.
- `cutoff` (the threshold.)
- `treatment` (name of the 0/1 treatment column for a fuzzy design, where): the cutoff changes the chance of treatment; `None` for a sharp
  design, where it decides treatment.
- `bandwidth` (half-width of the window around the cutoff; ``None`` uses): the Imbens-Kalyanaraman choice for the outcome.
- `covariates` (names of covariates fixed before the running variable was): measured; each is checked for a jump at the cutoff.
- `level` (coverage of the intervals.)

**Returns**

RDResult

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/_rd.py` lines 253-369](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_rd.py#L253-L369)
