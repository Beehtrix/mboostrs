# `cumulative_incidence`

Defined in `mboostrs.competing`; exported as `mboostrs.cumulative_incidence`.


*Function*

```python
cumulative_incidence(
    data,
    time,
    event,
    by=None,
    times=None,
    level=0.95,
    n_boot=200,
    seed=0
)
```

Cumulative incidence of each cause, by group (Aalen-Johansen).

**Parameters**

- `data` (frame with one row per subject.)
- `time` (name of the follow-up time column.)
- `event` (name of the event-type column: 0 for censored, and a different): nonzero value for each cause.
- `by` (optional name of a grouping column (a treatment arm).)
- `times` (times at which to report; by default the quartiles of the event): times and the last observed time.
- `level` (coverage of the bootstrap percentile intervals.)
- `n_boot` (bootstrap draws; each resamples rows within each group.)
- `seed` (random seed of the bootstrap.)

**Returns**

CumulativeIncidence

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/competing.py` lines 125-215](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/competing.py#L125-L215)
