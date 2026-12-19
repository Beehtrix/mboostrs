# `cause_specific_cox`

Defined in `mboostrs.competing`; exported as `mboostrs.cause_specific_cox`.


*Function*

```python
cause_specific_cox(data, time, event, covariates, *, cause=1, level=0.95, max_iter=50)
```

Cox model of one cause's hazard with partial-likelihood standard errors.

**Parameters**

- `data` (frame with one row per subject.)
- `time` (name of the follow-up time column.)
- `event` (name of the event column: 0 for censored, one nonzero code per): cause. A 0/1 column is a single cause.
- `covariates` (names of the numeric covariates, entered linearly.)
- `cause` (the event code whose hazard is modelled; rows with another): nonzero code are censored at their time.
- `level` (Wald interval coverage.)
- `max_iter` (Newton iterations.)

**Returns**

CauseSpecificCox

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/competing.py` lines 272-360](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/competing.py#L272-L360)
