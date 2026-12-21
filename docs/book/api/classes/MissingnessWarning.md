# `MissingnessWarning`

Defined in `mboostrs.transforms`; exported as `mboostrs.MissingnessWarning`.


*Class*

```python
MissingnessWarning(message, rows=None)
```

Predicting rows whose missing values the fit never saw in training.

Under `na_action="impute"` (the `autofit`/`staged` default) a column
that was complete in training still carries a recorded fill, so a new row
missing it is predicted at the training median (or mode) with no
missing-value indicator effect: none could be estimated, because no
training row was missing. That is not a prediction given the observed
columns, and at a large missing fraction it can be far from one, so it is
announced rather than silent. A direct subclass of `Warning`, not of
`UserWarning`, for the same reason as `ExtrapolationWarning`: a
blanket `filterwarnings("ignore", category=UserWarning)` must not
silence it. `.rows` holds the `MissingnessRow` objects.

Source: [`python/mboostrs/transforms.py` lines 174-191](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/transforms.py#L174-L191)
