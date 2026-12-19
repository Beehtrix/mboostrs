# `survey_mean`

Defined in `mboostrs.survey`; exported as `mboostrs.survey_mean`.


*Function*

```python
survey_mean(
    data,
    outcome,
    weights,
    strata=None,
    psu=None,
    by=None,
    level=0.95,
    lonely_psu='error'
)
```

Estimate a population mean from a weighted, stratified, clustered sample.

**Parameters**

- `data` (DataFrame or mapping)
- `outcome` (str): The column to average. A 0/1 column gives a proportion.
- `weights` (str or array): Sampling weights: the number of population units each row stands
  for (the inverse of its inclusion probability).
- `strata` (str or array, optional): The sampling strata. Without it the sample is one stratum.
- `psu` (str or array, optional): The primary sampling units (clusters). A label is read within its
  stratum. Without it each row is its own PSU.
- `by` (str, optional): A column whose values define domains (subpopulations); each gets its
  own estimate, with the variance computed over the whole design.
- `level` (float): Interval coverage.
- `lonely_psu` ({"error", "adjust", "remove"}): What to do with a stratum that has one PSU, whose variance cannot be
  estimated: refuse (default), measure it against the mean of all PSU
  totals, or let it add nothing.

**Returns**

SurveyMean

**Notes**

The variance is the Taylor linearization of the ratio estimator under
with-replacement sampling of PSUs within strata, as R's `svymean` with
`svydesign(ids=~psu, strata=~strata, weights=~w, nest=TRUE)` computes it.

Source: [`python/mboostrs/survey.py` lines 259-334](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/survey.py#L259-L334)
