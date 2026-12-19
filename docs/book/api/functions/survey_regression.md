# `survey_regression`

Defined in `mboostrs.survey`; exported as `mboostrs.survey_regression`.


*Function*

```python
survey_regression(
    data,
    outcome,
    covariates,
    weights,
    strata=None,
    psu=None,
    intercept=True,
    level=0.95,
    lonely_psu='error'
)
```

Fit a linear regression to a weighted, stratified, clustered sample.

**Parameters**

- `data` (DataFrame or mapping)
- `outcome` (str)
- `covariates` (sequence of str): Numeric columns. Code a categorical column as indicators first.
- `weights, strata, psu, level, lonely_psu`: As in `survey_mean`.
- `intercept` (bool): Add an intercept term, named `"(Intercept)"`.

**Returns**

SurveyRegression

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

**Notes**

The estimate solves the weighted normal equations. Its covariance is the
sandwich `A^{-1} B A^{-1}` with `A = X' W X` and `B` the design
covariance of the per-row score totals `w_i x_i e_i`, as R's `svyglm`
with the Gaussian family computes it.

Source: [`python/mboostrs/survey.py` lines 389-455](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/survey.py#L389-L455)
