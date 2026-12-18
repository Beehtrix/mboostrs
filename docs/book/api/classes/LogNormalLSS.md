# `LogNormalLSS`

Defined in `mboostrs.gamlss`; exported as `mboostrs.LogNormalLSS`.


*Class*

```python
LogNormalLSS(stabilization: str = 'L2')
```

Log-normal AFT family. Matches R `gamboostLSS::LogNormalLSS()` for a
right-censored `Surv(time, status)` response.

A plain positive response is treated as uncensored (every status 1). Its
risk is the negative log-likelihood of the response on its own scale,
comparable with the other `realplus` families.

Source: [`python/mboostrs/gamlss.py` lines 2932-2958](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2932-L2958)

## Members

| Member | Kind | Summary |
|---|---|---|
| `mean` | Method | Uncensored survival-time mean ``exp(mu + sigma**2 / 2)``. |

(lognormallss-mean)=
## `LogNormalLSS.mean`

*Method* of `LogNormalLSS`

```python
LogNormalLSS.mean(params) -> ndarray
```

Uncensored survival-time mean `exp(mu + sigma**2 / 2)`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 2942-2948](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2942-L2948)
