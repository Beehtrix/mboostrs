# `JSULSS`

Defined in `mboostrs.gamlss`; exported as `mboostrs.JSULSS`.


*Class*

```python
JSULSS(stabilization: str = 'L2')
```

Johnson's SU family: `mu` (identity link, location), `sigma`
(log link, scale), `nu` (identity link, skewness), `tau` (log link,
kurtosis). Matches R `gamboostLSS::JSULSS()` (wrapping gamlss.dist
`JSU`).

Source: [`python/mboostrs/gamlss.py` lines 2511-2580](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2511-L2580)

## Members

| Member | Kind | Summary |
|---|---|---|
| `response` | Method |  |
| `mean` | Method | Conditional mean ``mu`` under the centered JSU parameterization. |
| `cdf` | Method | Johnson SU CDF in the centered parameterization. Matches |
| `quantile` | Method | Johnson SU quantile. Matches ``gamlss.dist::qJSU``. |
| `pdf` | Method | Johnson SU density in the centered parameterization. Matches |

(jsulss-response)=
## `JSULSS.response`

*Method* of `JSULSS`

```python
JSULSS.response(k: int, eta: numpy.ndarray) -> ndarray
```

*No description in the docstring.*

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `IndexError`

Source: [`python/mboostrs/gamlss.py` lines 2522-2528](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2522-L2528)

(jsulss-mean)=
## `JSULSS.mean`

*Method* of `JSULSS`

```python
JSULSS.mean(params) -> ndarray
```

Conditional mean `mu` under the centered JSU parameterization.

Source: [`python/mboostrs/gamlss.py` lines 2530-2532](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2530-L2532)

(jsulss-cdf)=
## `JSULSS.cdf`

*Method* of `JSULSS`

```python
JSULSS.cdf(y, params) -> ndarray
```

Johnson SU CDF in the centered parameterization. Matches
`gamlss.dist::pJSU`.

Source: [`python/mboostrs/gamlss.py` lines 2552-2561](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2552-L2561)

(jsulss-quantile)=
## `JSULSS.quantile`

*Method* of `JSULSS`

```python
JSULSS.quantile(p, params) -> ndarray
```

Johnson SU quantile. Matches `gamlss.dist::qJSU`.

Source: [`python/mboostrs/gamlss.py` lines 2563-2565](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2563-L2565)

(jsulss-pdf)=
## `JSULSS.pdf`

*Method* of `JSULSS`

```python
JSULSS.pdf(y, params) -> ndarray
```

Johnson SU density in the centered parameterization. Matches
`gamlss.dist::dJSU`.

Source: [`python/mboostrs/gamlss.py` lines 2567-2580](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2567-L2580)
