# `StudentTLSS`

Defined in `mboostrs.gamlss`; exported as `mboostrs.StudentTLSS`.


*Class*

```python
StudentTLSS(stabilization: str = 'L2')
```

Student's t family: `mu` (identity link), `sigma` (log link, scale),
`df` (log link, degrees of freedom). Matches R `gamboostLSS::StudentTLSS()`.

Source: [`python/mboostrs/gamlss.py` lines 1313-1375](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1313-L1375)

## Members

| Member | Kind | Summary |
|---|---|---|
| `response` | Method |  |
| `mean` | Method | Conditional response mean, defined only for df > 1. |
| `pdf` | Method | Student-t density: location ``mu``, scale ``sigma``, df ``df``. |
| `cdf` | Method | Student-t CDF for location ``mu``, scale ``sigma``, and ``df``. |
| `quantile` | Method | Student-t quantile, obtained by inverting the standardized CDF. |
| `simulate` | Method | Draw Student-t samples: mu + sigma * standard_t(df). |
| `deviance_increment` | Method |  |

(studenttlss-response)=
## `StudentTLSS.response`

*Method* of `StudentTLSS`

```python
StudentTLSS.response(k: int, eta: numpy.ndarray) -> ndarray
```

*No description in the docstring.*

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `IndexError`

Source: [`python/mboostrs/gamlss.py` lines 1322-1328](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1322-L1328)

(studenttlss-mean)=
## `StudentTLSS.mean`

*Method* of `StudentTLSS`

```python
StudentTLSS.mean(params) -> ndarray
```

Conditional response mean, defined only for df > 1.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1330-1335](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1330-L1335)

(studenttlss-pdf)=
## `StudentTLSS.pdf`

*Method* of `StudentTLSS`

```python
StudentTLSS.pdf(y, params) -> ndarray
```

Student-t density: location `mu`, scale `sigma`, df `df`.

Source: [`python/mboostrs/gamlss.py` lines 1337-1347](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1337-L1347)

(studenttlss-cdf)=
## `StudentTLSS.cdf`

*Method* of `StudentTLSS`

```python
StudentTLSS.cdf(y, params) -> ndarray
```

Student-t CDF for location `mu`, scale `sigma`, and `df`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1349-1357](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1349-L1357)

(studenttlss-quantile)=
## `StudentTLSS.quantile`

*Method* of `StudentTLSS`

```python
StudentTLSS.quantile(p, params) -> ndarray
```

Student-t quantile, obtained by inverting the standardized CDF.

Source: [`python/mboostrs/gamlss.py` lines 1359-1361](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1359-L1361)

(studenttlss-simulate)=
## `StudentTLSS.simulate`

*Method* of `StudentTLSS`

```python
StudentTLSS.simulate(params, rng=None, size=None) -> ndarray
```

Draw Student-t samples: mu + sigma * standard_t(df).

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1363-1371](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1363-L1371)

(studenttlss-deviance_increment)=
## `StudentTLSS.deviance_increment`

*Method* of `StudentTLSS`

```python
StudentTLSS.deviance_increment(y, params) -> ndarray
```

*No description in the docstring.*

Source: [`python/mboostrs/gamlss.py` lines 1373-1375](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1373-L1375)
