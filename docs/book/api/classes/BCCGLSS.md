# `BCCGLSS`

Defined in `mboostrs.gamlss`; exported as `mboostrs.BCCGLSS`.


*Class*

```python
BCCGLSS(stabilization: str = 'L2')
```

Box-Cox-Cole-Green family: `mu` (log link, median), `sigma`
(log link, scale), `nu` (identity link, Box-Cox power).
Matches R `gamboostLSS::BCCGLSS()` (wrapping gamlss.dist `BCCG`).
Requires `y > 0`.

Source: [`python/mboostrs/gamlss.py` lines 2435-2513](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2435-L2513)

## Members

| Member | Kind | Summary |
|---|---|---|
| `response` | Method | Return response-scale parameters: log-linked mu and sigma, identity nu. |
| `cdf` | Method | Box-Cox-Cole-Green CDF. Matches ``gamlss.dist::pBCCG``. |
| `quantile` | Method | Box-Cox-Cole-Green quantile. Matches ``gamlss.dist::qBCCG``. |
| `pdf` | Method | Box-Cox-Cole-Green density. Matches ``gamlss.dist::dBCCG``. |

(bccglss-response)=
## `BCCGLSS.response`

*Method* of `BCCGLSS`

```python
BCCGLSS.response(k: int, eta: numpy.ndarray) -> ndarray
```

Return response-scale parameters: log-linked mu and sigma, identity nu.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `IndexError`

Source: [`python/mboostrs/gamlss.py` lines 2446-2453](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2446-L2453)

(bccglss-cdf)=
## `BCCGLSS.cdf`

*Method* of `BCCGLSS`

```python
BCCGLSS.cdf(y, params) -> ndarray
```

Box-Cox-Cole-Green CDF. Matches `gamlss.dist::pBCCG`.

The Box-Cox transform maps `y > 0` to a normal variate truncated
below, so the normal CDF is renormalized by `Phi(1 / (sigma |nu|))`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 2455-2476](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2455-L2476)

(bccglss-quantile)=
## `BCCGLSS.quantile`

*Method* of `BCCGLSS`

```python
BCCGLSS.quantile(p, params) -> ndarray
```

Box-Cox-Cole-Green quantile. Matches `gamlss.dist::qBCCG`.

Source: [`python/mboostrs/gamlss.py` lines 2478-2480](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2478-L2480)

(bccglss-pdf)=
## `BCCGLSS.pdf`

*Method* of `BCCGLSS`

```python
BCCGLSS.pdf(y, params) -> ndarray
```

Box-Cox-Cole-Green density. Matches `gamlss.dist::dBCCG`.

Includes the truncation normalizer `Phi(1 / (sigma |nu|))` that makes
it integrate to one over `y > 0`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 2482-2513](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2482-L2513)
