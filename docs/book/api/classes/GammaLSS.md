# `GammaLSS`

Defined in `mboostrs.gamlss`; exported as `mboostrs.GammaLSS`.


*Class*

```python
GammaLSS(stabilization: str = 'L2')
```

Gamma location-shape family: `mu` (log link, mean), `sigma` (log link,
shape). Matches R `gamboostLSS::GammaLSS()`. Requires `y > 0`.

Source: [`python/mboostrs/gamlss.py` lines 1251-1305](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1251-L1305)

## Members

| Member | Kind | Summary |
|---|---|---|
| `response` | Method |  |
| `mean` | Method | Conditional response mean. |
| `pdf` | Method | Gamma density with response-scale ``mu`` (mean) and ``sigma`` (shape). |
| `cdf` | Method | Gamma CDF with shape ``sigma`` and scale ``mu / sigma``. |
| `quantile` | Method | Gamma quantile, obtained by inverting :meth:`cdf`. |
| `simulate` | Method | Draw Gamma samples with response-scale ``mu`` and ``sigma``. |
| `deviance_increment` | Method |  |

(gammalss-response)=
## `GammaLSS.response`

*Method* of `GammaLSS`

```python
GammaLSS.response(k: int, eta: numpy.ndarray) -> ndarray
```

*No description in the docstring.*

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `IndexError`

Source: [`python/mboostrs/gamlss.py` lines 1260-1264](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1260-L1264)

(gammalss-mean)=
## `GammaLSS.mean`

*Method* of `GammaLSS`

```python
GammaLSS.mean(params) -> ndarray
```

Conditional response mean.

Source: [`python/mboostrs/gamlss.py` lines 1266-1268](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1266-L1268)

(gammalss-pdf)=
## `GammaLSS.pdf`

*Method* of `GammaLSS`

```python
GammaLSS.pdf(y, params) -> ndarray
```

Gamma density with response-scale `mu` (mean) and `sigma` (shape).

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1270-1279](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1270-L1279)

(gammalss-cdf)=
## `GammaLSS.cdf`

*Method* of `GammaLSS`

```python
GammaLSS.cdf(y, params) -> ndarray
```

Gamma CDF with shape `sigma` and scale `mu / sigma`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1281-1288](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1281-L1288)

(gammalss-quantile)=
## `GammaLSS.quantile`

*Method* of `GammaLSS`

```python
GammaLSS.quantile(p, params) -> ndarray
```

Gamma quantile, obtained by inverting `cdf`.

Source: [`python/mboostrs/gamlss.py` lines 1290-1292](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1290-L1292)

(gammalss-simulate)=
## `GammaLSS.simulate`

*Method* of `GammaLSS`

```python
GammaLSS.simulate(params, rng=None, size=None) -> ndarray
```

Draw Gamma samples with response-scale `mu` and `sigma`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1294-1301](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1294-L1301)

(gammalss-deviance_increment)=
## `GammaLSS.deviance_increment`

*Method* of `GammaLSS`

```python
GammaLSS.deviance_increment(y, params) -> ndarray
```

*No description in the docstring.*

Source: [`python/mboostrs/gamlss.py` lines 1303-1305](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1303-L1305)
