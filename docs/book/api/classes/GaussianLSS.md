# `GaussianLSS`

Defined in `mboostrs.gamlss`; exported as `mboostrs.GaussianLSS`.


*Class*

```python
GaussianLSS(stabilization: str = 'L2')
```

Normal location-scale family: `mu` (identity link), `sigma` (log link).

Matches R `gamboostLSS::GaussianLSS()`.

Source: [`python/mboostrs/gamlss.py` lines 1126-1183](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1126-L1183)

## Members

| Member | Kind | Summary |
|---|---|---|
| `response` | Method |  |
| `mean` | Method | Conditional response mean. |
| `pdf` | Method | Normal density at ``y`` for response-scale ``mu`` and ``sigma``. |
| `cdf` | Method | Normal CDF at ``y`` for response-scale ``mu`` and ``sigma``. |
| `quantile` | Method | Normal quantile for probabilities ``p``. |
| `simulate` | Method | Draw Normal samples for response-scale ``mu`` and ``sigma``. |
| `deviance_increment` | Method | Per-observation deviance contribution, ``-2 * log(pdf(y))``. |

(gaussianlss-response)=
## `GaussianLSS.response`

*Method* of `GaussianLSS`

```python
GaussianLSS.response(k: int, eta: numpy.ndarray) -> ndarray
```

*No description in the docstring.*

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `IndexError`

Source: [`python/mboostrs/gamlss.py` lines 1136-1142](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1136-L1142)

(gaussianlss-mean)=
## `GaussianLSS.mean`

*Method* of `GaussianLSS`

```python
GaussianLSS.mean(params) -> ndarray
```

Conditional response mean.

Source: [`python/mboostrs/gamlss.py` lines 1144-1146](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1144-L1146)

(gaussianlss-pdf)=
## `GaussianLSS.pdf`

*Method* of `GaussianLSS`

```python
GaussianLSS.pdf(y, params) -> ndarray
```

Normal density at `y` for response-scale `mu` and `sigma`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1148-1156](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1148-L1156)

(gaussianlss-cdf)=
## `GaussianLSS.cdf`

*Method* of `GaussianLSS`

```python
GaussianLSS.cdf(y, params) -> ndarray
```

Normal CDF at `y` for response-scale `mu` and `sigma`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1158-1165](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1158-L1165)

(gaussianlss-quantile)=
## `GaussianLSS.quantile`

*Method* of `GaussianLSS`

```python
GaussianLSS.quantile(p, params) -> ndarray
```

Normal quantile for probabilities `p`.

Source: [`python/mboostrs/gamlss.py` lines 1167-1169](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1167-L1169)

(gaussianlss-simulate)=
## `GaussianLSS.simulate`

*Method* of `GaussianLSS`

```python
GaussianLSS.simulate(params, rng=None, size=None) -> ndarray
```

Draw Normal samples for response-scale `mu` and `sigma`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1171-1178](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1171-L1178)

(gaussianlss-deviance_increment)=
## `GaussianLSS.deviance_increment`

*Method* of `GaussianLSS`

```python
GaussianLSS.deviance_increment(y, params) -> ndarray
```

Per-observation deviance contribution, `-2 * log(pdf(y))`.

Source: [`python/mboostrs/gamlss.py` lines 1180-1183](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1180-L1183)
