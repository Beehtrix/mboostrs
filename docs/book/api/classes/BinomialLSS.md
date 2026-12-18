# `BinomialLSS`

Defined in `mboostrs.gamlss`; exported as `mboostrs.BinomialLSS`.


*Class*

```python
BinomialLSS(stabilization: str = 'L2')
```

Binomial location family: `mu` (logit link, probability).
Matches R `gamboostLSS::BinomialLSS()` (wrapping gamlss.dist `BI`).
Requires `y` in `[0, 1]` (proportions).

Source: [`python/mboostrs/gamlss.py` lines 1853-1929](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1853-L1929)

## Members

| Member | Kind | Summary |
|---|---|---|
| `response` | Method |  |
| `mean` | Method | Single-trial response mean, the success probability ``mu``. |
| `pmf` | Method | Binomial mass for ``size`` trials and response-scale probability ``mu``. |
| `cdf` | Method | Binomial CDF with ``size`` trials (R's ``pbinom``). |
| `quantile` | Method | Binomial quantile: smallest ``k`` with ``CDF(k) >= p``. |
| `simulate` | Method | Draw binomial samples with ``n_trials`` and response-scale ``mu``. |
| `deviance_increment` | Method |  |
| `pdf` | Method | Bernoulli mass for a response in ``{0, 1}``. |

(binomiallss-response)=
## `BinomialLSS.response`

*Method* of `BinomialLSS`

```python
BinomialLSS.response(k: int, eta: numpy.ndarray) -> ndarray
```

*No description in the docstring.*

Source: [`python/mboostrs/gamlss.py` lines 1864-1866](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1864-L1866)

(binomiallss-mean)=
## `BinomialLSS.mean`

*Method* of `BinomialLSS`

```python
BinomialLSS.mean(params) -> ndarray
```

Single-trial response mean, the success probability `mu`.

Source: [`python/mboostrs/gamlss.py` lines 1868-1870](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1868-L1870)

(binomiallss-pmf)=
## `BinomialLSS.pmf`

*Method* of `BinomialLSS`

```python
BinomialLSS.pmf(y, params, size=1) -> ndarray
```

Binomial mass for `size` trials and response-scale probability `mu`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1872-1888](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1872-L1888)

(binomiallss-cdf)=
## `BinomialLSS.cdf`

*Method* of `BinomialLSS`

```python
BinomialLSS.cdf(y, params, size=1) -> ndarray
```

Binomial CDF with `size` trials (R's `pbinom`).

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1890-1896](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1890-L1896)

(binomiallss-quantile)=
## `BinomialLSS.quantile`

*Method* of `BinomialLSS`

```python
BinomialLSS.quantile(p, params, size=1) -> ndarray
```

Binomial quantile: smallest `k` with `CDF(k) >= p`.

Source: [`python/mboostrs/gamlss.py` lines 1898-1900](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1898-L1900)

(binomiallss-simulate)=
## `BinomialLSS.simulate`

*Method* of `BinomialLSS`

```python
BinomialLSS.simulate(params, rng=None, size=None, n_trials=1) -> ndarray
```

Draw binomial samples with `n_trials` and response-scale `mu`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1902-1909](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1902-L1909)

(binomiallss-deviance_increment)=
## `BinomialLSS.deviance_increment`

*Method* of `BinomialLSS`

```python
BinomialLSS.deviance_increment(y, params, size=1) -> ndarray
```

*No description in the docstring.*

Source: [`python/mboostrs/gamlss.py` lines 1911-1913](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1911-L1913)

(binomiallss-pdf)=
## `BinomialLSS.pdf`

*Method* of `BinomialLSS`

```python
BinomialLSS.pdf(y, params) -> ndarray
```

Bernoulli mass for a response in `{0, 1}`.

`mu` is the success probability, so this is `mu` at 1 and
`1 - mu` at 0. The family models a single trial; a count of
successes out of several needs a `Binomial` standard family instead.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1915-1929](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1915-L1929)
