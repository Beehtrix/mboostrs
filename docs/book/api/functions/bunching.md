# `bunching`

Defined in `mboostrs._bunching`; exported as `mboostrs.causal.bunching`.


*Function*

```python
bunching(
    data,
    column,
    threshold,
    kind='notch',
    bin_width=None,
    window=None,
    degree=7,
    excluded=None,
    level=0.95,
    n_boot=200,
    seed=0
)
```

Excess mass below a notch, or at a kink, against a polynomial counterfactual.

**Parameters**

- `data` (frame with one row per unit.)
- `column` (name of the numeric quantity units choose (income, hours, price).)
- `threshold` (where crossing becomes costly. Bins are aligned so that it): is a bin edge.
- `kind` (``"notch"`` (a jump in cost: excess mass below the threshold and): missing mass above it) or `"kink"` (a change in slope: excess mass
  around the threshold and no hole).
- `bin_width` (width of the bins; by default the window divided into 120.)
- `window` (``(low, high)``, the range of ``column`` binned and fitted; by): default its 1st to 99th percentiles.
- `degree` (degree of the counterfactual polynomial.)
- `excluded` (``(low, high)``, the region left out of the counterfactual fit.): By default its lower end is found from the data and, for a notch, its
  upper end is where the missing mass reaches the excess mass.
- `level` (coverage of the bootstrap intervals.)
- `n_boot` (bootstrap replicates over rows.)
- `seed` (seed of the bootstrap.)

**Returns**

BunchingResult

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/_bunching.py` lines 219-326](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_bunching.py#L219-L326)
