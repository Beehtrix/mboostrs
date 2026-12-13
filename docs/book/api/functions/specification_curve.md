# `specification_curve`

Defined in `mboostrs.specification_curve`; exported as `mboostrs.specification_curve`.


*Function*

```python
specification_curve(source, data, response, *, budget=None, seed=0, output='auto')
```

Score the specifications a search touched on one shared fold partition.

**Parameters**

- `source` (DiscoveryResult): The result of `mboostrs.discover` to read the candidates from.
  See the module notes for what it contributes.
- `data` (polars or pandas DataFrame, or a mapping of column to values): The training rows the source was built on.
- `response` (str): Name of the response column.
- `budget` (int, optional): Largest number of model fits the curve may perform. The count is
  taken from `mboostrs.estimate_cost` before any specification is
  scored, and a curve over the budget is refused with the count it would
  need. `None` means no limit.
- `seed` (int, default 0): Seed of the sign-flip draws when they are sampled.
- `output` ({"auto", "polars", "pandas", "records"}, default "auto"): The type of `SpecificationCurve.rows`. `"auto"` gives a polars
  frame when polars is installed, which it always is.

**Returns**

SpecificationCurve
    One record per specification, the joint test, the post hoc label and
    the cost. `to_dict()` gives plain types and `plot()` an Altair chart.

**Raises**

- `ValueError`: When the source has no decision log or the curve needs more fits than
`budget`.
- `TypeError`: When `source` is not a `discover` result.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `RuntimeError`

**Notes**

The fold partition is shared by every candidate, so the paired gaps are
paired fold by fold. `gap se` is the standard error that
`mboostrs.compare_specifications` reports as `change se`, so the
same caution applies: it understates the variation across data sets.
Candidates are not tuned: a candidate scores at the source's stopping
iteration. Response transforms (`log` or `log1p` of the response) are
not in the curve, because they change the target that every candidate is
scored on.

**Examples**

Scoring the candidates a `discover` run compared:

```python
>>> import numpy as np, polars as pl, mboostrs as mb
>>> rng = np.random.default_rng(0)
>>> x = rng.uniform(-2, 2, 200)
>>> data = pl.DataFrame({"x": x, "junk": rng.normal(size=200),
...                      "y": np.sin(x) + rng.normal(0, 0.3, 200)})
>>> result = mb.discover(data, "y")
>>> curve = mb.specification_curve(result, data, "y", budget=200)
>>> sum(row["role"] == "selected" for row in curve.records)
1
```

Source: [`python/mboostrs/specification_curve.py` lines 239-349](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/specification_curve.py#L239-L349)
