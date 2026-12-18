# `graph_search`

Defined in `mboostrs.graph_search`; exported as `mboostrs.graph_search`.


*Function*

```python
graph_search(
    data: Any,
    target: str,
    graph='kumo',
    exposure: str | None = None,
    temporal_order=(),
    required_edges=(),
    forbidden_edges=(),
    folds=5,
    seed: int = 0,
    mstop: int = 200,
    min_gain: float = 0.01,
    contrast: tuple[float, float] | None = None,
    orientation_budget: int = 4096,
    graph_options: dict | None = None
) -> dict
```

Fit and test graph-based specifications on common outer folds.

A supplied graph may be a Kumo CausalGraph or a mapping with directed
and undirected edge lists. With `graph="kumo"`, each training fold has
its own discovered graph. Temporal order and required or forbidden edges
constrain the candidate specifications. The report retains every formula,
paired predictive scores for each link and exposure contrasts across the
allowed adjustment sets. Predictive scores test associations. Directions
and adjustment sets depend on the graph and its causal assumptions.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/graph_search.py` lines 130-185](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/graph_search.py#L130-L185)
