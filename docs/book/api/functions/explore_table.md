# `explore_table`

Defined in `mboostrs.table_exploration`; exported as `mboostrs.explore_table`.


*Function*

```python
explore_table(
    data: Any,
    seed: int = 0,
    surrogate: Any = 'none',
    min_correlation: float = 0.3
) -> dict
```

Audit keys, ordering, redundancy and replicated associations before choosing a target.

Two independent halves must show the same sign and a material
correlation. Group demeaning and adjustment for a third field can reveal
alternative explanations. The predictability audit predicts each field
from the remaining fields in held-out folds. A high score is a lead to
investigate for leakage, shared measurement or a derived field.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/table_exploration.py` lines 93-136](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/table_exploration.py#L93-L136)
