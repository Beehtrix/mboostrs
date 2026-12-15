# `FamilySelectionEvidence`

Defined in `mboostrs.staged`; exported as `mboostrs.results.FamilySelectionEvidence`.


*Class*

```python
FamilySelectionEvidence(
    chosen: str,
    candidates: tuple[str, ...],
    n_scored: int,
    dispersion: float = nan,
    spread_tracks_mean: float = nan,
    metric_name: str = '',
    chosen_score: float = nan,
    baseline_score: float = nan,
    sentence: str = ''
) -> None
```

Audit record of automatic family selection inside `autofit`.

Source: [`python/mboostrs/staged.py` lines 885-897](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L885-L897)
