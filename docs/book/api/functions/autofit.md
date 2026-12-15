# `autofit`

Defined in `mboostrs.staged`; exported as `mboostrs.autofit`.


*Function*

```python
autofit(
    data: Any,
    target: str,
    family: str | typing.Any = 'auto',
    surrogate: str | typing.Any = 'none',
    folds: int | mboostrs.folds.FoldScheme = 5,
    groups: str | collections.abc.Sequence[str] | None = None,
    time: str | None = None,
    seed: int = 0,
    radial_kernel: str = 'matern32',
    include_radial: bool = True,
    include_tree: bool = True,
    tree_maxdepth: int = 6,
    max_pairs: int = 6,
    max_mstop: int = 4000,
    nu: float = 0.1,
    gate: str | float | None = 'cv',
    retain_fold_models: bool = False,
    copula: bool = False,
    weights: Any = None
) -> StagedBoostModel
```

Automatically discover structure, select family, and fit a CV-gated `StagedBoostModel`.

Integrates grouped cross-validation (`groups=` with `brandom` random
intercepts), rolling-origin temporal validation (`time=`), statistical
family selection (`family="auto"` choosing among `Binomial`, `Gaussian`,
`Poisson`, `NBinomial`, and `GammaReg` on held-out OOF log-likelihood),
optional retained fold models (`retain_fold_models=True` for jackknife
epistemic uncertainty on full staged fits including residual trees), and
optional rank-Gaussian target warping (`copula=True` for asymmetric,
support-respecting predictive uncertainty on skewed continuous targets).

Supports both surrogate-guided specification discovery (e.g. `onceover_kumo`)
and a pure-`mboostrs` CPU fallback:

- `surrogate="none"` *(default)*: pure-`mboostrs` 4-stage pipeline
  (auto-typed 1D main effects, empirical Stage-1 ARD weights,
  OOF-residual screened pairs, ARD Matérn-3/2 `brad`, and CV-gated
  residual `btree`). The same call gives the same model whatever else
  is installed, and touches no network.
- `surrogate="auto"`: uses `onceover_kumo` when installed and
  eligible ($p \le 500$), otherwise falls back to `surrogate="none"`.
  `onceover_kumo` downloads its model weights on first use.
- `surrogate="kumo"`: requires `onceover_kumo` and runs
  `discover_dgp_spec` to construct `main -> pairs -> surface -> tree`.
- `surrogate=<KumoModel or DgpSpec>`: reuses an already-loaded Kumo model
  or pre-computed DGP specification directly.

`weights=` takes one non-negative weight per row of `data`. Every fit
uses them: the family probes, every stage, and each fold's fit, as
`staged(weights=...)` does. Held-out scores (the family comparison and
the stage gates) are weighted means, and the residual screens that propose
pairs and the radial surface's ARD weights use weighted correlations. Two
steps cannot take weights and read only the rows with a positive weight:
the interaction radar and, on the Kumo route, `discover_dgp_spec`. A row
with weight zero takes no part in the fit. `refit` on new rows needs
weights for those rows (or `weights=None`). `copula=True` is refused
with weights, because its warp ranks the rows without them.

Each stage picks its number of steps by predicting its held-out folds at a
grid of steps, all in one pass. Setting the environment variable
`MBOOSTRS_SLOW_STAGE_SCORING=1` predicts them one step at a time instead,
which is slower and gives the same result up to rounding; it is there to
check that.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `KeyError`
- `ValueError`
- `ImportError`

Source: [`python/mboostrs/staged.py` lines 3340-3629](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L3340-L3629)
