# Changelog archive

Entries for releases before 0.2.0, moved out of `CHANGELOG.md` in 0.3.0. The
current changelog is `CHANGELOG.md` at the repository root.

## [0.1.3] - 2026-06-25

### Added

- 13 plotting functions (`plot_risk`, `plot_coef_path`, `plot_partial_effects`,
  `plot_cvrisk`, `plot_aic`, `plot_varimp`, `plot_residuals`, `plot_confint`,
  `plot_selected`, `plot_lss`, `plot_lss_risk`, `plot_multinomial`,
  `plot_lss_cvrisk`) — all return Altair charts (`alt.Chart` /
  `alt.LayerChart` / `alt.ConcatChart`) composable with `alt.hconcat` /
  `alt.vconcat`
- Model convenience methods: `.plot_varimp()`, `.plot_selected()`,
  `.plot_residuals()` on both GLMBoostModel and GAMBoostModel
- `mboostrs` Altair theme with bundled IBM Plex Sans / IBM Plex Mono fonts
  (SIL OFL 1.1, shipped in the wheel under `mboostrs/fonts/`): IBM Carbon
  palette, Plex Sans titles/labels, Plex Mono tick numerals. The fonts are
  registered with vl-convert at import, so static export
  (`chart.save("fig.png")` / `.svg`) renders identically on any machine;
  interactive renderers fall back through the CSS font stack. Charts embed
  with the SVG renderer (text re-paints when webfonts load; crisp at any
  zoom), and the docs book serves the Plex faces via `@font-face` (latin
  woff2 subsets inlined in `custom.css`). Theme registration uses the
  `alt.theme` API (no deprecation warning on Altair ≥ 5.5), with the legacy
  registry as fallback.
- Three-layer Jupyter Book documentation (34 pages: usage, methodology,
  implementation) with PDF and HTML export
- Expanded methodology chapters: functional gradient boosting, families,
  survival, base-learners, model selection, GAMLSS, stability selection
- Expanded `plotting_serialization.md` with full examples for all 13 functions

- Parallel fold loops for LSS cross-validation and stability selection
  (`cvrisk` over the per-parameter mstop grid, `stabsel` for glmboostLSS and
  gamboostLSS): folds run via Rayon with order-preserving collection, so
  results are identical to single-threaded runs. Combined with dropping
  unused per-step increment storage in the LSS drivers (no binding consumed
  it), measured 3.1–3.4× on 4 cores (n=2000, 4 bbs learners, mstop=200)

### Fixed

- Centralized GAMBoost Rust/formula learner index mapping in `LearnerLayout`,
  preventing drift between fit, predict, slicing, AIC/hatvalue, and external
  learner paths
- Applied the missing `nu` multiplier for Python-side Bkernel/Buser newdata
  prediction
- Replaced silent `LearnerStore` prediction metadata placeholders with explicit
  unsupported states and clear errors
- Updated LSS CV comments to describe the actual per-grid refit semantics
- Corrected LSS stability-selection parity coverage to compare against R's
  returned cutoff/q values instead of a stale hard-coded cutoff
- LSS drivers (`fit_lss`, `fit_lss_noncyclic`) record an explicit no-op step
  when every base-learner fit yields a non-finite SSE (degenerate gradient),
  instead of silently re-applying the previous iteration's update buffers
- `Laplace` offset reverted from the closed-form weighted median to R's exact
  `optimize()` Brent search over `range(y)`: the median deviated from R at
  Brent-tolerance scale on every fit (not only on even-n plateaus) and broke
  R-parity at 1e-10
- Unicode arrows (→ ↔) in doc source that broke LaTeX PDF rendering
- Replaced `\mathbb{1}` / `\mathbb{R}` with LaTeX-safe alternatives
- Removed `{func}`/`{meth}`/`{class}` Sphinx roles (unsupported in MyST 2.x)

## [0.1.0] - 2026-06-07

### Added

#### Core engine (Rust)

- Component-wise functional gradient boosting: `fit()`, `fit_with()` in
  `mboostrs-core`
- 13 loss families: Gaussian, GaussReg, Binomial, Poisson, Laplace, GammaReg,
  Quantile, Expectile, Huber, AdaExp, CoxPH, Weibull, Loglog, Multinomial
- Gaussian covariance/Gram-update fast path for single-fit inbag risk with
  all-linear learners
- Incremental risk update for Gaussian in general engine path
- Monomorphized cvrisk via `with_concrete_family!` dispatch
- Cached design matrices in `LearnerStore` for fast predict
- Learner-store reuse across CV folds via `reweight()`
- Streaming OOB risk in cvrisk (no per-fold increment storage)
- Parallel bootstrap refit loops via `n_jobs` (GIL-released fits)
- GEMV-ified engine inner column loop (3× speedup on large-n)
- SSE-by-identity selection, Binomial clamp, center_spectral eigenvalue fix
- Bounds-check elimination in engine hot loops
- Zero-alloc solve/SSE for gamboost performance
- O(n log n) bootstrap fold draws + eliminated per-fold y copy
- R's type-7 quantile in `families.rs` (deliberately matching R, not numpy)

#### Base learners

- `bols` (linear), `bbs` (P-spline), `bmono` (monotone P-spline), `btree`
  (regression tree), `brandom` (random effects), `bmrf` (Markov random fields),
  `bspatial` (spatial), `bns` (B-spline), `bkernel` (kernel)
- `by=` varying-coefficient support through full Python stack
- Kronecker-product learners for Multinomial (`bbs %O% bols`)

#### Python API

- `glmboost()` / `GLMBoostModel` — linear boosting
- `gamboost()` / `GAMBoostModel` — additive boosting with mixed base-learners
- `glmboostLSS()` / `gamboostLSS()` / `LSSModel` — GAMLSS boosting (cyclic and
  non-cyclic)
- 12 LSS families: GaussianLSS, GammaLSS, StudentTLSS, BetaLSS, NBinomialLSS,
  ZIPoLSS, ZINBLSS, DirichletLSS, LogNormalLSS, LogLogLSS, WeibullLSS
- `cvrisk()` with bootstrap, subsampling, and k-fold CV (per-model and LSS
  2-D grid)
- `stabsel()` for stability selection (GLM, GAM, and glmboostLSS)
- Inference: `coef()`, `confint()`, `varimp()`, `extract()`, `residuals()`
- Model utilities: `logLik()`, `summary()`, `update()`, `fitted_`,
  `coef_path()`, `aic()`
- `predict()` with `newdata`, `mstop`, and `type` arguments
- `boost_control(mstop=, nu=, risk=, trace=)` matching R's `boost_control`
- `cv()` and `mstop()` helpers for CV risk objects
- scikit-learn compatible estimators (`mboostrs.sklearn`)
- Pickle serialization for GLMBoostModel and GAMBoostModel

#### R binding (extendr)

- `gamboost()`, `cvrisk()`, `stabsel()` via extendr
- `glmboostLSS` + `gamboostLSS` R bindings
- Smooth (bbs) Multinomial in R binding
- `stabsel_glmboostLSS` R binding
- gamboost bbs designs built via the core basis (matching mboost)

#### Validation

- R parity tests (via rpy2, `--run-r-parity` flag) validating numerical
  agreement to ~1e-6 tolerance
- Parity tests for: Gaussian bols/bbs/bmono/btree/brandom/bmrf, Binomial,
  Poisson, CoxPH, survival families, all LSS families, Multinomial
- Property-based tests (NaN/Inf input validation)
- Smoke tests (R-independent)

#### CI / infrastructure

- Release pipeline + PyPI publish via maturin-action
- crates.io publish for `mboostrs-core`
- ruff lint gate
- `panic = "unwind"` for PyO3 (panics → Python exceptions)
- macOS cargo link config for dynamic_lookup

#### Documentation

- README with installation, quickstart, and scikit-learn guide
- Jupyter Book (34 pages) with PDF and HTML export
- R parity matrix appendix

### Fixed

- Multinomial softmax denominator (reference-class term) — risk/fitted now
  match R
- ScalarBols hat matrix intercept component
- brandom centering-means cumulative-offset indexing in predict_gamboost
- brandom center=True predict: column-mean centering instead of spectral
- GAMBoost `coef()`: warn on `off2int`, include offset in result
- `risk='none'` to match R semantics (inbag risk values)
- Binomial inverse link
- faer matmul β=0 silently writes nothing — zero buf + β=1 instead
- Gram path falls back to general path on degenerate (singular) learners
- Correctness bugs from engineering audit (2026-06-07)
