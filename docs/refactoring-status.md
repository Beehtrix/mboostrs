# Refactoring status

A working note for whoever prepares the next release. It records what the
December 2026 refactor changed, what is left of its plan, and what was found
along the way but not fixed. Delete it once the release is out.

## Release

The next release from `main` must be 0.3.0, because Phase 5 changes outputs
and removes public names. `CHANGELOG.md` has one `[Unreleased]` section that
covers every change below. The package version in `Cargo.toml` and
`pyproject.toml` is still 0.2.15, and `docs/book/check_docs.py` requires a
CHANGELOG section named after the current version, so the version bump and the
release section go in together.

The R package is frozen: it compiles against the new core but its R code is
unchanged and it is not released (Phase 9).

## What was done

Each phase was one pull request, merged into `main` with all CI checks green.

| Phase | PR | Change |
|---|---|---|
| 0 | #63 | Golden snapshots in `tests/golden/` (279 cases), more `autofit` tests, mypy baseline, CI numbers, the autofit vs autospec run in `benches/autofit_vs_autospec/` |
| 1 | #64 | Removed `fit_gamboost`, the 0.3.0 accessor shims, the duplicate `"Hinge"`; moved the root `package.json` to `docs/book/`; split the changelog |
| 2 | #65 | One `FamilySpec` and one `LearnerSpec` in `mboostrs-core`, used by both bindings |
| 3 | #66 | One `FitRequest` and one `AicRequest` in the engine; old Rust names kept as deprecated wrappers |
| 4 | #70 | `GLMBoostModel` is a subclass of `GAMBoostModel`; 0.2.15 pickles still load |
| 5 | #71 | Retired `autospec`, `mb.fit`, the search session, the policy ladder and the modeler loop; `autofit(surrogate=)` defaults to `"none"`; 27 book pages that called the retired functions are kept as records whose code cells no longer run |
| 6 | #72 | Top-level names cut from 289 to 206; result classes moved to `mboostrs.results`, causal tools to `mboostrs.causal`, agent helpers to `mboostrs.agent`; old names warn until 0.4.0 |
| 7 | #73 | Typed `_rust.pyi`; mypy errors 181 to 0; ruff `ARG` and `C901`; per-function clippy allowances |
| 8 | #74 | `autofit` scores the pairs and surface stages in one pass: 70.8 s to 61.5 s mean on the ten slowest `fresh_heldout` tables, same steps and predictions |

Three bug fixes went in separately: #67 (Gehan and Cindex with a `Surv`
response), #68 (pickling `autofit` models) and #69 (the agent skill routes
automatic fits to `autofit`).

## Left of the plan

1. **Phase 8, item 1.** For each speed variant of `PreparedLearner` in
   `crates/mboostrs-core/src/learners.rs` (`BinnedScalarBols`, `BlockBols`,
   `BinnedBlockBols`, `FactoredBlockBols`, `DiagBrandom`, `KroneckerBols`,
   `BspatialStreamed`), remove it in a branch, run
   `crates/mboostrs-core/benches/bench_core.rs` and `benches/bench_python.py`,
   and keep it only if a realistic workload slows by more than 10%. The same
   test applies to `_FitCache`.
2. **Phase 8, item 3.** Fold the `tools/check_*.py` CI gates into one
   `tools/check.py` with subcommands, keeping every check.
3. **More `autofit` speed.** After this PR, on the ten slowest `fresh_heldout`
   tables the largest costs are the Rust fits (about half), the residual tree
   stage, and the screening step in `_fast_screen.py`. The screening step
   computes permutation importance with one scikit-learn `predict` call per
   column, so it grows with the number of columns; one stacked `predict` call
   would do the same work. The tree stage takes about three times as long as
   in 0.2.13; 0.2.14 raised `max_mstop` to 4000 and `tree_maxdepth` to 6.
4. **Phase 7, protocols.** The protocols in `_protocols.py` are not yet on the
   helper signatures in `summary.py` and `diagnostics.py`; those helpers read
   private model state, which gave about 50 type errors when tried.
5. **Phase 9.** Rebuild the R constructors on `FamilySpec` and `LearnerSpec`,
   merge `mboostrs_glmboost` into `mboostrs_gamboost`, then release the R
   package.

## Found, not fixed

Each of these needs its own pull request with a failing test first.

- Public parameters that are accepted and ignored: `plot_lss_risk(parameter=)`,
  `plot_lss_cvrisk(model=)`, `n_points` in the LSS plots, `stabsel(verbose=)`,
  `is_binary` in `staged`, `unseen_levels` in the direct GAM `__call__`, and
  `unseen` in `selection._BradDesign.transform`.
- The REML posterior covariance is badly conditioned: the interval width of the
  `autofit_bodyfat` REML case moves by about 1% between CI runners while the
  mean matches. The golden test checks only the mean for that case.
- Deprecations due in 0.1.x are still in `cv.rs`, `lss.rs` and `path.rs`.
- Unused code in `declarations.py`.
- `suggest_specifications` is still at the top level; it may belong in
  `mboostrs.agent` or nowhere.
- onceover 0.1.14 now covers all 13 scalar data-hygiene checks (skewness in
  column cards, directed `step_discontinuity`, `hinge_shape`, `unordered_levels`);
  `docs/benchmarks/onceover_coverage.md` records the 0.1.14 verification.

## Benchmark timing

`docs/book/benchmarks/bench_frontier_fresh_heldout.json` reports a mean of
276 s per table for `autofit`. That run was made with six fits at a time on
one machine. On a GitHub runner, one fit at a time, the same code averages
64 s on the ten slowest of those tables, where the committed file gives 688 s.
Running six at a time on a 4-core runner accounts for a factor of about 2.6;
the rest of the difference could not be reproduced. Rerun the benchmark one
fit at a time before quoting `autofit` times in the book.

## Branches

The `refactor/phase0-*` to `refactor/phase8-*` branches and
`bench/autofit-vs-autospec` are merged or recorded on `main` and can be
deleted.

## Checks

```
cargo test --workspace --exclude mboostrs-r
cargo clippy --workspace --exclude mboostrs-r --all-targets -- -D warnings
pytest -n 8 -m "not r_parity" tests
python tools/check_mypy_baseline.py
python docs/book/check_docs.py
```
