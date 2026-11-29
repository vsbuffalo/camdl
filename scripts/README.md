# Scripts index

This directory holds the scripts the Makefile, CI and the Claude Code hooks
call, the generators for committed reference fixtures, the figure builders for
the docs, and a set of measurement and diagnosis scripts that were written for
one investigation and are referenced from its note. Each entry says what the
script does and what runs it. The purpose line is taken from the script's own
header, and the caller from a search of the Makefile, `tests/recovery/Makefile`,
the CI workflows in `.github/workflows/`, `.claude/settings.json` and `docs/`.

## Gate and test tooling

| script                     | what it does                                                                                                                                                                                            | run by                                                                                                             |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `test-slot.sh`             | Runs a command while holding one of N machine-wide slots (a counting semaphore made of slot files), so concurrent sessions queue instead of running the full suite at once.                             | the Makefile, around `test`, `test-rust`, `test-inference` and `test-integration`; CI                              |
| `gate-stamp.sh`            | Records which source trees have passed `make test`, so the pre-push hook need not rerun the same gate on the same content. Subcommands: `tree`, `write TREE`, `check SHA...`.                           | the Makefile (`test`); `tests/gate_stamp_test.sh`                                                                  |
| `timed_shell.py`           | A shell for make that records when each recipe line starts and ends, writing the log named by `CAMDL_GATE_TIMING_LOG`.                                                                                  | `make gate-timing`, which passes it as make's `SHELL`                                                              |
| `gate_timing_report.py`    | Summarises that log: total wall time, time waiting for a test slot, and the longest recipe lines.                                                                                                       | `make gate-timing`                                                                                                 |
| `no_stray_stores.sh`       | Runs a test command and fails if it leaves a run store (`camdl-store/`) or an old `results/` root in the repository root or the cli crate directory.                                                    | the Makefile (`test-rust`)                                                                                         |
| `check_cli_docs.sh`        | Extracts each `camdl ...` command from the fenced bash blocks of the given docs and asks the CLI parser (`camdl __check-args`) whether the subcommand and flags exist. `--selftest` checks the checker. | `make test-cli-docs`; the `cli-docs` workflow                                                                      |
| `check_commit_trailers.sh` | Rejects AI or assistant attribution trailers in a commit message file.                                                                                                                                  | the `commit-msg` hook in `.githooks/`; the `changes` job in `ci.yml`                                               |
| `check_proposal_status.sh` | Fails if a proposal under `docs/dev/proposals/` lacks a status line using one of Draft, Proposed, Accepted, Implemented, Superseded, Deferred, Abandoned.                                               | the `changes` job in `ci.yml`                                                                                      |
| `check_score_moves.sh`     | Records what the scoring commands print so that two builds (before and after a code move) can be compared directory against directory for byte identity.                                                | by hand; see `docs/dev/proposals/2026-11-14-scoring-report-library.md` (fixtures in `tests/fixtures/score_moves/`) |
| `gc_camdlc.sh`             | Deletes stale hash-named `camdlc-<hash>` compilers from the install directory, keeping the one matching the installed `camdl`.                                                                          | the Makefile (`install`, `install-camdlc`, `clean-camdlc`; `DRY=1` for a dry run)                                  |
| `review_golden_diff.py`    | Read-only. For each `*.ir.json` that differs between two commits, classifies the change (for example, an `ir_version` bump plus an added `declared` member).                                            | by hand; no caller found in the Makefile, CI or docs                                                               |

## Release tooling

| script       | what it does                                                                                                       | run by                                                                           |
| ------------ | ------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------- |
| `release.sh` | Guided release cut with subcommands `suggest`, `prep VERSION` and `publish VERSION`. Policy is in `VERSIONING.md`. | `make release-suggest`, `release-prep`, `release-publish`; the `releasing` skill |

Publishing is the maintainer's step, not an agent's.

## Claude Code hooks

`scripts/hooks/` holds the PreToolUse hooks registered in
`.claude/settings.json`. Policy is in `docs/dev/agentic-burn-down.md`.

| script                          | what it does                                                                                                                                                                         | run by                                        |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------- |
| `hooks/bash-guard.sh`           | Blocks Bash calls that use `--no-verify` or its config-level twin (setting the hooks path), `git add -A`/`.`, `git commit -a`, or any force-push. Matches on the raw command string. | Claude Code, matcher `Bash`                   |
| `hooks/high-risk-edit-guard.sh` | When `CAMDL_BATCH=1` is set, blocks edits to the high-risk files listed in `CLAUDE.md`.                                                                                              | Claude Code, matcher `Edit\|Write\|MultiEdit` |
| `hooks/test-hooks.sh`           | Table test that feeds each hook the JSON Claude Code would send and checks the exit code (2 blocks, 0 allows).                                                                       | by hand, from the repository root             |

## Fixture generators

Each `gen_*` script writes a committed reference answer that a test checks camdl
against. CI loads the committed file and stays offline; the generator is run by
hand (or by the make target noted) when the reference needs regenerating. The
tests live in `rust/crates/sim/tests/` unless noted, and the fixtures in
`rust/crates/sim/tests/fixtures/`.

| script                                  | reference it writes                                                                                                                                                                                                      | run by                                      |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------- |
| `gen_bspline_scipy_fixtures.py`         | Three TSVs of B-spline reference values from scipy and numpy (including `bspline_basis_scipy.tsv` and `bspline_smooth_values_numpy.tsv`); checked by `bspline_reference_fixtures.rs`.                                    | `make fixtures-bspline`                     |
| `gen_bspline_splines_fixture.R`         | `bspline_basis_splines.tsv`, clamped basis values from R `splines::splineDesign`.                                                                                                                                        | `make fixtures-bspline`                     |
| `gen_periodic_bspline_scipy_fixture.py` | `periodic_bspline_scipy.tsv`, periodic B-spline forcing from scipy; checked by `periodic_bspline_oracle.rs`.                                                                                                             | `make fixtures-bspline`                     |
| `gen_periodic_bspline_pomp_fixture.R`   | `periodic_bspline_pomp.tsv`, the same forcing from `pomp::periodic_bspline_basis`.                                                                                                                                       | `make fixtures-bspline`                     |
| `gen_fourier_numpy_fixture.py`          | `fourier_numpy.tsv`, Fourier-series forcing from numpy; checked by `fourier_oracle.rs`.                                                                                                                                  | by hand                                     |
| `gen_convergence_posterior_fixture.R`   | `convergence_chains.tsv` and `convergence_posterior_ref.tsv`, convergence statistics from the R `posterior` package; checked by `convergence_oracle.rs`.                                                                 | by hand                                     |
| `gen_mcmc_ess_posterior_fixture.R`      | `mcmc_ess_chains.tsv` and `mcmc_ess_posterior_ref.tsv`, per-chain effective sample size from `posterior::ess_basic`; checked by `mcmc_ess_oracle.rs`.                                                                    | by hand                                     |
| `gen_newey_west_fixture.R`              | `newey_west_ref.tsv` in `rust/crates/score/tests/fixtures/`, long-run variance from `sandwich::lrvar`; checked by `evidence_oracle.rs` in the score crate.                                                               | by hand                                     |
| `gen_prequential_scores_fixture.R`      | `prequential_scores_ref.tsv`, reference values for CRPS (continuous ranked probability score), the mixture log score and the randomized PIT (probability integral transform); checked by `prequential_scores_oracle.rs`. | by hand                                     |
| `gen_zinb_gradient_fixture.R`           | `zinb_gradient_ref.tsv`, zero-inflated negative-binomial likelihood and gradient; checked by `zinb_oracle.rs`.                                                                                                           | by hand                                     |
| `gen_spatial_lineage_vgsim_fixture.py`  | `spatial_lineage_vgsim.tsv`, a lineage-attribution reference from the VGsim simulator; checked by `lineage_oracle_tier5.rs`.                                                                                             | by hand                                     |
| `gen_k12_truth.py`                      | `tests/fixtures/bspline_inference/beta_true.tsv`, the true transmission curve for the explicit-spline benchmark.                                                                                                         | `make -f tests/recovery/Makefile k12-truth` |

## Recovery and spline diagnosis

These scripts belong to the estimable-B-spline work
(`docs/dev/proposals/2026-10-27-estimable-bsplines.md`, section 8) and are
driven by targets in `tests/recovery/Makefile`. Their outputs go under that
directory's `results/`, except where noted.

| script                         | what it does                                                                                                                        | run by                                                              |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| `diagnose_smooth_sampling.py`  | Fits the explicit and smooth recovery models through `camdl fit run` on four data seeds and records PGAS+NUTS sampling diagnostics. | `smooth-diagnosis`                                                  |
| `report_smooth_divergences.py` | Reads each chain's `trace.tsv` from those runs and writes `divergence_report.tsv`.                                                  | `smooth-divergence-report`                                          |
| `diagnose_stuck_chains.py`     | Asks whether chains that disagree are stuck by initialisation or by PGAS; writes `stuck_chains.tsv`.                                | `smooth-stuck-chains`                                               |
| `diagnose_multistart.py`       | Opt-in PGAS starts from distinct pre-fit solutions; changes no default.                                                             | `smooth-multistart`                                                 |
| `diagnose_warmup_length.py`    | Tests whether longer adaptation removes the smooth fits' divergences.                                                               | `smooth-warmup-length`                                              |
| `r3c_explicit_criteria.py`     | Evaluates the recovery pass criteria for the explicit form on the fit-run draws.                                                    | `r3c-explicit`                                                      |
| `k12_benchmark.py`             | The explicit twelve-coefficient B-spline benchmark against the truth from `gen_k12_truth.py`.                                       | `k12-benchmark`                                                     |
| `calibrate_smooth_prior.py`    | Prior-predictive calibration of the `smooth` scale prior; writes `tests/recovery/cases/spline_seir/smooth_prior_calibration.tsv`.   | `calibrate-smooth-prior`                                            |
| `recovery_pairs.py`            | Pair (corner) plot of parameter estimates, with the planted truth overlaid. Not wired into the build; run with `uv`.                | by hand; see `docs/dev/notes/2026-06-06-stage0-inference-oracle.md` |

All targets are in `tests/recovery/Makefile`.

## Benchmarks and scaling figures

The first five are called from the Makefile. The plotting scripts below them
were written for the force-of-infection scaling study and are run by hand with
`uv run --with matplotlib --with numpy`; the notes named give the context.

| script                         | what it does                                                                                                                    | run by                                                                      |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| `gen_scaling_models.py`        | Generates parametric toy SEIR spatial and age `.camdl` models for scaling benchmarks.                                           | the Makefile (`GEN`); imported by `bench_scaling.py` and `bench_compile.py` |
| `bench_scaling.py`             | Macro sweep over patches, ages, coupling and gradient mode; records compile time, IR size, simulate time and peak RSS to a TSV. | `make bench-scaling`                                                        |
| `plot_scaling.py`              | Draws scaling curves from the `bench_scaling.py` TSV.                                                                           | `make bench-scaling`                                                        |
| `bench_compile.py`             | Times `camdlc` alone over the same model ladder (wall time, peak RSS, IR size).                                                 | `make bench-compile`                                                        |
| `plot_compile.py`              | Draws compiler-scaling figures from the `bench_compile.py` TSV.                                                                 | `make bench-compile`                                                        |
| `plot_d_reduce.py`             | IR size before and after the n-ary `Reduce` node.                                                                               | by hand; see `docs/dev/notes/assets/scaling/README.md`                      |
| `plot_deser_before_after.py`   | Model load time before and after the hand-written deserializer.                                                                 | by hand; see `docs/dev/notes/assets/scaling/README.md`                      |
| `plot_scaling_before_after.py` | IR size, peak RSS and simulate time with inlined versus hoisted bindings.                                                       | by hand; see `docs/dev/notes/assets/scaling/README.md`                      |
| `plot_eval_ab.py`              | Per-evaluation cost and end-to-end particle-filter speedup, string-keyed versus indexed evaluation.                             | by hand; see `docs/dev/notes/2026-06-01-pf-eval-profiling.md`               |
| `plot_sparse_fold.py`          | IR size and particle-filter wall time with the sparse-coupling constant fold off versus on.                                     | by hand; see `docs/dev/notes/2026-06-01-sparse-coupling-fold.md`            |

## Docs and site figures

| script                          | what it does                                                                                                                     | run by                                                          |
| ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| `docs_first_fit_screenshots.sh` | Runs the first-fit page's fits, serves the result with camdl-scope and saves the tab screenshots to `docs/guide/first-fit/img/`. | `make docs-first-fit-screenshots`                               |
| `scope_screenshots.py`          | Headless Chrome screenshots of tabs of a running camdl-scope viewer.                                                             | `docs_first_fit_screenshots.sh`                                 |
| `readme_figure.sh`              | Regenerates the fit figure at the top of the root `README.md`.                                                                   | `make readme-figure`                                            |
| `social_card.sh`                | Renders `docs/assets/social-card.png` from the SVG sources (needs `rsvg-convert`).                                               | `make social-card`                                              |
| `blog_index_color_figure.py`    | Draws the index-colour figure (math beside camdl notation) to `docs/assets/math-vs-dsl.png`.                                     | by hand; see `docs/dev/notes/2026-06-25-v0.2.0-release-prep.md` |

## Review zips

`review-zip.sh` makes `git archive` snapshots of the tracked tree at `HEAD`,
scoped to a subsystem, for an external code reviewer. Each snapshot unzips under
a `camdl/` prefix. Uncommitted changes are not included. The reviewer prompt and
staging order are in
[`docs/dev/review-request.md`](../docs/dev/review-request.md).

```
./scripts/review-zip.sh inference    # one subsystem
./scripts/review-zip.sh all          # every subsystem
./scripts/review-zip.sh full         # whole repo
./scripts/review-zip.sh list         # subsystems and token estimates
./scripts/review-zip.sh clean        # rm review-zips/*.zip
```

Output goes to `review-zips/` (override with `REVIEW_OUTDIR`) as
`review-<subsystem>-<YYYYMMDD>.zip`. The subsystems are:

- `inference`: fit algorithms, the fit CLI (`cli/src/fit/`) and the IR types
  they consume.
- `engine`: simulation backends, the propensity evaluator, interventions and
  observation sampling.
- `compiler`: the OCaml frontend, stratification expansion, IR emission, OCaml
  tests, golden fixtures and `rust/crates/ir/src/`.
- `docs`: every spec and proposal in `docs/`, the root `README.md`, `CLAUDE.md`
  and the golden fixtures.

A set of CLI plumbing files (`cas.rs`, `run_meta.rs`, `run_paths.rs`,
`hashing.rs`, `browse.rs`, `main.rs`, `serve.rs`, `util.rs`, `version.rs` and
`cli/tests/`) is copied into both `inference` and `engine`, because changes to
the fit and simulate paths usually touch them together. Token estimates are
bytes divided by four. There are no diff-scoped zips, since a reviewer of a
change needs the surrounding code. The paths in each subsystem are explicit
arrays at the top of the script.

To add a subsystem, define a `NEW_SUBSYSTEM=( paths... )` array, add a
`make_zip` case to the dispatch block and to `all`, add it to the hardcoded list
in `list`, and update the subsystem list above.
