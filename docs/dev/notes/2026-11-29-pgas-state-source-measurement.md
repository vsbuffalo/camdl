# Forecasts from a PGAS fit's stored states: the measurement

Date: 2026-11-29

Proposal: `docs/dev/proposals/2026-11-29-pgas-terminal-state-source.md`,
"Measurement" and D3.

Status: criteria fixed; no result yet.

## Context / question

`camdl predict --horizon` can start each posterior draw's forecast from the
restart state the PGAS fit stored with it (`--state-source fit`) instead of
running a bootstrap particle filter per draw through the training rows
(`--state-source filter`). The proposal
(`docs/dev/proposals/2026-11-29-pgas-terminal-state-source.md`, "Measurement")
makes the fit source the default only if the criteria below pass, and leaves the
defaults of `--replicates` and of `--n-draws` under the fit source to the
allocation measured here. This note fixes the criteria and their pass rules
before any result is computed; the results section is added after the runs.

## Setup

The fixture is the reweighting oracle (`tests/external/reweighting_oracle/`): a
closed chain-binomial SIR epidemic in a population of 20, weekly binomial
reports of the week's infections at ρ = 0.9, one unknown parameter, the
transmission rate β, under a uniform prior on [0.0015, 0.3]. Its state (S, I)
has 231 values, so the forward algorithm gives every distribution exactly. The
fit sees weeks 1–6 (days 1–42); the forecast predicts weeks 7–12 from day 42,
with nothing assimilated after day 42.

- `O33`: the committed data set (seed 33). The stage 5 filter was available on
  it in 50 of 50 replicates at 500 particles: the healthy fixture.
- `O73`: scanned seed 73, on which the stage 5 filter was refused in 10 of 10
  replicates at 500 particles: the collapsing fixture.
- `O50`: every usable scanned data set (at least 3 cases in weeks 1–6 and 5 in
  weeks 7–12; 50 of 192), for availability.

Each fit is `camdl fit run` with PGAS: 4 chains, 50 particles, 1500 sweeps, 500
of burn-in, thin 1, so 4000 retained draws, each with its restart state. Fits of
one data set differ only in `--seed`.

The oracle (`gen/state_source.py oracle`, `ref/state_source_*.tsv`) gives the
terminal posterior p(β, S_42, I_42 | y_{1:6}) and the forecast predictive P*_w,
for w = 7…12, propagated from it with no assimilation. PGAS samples β under the
continuous prior; the oracle integrates it on a midpoint grid of 2000 cells
(`fine`), and also on the 200-point grid of `gen/oracle.py` (`grid200`), whose
difference from `fine` measures the discretization.

Estimators:

- G_fit(M, R): the forecast from the fit's stored states, M draws (the strided
  subsample `camdl predict` takes) and R forward replicates of each draw's
  state.
- G_filter(N): the forecast from the same fit's draws, 200 of them, with a
  filter of N particles per draw.
- G_exact(M, R): M pairs (β, S_42, I_42) drawn independently from the fine-grid
  terminal posterior (β uniform within its cell), written as restart states and
  run through the same restart path, R replicates each: the error a correct
  joint sample of size M makes, MCMC dependence aside.

The harness (`rust/crates/cli/src/fit/state_source_harness.rs`) runs what
`camdl predict --horizon` runs (the plan, the subsample,
`OriginEnsemble::
from_fit`, the driver) and keeps every draw, of which
`forecast-samples.tsv` keeps five per posterior draw. It times the driver call.

The error of a forecast is the expected CRPS excess of the stage 5 note: for
week w, excess_w = Σ_{k=0}^{20} (F̂_w(k) − F*_w(k))², F̂_w the empirical
distribution of the forecast's M·R draws and F*_w the fine-grid oracle's; the
error is the mean over weeks 7–12.

## Criteria (fixed before any result)

**C1a, continuation; C1b, reconstruction; C2, refusals.** Tests, not
measurements: `rust/crates/sim/tests/filter_restart.rs` (a filter continued from
its checkpoint after every stop is the uninterrupted filter bit for bit; the
restart state replayed from a path, and rebased onto a model that resets at its
stop, is the state defined directly from the path's flows), the driver's
fit-source tests in `forecast_driver_tests.rs`, `origin_ensemble_tests.rs` and
the predict command's refusal test, each mutation-checked.

**C3, the stored states and the forecast target the oracle.** For each of `O33`
(20 fits) and `O73` (10 fits), and each functional f of the list below, the mean
of f over the fits differs from the oracle's value by at most t\_{1−0.05/(2K),
n−1} standard errors, where the standard error is the standard deviation over
the n fits divided by √n and K = 19 is the number of functionals. Independent
fits make the standard error honest whatever the chain's autocorrelation; the
Bonferroni bound keeps the chance of a false fail at or below 5% per data set.
The functionals: from each fit's 4000 restart states, E[β], sd(β), E[S_42],
E[I_42], P(I_42 = 0), corr(β, I_42) and corr(S_42, I_42); from each fit's
G_fit(1000, 100), each target week's predictive mean and P(y_w = 0). Passes if
every functional passes on both data sets. The total variation between each
fit's draws of (β cell, S_42, I_42) and the oracle on the 200-cell grid is
reported, not tested. The `grid200` value of each functional is reported beside
the `fine` one; if they differ by more than half the standard error the note
says so.

**C4, non-inferiority on the healthy fixture.** On `O33`, over the 20 fits, at
200 draws: the paired difference error(G_fit(200, 500)) − error(G_filter(500))
has a 95% Student-t interval whose upper bound is below 10% of the mean
error(G_filter(500)).

**C5, availability.** On every usable data set, its first fit: G_fit(200, 500)
produces a forecast. Any refusal fails. G_filter's availability at 500 and 5000
particles is reported beside it, each refusal classed as a zero likelihood at a
training row or particles lost.

**C6, the collapsing fixture.** On `O73`, G_fit(200, 500) is available in 10 of
10 fits, and C3 passes on `O73`.

**Consequences.** If a test of C1a, C1b or C2 fails nothing merges. The default
becomes `fit` only if C3, C4 and C6 pass; otherwise it stays `filter` and this
note records which failed. If C5 fails, the cause is found before merging.

**The allocation (D3).** On `O33`, over the 20 fits, G_fit and G_exact at (M, R)
= 200 × 500, 1000 × 100, 2000 × 50, 4000 × 25 (a budget of 100 000
trajectories), 200 × 50, 1000 × 10, 2000 × 5 (10 000) and 200 × 10, 1000 × 2,
2000 × 1 (2000), with the driver's wall-clock. Rule: let `best` be the
allocation of least mean G_fit error; the default is the allocation of least
mean wall-clock whose paired error excess over `best`, error(A) − error(best) on
the same fits, has a 95% upper bound below 10% of best's mean error (ties to the
larger M). Its M is the default `--n-draws` and its R the default `--replicates`
under the fit source.

## Storage and replay overhead

On the largest PGAS fixture in the repository, the spatial polio AFP+ES model
(`tests/fixtures/polio_afp_es/`), the bytes of `restart_states.tsv` beside
`trajectories.tsv`, and the cost of one replay (`RestartState::at_end_of`)
beside the fit's mean sweep. Reported, not a criterion.
