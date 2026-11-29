# Forecasts from a PGAS fit's stored states: the measurement

Date: 2026-11-29

Proposal: `docs/dev/proposals/2026-11-29-pgas-terminal-state-source.md`,
"Measurement" and D3.

Status: run. C5 and C6 pass; C3 passes on seed 73 and fails on seed 33, and C4
fails, so the default state source stays `filter` (the consequences fixed
below). The C3 failure is a bias of the PGAS fit's parameter draws under its
default NUTS θ-step, which both sources forecast from; with the MH θ-step the
fit's β agrees with the oracle ("Results", below). The allocation rule picks
4000 draws × 25 replicates as the fit source's defaults.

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

## Results

Every table is under `tests/external/reweighting_oracle/measured/` and comes
from `make state-source-measure-runs` (the 78 fits in about 1 minute and the 604
forecasts in about 5 minutes, at 6 shards of one thread under `nice`, on an M4
Max) and `make state-source-measure` (offline). The fits and forecasts are
seeded, so their counts and errors reproduce; the `seconds` columns are
wall-clock on this machine and do not.

| Criterion | Verdict | Detail (`state_source_criteria.tsv`)                                                                                                     |
| --------- | ------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| C1a, C1b  | pass    | the tests named above; each mutation-checked                                                                                             |
| C2        | pass    | one test per refusal; each mutation-checked                                                                                              |
| C3, O33   | fail    | 20 of 20 fits; E[β] at z = +4.48 and E[S_42] at z = −4.46 against the bound 3.46; the other 17 functionals pass, the largest at z = 3.13 |
| C3, O73   | pass    | 10 of 10 fits; max \|z\| = 1.29 against the bound 4.11                                                                                   |
| C4        | fail    | paired error(fit) − error(filter) at 200 draws: mean 5.2e−5, 95% upper bound 1.8e−4, against 10% of the filter's error, 2.9e−5           |
| C5        | pass    | the fit source forecasts from 50 of 50 fits; the filter from 46 of 50 at 500 particles (4 zero likelihoods at a training row)            |
| C6        | pass    | the fit source forecasts from 10 of 10 fits of seed 73, the filter from 0 of 10; accuracy by C3 on O73                                   |

The grid-200 and fine values of every functional differ by less than a tenth of
its standard error (`state_source_functionals.tsv`), so the discretization of β
does not enter the comparison.

### The C3 failure is the parameter draws, not the states

On O33 the fits' mean of E[β] is 0.08283 (standard error over the 20 fits
0.00018) against the oracle's 0.08195, and E[S_42] is correspondingly low
(14.426 against 14.437): more transmission, fewer susceptibles. The forecast's
weekly means sit 1.7 to 3.1 standard errors above the oracle's for the same
reason; none of them fails. The terminal states are what the fit's β implies:
corr(β, I_42), corr(S_42, I_42), E[I_42] and P(I_42 = 0) all pass.

The bias is in the θ-step of the fit, which both state sources share (G_filter
runs from the same draws). A supplementary run, not a criterion: 40 fits of O33
with the method's `use_nuts = false` (Metropolis–Hastings θ-steps, otherwise the
same configuration) give a mean E[β] of 0.08157 (standard error 0.00032), z =
−1.2 against the oracle; the 20 default fits with NUTS θ-steps give 0.08282, z =
+4.5. The difference between the two samplers is 0.00125 (z = 3.4). The test
that would settle it is the same comparison on the oracle without the forecast:
the PGAS posterior of β under each θ-kernel against `ref/posterior.tsv`, over
more fits and at a second data set. Seed 73's standard errors (0.0009 on E[β])
are too large to see a bias of this size.

### C4 measures variance at equal draws, and the fit source wins at equal cost

At 200 draws the filter source carries each draw's whole conditional state
distribution in its 500 particles, while the fit source carries one state per
draw, so at equal M the filter has less Monte Carlo error: G_filter(500) errs by
2.85e−4, below even G_exact(200, 500), 3.50e−4. That is the nested-estimator
effect of the review's point 1, and it is what C4 penalized. At an equal
forecast cost the order reverses (`state_source_allocation.tsv`):

| Allocation (M × R) | Budget | G_fit error (se)  | G_exact error (se) | Seconds |
| ------------------ | ------ | ----------------- | ------------------ | ------- |
| 200 × 500          | 100k   | 3.37e−4 (1.05e−4) | 3.50e−4 (0.82e−4)  | 0.80    |
| 1000 × 100         | 100k   | 0.98e−4 (0.25e−4) | 0.72e−4 (0.21e−4)  | 1.02    |
| 2000 × 50          | 100k   | 0.69e−4 (0.17e−4) | 0.38e−4 (0.11e−4)  | 1.18    |
| 4000 × 25          | 100k   | 0.44e−4 (0.11e−4) | 0.20e−4 (0.04e−4)  | 1.53    |
| 200 × 50           | 10k    | 3.86e−4 (1.15e−4) | 4.22e−4 (0.88e−4)  | 0.16    |
| 1000 × 10          | 10k    | 1.57e−4 (0.31e−4) | 1.16e−4 (0.17e−4)  | 0.28    |
| 2000 × 5           | 10k    | 1.03e−4 (0.19e−4) | 0.83e−4 (0.12e−4)  | 0.37    |
| 200 × 10           | 2k     | 5.77e−4 (1.08e−4) | 5.99e−4 (1.10e−4)  | 0.04    |
| 1000 × 2           | 2k     | 3.74e−4 (0.63e−4) | 3.68e−4 (0.58e−4)  | 0.14    |
| 2000 × 1           | 2k     | 3.53e−4 (0.35e−4) | 3.17e−4 (0.26e−4)  | 0.02    |
| filter, 200 × 500  | 100k   | 2.85e−4 (0.68e−4) | —                  | 1.61    |

At a fixed budget the error falls steadily with more draws and fewer replicates,
for G_fit and G_exact alike: the posterior sample dominates. G_fit(4000, 25)
errs 6.5 times less than the filter source's 200 × 500 in a little less time,
and G_fit(2000, 5), at a tenth of the budget and a quarter of the time, already
errs 2.8 times less. G_fit's excess over G_exact grows with M (about 2.4e−5 at
4000 draws): the chain's autocorrelation and the θ bias above, which an iid
exact sample does not have.

The allocation rule selects 4000 × 25: no other allocation's error is within 10%
of its error. That is the whole posterior of these fits, and the defaults under
the fit source become `--n-draws 4000` and `--replicates 25`; a cloud of fewer
draws runs all of them.

### Storage and replay

On the 2-patch polio fixture (10 integer compartments, 2 interval slots, 74
stops, 728 substeps; a fit of 4 chains × 60 sweeps at 600 particles, 30 retained
draws per chain) `restart_states.tsv` is 7.6 KB per chain against 2.7 MB for
`trajectories.tsv` of the same 30 draws: 254 bytes per draw against 90 KB. One
replay costs 24 µs (`restart_replay_cost`, 200 replays), and the fit's sweep
about 0.6 s per chain, so the replay is about 4·10⁻⁵ of the sampling. The
12-patch polio model of the 2026-06-14 trajectory note is not in the repository;
scaled by its substeps (1455) and slots, the replay stays well under a
millisecond. The accumulators need not be taken from the path construction.

### Interpretation

The restart path is exact (C1a, C1b), the fit source is always available where
the filter is not (C5, C6), and at equal forecast cost it is several times more
accurate than the filter source on the healthy fixture. The pre-registered
consequences still hold: C3 failed on seed 33 and C4 failed, so the default
stays `filter`. Neither failure is a defect of the state source. C4's failure is
the variance of one state per draw at 200 draws, which the defaults now avoid;
C3's is a bias of the PGAS fit's NUTS θ-step that the filter source inherits as
well.

## Next

- The maintainer decides whether the default becomes `fit` with C4 revised to
  compare at equal cost (4000 × 25 against 200 × 500), once the θ-step bias is
  settled; the evidence is above.
- The PGAS NUTS θ-step bias on β is an inference finding of its own, for its own
  issue and test (the PGAS posterior against `ref/posterior.tsv` under each
  θ-kernel).
