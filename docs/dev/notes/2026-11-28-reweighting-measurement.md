# The reweighting measurement: draw weights against an exact predictive

Date: 2026-11-28

Proposal: `docs/dev/proposals/2026-11-28-prediction-requests.md`, "The
reweighting measurement" and "Parameter treatment".

Status: E0 to E3 measured. E4, E4₀ and E4x need reweighting in `camdl predict`,
which is not built, and have not been run. No acceptance criterion is evaluated
here.

## Question

When `camdl predict` makes a prediction after conditioning rows past the
training rows, it is to weight each posterior draw θ_m by the probability its
filter gave those rows, so the prediction approximates the one the posterior
given all the rows would make. The measurement asks whether that brings the
predictive distribution closer to the exact updated one, rather than mostly
rewarding the filter's Monte Carlo noise, and how much of the remaining error
comes from the finite number of draws, from Pareto smoothing, from the filter's
estimate of the weights, and from the filter's particles.

This note covers the parts that need no reweighting code in camdl: E0 to E3 of
the proposal's table. They separate the first three sources of error. The
fourth, and camdl as built, are E4 and E4₀.

## The oracle and the data sets

The model is `tests/external/reweighting_oracle/models/sir20.camdl`: a closed
chain-binomial SIR epidemic in a population of 20, one-day steps, weekly reports
of the week's infections, each infection reported with known probability ρ =
0.9, and one unknown parameter, the transmission rate β, with a uniform prior on
a grid of 200 values from 0.0015 to 0.3. Weeks 1 to 6 are the training weeks and
weeks 7 to 12 the conditioning weeks. The state (S, I) has 231 values, so the
forward algorithm of `gen/oracle.py` gives, at every grid value, the likelihood
of each week given the weeks before it, the posterior of β after each week, and
each value's exact one-week predictive p(y_w | y_{1:w−1}, β). That the oracle
steps and observes as camdl does is checked against `camdl simulate` and
`camdl pfilter` by `make check-reweighting-oracle` (the oracle's README).

An origin w (w = 7 to 12) is the prediction of week w after weeks 1 to w − 1.
The exact updated predictive is P*_w(y) = Σ_β p(β | y_{1:w−1}) p(y_w = y |
y_{1:w−1}, β), and the exact frozen predictive weights each β by the training
posterior p(β | y_{1:6}) instead. At origin 7 the two coincide.

**The committed data set** (seed 33, `data/cases.tsv`) was not drawn at random.
It is the first of 192 data sets simulated at β = 0.1 (seeds 1 to 192,
`data/scan_cases.tsv`) to pass four thresholds on how much its conditioning
weeks move the prediction, and the thresholds were chosen after looking at the
scan, to obtain a data set on which reweighting changes the predictive: at least
3 training cases, at least 5 conditioning cases, a Kish fraction of the exact
weights from p(β | y_{1:6}) to p(β | y_{1:12}) between 0.3 and 0.8, and a mean
over the origins of KL(updated ‖ frozen) of at least 0.005 nats. On it the exact
update moves the predictive by 0.0006 to 0.040 nats at origins 8 to 12
(`ref/informativeness.tsv`). Results on it are conditional on that choice.

**The usable data sets** are the scanned data sets with at least 3 cases in the
training weeks and at least 5 in the conditioning weeks, a rule on case counts
alone. Applied to `data/scan_cases.tsv` it selects 50 data sets, not the 51 the
proposal states; the count was rederived from the scan and the rule was not
changed. Seed 33 is one of them. Their exact answers are in
`ref/datasets_summary.tsv`, `ref/datasets_informativeness.tsv` and
`ref/datasets_updated_predictive.tsv`. The mean over origins 8 to 12 of
KL(updated ‖ frozen), the error of the exact frozen predictive, has these
quantiles across the 50:

| min     | 10%     | 25%     | median  | 75%     | 90%    | max    |
| ------- | ------- | ------- | ------- | ------- | ------ | ------ |
| 1.35e-5 | 3.57e-5 | 2.99e-4 | 1.55e-3 | 5.31e-3 | 0.0123 | 0.0692 |

28 of the 50 lie between 1e-5 and 2e-3 nats, and 22 above 2e-3.

## Method

**Draws.** Each replicate draws S = 200 grid values of β from the exact training
posterior p(β | y_{1:6}), with replacement, from a generator seeded by the data
set's seed and the replicate (`draw_rng` in `gen/measure.py`). There is no MCMC,
so no MCMC error enters, and the draws are independent.

**Estimators.** At origin w each estimator is the mixture P̂_w(y) = Σ_m v_m p(y_w
= y | y_{1:w−1}, β_m) of the draws' exact predictives, and the estimators differ
only in the draw weights v:

| Estimator | Draw weights v                                                                                              |
| --------- | ----------------------------------------------------------------------------------------------------------- |
| E0        | 1/S                                                                                                         |
| E1        | the exact ratios p(y_{7:w−1} \| y_{1:6}, β_m), normalised, not smoothed                                     |
| E2        | the exact ratios, Pareto-smoothed by camdl's `ImportanceWeights`                                            |
| E3        | the ratios estimated by `camdl pfilter` with N particles, smoothed as E2; defined where no filter collapsed |
| E3z       | as E3, with a draw whose filter collapsed given weight zero from the week of the collapse on                |

At origin 7 every estimator has equal weights. The weights of E1, E2, E3 and E3z
are computed by camdl's own code: the `reweighting_bridge` example of the score
crate (`rust/crates/score/examples/reweighting_bridge.rs`) answers the harness's
requests with `score::psis::normalised_weights` (E1), `ImportanceWeights` (E2,
E3), and `score::psis::psis` at r_eff = 1 for a vector holding a ratio of zero,
which `ImportanceWeights` refuses (E3z). r_eff is the relative efficiency of the
draws that loo's `psis()` takes; at r_eff ≤ 1.125 it does not change the tail
length at S = 200, which is 40 there.

**E3's ratios.** For draw m,
`camdl pfilter --param beta=β_m --particles N
--trace` runs one bootstrap filter
on all 12 weeks with its own seed (`filter_seed`), the same seed at every N, and
the log ratio at origin w is the sum of the trace's `ll_increment` over weeks 7
to w − 1: the same-run ratio the proposal specifies. `--trace` writes the
increments to four decimals, so a log ratio carries a rounding error of at most
2.5e-4 over five weeks. N is 50, 200, 500, 2000 and 5000, with 50 replicates.

A filter collapses when every particle scores −∞ at some week, so that its
estimate of the likelihood is 0. On the committed data this happens at week 9,
whose report of 5 cases is out of reach from the filtered state for low β. camdl
then exits with an error and writes no trace, so the harness reruns the filter
with the same seed on the weeks before the collapse, which it steps through with
the same random numbers: on 20 draws whose filter completes, the increments of
weeks 1 to 8 from a run on weeks 1 to 8 alone equal those of the run on all 12
weeks to every digit written (`prefix_check`, run before the filter runs).

**Error.** The error of P̂_w is KL(P*_w ‖ P̂_w) over the 21 counts, beside the
expected log-score loss E_{y∼P*_w}[−log P̂_w(y)], which exceeds the KL by the
entropy of P*_w and so ranks estimators identically. A replicate's error is its
mean over origins 8 to 12; the origins of one replicate share their draws and
seeds, so the uncertainty is taken across replicates, which are independent.
Across the usable data sets a data set's error is its mean over 10 replicates
and the five origins, and the uncertainty is taken across data sets.

**Band widths.** The proposal's weighted type-7 quantile (Akinshin 2023,
arXiv:2304.07265, §6) pulls extreme quantiles toward the centre as the effective
sample size of the weights falls. To show how much, each draw is represented by
500 samples from its exact predictive, each of weight v_m/500 (a draw's
particles in a prediction carry its weight equally), and the widths of the 50%
and 90% central intervals are computed under camdl's rule
(`WeightedSample::quantile`, through the bridge) and under a weighted
plotting-position rule defined only in the harness (`hazen_quantile`): equal
values are merged, distinct value x_j is placed at C_{j−1} + u_j/2 where u_j is
its weight and C_j the cumulative weight, and the quantile interpolates linearly
between those points. At equal weights and distinct values it is Hazen's rule
(Hyndman and Fan 1996, _The American Statistician_ 50(4), definition 5). The
samples are shared by the estimators of a replicate.

**Reproducing.** From the repository root:

```bash
make reweighting-oracle-scan-data      # camdl simulate --seeds 1:192 → data/scan_cases.tsv (15 s)
make reweighting-oracle-datasets       # → ref/datasets_*.tsv (about 1 minute)
make reweighting-measure-filter-runs   # camdl pfilter → measured/filter_increments.tsv (about 3 hours)
make reweighting-measure               # → every other file of measured/ (about 2 minutes)
```

Every file is reproduced byte for byte from fixed seeds. The filter runs depend
on camdl's random number stream, and a change to it changes
`measured/filter_increments.tsv` and the E3 rows.

## Results on the committed data set

**Error by estimator** (`measured/committed_summary.tsv`). The error is in nats,
a replicate's mean over origins 8 to 12, then mean ± standard error across
replicates. "− E0" and "− E2" are paired differences of a replicate's error. The
exact frozen predictive's error, the limit of E0 as S grows, is 0.0182.

| Estimator | N    | Replicates | KL(P* ‖ P̂)          | − E0               | − E2              |
| --------- | ---- | ---------- | ------------------- | ------------------ | ----------------- |
| E0        |      | 50         | 0.01923 ± 0.00071   | 0                  | 0.01892 ± 0.00070 |
| E1        |      | 50         | 0.000320 ± 0.000054 | −0.01891 ± 0.00070 | 7.9e-6 ± 4.0e-6   |
| E2        |      | 50         | 0.000312 ± 0.000052 | −0.01892 ± 0.00070 | 0                 |
| E3        | any  | 0          | not defined         |                    |                   |
| E3z       | 50   | 33         | 0.000367 ± 0.000055 | −0.01826 ± 0.00084 | 5.5e-5 ± 4.1e-5   |
| E3z       | 200  | 50         | 0.000337 ± 0.000050 | −0.01890 ± 0.00071 | 2.5e-5 ± 1.4e-5   |
| E3z       | 500  | 50         | 0.000323 ± 0.000051 | −0.01891 ± 0.00070 | 1.1e-5 ± 8.5e-6   |
| E3z       | 2000 | 50         | 0.000316 ± 0.000052 | −0.01892 ± 0.00070 | 4.0e-6 ± 4.5e-6   |
| E3z       | 5000 | 50         | 0.000312 ± 0.000052 | −0.01892 ± 0.00070 | 3.3e-7 ± 2.9e-6   |

The expected log-score loss is the KL plus the entropy of P*, 1.4097 nats on
average over the origins, and is in the same file. E3 is defined at no replicate
over all five origins at any N, because in every replicate at least one draw's
filter collapses at week 9 (below); at origins 8 and 9, which week 9 does not
enter, it is defined in 18 of 50 replicates at N = 200 and 38 at N = 500
(`measured/committed_by_origin.tsv`). E3z at N = 50 is defined in 33 replicates:
in the other 17 some draw's filter collapsed on the training weeks.

**Filter collapses** (`measured/committed_collapses.tsv`): the share of the 10
000 draws (50 replicates × 200) whose filter collapsed, and at which week.

| N    | any week | week 7 | week 9 | other weeks | replicates with one |
| ---- | -------- | ------ | ------ | ----------- | ------------------- |
| 50   | 0.495    | 0.042  | 0.451  | 25 draws    | 50                  |
| 200  | 0.234    | 0.006  | 0.229  | 1 draw      | 50                  |
| 500  | 0.121    | 0.001  | 0.119  | 0           | 50                  |
| 2000 | 0.042    | 0.0003 | 0.042  | 0           | 50                  |
| 5000 | 0.019    | 0      | 0.019  | 0           | 50                  |

**PSIS diagnostics** (`measured/committed_diagnostics.tsv`), over the 250 weight
sets of 50 replicates × origins 8 to 12. The threshold at S = 200 is 0.565. k̂
was estimable in every set and above the threshold in one set of E3z at N = 50.

| Estimator | N    | median k̂ | `kish_ess` 10% / 50% / 90% | median `r_eff` |
| --------- | ---- | -------- | -------------------------- | -------------- |
| E2        |      | −1.13    | 112 / 134 / 188            | 1.02           |
| E3z       | 50   | 0.08     | 53 / 68 / 150              | 1              |
| E3z       | 200  | −0.03    | 89 / 104 / 176             | 1              |
| E3z       | 500  | −0.09    | 102 / 121 / 183            | 1              |
| E3z       | 2000 | −0.22    | 109 / 130 / 187            | 1              |
| E3z       | 5000 | −0.30    | 111 / 133 / 187            | 1              |

E3z's `r_eff` is 1 by construction wherever a weight is zero. Its
`reliable_fraction` column counts only weight sets with no zero weight, which
camdl's `ImportanceWeights` would mark; the sets with zero weights are labelled
`with_zero_weights` in `measured/committed_errors.tsv`.

**Band widths** (`measured/committed_bands.tsv`). At week 10, the origin the
update moves most, the 90% interval of P* is 4 counts wide by its inverse
distribution function and 3.78 under the plotting-position rule applied to P*
itself. Mean widths across replicates:

| Estimator | 90%, type-7 | 90%, plotting position | 50%, type-7 | 50%, plotting position |
| --------- | ----------- | ---------------------- | ----------- | ---------------------- |
| E0        | 3.00 ± 0    | 3.369 ± 0.010          | 2.00 ± 0    | 1.622 ± 0.002          |
| E2        | 3.72 ± 0.06 | 3.777 ± 0.005          | 1.02 ± 0.02 | 1.808 ± 0.003          |
| E3z (500) | 3.70 ± 0.07 | 3.777 ± 0.006          | 1.02 ± 0.02 | 1.809 ± 0.004          |

Each predictive here is represented by 100 000 weighted samples on 21 values, so
the effective sample size n* of the sample weights is in the tens of thousands
and the type-7 window 1/n* is far narrower than the spacing of the values. The
type-7 quantiles then fall on whole counts, and the differences between the two
rules come from the discreteness of the support, not from the pull toward the
centre that a small n* causes. The pull would show only where n* is small, which
these weights do not produce.

## Results across the usable data sets

E0, E1 and E2 on each of the 50 usable data sets, 10 replicates each
(`measured/datasets_summary.tsv`, per data set `measured/datasets_by_seed.tsv`).
A data set's error is its mean over replicates and origins 8 to 12; the
uncertainty is across data sets.

| Estimator | KL(P* ‖ P̂)          | − E0, mean ± se    | − E0, 95% interval   | data sets below E0 |
| --------- | ------------------- | ------------------ | -------------------- | ------------------ |
| E0        | 0.00589 ± 0.00168   | 0                  |                      |                    |
| E1        | 0.000131 ± 0.000022 | −0.00576 ± 0.00166 | −0.00902 to −0.00250 | 50 of 50           |
| E2        | 0.000132 ± 0.000022 | −0.00576 ± 0.00166 | −0.00902 to −0.00250 | 50 of 50           |

With exact ratios, reweighting lowered the error on every data set, including
the nine whose frozen predictive is within 1e-4 nats of the updated one. E2's
error is above E1's on 17 of the 50. E3 was not run on these data sets: at N =
500 it is 100 000 more filter processes, about 5 hours here, and under the
proposal's collapse rule it would be undefined wherever a draw's filter
collapses.

## E4, E4₀ and E4x

Not run. They need
`camdl predict --condition filter --data … [--parameter-update
fixed]`, which is
not built.

What the harness will need from that stage, for each replicate:

- **Predicting from 200 given values of β.** E4 holds the draws fixed to the
  replicate's exact posterior draws, so that its difference from E3 is the
  filter's particles alone. `camdl predict` takes its parameters from a stored
  fit run or from one point today (`PredictSource`,
  `rust/crates/cli/src/fit/predict.rs:1671-1677`; `resolve_source`,
  `:1971-2004`), and no flag reads draws from a file. The input the harness
  would write is a draws table in the form a fit writes it, `chain`, `draw` and
  one column per parameter (`fit/pmmh.rs:1121`), here `chain = 0`,
  `draw = 0..199` and `beta`, with the fixed parameters from
  `params/fixed.toml`. The chain column is what `r_eff` is computed over.
- **The weights.** `weights.tsv` of the stored prediction, as the proposal
  specifies it (origin, chain, draw, log ratio, smoothed weight), with each
  origin's k̂, `kish_ess`, `r_eff`, `psis_ess` and reliability from the manifest.
  The harness compares the log ratios with E3's at the same seed and the weights
  with E2's.
- **The predictive distribution over the whole support.** The error is a KL
  divergence over the 21 counts, so the harness needs P̂_w(y) at every y, not a
  band or a log score at the observed y alone. `forecast-samples.tsv` writes
  five particles per draw (`FORECAST_SAMPLES_PER_DRAW`,
  `fit/forecast_output.rs:35`), a histogram of 1000 sampled reports whose
  sampling error is larger than the differences measured here (E2's error is
  about 2e-4 nats). Two ways to obtain P̂_w(y): score the stored one-step
  prediction against outcome files that set week w's report to each of the 21
  values (a target row's value enters no prediction and no identity, proposal
  "What enters the identity"), reading the per-row log score log Σ v p(y | x,
  θ); or have the prediction store, per target row, its predictive probability
  at each value of a finite support. The first needs nothing new beyond per-row
  log scores written at full precision.
- **E4₀** is the same run with `--parameter-update fixed`, and E4x needs a PMMH
  fit of the training weeks: the exchange weight divides the prediction's filter
  estimate of p(y_train, y_C | θ_m) by the estimate draw m was accepted with. A
  PMMH fit keeps that estimate: each row of `chain_N/trace.tsv` has a
  `log_likelihood` column holding the chain's current, accepted estimate
  (`sim/src/inference/pmmh.rs:801` passes `current_ll` to the callback, which
  `fit/pmmh.rs:735` writes through `fit/trace_writer.rs:107`), written to four
  decimals. `draws.tsv` does not carry it; it is built from the trace rows with
  `step ≥ burn_in` (`fit/pmmh.rs:1097-1100`), so draw d of chain c corresponds
  to a trace row by position, a correspondence the stage has to state and test
  rather than infer.

## Acceptance criteria

Not evaluated. The criteria are fixed in the proposal before the measurement;
this note does not judge any of them.

1. E4 against E4₀ at N = 500 on the committed data set: not measured.
2. The excess of E3 over E2 as N increases: the quantities are in the tables
   above; the criterion is not judged here.
3. E4 against E4₀ across the usable data sets at N = 500: not measured.

## What the measurement found about camdl

- **Filters collapse at typical posterior draws, and the proposal makes that
  fail the prediction.** The exact likelihood is positive at every grid value,
  but a filter of finite N can have no particle able to produce week 9's 5
  reports; its estimate is then 0, camdl stops with an error, and under the
  proposal ("A draw's filter collapses … the prediction fails") so does the
  whole reweighted prediction. The counts are in
  `measured/committed_collapses.tsv` (table above). With S = 200 draws, a
  replicate at the default N = 500 almost always contains a collapsing draw, so
  E4 as specified would refuse to predict origins 10 to 12 on the committed data
  set in almost every replicate. E3z shows what giving such a draw weight zero,
  the realised value of the unbiased estimate, does to the error.
- **The per-stop increments reach a user only through `pfilter --trace`, to four
  decimals** (`rust/crates/cli/src/pfilter.rs:3290`, `:3299`, format `{:.4}`),
  and only for a single run (`--replicates` and `--sweep-file` refuse it,
  `pfilter.rs:35-75`). A run that collapses writes no trace.
- **`--trace`'s `observed` column is always empty.** It is written with the
  format `{:.0}` applied to a string (`pfilter.rs:3290-3299`), which truncates
  the string to zero characters.
- **`--no-store` does not avoid the store's syncs.** It computes in a scratch
  store (`rust/crates/store/src/storage.rs:214`) that skips only the index
  append (`:1610`); every pfilter run here took about 0.25 s of wall time with
  0.02 s of user time, at N = 5 as at N = 500. The filter runs are therefore
  bound by disk syncs, and E3 on the 50 data sets (100 000 more runs) was not
  run.
