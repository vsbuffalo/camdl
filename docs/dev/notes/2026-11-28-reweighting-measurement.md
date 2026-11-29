# The reweighting measurement: draw weights against an exact predictive

Date: 2026-11-28

Proposal: `docs/dev/proposals/2026-11-28-prediction-requests.md`, "The
reweighting measurement" and "Parameter treatment".

Status: every estimator of the proposal run, and the four acceptance criteria
evaluated as they were fixed on 2026-11-29. Criteria 1 (availability across the
data sets), 2 and 4 fail; criteria 1 on the committed data set and 3 pass. The
maintainer waived the availability failure across the data sets (D27, below) and
revised criteria 2 and 4 after the results to the expected CRPS excess (D26,
below); both revised criteria pass. E4x and the thinned-PMMH configuration were
not run.

## Results

| Criterion                                         | Result                                                                                        | Verdict |
| ------------------------------------------------- | --------------------------------------------------------------------------------------------- | ------- |
| 1. E4 available in ≥ 95% of replicates, committed | 50 of 50 at N = 500                                                                           | pass    |
| 1. E4 available in ≥ 95% of replicates, pooled    | 440 of 500 (0.88) across the 50 data sets at N = 500                                          | fail    |
| 2. E4 below E0 on the committed data set          | E4's divergence is infinite in 49 of the 50 replicates; E0 0.0192, F 0.0182                   | fail    |
| 3. excess(E3z − E2) at N = 50 above N = 5000      | 9.7e-5, 95% interval [3.2e-5, 1.6e-4], 40 replicates                                          | pass    |
| 4. E4 − E0 across data sets below 10% of E0       | mean infinite (E4's divergence is infinite in 267 of 440 successful replicates); bound 5.9e-4 | fail    |

Beside criterion 4, E3z − E0 across the 49 data sets with a successful replicate
is −0.0056, 95% interval [−0.0089, −0.0023]: with camdl's own filter-estimated
weights and each draw's exact predictive, reweighting lowers the error on every
data set. The table is `measured/criteria.tsv`.

The failures of criteria 2 and 4 have one cause, which is a property of camdl's
predictive distribution and not of its weights. camdl's one-step predictive of a
week is a mixture of the observation densities at the filter's particles, and a
binomial count of the week's infections has probability zero above the largest
number of infections any particle holds. The exact updated predictive P* gives
those counts a positive probability, however small, so KL(P* ‖ P̂) is infinite.
At N = 500 on the committed data set, 38% of the (replicate, week) rows of E4
have such a count; the median probability P* gives those counts is 0 and the
largest is 1.4e-5 (`measured/committed_unreached.tsv`). At 5000 particles 21% of
the rows still have one, and E4's error is finite in 7 of 50 replicates. E4₀,
camdl without reweighting, has the same property, so the infinite divergence
cannot be laid to the weights: wherever E4₀ produced a prediction on the usable
data sets, its error was infinite in 159 of 285 replicates
(`measured/datasets_unreached.tsv`).

The failure of criterion 1 across the data sets has another cause. Of the 60
failed replicates, 47 are refusals because some draw's filter gave a training
row zero likelihood (the filter could not reconstruct the state the training
rows condition), and 13 because a draw's filter lost its particles without a
zero likelihood before it; one data set (seed 73) failed in all 10 replicates.
Both refusals are the proposal's rules, and neither depends on reweighting:
under `--parameter-update fixed` the same draws fail the same way.

## Criterion 1 across the data sets failed and was waived (D27)

Criterion 1 across the usable data sets failed: E4 produced a prediction in 440
of the 500 replicates, below the bar of 95%. The bar is unchanged and the
criterion is not counted as passed. The maintainer waived it as a blocker for
making reweighting the default. The refusals behind it, a draw's filter giving a
training row zero likelihood or losing its particles, are shared by both
policies, and reweighting raises availability: under `--parameter-update fixed`,
the existing default, camdl produced a prediction in 285 of the same 500
replicates, because fixed also refuses wherever a draw's filter gives a row
after the training rows zero likelihood. Keeping fixed on grounds of
availability would lower it. The training-row zeros and the particle losses are
referred to a separate investigation of the filter's numerical reliability.

## A post hoc revision of criteria 2 and 4 (D26)

This revision was made after the results were seen, and the criteria as fixed on
2026-11-29 keep their verdicts above. The reason for it is a problem of support.
KL(P* ‖ P̂) is infinite whenever P̂ gives probability zero to a count to which P*
gives a positive probability, and camdl's particle predictive does so wherever
the largest number of infections among its particles is below a count P* can
reach. The infinite divergences are themselves a result: they show that the
particle predictive misses part of the oracle's support. Their size is in the
table below.

The revised criteria replace the divergence with the expected CRPS excess,
E_{y∼P*}[CRPS(P̂, y)] − E_{y∼P*}[CRPS(P*, y)], which is finite whatever the
support of P̂. For distributions on the integer counts, CRPS(F, y) = Σ_k (F(k) −
1{y ≤ k})², and its expectation under P* is Σ_k (F(k) − F*(k))² + Σ_k F*(k)(1 −
F*(k)), so the excess is Σ_k (F̂(k) − F*(k))², with F̂ and F* the distribution
functions of P̂ and P*. `measured/crps_excess.tsv` computes exactly that sum over
the counts 0 to 20 (`crps_excess` in `gen/measure.py`), from the same P̂ as the
divergence: for E4 and E4₀ camdl's mixture density over the particles at every
count, for E0 and E3z the mixture of the draws' exact predictives. It uses no
fair-ensemble correction and no further Monte Carlo sampling. A replicate's
value is its mean over origins 8 to 12. The margin, the pairing and the
intervals are those of criteria 2 and 4: on the committed data set, paired over
the replicates in which E4 succeeded, 95% Student-t interval across replicates;
across the data sets, per data set the mean over its successful replicates, the
interval across data sets, and the bound 10% of the mean over data sets of E0's
value.

| Revised criterion                                    | Result                                                                 | Verdict |
| ---------------------------------------------------- | ---------------------------------------------------------------------- | ------- |
| 2. E4 below E0, committed data set, N = 500          | E4 2.60e-4, E0 0.0139; difference −0.0137, interval [−0.0147, −0.0126] | pass    |
| 4. E4 − E0 across data sets below 10% of E0, N = 500 | −0.00400, interval [−0.00643, −0.00156], 49 data sets; bound 4.21e-4   | pass    |

Beside them, from the same table: across the data sets E3z − E0 is −0.00401
[−0.00644, −0.00157], E4₀ − E0 is +4.6e-5 [5.9e-6, 8.6e-5] over 34 data sets,
and E4 − E4₀ is −0.00126 [−0.00182, −0.00070] over the 34 data sets in which
both succeed, defined on all of them. On the committed data set E4 − E0 is
between −0.0129 and −0.0137 at every particle count from 50 to 5000.

**The oracle's probability outside the particle predictive's support**
(`measured/committed_unreached.tsv`, `measured/datasets_unreached.tsv`, written
by `make reweighting-measure`): P*'s probability of the counts to which P̂ gives
probability zero, over the (replicate, week) rows of weeks 8 to 12 of the
replicates in which the estimator is available. E0 to E3z use exact per-draw
predictives and have none.

| Data         | N    | Estimator | Rows | Rows with such counts | Mass: mean | Mass: max |
| ------------ | ---- | --------- | ---- | --------------------- | ---------- | --------- |
| committed    | 50   | E4        | 200  | 0.815                 | 3.3e-5     | 1.1e-4    |
| committed    | 200  | E4        | 250  | 0.500                 | 4.8e-6     | 1.0e-4    |
| committed    | 500  | E4        | 250  | 0.380                 | 1.2e-6     | 1.4e-5    |
| committed    | 2000 | E4        | 250  | 0.280                 | 1.2e-7     | 9.2e-7    |
| committed    | 5000 | E4        | 250  | 0.208                 | 5.3e-8     | 9.2e-7    |
| committed    | 5000 | E4₀       | 5    | 0.200                 | 6.6e-9     | 3.3e-8    |
| 50 data sets | 500  | E4        | 2200 | 0.318                 | 6.6e-7     | 6.0e-5    |
| 50 data sets | 500  | E4₀       | 1425 | 0.302                 | 4.9e-7     | 1.6e-5    |

E4₀ is available in no committed replicate at 50 to 2000 particles. The mass
outside the support falls with the particle count, its mean by a factor of about
600 from 50 to 5000 particles, and is at most 1.1e-4 in any row.

## Question

When `camdl predict` makes a one-step prediction after conditioning rows past
the training rows, it weights each posterior draw θ_m by the likelihood its own
filter gave those rows, so the prediction approximates the one the posterior
given all the rows would make. The measurement asks whether that brings the
predictive distribution closer to the exact updated one, rather than mostly
rewarding the filter's Monte Carlo noise, and how much of the remaining error
comes from the finite number of draws, from Pareto smoothing, from the filter's
estimate of the weights, and from the filter's particles.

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
y_{1:w−1}, β). F, the exact frozen predictive, weights each β by the training
posterior p(β | y_{1:6}) instead. At origin 7 the two coincide.

**The committed data set** (seed 33, `data/cases.tsv`) is the first of 192 data
sets simulated at β = 0.1 (seeds 1 to 192, `data/scan_cases.tsv`) to pass four
thresholds on how much its conditioning weeks move the prediction, thresholds
chosen after looking at the scan: at least 3 training cases, at least 5
conditioning cases, a Kish fraction of the exact weights from p(β | y_{1:6}) to
p(β | y_{1:12}) between 0.3 and 0.8, and a mean over the origins of KL(updated ‖
frozen) of at least 0.005 nats. Results on it are conditional on that choice.

**The usable data sets** are the scanned data sets with at least 3 cases in the
training weeks and at least 5 in the conditioning weeks, a rule on case counts
alone: 50 of the 192, seed 33 among them. Their exact answers are in
`ref/datasets_*.tsv`. The mean over origins 8 to 12 of KL(updated ‖ frozen) has
these quantiles across the 50:

| min     | 10%     | 25%     | median  | 75%     | 90%    | max    |
| ------- | ------- | ------- | ------- | ------- | ------ | ------ |
| 1.35e-5 | 3.57e-5 | 2.99e-4 | 1.55e-3 | 5.31e-3 | 0.0123 | 0.0692 |

## Method

**Draws.** Each replicate draws S = 200 grid values of β from the exact training
posterior, with replacement, from a generator seeded by the data set's seed and
the replicate (`draw_rng` in `gen/measure.py`), so no MCMC error enters and the
draws are independent. The 50 replicates of the committed data set and the 10 of
each usable data set share the same rule; the committed data set's replicates 0
to 9 at N = 500 are also its replicates among the usable data sets.

**Estimators.** All are compared with P* by the error below.

| Estimator | Draw weights                                                       | Each draw's predictive  |
| --------- | ------------------------------------------------------------------ | ----------------------- |
| F         | the exact training posterior over the whole grid                   | exact                   |
| E0        | 1/S                                                                | exact                   |
| E1        | the exact ratios p(y_{7:w−1} \| y_{1:6}, β_m), normalised          | exact                   |
| E2        | the exact ratios, Pareto-smoothed                                  | exact                   |
| E3z       | camdl's weights: filter ratios, zero after a zero likelihood, PSIS | exact                   |
| E3        | as E3z, where no draw's ratio is zero at any origin                | exact                   |
| E4        | camdl's weights, as E3z                                            | camdl's, from particles |
| E4₀       | equal (`--parameter-update fixed`)                                 | camdl's, from particles |

E1 and E2 are computed by camdl's code through the `reweighting_bridge` example
of the score crate (`score::psis::normalised_weights`,
`score::importance::ImportanceWeights`).

**camdl's prediction from given draws.** `camdl predict` takes its draws from a
stored fit, and the proposal gives it no draws-file input (d_4syc4j4j2v). The
harness `rust/crates/cli/src/fit/predict/reweighting_harness.rs`, a test-only
module of `fit::predict`, hands the 200 draws to the components `one_step_bands`
calls: the bootstrap filter with the configuration it builds,
`pool_one_step_draws` with its rule for a zero likelihood (weight zero from that
row on under reweight, refusal under fixed, refusal on a training row under
both, a rerun with the values withheld from the stop where a degenerate filter
stopped), `one_step_ratios` and the per-stop Pareto smoothing, and the mixtures
each row is banded and scored from. Each draw's filter is seeded as
`camdl predict` seeds it, from a base seed per replicate (`base_seed`) and the
draw's place; the base seed is the same at every particle count. E3z's weights
are E4's.

The divergence needs camdl's predictive probability of every count, and the
prediction records the density only of the observed one. The harness binds each
count k = 0 to 20 as the held-out value of a copy of the stream, which the
filter's scoring likelihood evaluates at every particle without assimilating,
and runs each draw's filter a second time with these copies on the same seed.
P̂_w(k) is then the survivor-conditional mixture density camdl scores with. Each
run checks that the two filters assimilate the same (increments, dead particles
and the observed count's density at every particle, bit for bit), and each row
that the mixture of the copies at the observed count equals the row's log score
from `Mixture::log_scores` to 1e-9.

**The harness against `camdl predict`.** The test
`the_harness_predicts_as_camdl_predict_does`
(`rust/crates/cli/src/predict_command/reweight_tests.rs`) runs `camdl predict`
and `camdl score` on a two-chain PMMH fit of the committed data set's training
weeks, and the harness on the same 100 draws, seed and particle count. Under
reweight at 50 particles, where week 9 gives some draws zero likelihood, the two
agree on every origin's raw log ratios and smoothed weights to 1e-12, on which
draws hold at weight zero, on k̂, `kish_ess`, `r_eff` and `psis_ess` bit for bit,
on the reliability, on every band quantile and on every row's two log scores;
under fixed at 2000 particles on the bands and scores. Banding the harness's
rows at equal weights makes it fail ("reweight, t = 84: q50 1 vs 0").

**Error.** The error of P̂_w is KL(P*_w ‖ P̂_w) over the 21 counts, beside the
expected log-score loss E_{y∼P*_w}[−log P̂_w(y)], which exceeds the KL by the
entropy of P*_w. A replicate's error is its mean over origins 8 to 12. On the
committed data set the uncertainty is across its replicates, which are
independent; across the usable data sets a data set's error is its mean over its
replicates, and the uncertainty is across data sets. Intervals are 95%
Student-t. An accuracy figure is conditional on the estimator's success in that
replicate. An infinite error is carried as infinite, and a difference of two
infinite errors is counted as undefined.

**Success.** E4 fails in a replicate when camdl refuses the prediction under
reweight; E4₀ when it refuses it under fixed; E3z with E4, whose weights it
takes; E3 also where some draw's ratio is zero.

**Reproducing.** From the repository root:

```bash
make reweighting-measure-runs   # jobs, the harness in 8 shards, collect → measured/runs_*.tsv (about 25 minutes here)
make reweighting-measure        # → every other table of measured/, criteria.tsv included (about 1 minute)
make reweighting-measure-crps   # the same, and measured/crps_excess.tsv for the revised criteria
```

`reweighting-measure-runs` writes each finished replicate to
`rust/target/reweighting-runs/`, so a stopped run resumes; `RW_SHARDS` sets the
number of one-thread processes, which run under `nice`. Both targets reproduce
their tables byte for byte, checked by running `collect` and `score` twice and
by comparing two replicates' harness files from separate runs. The runs depend
on camdl's random number stream.

## Results on the committed data set

**Error by estimator** (`measured/committed_summary.tsv`), in nats: a
replicate's mean over origins 8 to 12, then mean ± standard error over the
replicates in which the estimator is available. F's error is 0.0182.

| Estimator | N    | Available | Finite | KL(P* ‖ P̂)          | − E0               | − E2              |
| --------- | ---- | --------- | ------ | ------------------- | ------------------ | ----------------- |
| E0        |      | 50        | 50     | 0.01923 ± 0.00071   | 0                  | 0.01892 ± 0.00070 |
| E1        |      | 50        | 50     | 0.000320 ± 0.000054 | −0.01891 ± 0.00070 | 8.0e-6 ± 4.0e-6   |
| E2        |      | 50        | 50     | 0.000312 ± 0.000052 | −0.01892 ± 0.00070 | 0                 |
| E3z       | 50   | 40        | 40     | 0.000403 ± 0.000073 | −0.01823 ± 0.00070 | 9.7e-5 ± 3.3e-5   |
| E3z       | 200  | 50        | 50     | 0.000294 ± 0.000046 | −0.01894 ± 0.00071 | −1.8e-5 ± 1.2e-5  |
| E3z       | 500  | 50        | 50     | 0.000330 ± 0.000054 | −0.01890 ± 0.00071 | 1.8e-5 ± 1.0e-5   |
| E3z       | 2000 | 50        | 50     | 0.000313 ± 0.000052 | −0.01892 ± 0.00071 | 1.5e-6 ± 5.0e-6   |
| E3z       | 5000 | 50        | 50     | 0.000315 ± 0.000054 | −0.01892 ± 0.00071 | 3.3e-6 ± 4.1e-6   |
| E4        | 50   | 40        | 0      | inf                 |                    |                   |
| E4        | 200  | 50        | 0      | inf                 |                    |                   |
| E4        | 500  | 50        | 1      | inf                 |                    |                   |
| E4        | 2000 | 50        | 3      | inf                 |                    |                   |
| E4        | 5000 | 50        | 7      | inf                 |                    |                   |
| E4₀       | 5000 | 1         | 0      | inf                 |                    |                   |

E3 and E4₀ are available in no replicate at N = 50 to 2000 and in one at 5000:
in every other replicate some draw's filter gives week 9 zero likelihood
(below). E1 is below E0 in every replicate; the smoothing lowers the error by
8.0e-6 ± 4.0e-6 (E2 − E1), against 0.0189 gained by the exact update.

**Error by origin at N = 500** (`measured/committed_by_origin.tsv`). E4's error
is finite in every replicate at weeks 10 and 11 and infinite in most at the
others:

| Week | E0     | E2       | E3z      | E4: finite replicates | E4: KL where all finite |
| ---- | ------ | -------- | -------- | --------------------- | ----------------------- |
| 8    | 0.0256 | 0.000812 | 0.000838 | 11 of 50              |                         |
| 9    | 0.0012 | 0.000247 | 0.000258 | 1 of 50               |                         |
| 10   | 0.0420 | 0.000352 | 0.000392 | 50 of 50              | 0.000473 ± 0.000074     |
| 11   | 0.0197 | 0.000114 | 0.000124 | 50 of 50              | 0.000187 ± 0.000031     |
| 12   | 0.0077 | 0.000035 | 0.000036 | 43 of 50              |                         |

At weeks 10 and 11 E4's error exceeds E3z's by 8e-5 and 6e-5 nats, the part the
particles' predictive adds to the weights' error, and is below E0's by two
orders of magnitude.

**The filter's contribution** (`measured/committed_excess.tsv`), the excess of
E3z's error over E2's on the same draws:

| N    | Replicates | Excess, mean ± se | 95% interval      |
| ---- | ---------- | ----------------- | ----------------- |
| 50   | 40         | 9.7e-5 ± 3.3e-5   | [2.9e-5, 1.6e-4]  |
| 200  | 50         | −1.8e-5 ± 1.2e-5  | [−4.3e-5, 6.8e-6] |
| 500  | 50         | 1.8e-5 ± 1.0e-5   | [−3.0e-6, 3.9e-5] |
| 2000 | 50         | 1.5e-6 ± 5.0e-6   | [−8.5e-6, 1.1e-5] |
| 5000 | 50         | 3.3e-6 ± 4.1e-6   | [−4.9e-6, 1.1e-5] |

From 200 particles on the excess is within two standard errors of zero.

**Availability and zero likelihoods** (`measured/committed_availability.tsv`,
`measured/committed_collapses.tsv`). At N = 50, E4 fails in 10 replicates: in 8
some draw's filter gave a training week zero likelihood, in 2 a draw's filter
lost its particles. The share of draws whose filter gives a week zero
likelihood, over the replicates in which E4 succeeded:

| N    | Any week | Week 7 | Week 9 | Other weeks | Replicates with one |
| ---- | -------- | ------ | ------ | ----------- | ------------------- |
| 50   | 0.488    | 0.038  | 0.449  | 8 draws     | 40 of 40            |
| 200  | 0.231    | 0.005  | 0.226  | 1 draw      | 50 of 50            |
| 500  | 0.124    | 0.001  | 0.123  | 0           | 50 of 50            |
| 2000 | 0.043    | 0.0001 | 0.043  | 0           | 50 of 50            |
| 5000 | 0.020    | 0      | 0.020  | 0           | 49 of 50            |

**Weights' diagnostics** (`measured/committed_diagnostics.tsv`), over the 250
weight sets of 50 replicates × origins 8 to 12 (200 at N = 50). E4's weights
were marked reliable in every set from N = 200 on, and in 94% at N = 50, the
rest for k̂ above the threshold.

| Weights | N    | median k̂ | `kish_ess` 10% / 50% / 90% | median `r_eff` |
| ------- | ---- | -------- | -------------------------- | -------------- |
| E2      |      | −1.13    | 112 / 134 / 188            | 0.94           |
| E4, E3z | 50   | 0.12     | 54 / 68 / 151              | 0.95           |
| E4, E3z | 200  | 0.02     | 91 / 107 / 177             | 0.98           |
| E4, E3z | 500  | −0.09    | 102 / 121 / 183            | 0.94           |
| E4, E3z | 2000 | −0.22    | 109 / 131 / 187            | 0.95           |
| E4, E3z | 5000 | −0.32    | 111 / 133 / 187            | 0.95           |

**Band widths** (`measured/committed_bands.tsv`). At week 10, the origin the
update moves most, the 90% interval of P* is 4 counts wide by its inverse
distribution function. camdl's E4 band at N = 500 has a 90% width of 3.68 ± 0.07
and a 50% width of 1.06 ± 0.03, beside E2's 3.72 and 1.02 under the same
weighted type-7 rule on sampled exact predictives, and E0's 3.00 and 2.00.

## Results across the usable data sets

At N = 500, 10 replicates each (`measured/datasets_by_seed.tsv`,
`measured/datasets_summary.tsv`). The mean over data sets of E0's error is
0.00589.

| Difference | Data sets with replicates | Undefined | Mean      | 95% interval         |
| ---------- | ------------------------- | --------- | --------- | -------------------- |
| E1 − E0    | 50                        | 0         | −0.00576  | [−0.00910, −0.00241] |
| E2 − E0    | 50                        | 0         | −0.00576  | [−0.00910, −0.00241] |
| E3z − E0   | 49                        | 0         | −0.00561  | [−0.00894, −0.00228] |
| E4 − E0    | 49                        | 0         | inf       |                      |
| E4₀ − E0   | 34                        | 0         | inf       |                      |
| E4 − E4₀   | 34                        | 24        | −0.000238 | [−0.00041, −0.00007] |

E1, E2 and E3z are below E0 on every data set with a difference. E4 is available
in all 10 replicates on 33 data sets and in none on seed 73; E4₀ in 285 of the
500 replicates, on 34 data sets. E4's error is finite in 173 of its 440
replicates. E4 − E4₀, conditional on both succeeding, is undefined on 24 of the
34 data sets because both errors are infinite; on the other 10 it is negative.
It is a comparison on a selected subset, the replicates in which no draw's
filter gave a week after the training weeks zero likelihood.

## What was not run

E4x, the exchange ratios on a thinned PMMH chain, and the second configuration
whose draws are a thinned PMMH chain (which exercises `r_eff`) were not run. The
note reports no E3 or E4 distribution of k̂ against E2 beyond the table above,
and no plot of the data sets' paired differences against their KL(updated ‖
frozen); `measured/datasets_by_seed.tsv` holds both columns.

## What the measurement found about camdl

- **camdl's one-step predictive gives probability zero to counts its particles
  cannot produce.** The predictive of a row is a mixture of the observation
  densities at the live particles, so a count above every particle's projected
  trials has probability exactly 0. The exact predictive gives such counts small
  positive probabilities (up to 1.4e-5 here at N = 500), so any divergence of
  the form KL(P* ‖ P̂) is infinite for E4 and E4₀ in most replicates, at every
  particle count measured. A user meets this as a log score of −∞ when such a
  count is observed. It makes the proposal's error measure unable to rank E4
  against E0, which uses exact per-draw predictives.
- **One-step predictions are refused often on typical data.** At the default 500
  particles, 60 of the 500 replicates on the usable data sets were refused under
  reweight, 47 of them because a draw's filter gave a training row zero
  likelihood, and 215 under fixed.
- **`camdl pfilter --trace` writes its `observed` column empty.** It is written
  with the format `{:.0}` applied to a string (`rust/crates/cli/src/pfilter.rs`,
  the trace writer), which truncates the string to zero characters.
