# Reweighting oracle

Exact answers for the draw-weight measurement of
[the prediction-requests proposal](../../../docs/dev/proposals/2026-11-28-prediction-requests.md)
("The reweighting measurement"). The model is a closed chain-binomial SIR
epidemic in a population of 20 with weekly binomial reports and one unknown
parameter, the transmission rate β. Its state space has 231 values, so the
forward algorithm gives the likelihood, the posterior of β and every predictive
distribution exactly. `gen/oracle.py` computes them with numpy and nothing from
camdl but the data; its docstring states the one-step kernel it copies from
camdl and how it carries the incidence accumulated within a week.

## Choices

| Quantity         | Value                     | Why                                                                                                                                                                  |
| ---------------- | ------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| N0, I0           | 20, 1                     | 231 states (S + I ≤ 20); one index case gives a slow start, so the six training weeks say little about β                                                             |
| γ                | 0.035 per day             | a mean infectious period of about 29 days keeps the epidemic going through week 12; with periods of 7 to 14 days it was over by week 5 and weeks 7–12 were all zeros |
| ρ                | 0.9                       | reports close to the infections, so each week's report carries most of the information the week has                                                                  |
| dt               | 1 day, 7 steps per week   | the model's step; weekly incidence accumulates over 7 steps                                                                                                          |
| β grid           | 0.0015 j, j = 1..200      | uniform prior on [0.0015, 0.3]; the posteriors sit well inside it (week 6: mean 0.082, sd 0.038; week 12: mean 0.106, sd 0.032)                                      |
| β of the data    | 0.1 (`params/truth.toml`) | R0 = β/γ ≈ 2.9                                                                                                                                                       |
| seed of the data | 33                        | see below                                                                                                                                                            |

Most simulated data sets at these values make the conditioning weeks change the
prediction very little: the epidemic is over, or β is already pinned down by
week 6. The seed was chosen from a scan of seeds 1–192 (`gen/oracle.py --scan`
on a multi-seed `camdl simulate --obs-only-dir` file) as the first with at least
3 training cases, at least 5 conditioning cases, a population Kish fraction
(below) of the weights from p(β | y₁:₆) to p(β | y₁:₁₂) between 0.3 and 0.8, and
a mean over the origins of KL(updated ‖ frozen) of at least 0.005 nats. The
thresholds were set after looking at the scan, to obtain a data set on which
reweighting changes the predictive distribution; the measurement's results are
conditional on this data set.

## Files

`models/sir20.camdl` is the model. `params/fixed.toml` holds γ, ρ, N0 and I0;
`params/truth.toml` holds the β the data were simulated at.

`data/cases.tsv`, one row per week (weeks 1–6 are training, 7–12 conditioning):

- `time`: the day the week closes on (7, 14, …, 84).
- `cases`: the week's reported infections.

Every file in `ref/` opens with `#` lines saying what it holds and how it was
made. `week` is the week number 1–12, w below.

`ref/loglik.tsv`, one row per grid value and week:

- `beta_index`: j, 1–200. `beta`: 0.0015 j.
- `week`, `time`: w and its closing day. `cases`: y_w.
- `log_increment`: log p(y_w | y₁:w₋₁, β).
- `log_cumulative`: log p(y₁:w | β).

`ref/posterior.tsv`, one row per week (0–12) and grid value:

- `week`: w; 0 is the prior.
- `beta_index`, `beta`: as above.
- `posterior`: p(β | y₁:w) on the grid.

`ref/predictive_by_beta.tsv`, one row per grid value, week and count:

- `beta_index`, `beta`, `week`: as above.
- `cases`: a count y, 0–20.
- `probability`: p(y_w = y | y₁:w₋₁, β).

`ref/updated_predictive.tsv`, one row per origin (w = 7–12) and count:

- `week`: the predicted week w. `conditioning_weeks`: w − 7, the number of weeks
  after the training weeks already assimilated.
- `cases`: a count y, 0–20.
- `updated`: P*_w(y) = Σ_β p(β | y₁:w₋₁) p(y_w = y | y₁:w₋₁, β), the exact
  answer the estimators are scored against.
- `frozen`: the same mixture with the training posterior p(β | y₁:₆) as the
  weights, the exact limit of equal draw weights.

`ref/informativeness.tsv`, one row per origin:

- `week`, `conditioning_weeks`: as above.
- `posterior_mean`, `posterior_sd`: of p(β | y₁:w₋₁).
- `training_mean`: of p(β | y₁:₆).
- `kish_fraction`: 1 / Σ_β p(β | y₁:w₋₁)² / p(β | y₁:₆), the Kish effective
  sample size of exact importance weights from the training posterior to the
  updated one, as a fraction of the number of draws, in the limit of many draws.
- `kl_updated_frozen`: KL(updated ‖ frozen) in nats, the error the frozen
  predictive makes.
- `cases`: y_w. `log_score_updated`, `log_score_frozen`: log of `updated` and
  `frozen` at y_w.

### The scanned data sets

`data/scan_cases.tsv` holds the 192 scanned data sets (`seed`, `time`, `cases`;
seed 33's rows are `data/cases.tsv`). The usable ones are those with at least 3
cases in weeks 1–6 and at least 5 in weeks 7–12: 50 of the 192. For them, keyed
by a `seed` column:

- `ref/datasets_summary.tsv`: every seed, its training and conditioning case
  counts, `usable`, and for a usable one the week-12 Kish fraction and the mean
  of `kl_updated_frozen` over all origins and over origins 8–12.
- `ref/datasets_informativeness.tsv`: the columns of `ref/informativeness.tsv`.
- `ref/datasets_updated_predictive.tsv`: the columns of
  `ref/updated_predictive.tsv`.

### The measurement

`gen/measure.py` measures the estimators E0–E4 of the proposal against these
answers and writes `measured/`; every file there opens with `#` lines defining
its columns. The method and the results are in
`docs/dev/notes/2026-11-28-reweighting-measurement.md`. camdl's one-step
predictions from the exact posterior draws come from the harness
`rust/crates/cli/src/fit/predict/reweighting_harness.rs`; `measured/runs_*.tsv`
hold what they gave, and the other files are computed from those and the oracle.
`measured/criteria.tsv` evaluates the proposal's acceptance criteria.

### The state-source measurement

`gen/state_source.py` measures forecasts from a PGAS fit's stored states against
the oracle (`docs/dev/notes/2026-11-29-pgas-state-source-measurement.md`).
`ref/state_source_oracle.tsv` holds the functionals of the terminal posterior
p(β, S₄₂, I₄₂ | y₁:₆) and of the forecast predictive from day 42, and
`ref/state_source_predictive.tsv` the forecast predictive itself, for seeds 33
and 73, on a 2000-cell midpoint grid of the continuous prior (`fine`) and on the
200-point grid (`grid200`). `measured/state_source_*.tsv` are the measurement's
tables; every file opens with `#` lines defining its columns. The forecasts come
from the harness `rust/crates/cli/src/fit/state_source_harness.rs`.

```bash
make state-source-oracle          # → ref/state_source_*.tsv (about 30 s)
make state-source-measure-runs    # 78 PGAS fits and 604 forecasts (about 6 minutes)
make state-source-measure         # → measured/state_source_*.tsv (about 40 s)
```

## Regenerating

From the repository root:

```bash
make reweighting-oracle-data    # camdl simulate --seed 33 → data/cases.tsv
make reweighting-oracle         # data/cases.tsv → ref/ (numpy, about 2 s)
make reweighting-oracle-scan-data     # camdl simulate --seeds 1:192 → data/scan_cases.tsv
make reweighting-oracle-datasets      # → ref/datasets_*.tsv (about 1 minute)
make reweighting-measure-runs         # camdl's one-step predictions → measured/runs_*.tsv (about 25 minutes at 8 shards)
make reweighting-measure              # → the rest of measured/ (about 3 minutes)
```

Each reproduces its files byte for byte. The data depend on camdl's random
number stream; a change to it changes the data, and `ref/` must then be
regenerated.

## What validates the oracle

`make check-reweighting-oracle` (about 6 minutes, not part of `make test`) runs
`gen/check.py`, which compares the oracle with camdl at fixed β:

1. the distribution of (S, I) after 1, 3, 7, 8, 14 and 28 steps over 4000
   `camdl simulate` replicates at β = 0.1, by chi-squared tests;
2. the joint distribution of (S, I) and the infections accumulated over days
   8–10, from the same runs;
3. the distributions of the reports of weeks 1, 2 and 3, and the joint of weeks
   1 and 2, from the same runs' `--obs-dir`;
4. on `camdl pfilter` with the committed data, at β = 0.1 and 0.25: the
   distribution of 100 000 particles at day 7 before the first resampling; each
   particle's log weight against the oracle's binomial log density; and the mean
   of 400 filters' likelihood estimates divided by the exact likelihood, which
   is 1 for an unbiased estimate.

Its docstring gives the pooling rule and the threshold. On the committed data
every test passes (p from 0.08 to 0.96). Three deliberate errors in the oracle's
kernel were each caught by check 4, run on a candidate data set before seed 33
was chosen: the transition probability h·dt in place of 1 − exp(−h·dt) (4(a) and
4(c) at β = 0.25), letting individuals infected in a step recover in the same
step (4(a) at both β), and a six-step week (4(c) at both β). An error of the
first kind is small at β = 0.1, where h·dt is small, and was caught only at β =
0.25.
