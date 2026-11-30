# Model comparison in camdl: what `compare` computes, and how to read it

**Scope:** every number, label, and caveat that `camdl compare` prints — the
prequential score it is built on, the two ways a score can be optimistic and how
camdl labels them, the scoring rules, the uncertainty attached to a difference,
the held-out evaluation, and how fits on the ODE backend are scored. This is the
page the table's footer points at.

**Authoritative code:** the scoring rules a stored score applies live in
`rust/crates/cli/src/fit/scoring.rs` and the `score` crate, the evidence
formatting in `rust/crates/score/src/evidence.rs`, the reading of stored scores
in `rust/crates/cli/src/compare/stored.rs`, and the comparison logic
(preflights, rendering) in `rust/crates/cli/src/compare.rs`. The design records
are `docs/dev/proposals/2026-08-29-honest-predictive-evaluation.md` and
`docs/dev/proposals/2026-11-23-prediction-and-scores.md`.

---

## 1. The object being scored: one-step-ahead predictions

A fitted model is, among other things, a machine for making probabilistic
forecasts: given everything observed so far, it assigns a probability
distribution to the next observation. Comparing models by the quality of these
distributions — rather than by how closely a fitted curve threads the data — is
the prequential ("predictive sequential") approach of Dawid (1984), and it is
what `camdl compare` does.

Write $y_{1:T}$ for the observation series and $\theta$ for the model
parameters. At each step the model's one-step-ahead predictive density is

$$p(y_t \mid y_{1:t-1}, \theta),$$

read as: the probability the model assigns to the value actually observed at
step $t$, having seen only the observations before $t$. For a state-space model
this quantity is computed by the particle filter as a by-product of filtering —
the filter's particle cloud at step $t$ _is_ the model's belief about the latent
state given $y_{1:t-1}$, and averaging the observation density over that cloud
gives the predictive.

The headline score is the **expected log predictive density** (elpd): the sum of
log predictive densities over the scored steps,

$$\mathrm{elpd} \;=\; \sum_{t \in \text{scored}} \log \hat p(y_t \mid y_{1:t-1}, \theta).$$

Larger (less negative) is better. The log of a density is used, rather than the
density itself, because the log score is a _strictly proper_ scoring rule
(Gneiting & Raftery 2007): a forecaster maximizes its expected value only by
reporting its true predictive distribution, so the score cannot be gamed by
hedging.

One identity is worth internalizing, because it is the reason this page keeps
insisting on labels. If $\theta$ was fit to the **full** series and **every**
step is scored, the sum telescopes:

$$\sum_{t=1}^{T} \log \hat p(y_t \mid y_{1:t-1}, \hat\theta) \;=\; \log \hat p(y_{1:T} \mid \hat\theta),$$

which is exactly the in-sample log-likelihood at the fitted point. A
"prequential" score under those conditions is one-step-ahead in $y$ but not in
$\theta$ — it has already seen the future through the parameters. Whether a
score has this character is not something you should have to infer; camdl stamps
it (§2).

## 2. The two ways a score can flatter, and the two stamps

Every prequential trace carries two typed labels, printed in the JSON output and
governing the caveats under the table.

**Conditioning — which data $\theta$ has seen.**

- `in_sample`: $\theta$ was fit to all of the scored data. By the identity
  above, the elpd is the in-sample log-likelihood. Crucially, the optimism does
  **not** cancel when two models are differenced: it grows with the effective
  number of parameters each $\theta$ was free to tune (the bias term that
  AIC-style corrections estimate), so an in-sample Δelpd tilts toward the more
  flexible model. The caveat under the table says this whenever it applies.
- `hold_out_tail`: $\theta$ comes from a fit that was sealed at a boundary
  $\tau$ — its training data end there — and only observations with $t > \tau$
  are scored. Each one-step prediction still conditions the state on _all_ past
  observations: `camdl predict` assimilates each held-out week after predicting
  it, before it predicts the next (§6.2). That is legitimate, because
  forecasting from the past is the task. Only $\theta$ must not have seen the
  future, and here it provably has not (§6.3).

**Provenance — how $\theta$ enters the predictive.**

- `plug_in`: scored at a single parameter value (an optimizer's winner, or a
  posterior mean). Plug-in predictives drop parameter uncertainty, so they are
  sharper than the model honestly is — typically visible as too-narrow intervals
  and low PIT coverage (§4.3).
- `posterior`: the predictive is a mixture over $M$ draws from the posterior
  (§5). This is the honest Bayesian predictive; it widens the intervals by
  exactly the parameter uncertainty the plug-in ignores.

**Basis — how the predictive at one $\theta$ is formed.**

- `filtered`: a bootstrap particle filter's one-step-ahead estimate, for a fit
  on the chain-binomial backend (§1).
- `ode_free_forward`: for a fit on the ODE backend, the deterministic trajectory
  run from the start of the simulation at $\theta$, never re-anchored to data,
  with each observation scored by its exact density there (§8).
- `fit_states`: a forecast whose state at the origin for each draw is the latent
  state a PGAS fit stored with it (`camdl predict --state-source fit`),
  simulated forward `replicates_per_draw` times. Like a filtered forecast it is
  a Monte-Carlo mixture over sampled states, so `compare` differences the two
  and notes that their Δ also measures how each origin state was computed.

The axes are independent: a posterior-mixture score can still be in-sample, and
a held-out score can still be plug-in. `compare` refuses to difference rows
whose conditioning differs — the two quantities answer different questions —
refuses rows whose basis differs (§8.2), and mixing provenance requires an
explicit flag. It also refuses rows predicted by different requests
(free-forward, one-step or forecast), rows of different roles (training rows
against held-out ones), forecast rows at different leads, forecasts issued from
different origins, and scores of predictions made under different
`--parameter-update` policies (§6.2): each pair answers a different question, so
no flag waives the refusal.

## 3. Reading the table, column by column

```
Model      T_score     elpd   Δelpd       LR   se(Δ)               evidence    crps    Δcrps   PIT_cov90
```

- **T_score** — the number of scored observations. Comparisons demand the same
  scored set on every row; mismatched horizons, mismatched observation times,
  and mismatched stream sets are all refused before rendering. Fits that bound
  different streams can be compared on a stream they share with `--streams`
  (§7).
- **elpd** — the summed log predictive density (§1), in nats (natural-log
  units). Its absolute value is not interpretable across datasets; only
  differences on the same scored set are.
- **Δelpd** — this row's elpd minus the baseline's, computed pointwise on the
  paired per-step scores. Positive favors this row.
- **LR** — $e^{\Delta\mathrm{elpd}}$, the likelihood ratio against the baseline:
  how many times more probability this model assigned to the scored
  observations. It is _not_ a Bayes factor (no integration over $\theta$) and
  _not_ an e-value (no anytime-valid guarantee) — it is the exponentiated score
  difference, nothing more.
- **se(Δ)** — the standard error of Δelpd (§4.4). Read it as descriptive.
- **evidence** — the difference restated in decibans with a qualitative tier
  (§4.5), or `within noise` when the difference is inside two standard errors.
- **crps / Δcrps** — the mean continuous ranked probability score (§4.2), in the
  units of the observations, and its per-step mean difference vs the baseline.
  Lower is better.
- **PIT_cov90** — the fraction of scored observations that fell inside the
  model's central 90% predictive interval (§4.3). Nominal is 0.90; well below it
  means overconfident intervals.

The last three columns appear only when every row scored exactly one observation
stream, and the same one. CRPS is in the units of one observed quantity and PIT
locates one observation in its predictive, and a multi-stream step has no single
observed quantity: a case count plus a death count plus a count derived from a
proportion is not something anyone observed. So for multi-stream fits there is
no combined CRPS or PIT anywhere. The columns leave the main table, and a second
block, headed "Per-stream accuracy and calibration", has one line per stream and
model: `n` (the stream's scored observations), `mean CRPS`, `Δ mean CRPS`
against the baseline (shown only when both rows scored that stream at the same
times), and `PIT_cov90`. The overconfidence warning (coverage below 0.70) is
evaluated for each stream and names it, so a well-calibrated stream cannot mask
a poorly calibrated one. A non-finite CRPS or PIT value is left out of the
stream's figures and counted in a note. The joint log score, by contrast, is the
log of a well-defined joint predictive density, so elpd and Δelpd stay
cross-stream. A trace written before the per-stream breakdown existed (schema 1)
still compares on elpd; its CRPS and calibration are reported as not available.

## 4. The scoring rules and diagnostics

### 4.1 Log score

Defined in §1. Two properties matter in practice. It is _local_: only the
density at the realized value counts, so a model is rewarded for putting mass
exactly where the data landed. And it is harsh on tail failures: an observation
the model considered nearly impossible contributes a very large negative term.
That harshness is the rule working as designed, but at small $T$ it means one
bad week can dominate the sum — which is why CRPS is reported alongside.

When a particle's simulation step fails, the filter holds it dead at weight zero
until its next resample. The log score `compare` differences, the column
`log_score`, is then the joint score: the density of the observation and of no
computational failure together, each live particle of draw $m$ at weight
$w_m/N_m$. It is the quantity the filter's likelihood increments estimate, and
only its per-row scores chain into a log probability of the held-out rows given
the training rows, with the two qualifications of the run specification §2.2.4:
rows of several streams ending at one stop chain only through their joint row,
and the posterior draws are updated by the held-out rows only approximately, and
not at all under `--parameter-update fixed` (§5). Surviving the computation is
not necessarily an event of the scientific model, so a model whose particles
fail is charged for the failures. `camdl score` also writes
`log_score_given_survival` $= \text{log\_score} - \log s$, with $s$ the row's
`surviving_mass`, and the CRPS, PIT, WIS, coverage and bands are of that
predictive given survival. `compare` reports, for each model, how many compared
rows had a failure and the smallest surviving mass among them.

A draw whose filter gives a held-out row zero likelihood (no live particle can
produce the observed value) is a different event: it is not a computational
failure, and it does not lower any row's surviving mass. Under
`--parameter-update reweight` the draw's predictions of that row stay in the
row's mixture, and the draw has weight zero at every later row (§6.2); the
prediction's manifest counts such draws.

### 4.2 CRPS

The continuous ranked probability score of a predictive distribution $F$ against
an observation $y$ is

$$\mathrm{CRPS}(F, y) \;=\; \mathbb{E}_F\lvert X - y\rvert \;-\; \tfrac{1}{2}\,\mathbb{E}_F\lvert X - X'\rvert,$$

with $X, X'$ independent draws from $F$. The first term rewards putting draws
near the observation; the second penalizes diffuseness, which is what makes the
rule proper (Gneiting & Raftery 2007). CRPS is in the units of $y$ ("model A
beats B by 0.8 cases per week"), degrades gracefully in the tails, and is
therefore the robust companion to the log score: when the two rules disagree
about a ranking, the disagreement is usually a tail-calibration finding, not
noise.

From $S$ predictive samples camdl uses the _fair_ estimator (Ferro 2014;
pairwise form as in Zamo & Naveau 2018),

$$\widehat{\mathrm{CRPS}} \;=\; \frac{1}{S}\sum_{s}\lvert x_s - y\rvert \;-\; \frac{1}{2S(S-1)}\sum_{s \ne s'}\lvert x_s - x_{s'}\rvert,$$

which estimates the CRPS of the distribution the samples are drawn from, rather
than of their empirical distribution. It is unbiased for it when the $S$ samples
are independent draws, and camdl's are not: the particles of one posterior draw
share its parameter vector and, after resampling, their ancestors, and
successive MCMC draws are correlated. Dependent samples lie closer together than
independent ones, so the pairwise term is too small and part of the upward bias
of the empirical form remains, though less than without the correction. Removing
the $O(1/S)$ part of the bias still matters when the compared scores rest on
different sample counts. Both this and the log score are validated against the
`scoringRules` R package with committed reference cases.

### 4.3 PIT and interval coverage

The probability integral transform asks: where did the observation fall within
the predictive distribution? For a continuous predictive, $u_t = F_t(y_t)$ is
uniform on $[0,1]$ exactly when the predictive is calibrated (Dawid 1984;
Gneiting, Balabdaoui & Raftery 2007). Clumping near $0$ and $1$ means the
observations keep landing in the tails — the intervals are too narrow.

Count data need one adjustment: with a discrete predictive, $F_t(y_t)$ takes
only a few values and is not uniform even for a perfect model. camdl uses the
**randomized PIT**,

$$u_t \;=\; \hat P(X < y_t) \;+\; v_t\,\hat P(X = y_t), \qquad v_t \sim \mathrm{Uniform}(0,1),$$

which spreads each observation uniformly across its own probability atom and
restores exact uniformity under calibration. The randomized transform is due to
Smith (1985) and Brockwell (2007); Czado, Gneiting & Held (2009) is the standard
reference for predictive assessment of count data (their own proposal is a
nonrandomized variant). The randomization seed is recorded in the trace, so the
numbers are reproducible.

`PIT_cov90` compresses this to one number: the fraction of $u_t$ in
$[0.05, 0.95]$. A plug-in predictive commonly shows coverage well below nominal
— that is the parameter uncertainty it dropped, and the posterior-mixture
provenance (§5) is the remedy.

### 4.4 What se(Δ) is, and what it is not

The paired standard error of Δelpd treats the per-step differences
$d_t = \ell^A_t - \ell^B_t$ as the data:

$$\mathrm{se}(\Delta) \;=\; \sqrt{T \cdot \widehat{\mathrm{Var}}_t(d_t)}$$

(Vehtari, Gelman & Gabry 2017). Two refinements and one honest limitation:

- **Serial dependence.** Score differences along a time series are
  autocorrelated precisely when a model is misspecified, which makes the naive
  variance too small. camdl uses a heteroskedasticity-and-
  autocorrelation-consistent (Newey & West 1987) long-run variance with the
  Harvey, Leybourne & Newbold (1997) small-sample correction — the standard
  treatment in forecast comparison since Diebold & Mariano (1995). The lag-one
  autocorrelation of $d_t$ is printed so you can see how much this mattered.
- **Filter noise.** Each elpd is itself a Monte Carlo estimate from a particle
  filter, and its bias is model-dependent (the log of an unbiased estimate is
  biased downward, by more for models whose filters have higher weight variance;
  Bérard, Del Moral & Doucet 2014). With `--replicates R` (R ≥ 2, such as 5),
  `compare` predicts and scores each input $R$ times at successive seeds and
  combines the per-step log scores by log-mean-exp — the practice pomp
  established (King, Nguyen & Ionides 2016) — and prints the resulting MC
  standard error. A Δelpd within twice the filter noise is labelled as such. By
  default (`--replicates 1`) `compare` compares one prediction of each input,
  estimates no such SE, and prints a note saying the filter noise was not
  assessed. Because the bias grows as the particle count falls, `compare`
  refuses two rows whose traces record different particle or replicate counts
  (override: `--allow-mismatched-filter-settings`): part of their Δelpd would
  measure the filters rather than the models.
- **The limitation:** all of this rests on a normal approximation that is
  unreliable when the scored count is small (tens rather than hundreds) or the
  models predict alike (Sivula, Magnusson, Matamoros & Vehtari,
  arXiv:2008.10296). Compartmental fits routinely score 10–50 steps. The JSON
  output carries `se_caveat` whenever it applies; read se(Δ) as a description of
  scatter, not as a hypothesis test.

### 4.5 The evidence column: decibans and the Jeffreys tiers

A log-likelihood-ratio difference is easier to talk about in **decibans** (dB):
ten times the base-10 logarithm, so $+10$ dB means "assigned ten times the
probability," $+20$ dB a hundred times. One nat is $10 / \ln 10 \approx
4.34$ dB. The deciban as a unit of weight of evidence is due to Good (1950),
from wartime work with Turing.

The qualitative words attached to magnitudes follow Jeffreys (1961, Appendix B),
with one extension of camdl's own:

| band        | odds           | tier          | source          |
| ----------- | -------------- | ------------- | --------------- |
| 0–5 dB      | up to ~3:1     | indeterminate | Jeffreys (1961) |
| 5–10 dB     | ~3:1 to 10:1   | substantial   | Jeffreys (1961) |
| 10–15 dB    | 10:1 to ~30:1  | strong        | Jeffreys (1961) |
| 15–20 dB    | ~30:1 to 100:1 | very strong   | Jeffreys (1961) |
| 20–40 dB    | 100:1 to 10⁴:1 | decisive      | Jeffreys (1961) |
| above 40 dB | beyond 10⁴:1   | overwhelming  | camdl extension |

Jeffreys' own top tier is unbounded ("decisive, 20 dB and up"); camdl splits it
because epidemic-scale comparisons routinely produce thousands of decibans and
the single word erased that range. Kass & Raftery (1995) give the modern
alternative scale; its thresholds sit at different decibel values, so the two
scales are not interchangeable.

Two guards keep the words honest. First, a tier is printed only when
$\lvert\Delta\mathrm{elpd}\rvert \ge 2\,\mathrm{se}(\Delta)$ — otherwise the
cell reads `within noise`, because a tier names a magnitude the data cannot
resolve. Second, these scales calibrate **Bayes factors** — ratios of marginal
likelihoods, with $\theta$ integrated out — and a camdl Δelpd is not yet one: at
plug-in provenance it is a ratio of maximized (or point-evaluated) likelihoods,
which flatters the more flexible model in a way a Bayes factor would not. Treat
the tier as a readability aid for the magnitude, not as a Bayesian conclusion.
(The JSON output states this as `evidence_scale_note`; the rendered table points
here instead of repeating it.)

## 5. The posterior-mixture predictive

For a Bayesian fit, scoring at a single point (even the posterior mean)
understates the model's honest uncertainty. The posterior predictive
marginalizes instead:

$$\hat p(y_t \mid y_{1:t-1}, \mathcal{D}) \;=\; \frac{1}{M}\sum_{m=1}^{M} \hat p(y_t \mid y_{1:t-1}, \theta_m), \qquad \theta_m \sim p(\theta \mid \mathcal{D}),$$

estimated by running one filter per draw and averaging the per-step _densities_
(a log-sum-exp over draws). Averaging the per-draw _log_ scores instead would
give a strictly lower, different number — that is Jensen's inequality, and the
distinction matters: the mixture scores the model's actual predictive
distribution, while the mean of logs scores each parameter value separately.
Predictive samples are pooled across the $M$ filters, so CRPS, PIT, and the
intervals all inherit parameter uncertainty too.

The draws are from the training posterior, $p(\theta \mid y_{\text{train}})$.
For a held-out row $t$ the filter of each draw has assimilated the held-out rows
before $t$, so the state is conditioned on them. Under
`--parameter-update reweight`, the default, the parameters are conditioned on
them too, approximately: draw $m$'s weight $w_m$ at row $t$ is proportional to
the likelihood its own filter gave those rows, Pareto-smoothed (§6.2). The sum
of the scores over the held-out rows then estimates the log probability of the
held-out rows given the training rows, the quantity of Dawid's (1984)
prequential likelihood and the target of exact leave-future-out cross-validation
(Bürkner, Gabry & Vehtari 2020). Under `--parameter-update fixed` each draw
keeps the weight $1/M$ at every scored row, so what the earlier held-out rows
say about $\theta$ does not reach the prediction of row $t$; the sum is the
score of predictions made with the training posterior held fixed, and the
manifests of the prediction and of its score say so. At one parameter point
there is nothing to update, and the sum estimates the log-likelihood of the
held-out rows given the training rows at that point.

A score of a prediction from a stored fit is this mixture: the prediction runs
one filter per posterior draw, and `camdl score` averages the densities over
every particle of every draw (`--draws` sets $M$, as `camdl predict --n-draws`
does; a fixed point's copies are plug-in). For a fit on the ODE backend each
component is one ODE solve rather than one filter, and is exact (§8). Chain
selections (`--chains` or `--exclude-chains`) apply to the cloud before drawing.
A score costs about what its prediction cost, and is stored, so the next
`compare` of the same fits reads it.

## 6. Held-out evaluation

### 6.1 Declaring a holdout

Two forms, mutually exclusive, both in `fit.toml`:

```toml
[data]
holdout_after = 42.0 # or a date, or "last_obs - 4 weeks"

[data.observations]
weekly_cases = "cases.tsv" # the FULL series; rows past the boundary
# are withheld from training automatically
```

or, when the held-out rows are supplied as their own file:

```toml
[data.observations]
weekly_cases = "cases_train.tsv"

[data.holdout]
weekly_cases = "cases_holdout.tsv"
```

Both are tail-only: every held-out time must lie strictly after the last
training time, and the fit refuses otherwise. Held-out points interleaved with
training points are a different procedure (block cross-validation) with
different semantics, and camdl will not silently blur the two.

### 6.2 What gets scored

When every compared fit declares a holdout, `compare` compares each model's
one-step score of the rows past the boundary, at that model's sealed parameters.
A stored fit keeps the held-out rows' dates and not their values, so the
prediction reads them from the outcome files (`--data`, the files the fits were
given, or `--data-held-out`, the held-out rows alone): `compare` gives them to
the one-step prediction it makes of each fit run, as
`camdl predict RUN --condition filter --data STREAM=FILE` takes them. The filter
predicts a held-out week, then updates its state on that week before predicting
the next; the score then evaluates each stored prediction against its outcome
and assimilates nothing. Errors do not compound; each scored term is a forecast
of an observation the parameters never saw, from a state conditioned on every
earlier observation. `--in-sample` compares the training rows instead, clearly
stamped.

The held-out rows also update the parameters. Under
`--parameter-update
reweight`, the default of `camdl predict`, a held-out row
predicted after earlier held-out rows is predicted at importance weights of the
posterior draws: each draw is weighted by the likelihood its own filter gave the
earlier held-out rows, Pareto-smoothed (Vehtari, Simpson, Gelman, Yao and Gabry
2024, _J. Mach. Learn. Res._ 25(72)). With these weights the joint log scores of
the held-out rows sum to an estimate of
$\log p(y_{\text{held-out}} \mid y_{\text{train}})$, the prequential likelihood
(Dawid 1984, _J. R. Stat. Soc. A_ 147(2), §7), the quantity leave-future-out
cross-validation estimates (Bürkner, Gabry and Vehtari 2020, _J. Stat. Comput.
Simul._ 90(14), Eq. 3). Under `--parameter-update fixed` the draws keep equal
weights; the per-row scores then do not sum to that quantity, and the score is
labelled as not the prequential score. Each scored row carries
`weights_reliable` (empty where no importance weights were used), and `compare`
reports for each model how many compared rows rest on weights whose diagnostics
marked them unreliable. It compares those rows as the others; the reasons are in
the prediction's manifest.

The boundary is drawn on the end of what each row measures, not on its label. A
row that counts events over a period ends, and is scored, when the period
closes: under `covers = day(time)` the row labelled 10 covers [10, 11) and ends
at t = 11. A row trains if it ends at or before the cutoff, so with
`holdout_after = 10` and that daily stream the rows labelled 1–9 train and the
row labelled 10 is held out and scored. A `closing_at` stream ends at its
labels, so for it the row labelled 10 trains. The fit records, per stream, how
many leading rows trained and their row digest, and the training extent, the
latest end among them. A held-out score holds every row that did not train and
ends after the training extent; under `holdout_after` that is every row that did
not train. Under `[data.holdout]` the fit refuses a held-out row that ends at or
before the training extent, so there too every held-out row is scored. A
held-out score never includes a training row.

### 6.3 The non-leakage guarantee, and its limit

"Held out" is verified, not asserted. A fit's identity seals the training data
(by content digest) and the holdout declaration; applying the split writes the
training partition into the fit's metadata at the moment the rows are withheld,
and the stored fit keeps only its training rows. A prediction from it conditions
on those rows alone, and `camdl score` refuses an outcome file whose leading
rows are not those rows, by row digest, naming the first that differs; the rows
after them are the held-out rows, scored with the role `held_out` and stamped
`hold_out_tail`. A fixed point declared fitted through `--holdout-after` is
stamped `hold_out_declared` instead, since nothing records its fit, and
`compare` never differences the two.

The guarantee is exactly "no data leakage into $\theta$." It cannot certify that
the _modeler_ chose the model family without having seen the full curve — that
discipline is yours.

### 6.4 What a tail score can and cannot conclude

The held-out tail of an epidemic is usually the hard part — transmission is
changing there — so held-out scores are lower than in-sample intuition expects.
That is the deployment condition, not a bias: a forecast used for decisions is
always made at the frontier. In a comparison the shared difficulty largely
cancels, favoring (correctly) the model that tracks regime change. What a short
tail cannot give is power: with a handful of scored weeks, expect `within noise`
verdicts, and treat a decisive tier with corresponding respect. Scoring across
several origins (rolling-origin evaluation) would address both the small count
and the single-phase dependence of one split; camdl does not support it, and one
fit per cutoff is the way to approximate it.

## 7. Comparing fits on chosen streams

### 7.1 Why the joint score cannot do it

A step's log score is the joint score over every stream the fit observed at that
step. Two fits that bound different streams therefore score different
quantities, and their Δelpd is mostly the extra stream's presence on one side;
`compare` refuses such a pair. That refusal also blocks a question worth asking:
how much does an observation stream contribute to prediction? The experiment is
to fit the model with and without the stream (say, to `cases` and `deaths`, and
to `cases` alone) and compare the two fits on the stream they share.

### 7.2 What `--streams` scores

`--streams NAME[,NAME...]` (or `streams = [...]` in `compare.toml`) renders one
table per selected stream. A name is a stream of the model's `observations { }`
block, or a data source, which stands for every stream it expands to (the
streams of an indexed block, or the blocks that read it through `from`). In the
table for one stream, every row is scored on that stream alone: each step's
score is the stream's own entry in the trace's per-stream breakdown,
$\log \hat p(y^{s}_t \mid y_{1:t-1})$ — the one-step-ahead predictive density of
stream $s$ given everything the fit's filter had assimilated, the other streams
included. Steps at which the stream was not observed are dropped. Nothing is
recomputed and no random number is drawn, so this is exact, not an
approximation. The table's CRPS and PIT coverage are that stream's own, and the
filter-noise SE is computed from each replicate's total for that stream.

Each table states the stream it scores. When the rows' fits assimilated
different streams, its footer lists each set with its rows, and the JSON gives
each row's set as `streams_assimilated` (null for an explicit
`prequential.json`, which does not record it). The data check compares only the
data the table scores, that stream's source; the other sources are named as not
compared.

No figure combines streams. A stream's score is a marginal, with the other
streams integrated out, and a sum of marginal log scores over several streams is
not the log of their joint density. So two selected streams give two separate
tables and nothing else: no total, no mean, no combined row. Under `--streams`,
`--pointwise FILE` writes only the per-stream file (`FILE` with `.streams`
before the extension), with rows for the selected streams, and no joint file.

### 7.3 Ablation in-sample is biased; score it held out

Scored in-sample, the ablation comparison is biased by construction. The fit
trained on `cases` alone chose $\hat\theta$ to fit `cases`; the fit trained on
`cases` and `deaths` traded the two off, so on its own training data it fits
`cases` no better and usually slightly worse, whatever `deaths` contributes to
prediction. The in-sample difference therefore leans toward the fit trained on
fewer streams. Held-out scoring removes this, because neither fit's parameters
were tuned to the scored rows (§6).

So when the rows assimilated different streams and are scored in-sample,
`compare --streams` refuses and asks for the same `holdout_after` in every fit
(§6.1). `--allow-in-sample-ablation` renders anyway, and every format then
states the direction of the bias. An explicit `prequential.json` does not record
what its fit assimilated and counts as different from every other row.

A fit drops streams by source: binding is by source, so it cannot drop one
stream of an indexed block or one of several blocks sharing a `from` source. The
one-file shorthand `[data] file = "..."` binds every source, so the ablated fit
must use `[data.observations]`.

### 7.4 What a held-out ablation difference contains

A held-out difference between fits that assimilated different streams still
combines two effects. The larger fit's parameters were trained on the extra
stream, and its filter goes on assimilating the extra stream's held-out rows as
it forecasts. Both are part of the predictive that fit would actually issue, and
that predictive is what the table scores. The table does not separate the two
effects.

## 8. Fits on the ODE backend

### 8.1 What is scored

A fit whose method ran on `backend = "ode"` (`mh`, or an NLopt optimizer) has a
deterministic latent state: given $\theta$, the trajectory $x_t(\theta)$ is one
path, fixed from the start of the simulation. The observations before $t$ carry
no information about a state that is already determined, so the model's
one-step-ahead predictive is the observation density at that path,

$$p(y_t \mid y_{1:t-1}, \theta) \;=\; p(y_t \mid x_t(\theta), \theta).$$

A free-forward score evaluates this density exactly at each draw's trajectory —
the model the fit stored, its data binding, its integration step and its
observation model — and runs no particle filter. For a posterior fit with $M$
draws the step score is

$$\log \frac{1}{M}\sum_{m=1}^{M} p\big(y_t \mid x_t(\theta_m), \theta_m\big),$$

the log of the mixture density (§5), not the mean of the per-draw logs. For a
held-out fit (§6) the draws come from the sealed training posterior, the
trajectory is integrated from the start through the held-out rows, and the rows
compared are those after the boundary of §6.2.

What a held-out ODE score measures differs in one respect from a filtered one:
the ODE state is never updated on the held-out weeks it scores, so each is a
forecast from the parameters alone, however far past the boundary it lies,
whereas a stochastic model's filter assimilates each held-out week before
forecasting the next. That is a property of the deterministic model, and the
score reflects it rather than correcting for it.

The predictive samples behind CRPS, WIS, PIT and the intervals are draws from
the observation model at $x_t(\theta)$, one per draw; the log score does not
depend on them. There is no filter noise, and the row records `particles = 0`.
The row is stamped `basis = ode_free_forward`; the JSON states every row's
`basis`, and the table and markdown footers of an ODE cohort read "Predictive:
ODE free-forward" (a filtered cohort's footer is unchanged).

### 8.2 Why an ODE row is not differenced against a filtered row

At fixed $\theta$ both are the model's own one-step-ahead predictive, so the
refusal is not because the two answer different questions. It is because of the
estimator. A particle filter's log score is a Monte-Carlo estimate whose log is
biased downward, by an amount that depends on the model and shrinks with the
particle count (§4.4; Bérard, Del Moral & Doucet 2014); an ODE score is exact.
Between two filtered rows the bias enters both sides, and `compare` requires
equal particle and replicate counts and measures the filter noise. Between a
filtered row and an ODE row it enters one side only, and Δelpd would read the
filter's bias as evidence for the ODE model. `compare` therefore refuses the
pair, with no override; compare ODE fits with ODE fits and filtered fits with
filtered fits.

### 8.3 Requirements

- The model's horizon (`simulate { to }`) and output schedule must reach every
  scored observation; a held-out score integrates through the held-out rows.
- The scores integrate at the step the fit recorded, with the integrator it
  recorded; a fit whose config or model now resolves another is refused.
- A fit's `burnin_dt` (a coarser step for the unscored warm-up) is not applied:
  the warm-up is integrated at the fit's step, the exact skeleton that
  `burnin_dt` approximates.

## 9. Practical guidance

- Prefer held-out comparison whenever the question is "which model should we
  believe going forward." Reserve `--in-sample` for exploratory triage, and read
  its verdicts knowing the flexible-model bias.
- Report the pair (Δelpd, se) and the CRPS alongside any tier word; if log score
  and CRPS disagree on a ranking, investigate tail calibration before choosing.
- Check `PIT_cov90` before trusting any interval you plan to show a decision
  maker; a plug-in score with low coverage is understating uncertainty by
  construction.
- The per-observation vector behind every Δelpd is available via `--pointwise` —
  "model B wins by 12 nats" and "model B wins entirely on three weeks around the
  intervention" are different findings, and the pointwise file distinguishes
  them.

## References

- Bérard, J., Del Moral, P., & Doucet, A. (2014). A lognormal central limit
  theorem for particle approximations of normalizing constants. _Electronic
  Journal of Probability_, 19(94).
- Bürkner, P.-C., Gabry, J., & Vehtari, A. (2020). Approximate leave-future-out
  cross-validation for Bayesian time series models. _Journal of Statistical
  Computation and Simulation_, 90(14), 2499–2523.
  <https://doi.org/10.1080/00949655.2020.1783262>
- Brockwell, A. E. (2007). Universal residuals: a multivariate transformation.
  _Statistics & Probability Letters_, 77(14), 1473–1478.
- Czado, C., Gneiting, T., & Held, L. (2009). Predictive model assessment for
  count data. _Biometrics_, 65(4), 1254–1261.
- Dawid, A. P. (1984). Statistical theory: the prequential approach. _Journal of
  the Royal Statistical Society, Series A_, 147(2), 278–292.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy.
  _Journal of Business & Economic Statistics_, 13(3), 253–263.
- Ferro, C. A. T. (2014). Fair scores for ensemble forecasts. _Quarterly Journal
  of the Royal Meteorological Society_, 140(683), 1917–1923.
- Gneiting, T., Balabdaoui, F., & Raftery, A. E. (2007). Probabilistic
  forecasts, calibration and sharpness. _Journal of the Royal Statistical
  Society, Series B_, 69(2), 243–268.
- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules,
  prediction, and estimation. _Journal of the American Statistical Association_,
  102(477), 359–378.
- Good, I. J. (1950). _Probability and the Weighing of Evidence_. Griffin.
- Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of
  prediction mean squared errors. _International Journal of Forecasting_, 13(2),
  281–291.
- Jeffreys, H. (1961). _Theory of Probability_ (3rd ed.), Appendix B. Oxford
  University Press.
- Kass, R. E., & Raftery, A. E. (1995). Bayes factors. _Journal of the American
  Statistical Association_, 90(430), 773–795.
- King, A. A., Nguyen, D., & Ionides, E. L. (2016). Statistical inference for
  partially observed Markov processes via the R package pomp. _Journal of
  Statistical Software_, 69(12).
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite,
  heteroskedasticity and autocorrelation consistent covariance matrix.
  _Econometrica_, 55(3), 703–708.
- Sivula, T., Magnusson, M., Matamoros, A. A., & Vehtari, A. Uncertainty in
  Bayesian leave-one-out cross-validation based model comparison.
  arXiv:2008.10296.
- Smith, J. Q. (1985). Diagnostic checks of non-standard time series models.
  _Journal of Forecasting_, 4(3), 283–291.
- Vehtari, A., Gelman, A., & Gabry, J. (2017). Practical Bayesian model
  evaluation using leave-one-out cross-validation and WAIC. _Statistics and
  Computing_, 27, 1413–1432.
- Zamo, M., & Naveau, P. (2018). Estimation of the continuous ranked probability
  score with limited information and applications to ensemble weather forecasts.
  _Mathematical Geosciences_, 50(2), 209–234.
