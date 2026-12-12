# Replicate particle-filter log-likelihood combination, the delta-method SE ceiling, and zero-likelihood semantics

Date: 2026-12-12\
Commits: `2a1095eb7` (numerics, gating, fit caches), `353886054` (standalone
`pfilter`), `87c2bab6b` (removal of `fit` `algorithm = "pfilter"`)\
Classification: statistical defect (`code-vs-code` / silent estimator and
uncertainty distortion)

## Incident summary

Before these commits (reproduced against `d116c34a5`), two related defects
affected replicate particle-filter likelihood evaluation and downstream
diagnostic gating:

1. **Arithmetic mean of logs instead of log-mean-exp in
   `camdl pfilter --replicates` (and the removed `fit` `algorithm = "pfilter"`
   method).** Standalone `camdl pfilter` averaged replicate log-likelihoods
   $\frac{1}{M}\sum_{i=1}^M \log \hat{L}_i$ instead of taking the log of the
   mean likelihood $\log\bigl(\frac{1}{M}\sum_{i=1}^M \hat{L}_i\bigr)$, and
   reported the sample standard deviation of the replicate log-likelihoods as an
   unlabeled `±` and `loglik_sd` column.
   - In the London measles project, this created a false 0.1–2.3 nat gap against
     `pomp::logmeanexp` across 9 parameter points.
   - On a 4-replicate evaluation
     (`[-2981.9086, -2985.4230, -2987.6735, -2979.9767]`), the arithmetic mean
     was `-2983.7455` (sample SD `3.4555`), while log-mean-exp is `-2981.2235`
     (jackknife SE `1.4975`, Kish `replicate_ess = 1.29`). That 2.52-nat gap is
     a **difference between estimators**, not a measured bias relative to the
     true likelihood (which is unknown here).
2. **Algebraic `1.0` ceiling on the delta-method SE in
   `numerics::logmeanexp_with_se`.** Callers that _did_ use log-mean-exp (`fit`
   IF2 clean-eval, Richardson `dt_check`, and `compare`) computed the standard
   error via the delta method on the likelihood scale,
   $\operatorname{SE}_\text{delta} = \operatorname{SD}(\hat{L}) / (\bar{L}\sqrt{M})$.
   Because every non-negative sample satisfies
   $\operatorname{SD}(\hat{L}) / \bar{L} \le \sqrt{M}$, this estimator is
   **algebraically bounded above by `1.0` nat** for any sample size and any
   variance. High-variance filters therefore reported misleadingly small SEs,
   which could let downstream gates (`dt_check`, IF2 decibans gating, `compare`
   evidence) treat noisy evaluations as resolved.

Structurally, the first defect was another instance of the "shared mechanism
declined by a sibling path" pattern: `numerics` already exposed log-mean-exp for
`fit`, while `camdl pfilter` and the duplicate `[method] algorithm = "pfilter"`
path each reimplemented mean-of-logs inline.

## Statistical rationale

A bootstrap particle filter produces an unbiased estimator of the marginal
likelihood on the **likelihood** scale: $\mathbb{E}[\hat{L}_i] = L(\theta)$ with
$\hat{L}_i \ge 0$.

- **Why mean-of-logs is biased.** By Jensen's inequality,
  $\mathbb{E}[\log \hat{L}_i] < \log L(\theta)$ whenever
  $\operatorname{Var}(\hat{L}_i) > 0$. To second order,
  $\mathbb{E}[\log \hat{L}_i] \approx \log L(\theta) - \frac{1}{2}\operatorname{Var}(\log \hat{L}_i)$.
  Averaging $M$ independent logs reduces variance by $1/M$ but **does not reduce
  this bias at all**; because filter variance depends on $\theta$, the bias
  distorts likelihood surfaces, sweeps, and cross-tool comparisons.
- **Why log-mean-exp.** Averaging the unbiased likelihood estimates first,
  $\bar{L} = \frac{1}{M}\sum_{i=1}^M \hat{L}_i$, keeps
  $\mathbb{E}[\bar{L}] = L(\theta)$ while reducing $\operatorname{Var}(\bar{L})$
  by $1/M$, so the log-scale Jensen bias of $\log \bar{L}$ shrinks as $O(1/M)$
  once replicate variance is moderate.
- **Why leave-one-out jackknife SE.** Matching `pomp::logmeanexp(x, se = TRUE)`,
  leave-one-out jackknife on the log-mean-exp functional has no `1.0` ceiling:
  when one replicate dominates the sum, leaving it out shifts the estimate
  sharply and produces a correspondingly large SE (for example, on
  `[0, -100, -100, -100]`, delta-method SE is `1.0` while jackknife SE is
  `74.18`).
- **Why Kish `replicate_ess`.** Matching `pomp::logmeanexp(x, ess = TRUE)`, the
  effective sample size of the likelihood weights
  $w_i = \exp(\ell_i - \ell_{\max})$,
  $$\operatorname{ESS}_\text{rep} = \frac{\bigl(\sum_{i=1}^M w_i\bigr)^2}{\sum_{i=1}^M w_i^2} \in [1, M],$$
  immediately exposes when log-mean-exp is driven by a single lucky replicate
  ($\operatorname{ESS}_\text{rep} \approx 1$), even if the point estimate looks
  plausible.
- **Why retain `replicate_loglik_sd`.** The sample SD of the finite replicate
  log-likelihoods is still useful as a direct diagnostic of single-filter Monte
  Carlo noise (the quantity that governs PMMH/IF2 particle-count tuning). Naming
  it `replicate_loglik_sd` beside `loglik_se` prevents readers from mistaking
  single-filter spread for the standard error of the combined estimate.

## Enduring invariants

### 1. One authoritative replicate combiner

Every command that combines replicate particle-filter evaluations routes through
`numerics` (`combine_replicates`, `logmeanexp_with_se`, `logmeanexp`,
`replicate_ess`). No command reimplements replicate averaging inline.

Removing `[method] algorithm = "pfilter"` from `camdl fit` eliminates the
duplicate fixed-$\theta$ particle-filter path permanently; fixed-$\theta$
evaluation, replicate summaries, per-replicate export (`--replicates-out`),
prequential traces, and design sweeps live exclusively in `camdl pfilter`.

### 2. Zero likelihood vs computational failure

Every replicate produces one of three distinct outcomes (`ReplicateOutcome`):

| Status      | Meaning                                                                                                                                                                                     | Enters likelihood mean? | Stored count  |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- | ------------- |
| `ok`        | Completed with finite $\log \hat{L}_i$.                                                                                                                                                     | Yes, as $\hat{L}_i > 0$ | —             |
| `collapsed` | Completed with genuine zero observation weight ($\hat{L}_i = 0$, $\log \hat{L}_i = -\infty$) on live particles (`ZeroTrialsPositiveCount`, `CountExceedsTrials`, `ObservedOutsideSupport`). | Yes, as $\hat{L}_i = 0$ | `n_collapsed` |
| `failed`    | Computational failure: heuristic early abort (`PFDegenerate`), out-of-domain or NaN observation argument, numerical underflow, or runtime error.                                            | **No** — withholds mean | `n_failed`    |

Why genuine zero likelihood is **not** a computational failure: $\hat{L}_i = 0$
is a valid realization of the unbiased particle-filter likelihood estimator when
all particles happen to land outside the observation support. If a single
`collapsed` replicate withheld the combined estimate, the probability of
reporting a finite likelihood at a point with per-replicate collapse probability
$p > 0$ would be $(1 - p)^M$, which perversely **decreases** as the user runs
more replicates. Instead, including `collapsed` replicates as `0` on the
likelihood scale keeps $\bar{L}$ unbiased; the combined `loglik` is `-inf` only
when all replicates collapse (`n_collapsed == M, n_failed == 0`).

Conversely, any `failed` replicate (`n_failed > 0`) is _not_ a valid zero
realization (for instance, `PFDegenerate` aborts early on a heuristic before
evaluating the remaining observations), so `n_failed > 0` always withholds the
combined estimate (`None` / `NaN` / empty TSV cell) rather than silently
dropping the failed replicate or treating it as zero likelihood.

These semantics are enforced identically across `camdl pfilter` (`loglik.toml`,
`replicates.tsv`, `--replicates-out`, `--sweep-file`), `fit::loglik_eval`, and
`fit::dt_check`.

### 3. SE limitations and inconclusive gating

Jackknife SE fixes the `1.0` algebraic ceiling, but two limitations remain
inherent to small-replicate log-mean-exp:

1. **Undefined SE.** Leave-one-out jackknife SE is undefined (`NaN` / `None`)
   for $M = 1$ or when fewer than 2 replicates are finite (`ok`).
2. **Heavy-tail / low-ESS regime.** When `replicate_ess` is close to `1` (one
   replicate carries almost all likelihood mass), the finite-sample log-mean-exp
   distribution is strongly skewed and even jackknife SE can understate
   uncertainty relative to the true likelihood. In this regime, increase
   `--particles` rather than only increasing `--replicates`.

**Downstream gating invariant:** Insufficient Monte Carlo precision must yield
an **inconclusive / incomplete** diagnostic verdict, never automatic agreement.

- **`fit::dt_check`:** Non-finite SE, `NaN` log-likelihood, or MC uncertainty
  $4\sigma_{\max} > \tau$ (when observed drift $|\Delta| < \tau$) returns
  `DtCheckVerdict::Inconclusive` instead of `Pass`.
- **IF2 clean-eval decibans gate (`fit::gating`):** Undefined SE or MC noise
  floor $8\sigma_{\max} \cdot (10 / \ln 10) > \text{decibans\_thresh}$ (when
  observed spread $\Delta_\text{dB}$ is below threshold) marks the decibans leg
  `Inconclusive`, driving `GateVerdict::Incomplete` /
  `ScoutGateVerdict::Incomplete` rather than `Pass`.
- **`score::evidence` (`camdl compare`):** Non-finite `mc_se` (`Some(NaN)` /
  `Some(inf)`) is treated as unresolvable (`within_filter_noise == true`),
  suppressing any claim of evidence rather than passing the noise gate.

## Historical results and cache/schema invalidation

### Affected historical outputs

- **Pre-fix `camdl pfilter --replicates N` (`N > 1`) tables and `loglik.toml`
  files** (including `--sweep-file` landscapes) are on the old
  arithmetic-mean-of-logs scale with sample SD stored as `loglik_sd`. They are
  **not comparable** with post-fix log-mean-exp results and must be recomputed.
- **Pre-fix `camdl fit` IF2 clean-eval and `dt_check` results**
  (`fit_state.toml`, `chain_evaluations.tsv`, `mle_params.toml` provenance
  `loglik_sd`) used the delta-method SE (capped at `1.0`) and lacked
  `Inconclusive` gating. Fits whose chains or `dt_check` rungs had high filter
  variance should be re-run if their gating verdicts are load-bearing.
- **`camdl profile` was unaffected:** each profile cell runs IF2 with a single
  clean-eval particle filter per start and combines multi-start cells by `max`,
  not replicate averaging.
- **Deferred (out of scope):** `mle_params.toml`'s `[provenance] loglik_sd` key
  still holds the winning chain's clean-eval jackknife SE; renaming that
  provenance field is tracked separately.

### Cache and schema invalidation

Every store identity and persisted file schema that consumes replicate
combination was audited and bumped so historical artifacts are never silently
reinterpreted under the new semantics:

| Consumer / artifact                           | Change                                                                                                                         | Effect on historical stored results                                                          |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------- |
| `PfilterIdentity`                             | `version = 1` → `2`                                                                                                            | New run IDs; old runs are never served as cache hits.                                        |
| `pfilter` `loglik.toml`                       | Schema `camdl.pfilter-loglik/2` + `deny_unknown_fields`; replaced `loglik_sd`                                                  | `Loglik::from_bytes` explicitly refuses pre-v2 files with explanation.                       |
| `pfilter` file contract                       | `CONTRACT = 1` → `2` (`replicates.tsv` adds `status`)                                                                          | Output manifests distinguish v1 vs v2 `pfilter` artifacts.                                   |
| `fit_loglik_eval` / `fit_dt_check` identities | `version = 1` → `2`                                                                                                            | Re-keys IF2 clean-eval and `dt_check` runs in the store.                                     |
| `fit_state.toml`                              | Schema `camdl.fit-state/2`                                                                                                     | Historical v1 `fit_state.toml` files are rejected rather than misread.                       |
| `fit_run` file contract                       | `CONTRACT = 1` → `2` (`chain_evaluations.tsv` adds `replicate_ess`, `n_collapsed`, `n_failed`; removed `pfilter` method files) | Manifests distinguish v1 vs v2 `fit_run` artifacts.                                          |
| `compare` / `Score`                           | No key bump needed                                                                                                             | Stored `Score` artifacts hold single replicates; `mc_se` is computed in memory at read time. |
