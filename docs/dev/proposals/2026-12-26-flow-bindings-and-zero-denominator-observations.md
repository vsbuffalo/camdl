# Stream-local accumulated flow bindings and zero-denominator observation semantics

- **Status:** Implemented (D1(a), D2(a), D3(a), IR bump `0.56` → `0.57` approved
  2026-12-26; Part 2 revised per review)
- **Date:** 2026-12-26
- **Issues:** [#1456](https://github.com/vsbuffalo/camdl/issues/1456),
  [#1458](https://github.com/vsbuffalo/camdl/issues/1458)
- **Companion work:** [#1457](https://github.com/vsbuffalo/camdl/issues/1457)
  (rolling-origin `predict` performance, implemented immediately after this arc)

## Motivation

Age-structured and multi-pathway compartmental models routinely observe
window-level proportions alongside case counts: the fraction of weekly
recoveries or cases in adults versus preschool children, community versus
facility deaths, or confirmed versus total tests. In camdl, a proportion of
windowed flows is currently written as `Projection::FlowRatio`, e.g.:

```camdl
age_prop {
  columns { time : time, n_adu : count, n_tot : count }
  covers = closing_at(time, 7 'days)
  projected = incidence(recovery[adu]) / (incidence(recovery[adu]) + incidence(recovery[pre]))
  n_adu ~ beta_binomial(n = n_tot, mean = projected, concentration = phi)
}
```

When fitting this exact stream on a discrete stochastic backend (chain-binomial
or Gillespie) during epidemic troughs or near extinction, four separate defects
compound into broken likelihood evaluation, opaque filter diagnostics, corrupted
predictive distributions, and an expressiveness wall:

1. **Exact boundary proportions (`0 / positive` or `positive / positive`) fail
   under `beta_binomial`.** In a trough window where `adults = 0` and
   `preschool = 3`, the true flow ratio is `0.0`, which lowers through the
   `(mean, concentration)` sugar (`ocaml/lib/compiler/expander.ml:15913-15921`)
   to `alpha = 0.0, beta = phi > 0`. Even when the observed count is `k = 0`,
   `beta_binomial_logpmf` (`rust/crates/sim/src/inference/obs_loglik.rs:630`)
   rejects `alpha <= 0.0` as `-inf` (`ArgumentOutOfDomain`), killing particles
   whose prediction `k = 0` matches the data exactly. Under `binomial`,
   `p = 0,
   k = 0` scores `0.0`. Likewise, `E379` (`expander.ml:10872`)
   currently rejects constant `mean = 0` or `mean = 1` on `beta_binomial`.
2. **Undefined `0 / 0` observation kernels produce generic `NaN` failures
   without diagnosing the empty flow denominator.** When both flows are zero in
   a window (`0 / 0`) while the data observed `n_tot > 0` classified cases,
   `flow_ratio(0.0, 0.0)` returns `NaN`, the likelihood returns `-inf`, and
   `stream_attempts` reports only a generic `ArgumentNaN { arg: "alpha" }`
   instead of naming the empty flow denominator and pointing the modeler toward
   explicit regularization. Separately, if an unrelated sibling stream collapses
   at a time where a `FlowRatio` row had `n = 0, k = 0` and `0 / 0` (whose
   observation kernel _is_ well-defined as $\delta_0$ and scored `0.0`), the
   unscored `NaN` projection currently poisons
   `FilterCollapse::is_genuine_zero_likelihood`.
3. **`camdl predict` silently fabricates `0.0` draws when a forecast particle
   hits `0 / 0` with `n > 0` (#1458).** `MultiStreamObsModel::sample_streams`
   (`rust/crates/sim/src/inference/multi_stream_obs.rs:2452`) calls the
   infallible `sample_obs_resolved`, which silently substitutes `0.0` on
   `SampleUndefined` (`rust/crates/sim/src/inference/obs_model.rs:1145-1153`).
   Because `0.0` is finite, `forecast_driver.rs:667` accepts it without error,
   so fabricated zeros enter predictive quantiles, `forecast-samples.tsv`, CRPS,
   and PIT.
4. **The DSL cannot express regularized flow ratios or weighted sums of flows.**
   To define a proper observation distribution even when a particle produces
   zero model events in a window — for example, adding a baseline or
   pseudo-count prior `(adults + tau * p0) / (adults + preschool + tau)` to
   represent imported/background cases or misclassification — the modeler must
   combine multiple accumulated flows inside an expression. Today `E341`
   (`ocaml/lib/compiler/expander.ml`) forbids anything over `incidence(...)`
   beyond a bare unit-weighted sum or a bare unit-weighted ratio. The same
   restriction blocks age-differential reporting
   (`rho_c * incidence(inf[child]) + rho_a * incidence(inf[adult])`) and
   reporting-channel misclassification.

This proposal resolves all four defects in two cleanly separated layers:

- **Parts 1–3 (no IR bump):** Exact `beta_binomial` boundary limits at
  `mean = 0` and `mean = 1` (plus `E379` closed `[0, 1]` update); dedicated
  undefined-observation-kernel diagnostics (remaining
  `ReplicateOutcome::Failed`, never reinterpreted as genuine zero likelihood);
  and eliminating silent `0.0` substitution across `predict` and sibling
  samplers (#1458, failing loudly per D1(a)).
- **Part 4 (one general DSL + IR extension, `ir/VERSION` `0.56` → `0.57`):**
  Stream-local accumulated flow bindings (`let adults = incidence(...)`,
  including indexed families `let inc[a in age] = incidence(infection[a])`),
  optional `projected = ...` with named-column `--projected-out` fallback
  (D2(a)), keeping `Projection::FlowRatio` alongside `Projection::FlowBindings`
  (D3(a)) with strictly equivalent observation semantics for mathematically
  equivalent expressions.

Unregularized `0 / 0` with `n > 0` remains strictly undefined by default: camdl
does not add `is_nan()`, does not inject implicit pseudocounts, does not
silently skip rows, and does not reinterpret an undefined observation kernel as
a genuine zero likelihood.

---

## Part 1: Exact `beta_binomial` boundary limits and `E379`

### Mathematical definition

For integer trials $n \ge 1$, observed count $0 \le k \le n$, and positive
finite concentration $\phi > 0$, the `beta_binomial(n, mean, concentration)`
parameterization lowers in the expander (`expander.ml:15913-15921`) to shape
parameters $\alpha = \text{mean}\cdot\phi$ and
$\beta = (1 - \text{mean})\cdot\phi$. The PMF is:

$$P(K = k \mid n, \alpha, \beta) = \binom{n}{k} \frac{\Gamma(k + \alpha)}{\Gamma(\alpha)} \frac{\Gamma(n - k + \beta)}{\Gamma(\beta)} \frac{\Gamma(\alpha + \beta)}{\Gamma(n + \alpha + \beta)}.$$

Taking the one-sided limits at fixed finite positive opposite shape:

- **$\alpha \to 0^+$ with finite $\beta > 0$ (`mean = 0`):** For $k = 0$, the
  $\Gamma(\alpha)$ factors cancel identically and
  $P(K = 0) = \frac{\Gamma(n+\beta)\Gamma(\alpha+\beta)}{\Gamma(\beta)\Gamma(n+\alpha+\beta)} \to 1$,
  so $\log P(K = 0) = 0$. For $1 \le k \le n$,
  $\Gamma(k+\alpha)/\Gamma(\alpha) = \alpha(\alpha+1)\cdots(\alpha+k-1) \to 0$,
  so $\log P(K = k) = -\infty$. The limiting distribution is the point mass
  $\mathbf{1}_{k=0}$.
- **$\beta \to 0^+$ with finite $\alpha > 0$ (`mean = 1`):** By symmetry
  ($k \leftrightarrow n - k$, $\alpha \leftrightarrow \beta$), the limiting
  distribution is the point mass $\mathbf{1}_{k=n}$: $\log P(K = n) = 0$, and
  $\log P(K = k) = -\infty$ for $k < n$.
- **Both zero ($\alpha = 0, \beta = 0$), negative shapes ($\alpha < 0$ or
  $\beta < 0$), or non-finite shapes (`NaN`, `±inf`):** Remain out-of-domain
  (`-inf`, `ArgumentOutOfDomain`). When both $\alpha \to 0^+$ and
  $\beta \to 0^+$ simultaneously, the limit depends on the path ratio
  $\alpha / (\alpha + \beta)$ and is not determined by `(0, 0)` alone, so
  `(0, 0)` (which corresponds to `concentration = 0`) must stay rejected.

### Exact boundary gradients

At $k = 0$ and $\alpha > 0$,
$\log P(K = 0 \mid n, \alpha, \beta) = \ln\Gamma(n+\beta) - \ln\Gamma(\beta) + \ln\Gamma(\alpha+\beta) - \ln\Gamma(n+\alpha+\beta)$
has no singularity at $\alpha = 0$ (it is smooth on $[0, \infty)$ for fixed
finite $\beta > 0$). Its exact right-hand partial derivatives at $\alpha = 0^+$
are:

$$\left.\frac{\partial \log P(K = 0)}{\partial \alpha}\right|_{\alpha = 0^+} = \psi(\beta) - \psi(n + \beta) = -\sum_{j=0}^{n-1} \frac{1}{\beta + j}, \qquad \left.\frac{\partial \log P(K = 0)}{\partial \beta}\right|_{\alpha = 0^+} = 0.$$

Symmetrically, at $\beta = 0^+$, finite $\alpha > 0$, and $k = n$:

$$\left.\frac{\partial \log P(K = n)}{\partial \alpha}\right|_{\beta = 0^+} = 0, \qquad \left.\frac{\partial \log P(K = n)}{\partial \beta}\right|_{\beta = 0^+} = \psi(\alpha) - \psi(n + \alpha).$$

At the impossible-outcome boundary points ($\alpha = 0, \beta > 0, k > 0$ and
$\beta = 0, \alpha > 0, k < n$), the log-PMF is $-\infty$, so the gradient is
`(0.0, 0.0)`, matching every other `-inf` floor in `obs_loglik.rs`. For
`n == 0`, the log-PMF is identically `0.0` (when `k == 0`), so the gradient is
`(0.0, 0.0)`.

Under the `(mean, concentration)` sugar ($\alpha = m\phi$, $\beta = (1-m)\phi$),
chaining through these boundary partials at $m = 0, k = 0$ yields
$\partial \log P / \partial m = \phi(\psi(\phi) - \psi(n+\phi))$ and
$\partial \log P / \partial \phi = 0$, matching the right-hand finite difference
as $m \to 0^+$ without discontinuity.

### Lockstep updates across all five runtime arms and `E379`

All five evaluation paths for `BetaBinomial` and the compiler's `E379` check are
updated together so compile-time validation, value, gradient, sampling,
diagnostics, and mean cannot disagree:

1. **`beta_binomial_logpmf`**
   (`rust/crates/sim/src/inference/obs_loglik.rs:582-635`): After the `n == 0`,
   `NaN`, and `k > n` guards:
   - `if alpha == 0.0 && beta > 0.0 && beta.is_finite() { return if k == 0 { 0.0 } else { f64::NEG_INFINITY }; }`
   - `if beta == 0.0 && alpha > 0.0 && alpha.is_finite() { return if k == n { 0.0 } else { f64::NEG_INFINITY }; }`
   - `if alpha <= 0.0 || beta <= 0.0 || !alpha.is_finite() || !beta.is_finite() { return f64::NEG_INFINITY; }`
     (Guarding `!is_finite()` also closes an existing
     `lgamma(inf) - lgamma(inf) = NaN` hazard.)
2. **`beta_binomial_logpmf_grad`**
   (`rust/crates/sim/src/inference/obs_loglik.rs:66-78`): Guard `n == 0.0`
   (`(0.0, 0.0)`), then handle the two one-sided boundary cases above with the
   exact digamma differences for `k == 0` / `k == n` and `(0.0, 0.0)` otherwise;
   guard `!alpha.is_finite() || !beta.is_finite()`.
3. **`try_sample_obs_resolved`**
   (`rust/crates/sim/src/inference/obs_model.rs:1045-1073`): After
   `n_int == 0 => Ok(0.0)`:
   - `if alpha_raw == 0.0 && is_positive_finite(beta_raw) { return Ok(0.0); }`
   - `if beta_raw == 0.0 && is_positive_finite(alpha_raw) { return Ok(n_int as f64); }`
     Both consume zero RNG, matching `Binomial` at `p = 0` and `p = 1`.
4. **`explain_likelihood_neg_inf`**
   (`rust/crates/sim/src/inference/obs_model.rs:383-408`): After `k > n_int`:
   - `if (a == 0.0 && b > 0.0 && b.is_finite() && k != 0) || (b == 0.0 && a > 0.0 && a.is_finite() && k != n_int)`
     returns `NegInfCause::ObservedOutsideSupport { observed }` instead of
     `ArgumentOutOfDomain`. Because
     `ObservedOutsideSupport::is_genuine_zero_weight()` is `true`, a
     `beta_binomial` stream scoring `mean = 0, k > 0` or `mean = 1, k < n` now
     classifies as genuine zero weight (`Collapsed`), matching `binomial`.
5. **`eval_obs_mean_resolved`**
   (`rust/crates/sim/src/inference/obs_model.rs:1188-1195`): Already evaluates
   to `0.0` at `alpha = 0, beta > 0` and `n` at `alpha > 0, beta = 0`.
   Additionally, return `0.0` immediately when `n_val == 0.0` (for both
   `Binomial` and `BetaBinomial`), so a zero-trial row does not return
   `0.0 * NaN = NaN` when a flow ratio hits `0 / 0`.
6. **Compiler `E379` (`ocaml/lib/compiler/expander.ml:10870-10918`):** Change
   `LikBetaBinomial`'s `mean` entry in `probability_args` from open interval
   `(0, 1)` (`pa_open = true`) to closed interval `[0, 1]` (`pa_open = false`),
   matching `binomial`'s `p`. `LikBeta`'s `mean` remains open `(0, 1)` because a
   continuous Beta density is undefined at `0` and `1`. Update
   `check_probability_args`'s detail message, `docs/camdl-language-spec.md`,
   `docs/dev/warning-catalog.md`, `docs/language-changes.md`, and the `E379`
   compiler tests accordingly.

### Note on Stan parity

`obs_loglik.rs:602-630` currently documents rejecting `alpha == 0 || beta == 0`
to match Stan's `check_positive_finite` validator in `beta_binomial_lpmf.hpp`.
Update that comment to document this intentional, narrow departure: on discrete
stochastic backends an exact `0 / positive` or `positive / positive` flow ratio
is a routine boundary realization, not a modeling bug, so the one-sided
point-mass limits match `binomial` while `(0, 0)`, negative, and infinite shapes
continue to return `-inf` / `ArgumentOutOfDomain`. Existing unit test
`obs_loglik.rs:894` (`beta_binomial_logpmf(5, 10, 0.0, 3.0) == -inf`) still
passes because `k = 5 != 0`.

---

## Part 2: Undefined observation kernel diagnostics (stays `Failed`)

### Why an undefined kernel is NOT genuine zero likelihood

When a particle hits `0 / 0` with `n > 0` (whether via `FlowRatio` or via
`FlowBindings` evaluating `adults / (adults + preschool)`), the observation
kernel assigns zero probability to _every_ possible outcome
$k \in \{0, \dots, n\}$: $\sum_{k=0}^n p(k \mid x, \theta) = 0 \ne 1$. That is
fundamentally different from a well-defined boundary distribution such as
`beta_binomial(n = 10, mean = 0, concentration = phi)` scoring `k = 5`, where
$p(\cdot \mid x, \theta) = \delta_0$ sums to $1$ and truthfully assigns
probability $0$ to $k = 5$.

Interpreting an undefined observation kernel as a genuine zero likelihood
(`ReplicateOutcome::Collapsed`, $\hat L = 0$) would silently multiply the
parameter likelihood by
$\Pr_\theta(\text{denominator} > 0 \text{ in every window with } n > 0)$,
introducing an implicit, parameter-dependent likelihood penalty against
parameters that permit quiet windows. Therefore:

- An undefined observation kernel (`0 / 0` with `n > 0`) MUST receive a
  **dedicated, actionable diagnostic**, AND
- MUST remain **`is_genuine_zero_weight() == false`** →
  **`ReplicateOutcome::Failed`** (never automatically interpreted as
  `Collapsed`).

By contrast, on a row with `n = 0, k = 0` and `0 / 0`, `binom_logpmf` and
`beta_binomial_logpmf` define a valid degenerate kernel
($P(K = 0 \mid n = 0) = 1$, $\log p = 0.0$). If an unrelated sibling stream
collapses genuinely at that same union stop, the `n = 0` row's `NaN` projection
must not poison the sibling's `Collapsed` verdict.

### Proposed design (no fabricated probes; `FlowRatio` ≡ `FlowBindings`)

1. **New `NegInfCause` variant
   (`rust/crates/sim/src/inference/obs_attempt.rs`):**
   ```rust
   /// An observation stream over windowed flows (`FlowRatio` or `FlowBindings`)
   /// evaluated a likelihood argument to `NaN` while its referenced flow bin(s)
   /// were zero over the row's window (e.g. `0 / 0` against `n > 0` trials).
   ///
   /// The observation kernel is undefined (not a valid zero-likelihood
   /// realization): `is_genuine_zero_weight()` is `false`, so all-particle
   /// collapse stays `ReplicateOutcome::Failed` rather than introducing an
   /// implicit parameter-dependent penalty for empty windows.
   UndefinedFlowKernel {
       arg: String,
       /// Observed trial count `n` for `binomial` / `beta_binomial`; `None`
       /// for `beta` / `bernoulli`.
       n_trials: Option<u64>,
   },
   ```
   - `NegInfCause::is_genuine_zero_weight(&self)` returns **`false`** for
     `UndefinedFlowKernel { .. }`.
   - `Display` formats:
     - with `n_trials = Some(n)`:
       `"observation kernel undefined: likelihood argument '{arg}' is NaN with zero accumulated flow over the window against n = {n} trials (e.g. 0 / 0; regularize with stream-local flow bindings)"`
     - with `n_trials = None`:
       `"observation kernel undefined: likelihood argument '{arg}' is NaN with zero accumulated flow over the window (e.g. 0 / 0; regularize with stream-local flow bindings)"`.

2. **Exact, probe-free attribution in `MultiStreamObsModel::stream_attempts`
   (`multi_stream_obs.rs:2580-2665`):** Never fabricate a synthetic
   `projected = 0.5` probe. Inspect only the actual particle state and the
   actual guard walk from `explain_likelihood_neg_inf`:
   - Run `explain_likelihood_neg_inf` on the actual
     `(t, projected, obs_flows, observed, aux, params)`.
   - If it returns `NegInfCause::ArgumentNaN { arg }` with `arg != "n"`:
     - For `StreamProjection::FlowRatio { .. }`: if the denominator bin is zero
       (`acc[b.first + 1] == 0`), reclassify to
       `UndefinedFlowKernel { arg, n_trials }`.
     - For `StreamProjection::FlowBindings { .. }`: if all flow bins referenced
       by the stream's `projected` (if `arg` reads `Projected`) and/or by that
       likelihood argument are zero (`acc[b.first + slot] == 0` for every
       referenced slot, with at least one referenced slot), reclassify to the
       exact same `UndefinedFlowKernel { arg, n_trials }`.
   - Because `UndefinedFlowKernel` stays `Failed` (the same `ReplicateOutcome`
     as `ArgumentNaN` and `ArgumentOutOfDomain`), there is zero risk of
     misclassifying an invalid parameter as `Collapsed`, and zero need for any
     synthetic probe.
   - `n_trials` is read directly from the actual `n` expression of `Binomial` /
     `BetaBinomial` when finite and non-negative (`Some(n_int)`), and `None` for
     other families.

3. **Do not let an `n = 0, k = 0` row's `NaN` projection poison an unrelated
   sibling's `Collapsed` verdict:** In
   `FilterCollapse::is_genuine_zero_likelihood` (`particle_filter.rs:141-160`),
   `n_projected_nan` is only a failure on a stream when a particle on that
   stream actually scored `-inf` (or on a stream whose projection was `NaN` on a
   row whose observation kernel was undefined). Specifically, in
   `stream_attempts`, if `scores[si] != f64::NEG_INFINITY` on a `FlowRatio` or
   `FlowBindings` row (e.g. `n = 0, k = 0` where `scores[si] == 0.0` is an
   exact, defined $\delta_0$ kernel), record `n_empty_denominator` / do not
   treat that defined `n = 0` row as an undefined projection failure in
   `is_genuine_zero_likelihood`. When `n > 0` and `scores[si] == -inf`,
   `UndefinedFlowKernel::is_genuine_zero_weight()` is `false`, so the collapse
   is `ReplicateOutcome::Failed`.

---

## Part 3: Eliminating silent `0.0` substitution in `predict` and samplers (#1458)

### Audit of all observation-sampling sites

Searching all callers of `sample_obs_resolved` and `compile_obs_sample_pf`
reveals four sites beyond `simulate --design-from` (which already uses
`compile_obs_try_sample_pf` at `rust/crates/cli/src/obs_emit.rs:888`):

| Site                                                                  | Path                                                                                                                                  | Current behavior on `SampleUndefined`                                                                                           |
| --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `MultiStreamObsModel::sample_streams` (`multi_stream_obs.rs:2452`)    | Fixed-origin `predict` (`forecast_driver.rs`), filtered one-step `predict` (`predict.rs:6154`), ODE prequential (`ode_loglik.rs:126`) | Calls infallible `sample_obs_resolved` → silently returns `0.0`, increments `obs_sample_nan`.                                   |
| Free-forward `predict` (`predict.rs:1456`)                            | Unfiltered posterior predictive simulations                                                                                           | Calls `compile_obs_sample_pf` → silently returns `0.0`.                                                                         |
| Unbound `simulate --obs` / `--obs-dir` (`sim_command.rs:668`)         | Synthetic dataset emission without `--design-from`                                                                                    | Calls `compile_obs_sample_pf` → silently returns `0.0`.                                                                         |
| `observations.<stream>` generated quantities (`cli/src/main.rs:2516`) | Quantities reducing simulated observation series                                                                                      | Calls `compile_obs_sample_pf` → silently returns `0.0`.                                                                         |
| Reactive intervention draws (`sim/src/reactive.rs:259`)               | Forward reactive trigger watching a simulated stream                                                                                  | Calls `sample_obs_resolved` (out of scope for #1458; triggers only support projection-based count streams without aux columns). |

There is also a latent masking bug in one-step `predict`
(`rust/crates/cli/src/fit/predict.rs:6157-6167`):

```rust
let live: Vec<f64> = particles.iter().zip(dead).filter(|(_, &d)| !d).map(|(&y, _)| y).collect();
if live.iter().all(|y| !y.is_finite()) {
    continue;
}
if let Some(y) = live.iter().find(|y| !y.is_finite()) {
    return Err(...);
}
```

Line 6158 assumed `NaN` in `per_stream_samples` meant only "stream not scheduled
at this stop". If `sample_streams` returned `NaN` on `SampleUndefined` and
_every_ live particle at a scheduled stop hit `SampleUndefined`, line 6158 would
silently skip the entire stop instead of reporting the failure.

### Proposed changes (D1(a) approved)

1. **Switch `MultiStreamObsModel::sample_streams` to
   `try_sample_obs_resolved`.** Distinguish `NotScheduled`, `Drawn(f64)`, and
   `Undefined(SampleUndefined)` so `sample_streams` **never** substitutes `0.0`
   and never increments `eval_stats::obs_sample_nan`. Store `f64::NAN` in
   `per_stream_samples` when `NotScheduled` or `Undefined`, and record
   `per_stream_sample_undefined` (or expose `try_sample_streams`) on
   `PrequentialRecord` so callers never conflate `NotScheduled` with `Undefined`
   and can name the exact `SampleUndefined` argument, value, and zero-flow
   cause.
2. **Fix the one-step `predict.rs:6158` check.** Skip unscheduled stops by
   checking
   `obs_model.cell_state(stream_idx, obs_idx) == ObsCellState::NotScheduled`
   rather than `live.iter().all(|y| !y.is_finite())`, so an all-particle
   `SampleUndefined` at a scheduled stop can never be silently skipped.
3. **Fail `predict` loudly on any undefined live-particle draw (D1(a)).** Any
   live particle hitting `SampleUndefined` at a scheduled forecast or one-step
   target aborts `predict` with a structured error naming the draw, stream,
   target time, argument/value, and (for flow streams with zero accumulated
   flow) pointing to stream-local flow bindings for explicit regularization.
4. **Close the sibling silent-`0.0` sites.** Switch free-forward `predict`
   (`predict.rs:1456`), unbound `simulate --obs` (`sim_command.rs:668`), and
   `observations.<stream>` quantity emission (`cli/src/main.rs:2516`) from
   `compile_obs_sample_pf` to `compile_obs_try_sample_pf`, surfacing the same
   structured undefined-draw error (mirroring `obs_emit.rs:903`). Also fail ODE
   prequential (`ode_loglik.rs:126`) on `SampleUndefined` rather than silently
   writing `0.0`.

---

## Part 4: Stream-local accumulated flow bindings (DSL + IR `0.56` → `0.57`)

### Motivating shapes

Allowing an observation block to declare stream-local `let` bindings over
`incidence(...)` solves four real modeling patterns in one general mechanism:

1. **Regularized flow ratios (#1456):**
   ```camdl
   age_prop {
     columns { time : time, n_adu : count, n_tot : count }
     covers = closing_at(time, 7 'days)
     let adults    = incidence(recovery[adu])
     let preschool = incidence(recovery[pre])
     n_adu ~ beta_binomial(
       n = n_tot,
       mean = (adults + tau * p0) / (adults + preschool + tau),
       concentration = phi
     )
   }
   ```
2. **Direct shape-parameter / prior-conjugate likelihoods (no single scalar
   `projected`):**
   ```camdl
   age_prop {
     columns { time : time, n_adu : count, n_tot : count }
     covers = closing_at(time, 7 'days)
     let adults    = incidence(recovery[adu])
     let preschool = incidence(recovery[pre])
     n_adu ~ beta_binomial(n = n_tot, alpha = alpha0 + adults, beta = beta0 + preschool)
   }
   ```
3. **Age-differential reporting and weighted flow sums (subsuming Aggregation
   Semantics Increment B's `WeightedFlowSum` without a separate IR variant):**
   ```camdl
   cases {
     columns { time : time, cases : count }
     covers = closing_at(time, 7 'days)
     let inc[a in age] = incidence(infection[a])
     projected = sum(a in age, rho[a] * inc[a])
     cases ~ neg_binomial(mean = projected, r = k)
   }
   ```
4. **Misclassification / cross-channel mixing across stratified flows:**
   ```camdl
   confirmed {
     columns { time : time, pos : count, tested : count }
     covers = closing_at(time, 7 'days)
     let true_pos  = incidence(onset[pathogen_a])
     let false_pos = incidence(onset[pathogen_b])
     projected = (sens * true_pos + (1 - spec) * false_pos) / (true_pos + false_pos + eps_n)
     pos ~ beta_binomial(n = tested, mean = projected, concentration = phi)
   }
   ```

### Semantic equivalence invariant (`FlowRatio` ≡ `FlowBindings`)

Any two mathematically equivalent observation streams written with
`Projection::FlowRatio` versus `Projection::FlowBindings` — specifically:

- `projected = incidence(a) / (incidence(a) + incidence(b))` (`FlowRatio`),
- `let x = incidence(a); let y = incidence(b); projected = x / (x + y)`
  (`FlowBindings` with `projected`), and
- `let x = incidence(a); let y = incidence(b); k ~ beta_binomial(n = n, mean = x / (x + y), concentration = phi)`
  (`FlowBindings` without `projected`)

MUST have **identical observation semantics** across every evaluation path:

1. **Division by zero in observation expressions never coerces to `0.0` under
   `--allow-degenerate-rates`.** `allow_degenerate_rates` is a transition-rate
   escape hatch only; observation projections and likelihood arguments always
   evaluate `0.0 / 0.0` (and `x / 0.0`) to `f64::NAN`, matching `flow_ratio`, so
   `--allow-degenerate-rates` cannot turn `x / (x + y)` at `(0, 0)` into
   `mean = 0.0`.
2. **Exact boundary proportions (`0 / positive` and `positive / positive`)**
   evaluate identically to `0.0` and `1.0` (scoring `0.0` at `k = 0` / `k = n`
   and `-inf` with `ObservedOutsideSupport` otherwise).
3. **`0 / 0` with `n = 0, k = 0`** scores `0.0` and samples `Ok(0.0)` with zero
   RNG in both forms.
4. **`0 / 0` with `n > 0`** scores `-inf`, produces `UndefinedFlowKernel` with
   `ReplicateOutcome::Failed` in `pfilter`, and fails loudly with
   `SampleUndefined` in `predict` and `simulate --design-from` in both forms.
5. **ODE gradients and PGAS gradients** agree to floating-point precision
   between all three forms.

### Surface grammar and scoping rules (D2(a) approved)

Inside an observation block (`obs_kv` in `ocaml/lib/compiler/parser.mly:1312`),
add:

```menhir
| LET name = IDENT ibs = index_bindings_opt EQ body = expr
```

Because `LET` is already a reserved token (`%token LET`), this adds zero
shift/reduce or reduce/reduce conflicts to Menhir.

Rules enforced in the expander (`ocaml/lib/compiler/expander.ml`):

- **Allowed right-hand side:** Every stream-local `let` binds a unit-weighted
  disjoint flow sum accepted by the existing flow-sum walker: a single
  `incidence(tr)` / `incidence(tr[idx])`, `+` between such terms, or
  `sum(d in dim [where ...], incidence(tr[d]))`.
  - A flow named twice within one binding is `E342` (duplicate flow in union).
  - A `where` guard that prunes every level of a binding is `E351` (empty flow
    binding).
  - Two _different_ `let` bindings in the same stream **may** share a transition
    (e.g., `let part = incidence(a)` and
    `let total = incidence(a) + incidence(b)`), just as numerator and
    denominator may overlap in `FlowRatio`.
  - Any other expression on the RHS of an observation-block `let` (such as a
    weighted `rho * incidence(a)` or a compartment read) is `E341`, whose hint
    explains that observation-local `let` binds a plain `incidence(...)` flow
    sum and weights/expressions go in `projected = ...` or the `~` likelihood.
- **Indexed bindings (`let inc[a in age] = incidence(infection[a])`):** Expanded
  over the index bindings' Cartesian product (sharing the stream's header `env`
  if the stream itself is stratified, e.g. `obs[p in patch]`), producing
  concrete bindings `inc_<level>` and allowing indexed references `inc[a]`
  inside `sum(a in age, ...)` in `projected` and `~`.
- **No shadowing:** A stream-local `let` name cannot collide with `projected`,
  another `let` in the same block (`E122`), a declared column in `columns { }`,
  or a model parameter, constant, compartment, transition, forcing, table, or
  top-level `let`.
- **Scope:** Stream-local flow bindings are in scope inside that stream's
  `projected = ...` expression and its `~` likelihood arguments (excluding
  `Binomial`/`BetaBinomial`'s `n`, which remains data/constant-only — an
  `ObsFlowRef` in `n` is refused at compile time). They are never in scope in
  rates, ODEs, initial conditions, forcings, or quantities.
- **`projected = ...` optionality (D2(a)):** When a stream declares at least one
  flow `let`, `projected = ...` is optional:
  - If omitted, `projected` is absent in IR (`None`), and referencing
    `projected` inside `~` is a compile error naming the missing line.
  - If provided, `projected = <expr>` may reference the stream's flow `let`
    bindings (plus parameters, constants, forcings, tables, and compartments,
    but not data columns), and `~` may reference `projected` and/or the flow
    `let` bindings directly. Writing raw `incidence(...)` in `projected` on a
    stream that already declares flow `let`s is `E341` (bind the flow with `let`
    instead so every bin is declared in one place).
  - Streams with no flow `let`s keep all existing rules unchanged (`projected`
    required; `CumulativeFlow`, `CumulativeFlowSum`, `FlowRatio`, `CurrentPop`,
    `CurrentPopSum`, `DerivedExpr` unchanged; `E352` rate-ratio check
    unchanged).
- **`covers` required:** Any stream with flow `let` bindings is `Interval`
  (`projection_accumulates = true`) and requires `covers = ...` or
  `window_start`/`window_stop` (`E350` without it, never `E348`).
- **Updated `E341` hint:** When a modeler writes a weighted or regularized
  `incidence(...)` expression inline in `projected = ...`, the `E341` hint now
  shows the stream-local `let` pattern directly instead of saying it is
  unsupported.

### IR representation (`ir/VERSION` `0.56` → `0.57`, D3(a) approved)

#### OCaml (`ocaml/lib/ir/ir.ml`) and Rust (`rust/crates/ir`)

1. **New observation-scoped expression node (`expr`):**
   - OCaml: `| ObsFlowRef of string`
   - Rust: `Expr::ObsFlowRef(ObsFlowRefExpr { obs_flow_ref: String })`
   - Wire JSON: `{"obs_flow_ref": "adults"}` (paralleling
     `{"obs_column_ref": "n_tot"}`).
   - Permanent model-hash variant index: `21` (immediately after
     `UnitLiteral = 20` in `rust/crates/ir/src/model_hash/impls.rs:311`).

2. **New `Projection` variant (`observation.rs` / `ir.ml`), keeping
   `FlowRatio`:** Keeping the flow bindings inside a dedicated `Projection`
   variant guarantees `Projection::temporal_kind(&self)` stays total and makes
   an illegal combination (such as an `Instant` `DerivedExpr` carrying flow
   bins, or a `FlowBindings` with empty `bindings`) unrepresentable:
   ```rust
   #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
   pub struct ObsFlowBinding {
       pub name:  String,
       pub flows: Vec<String>,
   }

   pub enum Projection {
       CumulativeFlow(String),
       CurrentPop(String),
       CurrentPopSum(Vec<String>),
       DerivedExpr(Expr),
       CumulativeFlowSum(Vec<String>),
       FlowRatio { numerator: Vec<String>, denominator: Vec<String> },
       /// Named accumulated flow sums over the row's `covers` window,
       /// optionally combined by a scalar `projected` expression.
       FlowBindings {
           bindings: Vec<ObsFlowBinding>,
           #[serde(default, skip_serializing_if = "Option::is_none")]
           projected: Option<Expr>,
       },
   }
   ```
   - Wire JSON:
     `{"flow_bindings": {"bindings": [{"name": "adults", "flows": ["recovery_adu"]}, {"name": "preschool", "flows": ["recovery_pre"]}], "projected": ...}}`
     (`"projected"` omitted when `None`).
   - `Projection::temporal_kind`:
     `FlowBindings { .. } => TemporalKind::Interval`.
   - Permanent model-hash variant index: `6` (immediately after `FlowRatio = 5`
     in `model_hash/impls.rs:685`), hashing `bindings` in declaration order
     (each `name` and `flows`) and `projected`.

3. **Compiler-emitted bin gradients (omitted in JSON when empty):**
   - On `ObservationModel`:
     `#[serde(default, skip_serializing_if = "CompGradMap::is_empty")] pub projection_flow_grad: GradMap`
     holding $\partial \text{projected} / \partial b_j$ for
     `FlowBindings { projected: Some(_), .. }`.
   - On `Diffable` (`rust/crates/ir/src/deriv.rs`, `ocaml/lib/ir/ir.ml:877`):
     `#[serde(default, skip_serializing_if = "GradMap::is_empty")] pub flow_grad: GradMap`
     holding $\partial \text{arg} / \partial b_j$ for any likelihood argument
     that references `ObsFlowRef` directly.
   - Neither `projection_flow_grad` nor `flow_grad` enters the content hash
     (compiler-derived autodiff, matching `projection_state_grad`, `grad`, and
     `proj_grad`), and both are omitted from JSON when empty so existing models
     serialize identically apart from `ir_version`.

### Compiler passes (OCaml)

- **`validate.ml`:** Enforce that `ObsFlowRef name` appears only inside
  `InObservation obs.name` and names a binding in `obs.projection`'s
  `FlowBindings.bindings`; enforce `bindings <> []`, unique binding names,
  non-empty transition lists, every transition exists in `m.transitions`,
  disjoint flows within each binding (`DuplicateFlowInUnion`), and no
  `Projected` node in `obs.likelihood` when `projected = None`. Mirror these
  checks in `rust/crates/ir`.
- **`constant_fold.ml` & `licm.ml`:** Treat `ObsFlowRef` identically to
  `Projected` and `ObsColumnRef` — non-constant, non-hoistable into
  `per_eval_bindings`. Fold `projected = Some e` inside `FlowBindings` and fold
  `projection_flow_grad` / `flow_grad` expressions.
- **`dimcheck.ml` & `dim_sites.ml`:**
  - Every `ObsFlowRef _` has dimension `population` (event count over the
    window). In `(adults + tau * p0) / (adults + preschool + tau)`, `adults` and
    `preschool` are `population`, `p0` is dimensionless, `tau` is required to be
    `population` (e.g. `tau : count` or `tau : positive dim P`), and the
    quotient is dimensionless, satisfying `beta_binomial`'s `mean` obligation.
  - For `FlowBindings { projected = Some e; _ }`, `dim_sites.ml` emits
    `Defines (K_stream name)` on `e`, exactly as for `DerivedExpr e`.
  - For `FlowBindings { projected = None; _ }`, no `Defines (K_stream name)`
    equation is emitted on a nonexistent projection; if a quantity references
    `observations.<name>`, `K_stream name` takes the scored column's dimension.
- **`autodiff.ml`:**
  - Add `| WrtObsFlow of string` to `wrt`:
    - `ObsFlowRef n -> if n = target then Known (Const 1.0) else Known (Const 0.0)`.
    - Every other leaf (`Projected`, `Pop`, `Param`, `Const`, `ObsColumnRef`,
      etc.) differentiates to `Const 0.0`.
    - Nonsmooth ops (`Floor`, `Ceil`, `Abs`, `Min`, `Max`, `Mod`, `Cond` whose
      predicate mentions `target`) produce `Omitted` / `DEUnsupported`, matching
      `WrtProjected` and `WrtPop`.
  - Under `WrtParam _`, `WrtPop _`, and `WrtProjected`:
    `ObsFlowRef _ -> Known (Const 0.0)`.
  - `differentiate_projection`: for
    `FlowBindings { bindings; projected = Some e }`, emit
    `projection_state_grad` (`WrtPop`) and `projection_flow_grad`
    (`WrtObsFlow b.ofb_name` for each binding `b`).
  - `inline_projection`: for `FlowBindings { projected = Some e; _ }`, inline
    `e` for `Projected` before `WrtParam` differentiation (same as
    `DerivedExpr e`), so `mean = projected` with
    `projected = (adults + tau * p0) / (adults + preschool + tau)` picks up
    $\partial \text{mean}/\partial \tau$ and
    $\partial \text{mean}/\partial p_0$.
  - `differentiate_diffable`: compute `flow_grad` by differentiating `d.expr`
    (un-inlined) w.r.t. `WrtObsFlow b.ofb_name` for each binding `b`. Because
    `d.expr` is not inlined when computing `flow_grad`, the total derivative of
    any likelihood argument $a(\theta, x, \text{proj}, b)$ decomposes cleanly
    with zero double-counting across all three usage styles (direct `ObsFlowRef`
    without `projected`, `projected` alone, or a hybrid referencing both):
    $$\frac{da}{d\theta_k} = \underbrace{\left.\frac{\partial a}{\partial \theta_k}\right|_{b,x} + \frac{\partial a}{\partial \text{proj}}\left.\frac{\partial \text{proj}}{\partial \theta_k}\right|_{b,x}}_{\texttt{d.grad}} + \sum_j \left(\underbrace{\left.\frac{\partial a}{\partial b_j}\right|_{\text{proj}}}_{\texttt{d.flow\_grad}[b_j]} + \underbrace{\frac{\partial a}{\partial \text{proj}}}_{\texttt{d.proj\_grad}}\cdot\underbrace{\frac{\partial \text{proj}}{\partial b_j}}_{\texttt{proj\_flow\_grad}[b_j]}\right)\frac{\partial b_j}{\partial \theta_k} + \sum_c \frac{\partial a}{\partial \text{proj}}\frac{\partial \text{proj}}{\partial x_c}\frac{\partial x_c}{\partial \theta_k}.$$
- **`lint.ml` (`L404`):** Add `KFlowBindings` to `projection_key`,
  canonicalising each binding's flow list sorted and alpha-normalising
  `ObsFlowRef` names in `projected` (or `None`) to their canonical flow set so
  two streams scoring the same quantity under different local names are still
  caught, while a ratio stream and a total-count stream over its denominator do
  not collide.
- **`declared_emit.ml` & `time_census.ml`:** Handle `oflow_lets` on `obs_decl`.

### Runtime (Rust `crates/sim` & `crates/cli`)

1. **Strict, non-defaulting flow-binding evaluation (`propensity.rs`,
   `resolved_expr.rs`):**
   - Add `pub obs_flows: Option<&'a [f64]>` and `pub in_observation: bool` to
     `EvalCtx<'a>` (`None` / `false` everywhere outside observation evaluation).
   - Add `ResolvedExpr::ObsFlowRef(usize)` (local 0-based binding slot resolved
     once against the stream's `bindings` slice inside `ResolveCtx`).
   - **No silent zero default for missing flow contexts:**
     - In `eval_resolved`, `ResolvedExpr::ObsFlowRef(slot)` **never** falls back
       to `0.0`: if `ctx.obs_flows` is `None` or `*slot >= flows.len()`, it
       panics immediately with an explicit invariant message naming the missing
       observation flow context / out-of-bounds slot.
     - In `eval_expr` (`propensity.rs`), `Expr::ObsFlowRef` returns
       `Err(SimError::Validation(...))` when `ctx.obs_flows` is absent or the
       binding name is missing.
     - `flat_eval` (used only for transition propensities) rejects `ObsFlowRef`
       explicitly.
   - **No `--allow-degenerate-rates` coercion in observation expressions:** When
     `ctx.in_observation` is `true`, `BinOp::Div` with `b == 0.0` always returns
     `f64::NAN`, never `0.0`, guaranteeing `FlowRatio` ≡ `FlowBindings`.

2. **Multi-bin accumulation (`multi_stream_obs.rs`):**
   - Add
     `StreamProjection::FlowBindings { bindings: Vec<(String, Vec<usize>)>, projected: Option<ResolvedExpr> }`
     with `temporal_kind() == TemporalKind::Interval`.
   - `MultiStreamObsModel::new` registers `bindings.len()` consecutive
     `IntervalSlot`s sharing the stream's `reset_at_union` and stores
     `BinRange { first, len: bindings.len() }` in `stream_bins[si]`. All
     existing bin folding and resetting (`fold_into_acc`,
     `fold_into_acc_real_blocks`, `reset_due_acc`) work unchanged.
   - `incidence_streams()` names each bin `<stream>_<binding_name>`.
   - **PGAS restart checkpoint alignment (`forecast_driver.rs:746-747`):**
     Replace the hardcoded `_numerator`/`_denominator` suffix check with
     `obs_model.stream_slot_names(t.stream)` so `--state-source fit` enforces
     mid-period bin-alignment identically for `FlowBindings` streams.

3. **Scoring, sampling, diagnostics, and gradients (`obs_model.rs`,
   `multi_stream_obs.rs`, `gradient_capability.rs`):**
   - Thread `obs_flows: &[f64]` into `eval_likelihood_resolved*`,
     `eval_likelihood_resolved_grad*`, `dlogp_dprojected`, `dlogp_dobs_flow`,
     `try_sample_obs_resolved`, `eval_obs_mean_resolved`, and
     `explain_likelihood_neg_inf`. Pass `projected: None` (never a fabricated
     `0.0`) when `FlowBindings.projected` is `None`.
   - **PGAS (`pgas_grad.rs`):** Given a fixed latent trajectory, the accumulated
     bins are fixed, so `eval_likelihood_resolved_grad` evaluates `d.grad` with
     `obs_flows` populated from `acc[b.first .. b.first + b.len]`.
   - **ODE gradients (`ode_loglik_and_grad` in `multi_stream_obs.rs:2747`):**
     Pass `obs_flows = &acc[b.first .. b.first + b.len]` directly (zero copy).
     Add Factor 1 (`eval_likelihood_resolved_grad_with_override`), Factor 2a
     (when `projected = Some(_)`, chaining `projection_flow_grad` through
     `acc_sens` and `projection_state_grad` through `state_sens`), and Factor 2b
     (for each bin `j` with non-empty `flow_grad` in `s.resolved`,
     `grad[k] += dlogp_dobs_flow(j) * acc_sens[(b.first + j) * d + k]`).
   - **Gradient capability gate (`gradient_capability.rs:434-505`):**
     - Refuse `DerivEntry::Unsupported` in `projection_flow_grad`,
       `projection_state_grad` (when `FlowBindings { projected: Some(_), .. }`),
       and every `Diffable.flow_grad`.
     - Refuse `expr_references_obs_flow(n)` on `Binomial`/`BetaBinomial`'s `n`.
     - Refuse a `FlowBindings` likelihood argument that reads a compartment
       (`Pop`/`PopSum`) directly without going through `projected` on ODE
       gradient paths, since `Diffable` carries no `state_grad`.
   - **`StreamAttempt` when `projected = None`:** When a `FlowBindings` stream
     omits `projected`, `stream_attempts` reports `projected_max = None`,
     `projected_median = None` (without incrementing `n_projected_nan`), so a
     genuine zero-weight collapse (`ObservedOutsideSupport`) still classifies as
     `Collapsed` while an undefined `0 / 0` kernel produces
     `UndefinedFlowKernel` → `Failed`.

4. **Trajectory projection, emission, and `--projected-out` (`cli/src/main.rs`,
   `obs_emit.rs`, `predict.rs`):**
   - Add a `project_stream_rows` helper returning both
     `projected: Option<Vec<f64>>` and `flow_bindings: Vec<(String, Vec<f64>)>`
     (each binding computed via `incidence_over_rows`, and
     `projected = Some(expr)` evaluated with those binding values and snapshot
     state at each row).
   - Extend `compile_obs_try_sample_pf`, `compile_obs_mean_pf`, and
     `compile_obs_loglik_pf` to accept `obs_flows: &[f64]` (empty `&[]` for
     non-`FlowBindings` streams), so `simulate --design-from`, `simulate --obs`,
     free-forward `predict`, and `observations.<stream>` quantities all evaluate
     `ObsFlowRef` streams through the exact same likelihood code as `pfilter`.
   - For `simulate --projected-out` (`obs_emit.rs:941`, D2(a)): when a
     `FlowBindings` stream declares `projected = ...`, write the single
     `projected` column as today; when it omits `projected = ...`, write the
     temporal columns followed by one column per declared flow binding
     (`<binding_name>`).

### Cache invalidation and `ir/VERSION` impact (verified)

Verified against `rust/crates/cli/src/camdl_store.rs`,
`rust/crates/cli/src/version.rs`, `rust/crates/cli/src/engine_fingerprint.rs`,
and `rust/crates/cli/src/util.rs`:

- **Runtime-only changes (Parts 1–3):** Every run store entry (fits,
  simulations, pfilters, profiles) includes
  `camdl_store::Engine { build: ENGINE_ID, env }` (`camdl_store.rs:38-42`), and
  `predict` stamps `engine_version = ENGINE_ID` (`predict.rs:5576`). `ENGINE_ID`
  (`engine_fingerprint.rs`, wired by `cli/build.rs`) digests the git commit plus
  uncommitted changes to every workspace crate's `src/`, `Cargo.toml`,
  `build.rs`, `Cargo.lock`, and `ir/VERSION`. Therefore **edits in
  `rust/crates/sim` and `rust/crates/cli` automatically invalidate the run store
  on every commit and dirty build — no prior stored result can be reused across
  Parts 1–3**.
- **Compiler `E379` change (Part 1) and IR bump (Part 4):** The compiled-IR
  cache (`cli/src/util.rs:624-632, 1217`) keys on
  `ir_cache_key(content, model_name, camdlc_identity, IR_VERSION, fold, licm, needs_state_grad)`,
  where `camdlc_identity` folds `GIT_HASH`, canonical `camdlc` path, file size,
  and nanosecond `mtime`. Rebuilding `camdlc` after `E379` changes `mtime` /
  size / `GIT_HASH`, and Part 4 bumps `ir/VERSION` from **`0.56` to `0.57`**
  (checked both in the cache key and by `entry_ir_version_matches`). No stale
  compiled IR can be served.
- **What the `0.56` → `0.57` bump invalidates:** Every committed golden fixture
  changes by `"ir_version": "0.57"` (plus new golden fixtures for
  `FlowBindings`), existing `observations` JSON stays unchanged because
  `projection_flow_grad` and `flow_grad` are omitted when empty, existing
  `Projection` (`0..=5`) and `Expr` (`0..=20`) hash indices are untouched
  (`FlowBindings = 6`, `ObsFlowRef = 21`), and prior `0.56` stored runs remain
  as a distinct lineage.

---

## Implementation sequence

1. **Commit 1 (Part 1 — `beta_binomial` boundaries + `E379`):** Exact
   `beta_binomial` boundary limits across all five Rust runtime arms
   (`obs_loglik.rs`, `obs_model.rs`), OCaml `E379` closed `[0, 1]` update
   (`expander.ml`), docs (`camdl-language-spec.md`, `warning-catalog.md`,
   `language-changes.md`), and unit + FD gradient + OCaml tests.
2. **Commit 2 (Part 2 — undefined flow kernel diagnostics):**
   `NegInfCause::UndefinedFlowKernel` (`is_genuine_zero_weight() == false`,
   stays `ReplicateOutcome::Failed`), probe-free attribution in
   `stream_attempts`, `n = 0` row non-poisoning on sibling collapse, and
   `pfilter` tests.
3. **Commit 3 (Part 3 — #1458 `predict` & samplers):** Switch
   `MultiStreamObsModel::sample_streams` and sibling samplers (`predict.rs`,
   `sim_command.rs`, `main.rs`, `ode_loglik.rs`) to `try_sample_obs_resolved`,
   fix `predict.rs:6158`, fail loudly on any undefined live-particle draw
   (D1(a)), and add forecast/one-step/free-forward tests.
4. **Commit 4 (Part 4 — DSL + IR `0.56` → `0.57`):** Atomic OCaml compiler +
   IR + Rust IR + runtime + CLI + schema + golden update for stream-local
   accumulated flow bindings (D2(a), D3(a)), strict non-defaulting flow context,
   `FlowRatio` ≡ `FlowBindings` equivalence tests, plus spec/docs updates.
5. **Commit 5 (#1457):** Fixed-point `predict` `PlugIn` default and checkpointed
   multi-origin rolling forecasts.

---

## Verification matrix

Every test is written red before green and asserts on exact numbers, IR shapes,
or structured outcomes:

| Area                                                      | Verification                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| --------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Part 1 (`beta_binomial` boundaries & `E379`)**          | Rust unit tests in `obs_loglik.rs` and `obs_model.rs`: `(alpha=0, beta>0)` gives `0.0` at `k=0`, `-inf` at `k>0`, `ObservedOutsideSupport`, `try_sample == Ok(0.0)` with zero RNG consumption, `mean == 0.0`, and `grad` matches right-hand FD to `< 1e-6`; symmetric checks for `(alpha>0, beta=0, k=n)`; `(0, 0)`, negative, and `±inf` shapes remain `-inf` / `ArgumentOutOfDomain` / `Err(SampleUndefined)` / `(0, 0)`. OCaml tests: `beta_binomial` accepts constant `mean = 0` and `mean = 1`, rejects `-0.1` / `1.1`; `beta` still rejects `0` and `1` with `E379`.                                                                                                                                                                                |
| **Part 2 (undefined flow kernel diagnostics)**            | Chain-binomial `FlowRatio` hitting all-particle `0 / 0` with `n > 0` → `ReplicateOutcome::Failed` (NOT `Collapsed`) with `UndefinedFlowKernel { arg, n_trials: Some(n) }` naming stream, time, `n`, and zero flow. Negative controls: `FlowRatio` with `concentration = -1` stays `Failed`; `DerivedExpr` `0 / 0` stays `Failed` (`ArgumentNaN`); sibling genuine collapse beside a `FlowRatio` row with `n = 0, k = 0` and `0 / 0` classifies as `Collapsed`.                                                                                                                                                                                                                                                                                            |
| **Part 3 (#1458 `predict` & samplers)**                   | Fixed-origin `predict`, one-step `predict` (both partial and all-particle `0 / 0`), free-forward `predict`, ODE prequential, and unbound `simulate --obs` on an unregularized `FlowRatio` hitting `0 / 0` with `n > 0` never emit fabricated `0.0` and fail loudly per D1(a); `n = 0` still emits `0.0` cleanly.                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| **Part 4 (OCaml lowering & validation)**                  | Unindexed `let`, multi-flow union `let`, indexed `let inc[a in age] = incidence(tr[a])`, stratified stream header + `let`, Form 1 (with `projected`) and Form 2 (without `projected`), multi-arg `alpha = alpha0 + adults, beta = beta0 + preschool`. Rejections: E341, E342, E351, E350, E122, shadowing, `ObsFlowRef` in `n`, `projected` referenced when omitted, `ObsFlowRef` outside observation stream in `validate.ml`, `dimcheck` catching dimensionless `tau` added to `adults` and passing `tau : count`, `L404` catching renamed duplicate streams without false-positiving on ratio + total-count pairs.                                                                                                                                      |
| **Part 4 (Rust scoring, equivalence, safety, gradients)** | **Equivalence test:** identical model written as `FlowRatio`, `FlowBindings` with `projected`, and `FlowBindings` without `projected` produces bit-identical log-likelihoods, identical ODE/PGAS gradients, identical `ReplicateOutcome::Failed` + `UndefinedFlowKernel` on `0 / 0` with `n > 0`, identical `0.0` on `n = 0`, and identical `NaN` even under `--allow-degenerate-rates`. **Missing flow context test:** evaluating `ObsFlowRef` with `obs_flows: None` or out-of-bounds panics in `eval_resolved` and returns `Err` in `eval_expr` (never `0.0`). Full backend × method coverage (chain-binomial/Gillespie/ODE × pfilter/IF2/PMMH/PGAS/NUTS/L-BFGS/simulate/`--projected-out` D2(a)/predict + `--state-source fit` checkpoint alignment). |
| **End-to-end gate**                                       | `make update-golden` (existing goldens differ only in `ir_version: "0.57"`), `cargo clippy` two-pass lint, and full `make test`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
