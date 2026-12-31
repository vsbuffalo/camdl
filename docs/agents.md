# Agents using camdl

Orientation for an AI coding agent helping someone build and fit models with
camdl. Read it once at the start of a session — it's denser than a tutorial and
covers what you can't infer from a `.camdl` file alone. Surfaced offline and
version-matched via `camdl docs agents`.

This is about _using_ camdl — writing models, fitting them, reading diagnostics.
It is **not** about developing camdl itself (the OCaml compiler, the Rust
runtime); that lives in the source tree's `CLAUDE.md` and you do not need it to
build models.

---

## What camdl is

A **DSL plus runtime for stochastic compartmental epidemic models**. You write
the math (compartments, transitions, rate laws, observations); a compiler
expands it into a flat IR; a runtime simulates and fits.

Think of it as the lineage of:

| Tool      | Compiler-DSL? | Stochastic? | Inference?           | Closest analogue                              |
| --------- | ------------- | ----------- | -------------------- | --------------------------------------------- |
| **Stan**  | Yes           | Latent      | NUTS HMC             | Probabilistic-programming DSL with autodiff   |
| **odin**  | Yes           | ODE-only    | External fitting     | Compartmental ODE DSL in R                    |
| **pomp**  | No (R+C)      | Yes         | IF2, PMMH, particle  | Hand-coded SSA + obs models in R              |
| **camdl** | Yes (OCaml)   | Yes         | IF2, PGAS+NUTS, PMMH | DSL + stochastic runtime + autodiff inference |

Models in pretraining data: **lots of Stan and pomp, very little camdl.** When
in doubt, analogize from pomp (closest in problem domain) or Stan (closest in
DSL philosophy), then verify against the camdl spec.

---

## Mental model in one paragraph

A camdl model is a flat declaration: `compartments { ... }`,
`transitions { ... }`, `observations { ... }`, optionally
`dimensions { ... } + stratify(...)` for expansion,
`interventions { ... } / events { ... }` for scheduled state changes. The OCaml
compiler (`camdlc`) reads the `.camdl` file, dim-checks every expression,
expands stratification at compile time, emits source-to-source gradients for
every rate, and serialises the result as a versioned IR JSON envelope. The Rust
runtime (`camdl`) consumes that IR and runs simulation backends (Gillespie,
chain-binomial, ODE) plus inference algorithms (particle filter, IF2, PGAS+NUTS,
PMMH). Parameter values are supplied at runtime — the model file is
parameter-free.

---

## Canonical workflow

`camdl docs workflow` is the authoritative, command-verified runbook — read it
for the full sequence, the diagnostics table, and the guardrails. In one line:

```
check -> simulate (sanity) -> synthetic recovery -> choose a method
      -> write fit.toml -> fit run -> fit summary -> read diagnostics
      -> refine priors -> camdl predict (predicted-vs-observed) -> validate
```

The predicted-vs-observed step is **one verb, not a hand-rolled pipeline**:
`camdl predict @fit --stream <name>` resolves the fit's posterior draws and
writes a tidy `predictive/<stream>.tsv` (`q05…q95` ribbon + typed
`condition`/`treatment` columns, a `role` column saying whether the fit
`trained` on each row or `held_out` it, the fit's `fit_rhat_max`/`fit_ess_min`
stamp, and the per-row `rhat_mean`/`rhat_pred` convergence channels — act on
`rhat_mean`, which observation noise cannot dilute) and `observed/<stream>.tsv`
under the run directory. Join the two on `(time, <dims>)` and plot — do not glob
the run store for `trace.tsv`, re-inject fixed params, shell `simulate --draws`,
and pivot/quantile by hand; that reconstruction is exactly what this verb owns.
Omit `--condition` for every prediction that applies: free-forward (`condition`
`none`) and one-step (`filter`) on chain-binomial, free-forward alone on ODE. A
held-out row is predicted one step ahead only when the prediction is given it:
`camdl predict @fit --condition filter --data STREAM=FILE` with the file the fit
was given, then `camdl score` on that prediction.

Two reflexes it drills (and you should not import elsewhere): a failing
convergence gate is _information_, not a thing to tune away; and `Â` (IF2
chain-agreement) is not `R̂` (posterior mixing). The _why_ behind the procedure —
identifiability, what priors are for — is `camdl docs concepts`.

---

## When to stop and ask the human

camdl outputs feed real public-health decisions. The asymmetry matters: a fit
that takes an extra day because the agent paused for confirmation costs roughly
nothing; a posterior that's silently miscalibrated because the agent bypassed an
error costs much more. Default to pausing.

**Always pause and ask before:**

- **Reaching for an escape-hatch flag** (`--allow-degenerate-rates`,
  `CAMDL_SKIP_VERSION_CHECK=1`, `--no-nuts`, `--force` on a fit re-run). Each of
  these bypasses a check that exists for a reason. If a flag is the obvious fix
  to make an error go away, that's the signal to stop.
- **Loosening a convergence gate** because a fit failed it, or starting a
  posterior from an unconverged fit with `--allow-nonconverged-source`. The gate
  exists to fail loudly rather than pass a bad fit through. The right move when
  it fires is to diagnose _why_ (widen bounds? more chains? more iterations?),
  not lower the threshold.
- **Choosing prior shape for a parameter you don't have domain context for.**
  Picking `Normal(0, 1)` "to make PGAS run" is the worst-case communication
  failure the audit's C4 fix was designed to prevent. Priors show up in the
  posterior. If the model author's prior intent isn't documented, ask.
- **Anything that publishes / shares a fit hash** as a result. Before a fit's
  output goes into a paper, brief, or policy artefact, a human should sign off
  on the diagnostics, the priors, and the model assumptions.

**Flag and proceed (don't block, but surface):**

- **Diagnostics fired in `camdl fit summary`.** Report which fired (R̂,
  ParamNearBound, DivergentTransitions, etc.), with the interpretation from the
  diagnostics table below. Don't decide unilaterally that "R̂ = 1.12 is fine."
- **An `eval-stats summary` at the end of a run** with a `div_by_zero`,
  `pow_nan_inf` or `unop_nan` line. An expression evaluated an operation with no
  defined value that many times (see "`eval-stats` summary" below). Even when
  per-particle recovery handled it, show the user the counts and decide whether
  the model needs a `cond` guard.
- **Profile likelihood non-monotonicity** or wide CIs from `camdl profile`.
  Identifiability problems are model-design issues, not fitting bugs.
- **A scatter of log-likelihoods over a parameter design.** Agent vision is
  unreliable on scatter geometry — what looks like a "clear basin" or a "ridge"
  or "bound pinning" to an agent is often partially wrong about location,
  extent, or whether multiple basins are present. Surface the plot's path and a
  one-line summary ("my read is X but please confirm before I start the fit from
  it"), and don't act on it unilaterally. The table of log-likelihoods is
  reliable for the highest-scoring points; the geometry interpretation is not.
- **External-oracle disagreements**: if a model is meant to reproduce a
  published result (He et al. 2010 measles, K-McK final-size, etc.) and the
  numbers don't match within the expected tolerance, surface immediately rather
  than tweaking until they match.

When a bug looks like a camdl defect (not a modeling mistake) and you can't
resolve it, **package a minimal reproducible example** for the maintainer rather
than guessing: `camdl mre fit fit.toml` bundles the model, its compile-time
`read()` files, the data, and the config into one tarball. See `camdl docs mre`
(includes `--no-data` for sensitive data).

**Safe to do autonomously:**

- Run `camdl check`, `camdl simulate`, `camdl design lhs`, `camdl pfilter`,
  `camdl fit run` (a single method, not committing the fit dir),
  `camdl fit
  summary`, `camdl predict`, `camdl list`, `camdl show`,
  `camdl fit diff`.
- Edit a `.camdl` model file in response to a compile error from the error table
  (typo fix, missing declaration, dim-correction).
- Respond to `ParamNearBound` (IF2 only): first check whether the bound is a
  physical boundary, model misspecification/compensation, or an artificial
  search box (`camdl docs diagnosing-fits`, §6). Only widen artificial boxes —
  relax a _narrowed_ `fit.toml` bound back toward the model's declared domain,
  or widen the domain in the **model** itself (a `fit.toml` bound may only
  narrow the model, never widen past it; use `[estimate.<p>] starts = [lo, hi]`
  when you want a start box without a search wall). Add a missing
  `[estimate.X.prior]` block (asking what shape the user wants if not obvious).
- Add `Cond` guards to rate expressions in response to
  `NumericalCollapse{DivByZero}` (this is the _correct_ fix, not a bypass).
- Run `make build && make install` after pulling.

**The general principle:** agents are good at running the workflow; humans are
needed for _modeling decisions_ and _interpreting calibration_. Calibration is
the half of compartmental modelling that's actually identifiability and
prior-belief judgement, not engineering. Don't pretend otherwise to "make
progress."

---

## Error → cause → fix table

Compile-time errors (from `camdlc`):

> If a construct looks correct but still errors — especially a bare `E001`
> syntax error on a forcing, a block keyword, or a likelihood — the **DSL may
> have changed since the model (or doc) was written**. Check
> `camdl docs
> language-changes` for the migration (old → new) before "fixing"
> the model.

| Code                                                    | What it says                                                     | What it usually means                                                                                        | What to do                                                                                                                                  |
| ------------------------------------------------------- | ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `E100`                                                  | undeclared name 'X'                                              | Typo, or use of a name not declared in compartments/parameters/let                                           | Add the declaration. Don't introduce a new symbol just to make the error go away.                                                           |
| `E107`                                                  | ambiguous unit literal after '/'                                 | `20 / 100_000 'per_year` — unit binds to the adjacent number                                                 | Parenthesise: `(20 / 100_000) 'per_year`, or pre-compute a single literal.                                                                  |
| `E398`                                                  | an index expects `level(D)` but the variable has type `level(E)` | A binder over one dimension fills a slot of another; matching level names do not make them the same          | Bind over the slot's dimension, or declare a `level(D)` table from `E` to `D` and index with its lookup. Don't rename levels to silence it. |
| `E399`                                                  | `consecutive(D)` or `advance(D)` requires an ordered dimension   | `D` is read from a file without `order_by`                                                                   | Add `order_by = "col"` naming a numeric column that orders the levels. Don't sort the file: row order is never used as an order.            |
| `E383`                                                  | blank or duplicate column header in a data file                  | A CSV exported with an unnamed row-number column, or a repeated name                                         | Export without row names (`row.names = FALSE` in R, `index = False` in pandas), or name the column.                                         |
| `E300`                                                  | transition rate has wrong dimension                              | Per-capita rate where population-level was needed (or vice versa)                                            | The rate must have dim `P·T⁻¹` (population per time). If you have a per-capita rate `T⁻¹`, multiply by `S` (the source pop).                |
| `E302`                                                  | dimension mismatch in addition                                   | Adding incompatible quantities                                                                               | Check units of both sides; usually a missing `* N` or `/ N`.                                                                                |
| `E300` with "the conflicting requirement comes from: …" | one parameter needs two dimensions                               | The same parameter is used as a rate in one place and a count (say) in another; the note names the other use | Decide which use is right and fix the other one; don't add a second parameter to silence it.                                                |
| `E316`                                                  | a prior argument's unit literal has the wrong dimension          | A unit on a log-scale argument (`log_normal(mu = -2 'per_day)`) or on the wrong argument                     | Write `mu = log(0.2 'per_day)` for a median with a unit; bare numbers are in model units.                                                   |
| `L401`                                                  | rate expression `(1 - exp(-rate * 1 'days))` not dt-invariant    | Discretization-correction shape that's only correct at dt=1 day                                              | Use the `dt` primitive: `(1 - exp(-rate * dt))/dt` — invariant across integrator steps.                                                     |

Run-time errors from `camdl simulate` / `pfilter` / `fit`:

| Error                                                                             | What it usually means                                                                                                                                                | What to do                                                                                                                                                                                                              |
| --------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `IR version mismatch`                                                             | Stale `camdlc` binary vs `camdl` binary. The IR envelope's `ir_version` doesn't match what the runtime expects.                                                      | `make build && make install`. The runtime checks the on-PATH `camdlc` hash against its own.                                                                                                                             |
| `SimError::NumericalCollapse { kind: DivByZero }`                                 | A rate expression hit `0/0` or similar (e.g. `beta * I[a] / N_local[a]` when stratum `a` is empty)                                                                   | Add a `Cond` guard: `cond(N_local[a] > 0, beta * I[a] / N_local[a], 0)`. **Do not** reach for `--allow-degenerate-rates` unless you've decided the silent-zero is the modeling intent.                                  |
| `SimError::NumericalCollapse { kind: PowNanInf / SqrtNegative }`                  | Negative base raised to fractional power, or sqrt of negative                                                                                                        | Domain bug in the rate expression. Add a guard or fix the formula.                                                                                                                                                      |
| `SimError::NumericalCollapse { kind: LogNonPositive }`                            | `log` of zero or of a negative number                                                                                                                                | Domain bug in the rate expression. Add a guard or fix the formula.                                                                                                                                                      |
| `SimError::NumericalCollapse { kind: ModByZero }`                                 | A modulus whose divisor is zero                                                                                                                                      | Add a `cond` guard on the divisor, as for `DivByZero`.                                                                                                                                                                  |
| `SimError::NumericalCollapse { kind: UnOpNan }`                                   | Another function returned NaN (`sin` of an infinite argument), or the overdispersion of a transition is not finite                                                   | Find the argument that overflows or is undefined and guard it.                                                                                                                                                          |
| `SimError::NumericalCollapse { kind: NonFiniteRate }`                             | A rate is infinite or NaN although no single operation in it is undefined, usually an overflow such as `exp` of a large argument                                     | Bound the argument, or rewrite the rate so it stays finite.                                                                                                                                                             |
| `SimError::NegativeCount { cause: InitialState }`                                 | A compartment's starting value is negative at these parameters, and its `init {}` entry is a function of the parameters alone, e.g. `S = N - I0` with `I0 > N`       | Constrain the parameters (bounds or priors so that `I0 <= N`). During `fit`, every particle starts there, so the parameters get `−Inf` log-likelihood and are rejected; the fit continues.                              |
| `SimError::NegativeCount { cause: InitialStateDrawn }`                            | A random initial law produced a negative starting count, e.g. `S = N - I` after `I ~ poisson(...)` drew more than `N`                                                | Write the init so it cannot go negative, e.g. `I ~ binomial(n = N, p = ...)`. This stops `fit` and `pfilter` too: rejecting only those particles would condition the fit on the draw.                                   |
| `transition 'X' consumes 2 units of S per firing; the chain-binomial backend ...` | A transition removes more than one member of a compartment per firing (`S + S --> D`); chain-binomial draws individuals one at a time and refuses it before any step | Simulate on `--backend gillespie` (which fires it only while `S >= 2`), fit on `ode`, or restructure the transition so each firing removes one member.                                                                  |
| `SimError::SimulatorInvariant`                                                    | A guarantee the simulator makes was broken (today: the transition stage left a compartment negative)                                                                 | This is a camdl bug, not a model problem: report it with the model and the command. It stops the run under inference too.                                                                                               |
| `SimError::NegativeCount { cause: InterventionNegative }`                         | An event or intervention left a compartment negative, e.g. a `set` to a negative value                                                                               | Fix the action's value; this stops the run on every backend, including under inference.                                                                                                                                 |
| `SimError::NegativeCount { cause: InterventionAddNegative }`                      | An `Action::Add` expression resolved to a negative value                                                                                                             | Config bug. There's no inference scenario where `Add` should remove individuals. Fix the expression or use `transfer` instead of `add`.                                                                                 |
| `SimError::NegativeCount { cause: InterventionTransferNegative }`                 | A plain `transfer(count = ...)` resolved to a negative count, e.g. a parameter that is negative at these parameters                                                  | Config bug: a negative count would move people from the destination back to the source. Fix the expression, or write the transfer in the other direction.                                                               |
| `requires capabilities: TIME_VARYING_RATES` (on gillespie)                        | A rate reads `t`, a forcing or a real compartment, so it changes between events; Gillespie's waiting-time draw is exact only for constant rates                      | Use `--backend chain-binomial` or `--backend ode`. Replacing the forcing with a constant to make Gillespie run changes the model.                                                                                       |
| `requires capabilities: BALANCE` (on gillespie/ode)                               | Model uses `balance { ... }`; only chain-binomial supports it                                                                                                        | Use `--backend chain-binomial`. Don't try to translate `balance` to a manual transition — its semantics are chain-binomial-specific (the residual-compartment fix).                                                     |
| `pgas refuses to run with implicit improper-uniform priors`                       | `[estimate.X]` block exists with no `[estimate.X.prior]`                                                                                                             | Add an explicit prior. For uniform-on-bounds: `prior = { uniform = { lower = ..., upper = ... } }`. **Do not** add a wide normal "to make it shut up" — the prior shows up in the posterior.                            |
| `IR JSON parse error: missing field 'ir_version'`                                 | Loading a bare-Model JSON; runtime requires the envelope wrapper                                                                                                     | Re-emit with `camdlc` (it always wraps). For hand-curated JSON: wrap with `jq '{ir_version: "<match ir/VERSION>", validated_by: "manual", model: .}' in.json > out.json` — the version must match your binary's schema. |

---

## Diagnostics → interpretation table

After `camdl fit run`, `camdl fit summary <run>` shows diagnostics. They're not
all "the fit failed"; they're typed signals.

| Diagnostic                   | Threshold                                                                                     | What it means                                                                                                                            | What to do                                                                                                                                                                                                                                       |
| ---------------------------- | --------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `RhatHigh`                   | R̂ > 1.1 (warn), > 1.5 (error)                                                                 | Chains haven't agreed on this parameter's posterior                                                                                      | More sweeps; check for multimodality with more chains from separate starts. R̂ > 1.5 → almost certainly a real basin problem.                                                                                                                     |
| `LowESSAtMLE`                | ESS < 5% × n_particles                                                                        | Particle filter is struggling at the point estimate. Loglik estimate has wide variance.                                                  | Increase `n_particles` for the likelihood evaluation, or check for model misspecification at the MLE.                                                                                                                                            |
| `ParamNearBound`             | IF2 only: chain `θ̂` within 1% of natural-scale width `(hi - lo)` of a finite two-sided box    | IF2 estimate approaches a finite search bound (not emitted by PGAS, PMMH, MH, or NLopt; half-infinite `[0, ∞)` domains never trigger it) | Do not reflexively widen. Check whether the bound is artificial, physical, or compensation (`camdl docs diagnosing-fits`, §6); profile the parameter (`camdl profile --fit`) or refit with `nl-sbplx` (ODE); widen only artificial search boxes. |
| `CompressedLogitPosition`    | start `\|z\| > 2` in a finite two-sided box (shown as `start near bound` in the launch table) | Start-time compression: a step in `z` moves `θ` much less than at the box midpoint before the fit even moves                             | Move the initial `start` inward (or check whether the box is too tight around the start); distinct from post-fit `ParamNearBound`.                                                                                                               |
| `DivergentTransitions`       | any post-burn-in divergence                                                                   | NUTS hit a divergent trajectory (high curvature in posterior geometry)                                                                   | Reparameterise (log/logit transforms), shrink the step size, or check for funnel geometry. Stan-canonical: any post-burn divergence is suspicious.                                                                                               |
| `ChainLoglikDiffers`         | leave-one-out Z above the Bonferroni cutoff (α = 0.001)                                       | One chain's mean log-likelihood differs from the other chains' by more than its standard error explains                                  | Compare that chain's posterior with the others': a side mode, a weakly identified ridge, or a chain that has not mixed. It corroborates R̂; it is not the verdict.                                                                                |
| `ChainFrozen`                | every retained draw of a chain is one parameter vector                                        | The chain took no step after burn-in: its draws are a point mass, and the fit is not converged whatever R̂ says                           | Under PGAS/NUTS, lengthen `burn_in` so step-size adaptation settles, or raise `particles`; under PMMH, raise `particles`.                                                                                                                        |
| `MaxTreeDepthHits`           | > 5% of post-burn-in sweeps                                                                   | NUTS trees not finishing — step size too small or posterior too elongated                                                                | Increase `max_tree_depth`, or reparameterise.                                                                                                                                                                                                    |
| `DegenerateAncestorSampling` | > 10% of post-burn-in CSMC substeps                                                           | Reference trajectory too far from particle cloud                                                                                         | More particles, or smaller PGAS proposal SDs.                                                                                                                                                                                                    |
| `LowTrajectoryRenewal`       | mean post-burn renewal < 10%                                                                  | PGAS reference trajectory not getting refreshed — possibly stuck                                                                         | More particles. Check that CSMC is actually proposing diverse trajectories (run with `RUST_LOG=sim::inference::pgas=debug`).                                                                                                                     |
| `MultimodalLikelihood`       | ll spread > 50 nats with R̂ > 1.5                                                              | Different chains are in different basins                                                                                                 | Score a Latin-hypercube design with `camdl pfilter` (`camdl docs workflow`). Likely need more chains or different initialisation.                                                                                                                |
| `ConvergenceIncomplete`      | max R̂ > 1.1 with finite agreements                                                            | Some parameters haven't converged                                                                                                        | More sweeps; check the per-parameter R̂ table to see which.                                                                                                                                                                                       |
| `AcceptanceRateUnhealthy`    | < 10% or > 50%                                                                                | MH proposal SD is too big (low accept) or too small (high accept)                                                                        | Let burn-in run longer; the Robbins-Monro adapter usually fixes this. If not, write the proposal SD, in z, in `[method.proposal]` (`camdl docs fit-toml`, "Step sizes").                                                                         |

`eval-stats` summary at end of run (separate from diagnostics) shows the
counters that moved during the run; a run in which none moved prints no summary.
Three of them count operations with no defined value: `div_by_zero` (a division
or a modulus by zero), `pow_nan_inf` (a power that is NaN or infinite) and
`unop_nan` (`log` of a non-positive number, `sqrt` of a negative one, or another
function that returned NaN). Each counts evaluations, so one division evaluated
at 30 steps counts 30.

- Under `--allow-degenerate-rates` every such operation was set to 0 and
  counted, so the counts say how many zeros the run substituted.
- Without the flag nothing is set to 0, and a rate that such an operation makes
  undefined is refused. `camdl simulate` stops with `NumericalCollapse` and
  prints no summary. Under inference the particle is killed and the run goes on,
  so the summary at its end counts those operations. A count on a run that
  finished with no error and no killed particle can mean the undefined value sat
  inside `min`, `max` or the condition of a `cond` and was discarded, leaving a
  finite rate that is wrong. Guard the operation.

The other counters (`neg_binomial_pois`, `binomial_fallback`, `obs_sample_nan`,
`table_oob`, `balance_negative`) record other fallbacks. Cross-reference with
`camdl fit summary` for context.

---

## Idioms / anti-idioms

**If the data is dated, anchor the model.** Declare `origin` at the top level
whenever you are fitting real surveillance data. This is the first decision in
the file and the hardest to notice you got wrong:

```camdl
time_unit = 'days
origin    = date("2020-03-01")   # t = 0 is 1 March 2020
```

The argument is a quoted ISO date and nothing else — `date(2020, 3, 1)` is
**E101**.

Anchored, camdl reads a dated `time_col` directly, and every time it reports
back — an outbreak peak, an intervention date, a forecast window, `time_of_max`
in a `quantities {}` block — is a calendar date you can check against the
record. Unanchored, all of those are bare numbers on an axis whose zero means
nothing, and only you know what day 84 was.

**The anti-idiom is converting dates to integers before camdl sees them.** It
looks like helpfulness — the data has `2020-03-01`, the model wants a number, so
you map dates to day indices in your loader and hand camdl the integers. It
compiles, it fits, the numbers are right, and the calendar is gone: nothing
downstream can map an estimate back to a date, and the loss is invisible in
every artifact, so it can survive a long way into an analysis before anyone
notices.

**If a scheduled day is unusable, write `NA` — never drop the row.** This is the
one that costs the most time to diagnose, because the symptom does not point at
the cause.

For a stream whose `projected` is an `incidence(...)`, camdl accumulates
modelled flow over the period the stream's `covers` declaration assigns to each
row — `covers = day(time)` for a daily file labelled by the day it describes —
and every incidence stream must carry one (**E350**; the forms are in
`camdl docs data`, "What a row covers"). Under such a form a row's window
follows from its label, so the two ways of handling a bad day mean different
things:

| you write         | the model sees                                                                              |
| ----------------- | ------------------------------------------------------------------------------------------- |
| `2026-07-14  NA`  | scheduled, unobserved — no likelihood term, the window is kept                              |
| (no row on 07-14) | a missing row — the file is refused, naming both neighbouring windows and the uncovered day |

The refusal exists because of what dropping a row used to do. Before a stream
could state its period, the next row's window silently stretched back across the
gap while its count still covered one day. A real case: after filtering, the
retained rows sat up to 13 days apart, so `projected` compared 13 days of
modelled flow against one day of specimens — a 13x inflation that **refused 23
of 24 chains at initialisation**, because a modelled flow above the specimen
count is impossible rather than merely a poor fit, and nothing in that error
mentioned the filtering. If one row genuinely covers a longer span (publication
was suspended), say so with `window_start`/`window_stop` columns rather than by
leaving a gap.

So: **emit every scheduled time, and make the unusable ones `NA`.** The days you
cannot use then contribute no observation at all — which is what they are,
rather than a fabricated zero or an invisible widening.

```python
# polars: reindex onto the full span, then left-join, so gaps become nulls
span = pl.date_range(out["time"].min(), out["time"].max(),
                     interval="1d", eager=True).alias("time")
full = pl.DataFrame({"time": span}).join(out, on="time", how="left")
full.write_csv(path, separator="\t", null_value="NA")
```

Two traps that follow:

- **A proportion stream needs a non-zero denominator even on unscored rows.** If
  the stream is `k / n`, fill `n` with `1` (or any positive value) on the `NA`
  rows. The observation is `NA` so the denominator is never read, but a `0`
  there can still reach a division depending on how the projection is written.
- **A fraction of the window's events is a ratio of flows, not of rates.** If
  the column is "of the week's classified deaths, how many were in the
  community", write
  `projected = incidence(die_comm) / (incidence(die_comm) + incidence(die_fac))`
  with a `covers` line, and score it with
  `binomial(n = n_deaths, p = projected)` where `n_deaths` is the file's
  denominator. When you need regularized proportions (so zero-event windows stay
  well-defined) or weighted sums across strata, declare stream-local flow
  bindings inside the observation block:
  ```camdl
  let adults    = incidence(infect[adult])
  let preschool = incidence(infect[preschool])
  projected = (adults + tau * p0) / (adults + preschool + tau)
  ```
  (or indexed `let inc[a in age] = incidence(infect[a])` with
  `projected = sum(a in age, w[a] * inc[a])`). When flow bindings are present,
  `projected` is optional and the likelihood can read the bound names directly.
  The ratio of the two transitions' _rates_ (`mu_c * I / (mu_c * I + mu_f * H)`)
  is a different quantity — the hazard share at one instant, which sat 7–27 %
  below the window fraction on a simulated epidemic — and the compiler refuses
  it (E352) unless it is spelled
  `prevalence(of = mu_c * I, among = mu_c * I + mu_f * H)`. A weekly ratio and a
  weekly count over its denominator are two streams and two pieces of evidence,
  not a double count.
- **`NA` is not a null token in every tool.** polars does not parse it as null
  by default, so one `NA` turns a numeric column into a string column, and a
  plotting library will then draw those strings at the axis baseline — holes
  rendering as _observed zeros_ in a figure that looks entirely plausible. Read
  with `null_values="NA"`.

Full semantics, including how a hole differs from an observed `0`:
[`camdl-data-spec.md`](camdl-data-spec.md), "Missing observations".

camdl refuses the dated file rather than guessing, and the refusal names the
fix:

```
error: data has dated time cells but the model declares no `origin`.
       Add `origin = date("YYYY-MM-DD")` to the model, or supply numeric times.
```

Take the first branch. "Supply numeric times" is there for data that genuinely
has no calendar; reaching for it to silence the error gets you past the guard
rather than past the problem.

Anchoring is not always right. A textbook SIR, an SBC run, a simulation study on
synthetic indexed time — none of these have a calendar, and `origin` would be a
fiction. The rule is about provenance, not preference: **if a date exists in the
source data, it should still exist in the output.** One constraint to know
before you choose: `time_unit = 'months` and `'years` are refused in anchored
mode (**E320**), because a calendar month is not a constant number of days —
anchored models step on `'days` or `'weeks`. Read `camdl docs dates` before
anchoring a monthly model; it has the migration.

**Annotate your parameters with `#'` doc comments.** A name and kind
(`beta : rate`) tells the next reader almost nothing about what the parameter
_is_ — and parameters are the easiest part of a model to leave unexplained. Put
a one-line `#'` doc comment directly above each one:

```camdl
parameters {
  #' per-capita transmission rate (contact rate × per-contact prob)
  beta : rate
  #' mean infectious period is 1/gamma
  gamma : rate
}
```

It surfaces in `camdl inspect --parameters` (and in machine-readable JSON via
`camdl inspect model.camdl --parameters --format json`, alongside each
parameter's kind, declared bounds, domain, search scale, and transform), travels
with the model, and costs one line. This is a strong recommendation, not a
requirement — an unannotated model compiles fine — but **when you author or edit
a model, default to documenting at least its parameters.** They carry the
largest information deficit (an `S`/`I`/`R` usually explains itself; `beta`,
`rho`, `k` do not) and are the easiest to forget. Annotation is a graded style:
**parameters always** → then the non-obvious **compartments** (an environmental
reservoir `W`, distinct latent stages) → then any **`let`** whose meaning is not
evident from its arithmetic (`let N = S + I + R` — total population, or the
force-of-infection denominator?) → broader declarations by request. `#'`
attaches to a _declaration_, so inside a block it goes above the member, not
above the `{`; the sites that take one are compartments, parameters, dimension
entries, transitions, observation streams, quantities, and `let`. The `#'` says
what a parameter _means_; its _value_ still belongs in a `--params` TOML, never
the model — `#'` is the right home for the intent that otherwise leaks into a
`# FIXED = 0.3` comment (which does nothing, drifts from the real value, and is
exactly what `#'` replaces).

**Open the file with a `#'` block saying what the model is.** A `#'` block at
the very top — above `time_unit`, with only blank lines or `#` comments before
it — documents the model itself rather than any one declaration:

```camdl
#' National SEIR with a facility-death delay: cases and deaths come from one
#' confirmation flow, deaths lagged through an isolation compartment.
#' Fitted to weekly confirmed cases and weekly confirmed deaths.
#' @base bvd_national_twocfr.camdl
#' @adds nothing
#' @changes f_cfr_unret becomes free with a beta(2,2) prior

time_unit = 'days
```

Say what the compartments mean, what observation streams it is fitted to, and —
when the model is a variant of another — what it branches from and what that
variant changes. The header's `@tag` vocabulary is open: every `@tag` line (one
per line, such as `@base`, `@adds`, `@changes`, `@family`, `@features`, `@ref`,
`@report`) is parsed into structured entries under `docs.model.tags` in the IR
envelope, `model.tags` in stored `docs.json`
(`camdl cat <handle>
model_source:docs`), and `doc.tags` in
`camdl render <model> --format json`, in file order (with repeated tags kept as
a list of strings). Prose paragraphs stay in `text`. Nothing validates
model-level tags, and no `@tag` is refused here. The block also reaches
`camdl inspect`, LaTeX `camdl render`, and `camdl fit summary`, so "what is this
model?" is answerable without opening the file. It is envelope metadata, so
correcting it never re-keys a fit — write real content, and fix it when it is
wrong.

**A second exit from an Erlang-staged compartment is written on the compartment,
never on its stages.** When `E` has `via erlang(stages = 3, ...)`, write deaths,
treatment or ageing out of it as an ordinary transition from `E[a]`:

```camdl
latency[a in age] : E[a] --> I[a] via erlang(stages = 3, rate = sigma)
death_E[a in age] : E[a] --> @ mu * E[a]
```

The compiler expands `death_E` over the stages and splits its rate in proportion
to stage occupancy, so every stage faces the same hazard per person, and
`incidence(death_E[a])` reads all the stage copies. The generated stage
dimension is not nameable: `E[a, s2]` and `[st in __latency_stage]` are refused
(**E376**, **E375**), each with the text to write instead. Two things to state
when you report such a model. The law's `mean` is the dwell time absent the
competing exit, and the time actually spent in `E` is shorter: at a constant
hazard `mu` the fraction that completes an Erlang-`k` dwell of stage rate
`k * sigma` is `(k*sigma / (k*sigma + mu))^k`. And an exit into a _different_
staged compartment enters its first stage, restarting that dwell; the compiler
warns (**W107**) because continuing the progression may be what was meant.

**Interventions and events on an Erlang-staged compartment are written on the
compartment too.** `transfer(fraction = 0.2, from = E[pre], to = E[sch])`,
`transfer(fraction = cov, from = E, to = R)` and `add(E[pre], 5)` all compile
whatever `stages` is. A transfer out of the compartment is one action over its
stages: the amount applies to the compartment's total, and on integer
compartments the floor is taken once for that total (`floor(N * fraction)`) and
the stages give up their shares in proportion to occupancy. Do not write one
transfer per stage to move a share of the compartment
(`[st in stages(E)] : transfer(from = stage(E[pre], st), ...)`): that floors
each stage separately, so the number moved shrinks as `stages` grows (three
stages of 10 at a fraction of 0.2/3 move nobody, where the compartment form
moves 2). `transfer` and `add` into the compartment enter its first stage. A
`set` on the compartment is refused (**E366**): a total has no single meaning
across stages. Two events that each transfer out of the same staged compartment
at the same instant are refused when they fire; give them different times or
write one transfer.

**Name a stage only when the model means one stage, and name it with
`stage(...)`.** `stage(E[pre], 2)` is stage 2 of `E[pre]`, as a value in a rate
or an observation and as an endpoint of a transition, `transfer`, `add`, `set`
or `init`; `[st in stages(E)]` binds a variable over the stages for a family,
whose members then write `stage(E[pre], st)`. A location is a whole number from
1 to `stages` or such a variable, and a stage variable indexes nothing else.
`init` and `add` without a stage land in stage 1. Prefer location 1 and stage
variables to larger literals: at `stages = 1` there is one location,
`stage(E[pre], 1)` is `E[pre]`, and a literal above the stage count is an error
(**E370**). When you report a model that reads a stage, say what a stage is: a
stochastic progression state, not an elapsed-time interval. `stage(E, 3)`
selects people who have completed two stage transitions, not people infected
between two dates.

**Backend choice for fits.** Use `chain_binomial` — the production fit backend.
Gillespie is for forward-simulation sanity checks, not fits (too slow).

**Fit a posterior, not only a point estimate.** For a stochastic model the
default method is `pgas`, with `pmmh` as a second sampler to check it against. A
posterior shows a parameter the data cannot pin down (a ridge in the pair plot,
a marginal that looks like its prior, a failing R̂); an `if2` or optimizer point
estimate returns one point and hides it. Use `if2` for a likelihood estimate
without priors or for profiles, not to place the final chains:
`starts = { from_mle = … }` leaves R̂ not assessed. The method table and the
reasoning are `camdl docs workflow`, "Choose a method".

**Profile likelihoods use `camdl profile`, not `fit run --sweep` or hand-written
per-point configs.** To profile a parameter (pin it at each grid value and
re-estimate the remaining `[estimate]` parameters), run
`camdl profile MODEL --fit fit.toml --sweep "R0=lin(1,5,15)"`. Do not use
`fit run --sweep` (which sweeps a `[fixed]` parameter) and do not generate one
`fit.toml` per grid point by hand. Every swept parameter must be listed under
`[estimate]` in `fit.toml` (not `[fixed]`), whose bounds constrain the grid.
When `--algorithm` and `--backend` are omitted, `camdl profile --fit` inherits
both from the fit's `[method]` if it uses `if2` or an ODE optimizer (`nl-sbplx`,
`nl-bobyqa`, `nl-lbfgs`), and accepts the flags as overrides. To profile over
paired parameter combinations (for example `latent_days` and `infectious_days`
along a fixed share without rewriting the model), pass `--sweep-file design.tsv`
where each row is one design point over several `[estimate]` parameters
(`camdl docs profile`).

**Score a parameter design when a fit needs it, not by reflex.**
`camdl design lhs MODEL --fit fit.toml --n 200 --seed 1 -o design.tsv` writes a
Latin-hypercube design over the `[estimate]` bounds, and
`camdl pfilter MODEL --fit fit.toml --sweep-file design.tsv --particles 1000 -o landscape.tsv`
scores every row (`camdl docs workflow`). Do it when the model estimates many
parameters, when chains disagree or one chain's log-likelihood differs, or when
the priors are weak; a small model with informative priors and agreeing chains
gains little from it.

**Explicit priors, always.** PGAS now refuses implicit-Flat priors. A wide
uniform is fine if that's actually your belief; a wide normal is fine for log
parameters; but the choice has to be in the file. "No prior" is no longer an
option.

**Cond guards on rate expressions with potentially-zero divisors.** Spatial and
stratified models are the common case (an empty patch's force-of-infection is
`0 / 0`). Write `cond(N > 0, beta * I / N, 0)` rather than relying on
silent-zero (the runtime no longer silently zeros — it errors).

**Reparameterise to natural support.** Declare each parameter's kind (`rate`,
`probability`, …) and its range; the transform follows from them, and there is
no override. The MCMC moves on the transformed scale; bounds are enforced by
construction.

**Put domains in the model, search ranges and start boxes in `fit.toml`.** A
model's `parameters { p : rate in [lo, hi] }` is the parameter's **domain** —
values outside it are wrong for the model and are refused even by `simulate`. A
fit's search range belongs in `fit.toml` `[estimate.p] bounds = [lo, hi]` (which
may only _narrow_ the model's domain, never widen it; widening requires editing
the model so the IR identity updates). If you only want a finite box to draw
initial points from — without walling the search or truncating a prior — use
`[estimate.p] starts = [lo, hi]` instead of narrowing `bounds`. When resolved
`bounds` cut off more than 5% of a fixed prior's mass, `fit run` warns at
startup with the tail shares below and above.

**Use `from_fit` for multi-stage optimizer/IF2 refinement, `from_table` for
analyst-chosen tables, and `from_posterior` for posterior starts.** To fan out
the top-`k` endpoints of an upstream optimizer or IF2 fit while preserving
stage-1 `origin` lineage across stages, write
`starts = { from_fit = "@scout", top = 8, jitter = 0.05, distinct_origins = true }`
(with optional `[method] starts_seed` / `--starts-seed` to keep starts fixed
across inference seeds). To start chain `i` at row `i` of a TSV (e.g., an LHS or
hand-built design for IF2), write `starts = { from_table = "starts.tsv" }` — it
assigns row `i` to chain `i` without shuffling or silently replacing a failed
row, requires at least as many rows as chains, and keys the run by the file's
bytes. Reserve `starts = { from_posterior = ... }` for starting from a stored
fit's posterior.

**Reach for `camdl fit summary`, not eyeballed traces.** The summary already
extracts R̂, ESS, the MLE table, and any fired diagnostics. Eyeballing trace TSVs
is for debugging the summary, not for routine inspection.

**When a PGAS fit will not behave, read `camdl docs diagnosing-fits` before
guessing.** It carries the readings for the per-sweep columns in
`chain_N/trace.tsv` that most agents never open: path renewal by tenth of the
trajectory, and the ancestor-sampling health block (`as_finite_frac`,
`as_admissible_frac`, `as_ess_pre`, `as_ess_post`, `as_starved`). Those five
separate three failures that all look like "the chains are stuck" — the ancestor
move having no candidates, having candidates it cannot reach, and having
reachable candidates the Metropolis step rejects. The fixes differ, and the
aggregate acceptance rate cannot tell them apart.

**A refused chain names what refused it.** `diagnostics.json` carries a
`bad_init` record per refused chain, whose `attempts` array gives, per stream at
the failing observation, the stream name, the date, the observed value, what the
ensemble managed across the live particles, and the specific guard that produced
`-inf` — with live and dead particle counts kept apart, so a process-model death
is not read as an observation refusal. Read those fields rather than parsing the
prose `reason`; the prose is rendered from them. Layout in `camdl-run-spec.md`
§10.7.

It leads with the verdict and the estimates; the diagnostics follow, and the
posterior table is sorted worst-R̂ first so the problems are at the top rather
than alphabetized among the healthy parameters. Two flags add material that is
off by default:

```bash
camdl fit summary <run>                # verdict, estimates, diagnostics
camdl fit summary <run> --explain      # + what each column means
camdl fit summary <run> --parameters   # + the model's parameter legend
```

`--explain` appends a short prose block after each section defining that
section's terms — R̂ and its bulk/folded halves, the per-chain log-likelihood
columns, what a forkable draw is, what a frozen latent cell is. Each term is
defined once, under the section it is read in. **Use it when you are unsure what
a column means rather than guessing from the name**; several of these (`Z`,
`frozen-disagree`, `chains frozen`) mean something narrower than they sound. It
interleaves prose with the tables, so under `--explain` the text output is no
longer cleanly machine-readable — use `--format json` for that.

`--parameters` prints the model's parameter legend: each parameter's symbol,
prior, citations and caveats, from the `#'` doc comments. It is off by default
because on a well-documented model it runs to dozens of lines before the first
number. Reach for it when you need to know what a parameter _means_ or what its
prior asserts, not when you need its value.

**Residual compartments belong in `compartments {}` as `: derived = expr`, not
bare exits + `let` or `balance {}`.** When a model takes total population from a
forcing `pop(t)` and `R = pop(t) - S - E - I` is never a transition source,
declare `R : derived = pop(t) - S - E - I` in `compartments {}` and write
`recovery : I --> R` (and `transfer(fraction = cov, from = S, to = R)`). It adds
zero simulator state, works on every backend (ODE, chain-binomial, Gillespie)
and every inference method with full autodiff, emits `R` directly in `traj.tsv`,
shows `R` dashed in `camdl render`, and statically verifies that declared flows
into `R` match the residual algebra (**E427**). Reserve `balance {}` for models
that genuinely need to overwrite a stored chain-binomial state variable (for
example when transitions leave `R`). Reserve `let` for intermediate rates or
denominators, and `quantities {}` for non-compartment outputs (ratios,
prevalence, peaks).

**Derived channels belong in `quantities {}`, not a downstream script.** When
you want a time-varying quantity the model computes but doesn't carry as a
compartment — force of infection `λ(t)`, effective reproduction number `Rₑ(t)`,
cumulative incidence, EIR, prevalence `I/N` — declare it in a `quantities {}`
block as an **unreduced** expression. camdl evaluates it at every output time,
writes `quantities/<name>.tsv` (`quantities-model/<name>.tsv` in a stored
prediction), and `camdl predict` bands it over the posterior alongside the
observed streams. Do **not** reconstruct it in a pandas/matplotlib script from
`traj.tsv`: a hand-rolled recomputation drifts from the model's own arithmetic
(a subtly different `N`, a dropped `cond` guard), is not banded over the
posterior, and has to be rewritten for every run. A reduction (`max`, `final`,
`time_of_max`, …) collapses the same expression to a scalar summary (peak,
attack rate, time-to-peak); omit the reduction to keep the full series. See
`camdl docs user-features` ("Reporting derived quantities").

**Quantities belong in the model file.** Adding or editing a quantity there
changes no compiled model, so no fit is invalidated; only predictions that
evaluate quantities are computed again. A stored cell that lacks the quantities
asked for is simulated again to evaluate them, and its trajectory is checked
against the stored one.

This is also the answer to "I corrected a `quantities {}` formula and
`camdl predict` still reports the old number": a prediction from a stored fit
evaluates the quantities of the model file the run's invocation recorded. On the
same camdl build, run `camdl fit run` again with the edited file, which reuses
the stored fit and records the edited file, and predict from its `@label`. After
a camdl upgrade, which would compute the fit again, pass the edited file
instead:

```
camdl predict @jigawa-baseline --model models/jigawa.camdl
```

It is refused if the file is not the model the fit ran on apart from its
`quantities {}` and `contrasts {}`.

**Share and correlate environmental noise across strata with `noise {}`.** Do
not put independent `@ overdispersed(rate, sigma_se)` on every birth cohort or
sub-compartment that represents a single contact group: independent draws shrink
aggregate environmental variance by $1/K$ and eliminate cross-cohort covariance.
Declare independent processes with `in` binders, or a **correlated joint
process** with bare output axes and a variance-allocation table
(`fractions = W`), and bind transitions to it with `noise =`:

```
noise {
  transmission[g in group] : gamma_white_noise(intensity = sigma_env[g])
  env[age]                 : gamma_white_noise(intensity = q, fractions = W)
}
transitions {
  infection[c in cohort, g in group] : S[c] --> E[c]
    @ overdispersed(lambda[c] * S[c], noise = transmission[g])
    where in_group[c, g] == 1
}
```

`intensity` must have dimension `T` (`positive dim T`) and be state-independent.
For correlated `env[age]`, `W[age, shock] : probability` decomposes variance
across independent latent shocks (same value for all non-zero entries in a
column, rows summing to 1) while preserving exact marginal `Gamma(dt/q, q/dt)`
dynamics. Inspect symbolic structure with `camdlc inspect FILE --noise` and
evaluate numeric correlation matrices at parameters with
`camdl eval FILE --noise --params ...`. Correlated joint processes run on
chain-binomial (`simulate`, `pfilter`, `if2`, `pmmh`); PGAS/NUTS supports
independent shared drivers and refuses correlated joint processes. Shared noise
also enables overdispersed competing exits out of `via erlang` compartments
(where independent `overdispersed(rate, sigma)` is refused with `E361`).

**Move school or birth cohorts with `advance(D)`, not with hand-written
transfers.** When everyone in a dimension moves up one level on the same date,
write one event:

```camdl-doctest-preamble agents-cohorts
compartments { S, I, R }
dimensions { cohort = [k00..k05] }
stratify(by = cohort)
```

```camdl preamble=agents-cohorts
events {
  promote : advance(cohort) { every = 365 'days  from = 250 'days  to = 1400 'days }
}
```

It moves every integer compartment stratified by `cohort`, including one added
later, which a written-out list of `transfer`s silently leaves behind. Run
`camdlc inspect FILE` and check that the `enrolled` line lists what should move.
Write indexed `transfer` events when only some compartments or levels move, when
a fraction below 1 moves, or when the move depends on a condition: `advance`
takes no indices and no `where` guard. For ageing at a constant rate, write a
transition over `consecutive(D)`.

- **Other events on the same date.** An `add` into the first level applies
  before the move, so newborns added on the promotion date are promoted at once;
  add them at a later date. A `transfer` out of any level but the last, or a
  `set` on any of them, conflicts with the move. **The compiler does not report
  this conflict.** The run stops with an error when it reaches the date, so
  simulate past the first promotion before fitting. Put a vaccination at school
  entry in `interventions {}`, which apply after events.
- **Order.** `consecutive(D)` and `advance(D)` need an ordered dimension. An
  inline list or a range is ordered as written. A dimension read from a file is
  not, until `order_by` names a column of finite, distinct numbers:
  `age = read("ages.tsv", column = "age", order_by = "youngest")`.
- **One level.** `consecutive(D)` over a dimension with one level yields no
  transitions and compiles, so a model generated for any number of age classes
  needs no special case. `advance(D)` over one level is refused (`E429`); leave
  the event out.

**Select a shared parameter with a `level(D)` table.** To give many strata a few
parameters, map each stratum to its group and index by the lookup, as in
`beta[mixing[a]]` with `mixing[cohort] : level(setting) = [...]`. Do not write a
0/1 membership table and a guard for this. `camdl docs user-features`
("Parameters shared by a group of levels") has a worked example.

**Data files are checked strictly.** Every file a model reads, for a table, a
dimension or a forcing, has a header whose names are all present and distinct
(`E383`) and rows as wide as the header (`E206`). Write a missing trailing cell
as an empty field, not as a shorter row. In a dimension's level column every
cell is filled (`E428`). A table's index columns are named by its axis labels
and its value column by the table; an unread column named after a declared
dimension must be listed in `ignore = ["col"]` (`E383`).

**Don't reach for these escape hatches without understanding them:**

- `--allow-degenerate-rates` — restores legacy silent-zero on `Div by zero` etc.
  Use only when the model legitimately means "rate is 0 when divisor is 0" (e.g.
  force of infection in a patch with no people). Default is hard error, which is
  correct for almost every model.
- `CAMDL_SKIP_VERSION_CHECK=1` — bypasses the camdl/camdlc version handshake.
  Almost always means you should `make install` instead.
- `--no-nuts` (PGAS) — falls back to MH-within-Gibbs. For posterior geometries
  where NUTS struggles, but verify with a small run before committing.

---

## fit.toml shape

The full, verified schema — `[model]`, `[data.observations]`, `[estimate]`
(bounds, start, prior), `[fixed]`, and one `[method]` with
`algorithm = if2|pgas|pmmh|mh|nl-sbplx|nl-bobyqa|nl-lbfgs`, its `starts` rule
and its step table — is `camdl docs fit-toml`. Two load-bearing rules: every
estimated parameter needs an explicit prior for a Bayesian method (in the
model's `~` declaration or `[estimate].prior`; PGAS refuses _silent_ flat), and
the stochastic-process methods run the `chain_binomial` backend.

Step sizes are in `[method]`, in the parameter's transformed coordinate z:
`[method.perturbation]` for `if2` and `[method.proposal]` for `pmmh` and `mh`. A
parameter left out takes its map's default. Under `if2` an estimated parameter
that enters only `init { }` must be written `I0 = { initial_state = true }` in
`[method.perturbation]`, and `fit run` refuses the config otherwise; the rules
and the conversion from a natural-scale step are `camdl docs fit-toml`, "Step
sizes".

A long unscored warm-up before the first observation (years of transient before
months of data) makes every ODE likelihood evaluation pay for the warm-up at the
fine `dt`. For `mh` on the `ode` backend, `burnin_dt = 7.0` under `[method]`
integrates only that warm-up with a coarser RK4 step (≈3.5× per evaluation on a
real mosquito model). It is prevalence-streams-only and refuses
`balance`/`events` models and `rk45`; the rules and the check to run are
`camdl docs fit-toml`, "Coarse warm-up step".

---

## Reproducibility primitives — use them

Every fit run is content-addressed: hash of
`(model IR, params, seed, data,
algorithm config, tool version)`. Same inputs →
same hash → cache hit (no re-run).

```bash
camdl list                        # all cached runs; fits one row per fit run
camdl list --kind fit             # fit runs only
camdl show <run>                  # full metadata for one run
camdl show @label --format json   # one result as JSON
camdl show @label~1               # the result the label named before
camdl cat  <run>                  # emit a simulated cell's trajectory
camdl cat  <run> cases            # one file of a cell or of its by-products, by its name
camdl cat  @label                 # a simulate run's combined table, rendered from its cells
camdl cat  @label draws           # one file of a fit run
camdl path @label draws           # that file's path in the store
camdl path --manifest m.json traj --each  # one row per result the manifest lists: run_id, attributes, path
camdl fit summary @label          # convergence, gate verdict, MLE table for a fit run
camdl fit summary @label --explain      # ... plus what each column means
camdl fit summary @label --parameters   # ... plus the model's parameter legend
camdl fit table   camdl-store     # one row per fit run in a run store
camdl fit diff <a.toml> <b.toml>  # diff two fit.toml *configs* (not run hashes)
```

The iterative model-building loop:

```bash
cp fit.toml fit_prev.toml               # snapshot the config you're about to change
# edit fit.toml — say, widen a prior
camdl fit diff fit_prev.toml fit.toml   # what changed in the config
camdl fit run fit.toml                  # output lands in a new content-addressed run
camdl list                              # the new run appears alongside the previous one
```

A label names an invocation and moves: rerunning a changed fit under
`--label m0` makes `@m0` the new run and `@m0~1` the previous one. Set `--label`
when a run starts; to backfill labels on already-stored or imported runs, use
`camdl dev label <handle> <label>` or `camdl dev label --from-file labels.tsv`
(add `--dry-run` to preview). Resolve each label once per session with
`camdl show @m0 --format json`, read its `run_id` and `path`, and use the run id
from then on.

A `fit.toml` path never names a run: one file makes a new run whenever its data,
its seeds, a sweep or the camdl build changes. `fit summary`, `camdl predict`,
`compare`, `simulate --draws posterior --fit`, `--starts from_mle=…` and
`--resume` refuse one and list the runs it made; `pfilter --fit`, `design` and
`profile --fit`, which need only the problem, accept it.

Cite a fit hash in writeups — paste it into a methods section and any reader
with the source can reproduce the result bit-for-bit.

---

## Project layout, the run store, and tooling

### The layout the tools expect

| Path           | What                                                                                                                  |
| -------------- | --------------------------------------------------------------------------------------------------------------------- |
| `models/`      | `.camdl` model files and their `fit.toml` configs, side by side                                                       |
| `data/`        | committed input streams plus the lock/manifest pinning their provenance                                               |
| `camdl-store/` | the run store of `simulate`, `pfilter`, profiles and fits (`--store DIR`, `CAMDL_STORE`, or a fit file's `store` key) |
| `scripts/`     | everything the Makefile or workflow calls; no logic inline in a rule                                                  |
| `workflow/`    | the fit DAG (`*.smk`), once the project has enough fan-out to need one                                                |
| `tests/`       | offline contract tests — do the data's columns match what the model's `observations` declare?                         |
| `notes/`       | dated working notes                                                                                                   |
| `Makefile`     | the named entry points, including the networked/offline split                                                         |

`camdl-store/` is the one that is not a matter of taste. Every run is
content-addressed on the tuple above, so keeping them all under this root is
what makes a run **addressable**: `camdl list`, `camdl show <run>` and
`camdl fit table camdl-store` work off them, an identical re-run is a cache hit
rather than a recompute, and a refit on updated data forks a new problem folder
beside the old one instead of overwriting it. Scatter fits into per-experiment
stores and all three are lost. A stored folder belongs to camdl — never write a
derived summary into one.

The reasoning behind each directory, and the house style for a model file's
header, is `docs/camdl-style.md` in the camdl repo.

### camdl 'scope — read a fit store in a browser

**camdl 'scope** is a browser-based viewer and live monitor for a fit store. Per
fit it shows a doc-labelled forest of marginal posteriors (median [90%], R̂ /
ESS), a pair/corner plot with a prior overlay, posterior-predictive ribbons
against the observed series, generated quantities, per-parameter and
log-posterior traces, camdl's own convergence verdict, and the
syntax-highlighted `.camdl` + `fit.toml`. Across fits it runs the authoritative
`camdl compare` on any that carry a `prequential.json` (elpd, Δelpd ± paired SE,
CRPS, PIT — what those are and how to read them is `camdl compare --explain`).
It is read-only on the store, auto-discovers concurrent runs, and refreshes a
run that is still sampling — so diagnostics are readable _during_ a long fit
rather than only after it.

It is a separate package; install its `camdl-scope` command with `uv`. The
install builds the browser UI from source, so Node.js (for `npm`) must be on the
PATH alongside `uv` — without it the install fails rather than leaving a server
with no UI:

```sh
uv tool install git+https://github.com/vsbuffalo/camdl-scope
# or, without installing:
uvx --from git+https://github.com/vsbuffalo/camdl-scope camdl-scope --port 8800
```

Run it from the project root. `--store` defaults to `results/fits` under the
current directory. `camdl fit run` stores fits in `camdl-store/`, which that
default does not name:

```sh
camdl-scope --port 8800                  # http://127.0.0.1:8800
camdl-scope --port 8800 --host 0.0.0.0   # reachable from a phone over the LAN
```

Hand the human the URL and let them read the plots. Agent vision on scatter and
ribbon geometry is unreliable — the same caution as for a log-likelihood scatter
above.

### Reading camdl outputs correctly

This matters more than any tool recommendation: the store is only as useful as
your ability to read what it wrote.

**Every chain id counts from 0, everywhere.** The `chain_N/` directories, the
per-chain table in `camdl fit summary`, `--exclude-chains 3,5`, `best_chain`,
and the `chain` column inside `draws.tsv` and `trajectories.tsv` all carry the
same number: chain `k` is `chain_k/`, and its draws are the rows whose `chain`
field is `k`. There is no second base, so no `k - 1` anywhere. (Spec:
`docs/camdl-run-spec.md` §6.8, "One index base".)

**A simulated cell's `traj.tsv` has a fixed layout,** that of
`docs/camdl-run-spec.md` §10.1. No result in the run store declares an
`output_schema` in its `run.json`.

**To ask whether a long fit is still alive, read `progress.json`, not the
mtimes.** Every method but `pfilter` writes one and a background thread
refreshes it every five seconds, independent of step cadence — one
national-scale sweep can take minutes. A fit run's method works in a directory
outside the store, and only `progress.json` and `events.jsonl` reach the run's
folder while it runs; `trace.tsv` and the other chain files arrive when the
method ends. In the run's folder the method's record is under `snapshot`, beside
the time the store wrote it (`at`). Its `state` is
`{"running": {phase, step, total}}`, `"done"`, or `{"failed": {"reason": …}}`,
where the failure reason is the sentence the command printed. Deadness is
**your** inference from staleness, never a claim the file makes: a `running`
record that has stopped being refreshed is a run that was killed or panicked,
and a run that was SIGKILLed cannot write anything at all. Spec:
`docs/camdl-run-spec.md` §10.10, which tabulates what one step means for each
method.

**To see whether an NLopt search is still climbing, read `opt_trace.tsv`.** An
`nl-sbplx`, `nl-bobyqa` or `nl-lbfgs` leaf holds it beside `chain_results.tsv`:
rows of `chain`, `eval`, `loglik`, `best_loglik` and the best point so far,
written every 25 evaluations or 2 seconds while the searches run, and copied
into the fit run's folder when the method ends. While it runs, the `searches`
array of `progress.json` is the view from the run's folder. A search whose
`best_loglik` was still rising at its last row when it stopped at `max_evals`
had not converged; raise `max_evals`. `progress.json` carries the same
per-search count and best in its `searches` array. Spec:
`docs/camdl-run-spec.md` §10.13.

### Workflow tooling — the principle, not a mandated tool

**Every artifact is a named, re-runnable target.** Nothing that feeds a model, a
figure, or a fit is generated ad hoc from a shell one-liner or a notebook cell;
a file under a build directory with no rule that regenerates it is a bug, not
furniture. Two reasons specific to camdl, beyond ordinary hygiene:

- **The run store is already content-addressed caching, so a workflow that
  re-runs unconditionally fights it.** Declare the artifact you want and let
  camdl's hashing decide whether sampling has to happen at all. A rule that
  shells out into a fresh output directory every time throws the cache away and
  hides the fact that an input changed.
- **Target the thing you actually want to look at.** Asking the workflow for the
  fit alone stops at the end of sampling with no posterior predictive written,
  so the viewer has no ribbons; targeting the predictive runs
  `fit run → camdl predict` as one chain.

`make` for light pipelines and for the networked/offline seam — a networked
target refreshes a **committed** reference copy of the data, every other target
is offline and deterministic, so a fit can never silently acquire different
inputs. Snakemake once the DAG, or the fan-out over models × configs, warrants
it. A real project uses both, split exactly that way: `make` for the data seam,
Snakemake for the fit DAG.

---

## Where the docs live

**Run `camdl docs`.** The guides are embedded in the binary — offline, and
version-matched to the `camdl` you're running. No checkout, no network:

| For                                                 | Run                                                 |
| --------------------------------------------------- | --------------------------------------------------- |
| Writing a model (the DSL by example)                | `camdl docs getting-started`, `camdl docs language` |
| The fit workflow, in depth                          | `camdl docs workflow`                               |
| The `fit.toml` schema                               | `camdl docs fit-toml`                               |
| The reasoning (identifiability, priors, the stance) | `camdl docs concepts`                               |
| Backends / data format / debugging                  | `camdl docs backends` / `data` / `debugging`        |
| Dated data and calendar time (`origin`, anchoring)  | `camdl docs dates`                                  |
| Packaging a bug report (minimal repro example)      | `camdl docs mre`                                    |
| Reading a `camdl compare` table (elpd, evidence)    | `camdl docs model-comparison`                       |
| Full topic list / search                            | `camdl docs` / `camdl docs --search <term>`         |

For sustained work you can also pin the source (working `.camdl` for every
language feature under `ocaml/golden/`):

```bash
git clone --depth 1 --filter=blob:none --sparse \
    https://github.com/vsbuffalo/camdl .camdl-source
(cd .camdl-source && git sparse-checkout set docs ocaml/golden)
```

Inside the camdl repo itself, the same content is the source `docs/*.md`, with
`docs/dev/` for design proposals and reviews.

---

## What the runtime can validate that you can't see in source

Things to remember the compiler is doing for you, so you can lean on them:

- **Unit conversion** between `'days`, `'weeks`, `'years`, `'per_year`, etc. to
  the model's `time_unit`. Don't pre-convert; the compiler handles it.
- **Dimensional analysis** on every expression. Per-capita vs population-level
  rate confusion → `E300` at compile time.
- **Source-to-source autodiff** on every rate expression. PGAS+NUTS gets exact
  gradients; you don't need to hand-write Jacobians.
- **Identifiability checks** in `camdl profile` (1D and 2D profile likelihoods).
- **Backend-capability gate**: requesting a backend that can't run a model (e.g.
  `--backend gillespie` on a model with `overdispersed()`) errors at dispatch
  time with a hint.
- **Per-particle recovery** in PGAS / particle filter: a particle that hits
  `NumericalCollapse` is killed in resampling (its log-weight goes to `−Inf`).
  The chain continues. The eval-stats summary's `div_by_zero`, `pow_nan_inf` and
  `unop_nan` counts include the undefined operations those particles evaluated;
  they count operations, not particles.

---

## When to write back

If the agent gets stuck in a way the tables above don't cover:

1. Run `camdl check` on the current model file — the compile error is almost
   always the right entry point.
2. Run `camdl --help` and `camdl <subcommand> --help` — the help text is
   maintained as part of CI.
3. Look at `docs/dev/reviews/` for recent design discussions.
4. Look at `ocaml/golden/*.camdl` for working examples of every language
   feature; corresponding `*.params.toml` shows runtime parameter values.
5. As a last resort, the source is in `ocaml/lib/compiler/` (parser, expander)
   and `rust/crates/sim/src/inference/` (inference math).
