# What IF2 and PGAS should do when one particle's step fails

Date: 2026-11-28 Tags: inference, if2, pgas, error-handling

An investigation for gh#1365. No behaviour is changed. The recommendation is
input to the error-architecture proposal and needs the measurements at the end
before anything lands. Each claim is marked as run, read or inferred in the last
section.

## The question

A **particle** is one simulated latent path (compartment counts over time). In
IF2 each particle also carries its own parameter vector, which IF2 perturbs.
**Killing** a particle means setting its log weight to −∞, so it has no
descendants at the next resampling.

The bootstrap particle filter kills a particle whose step raises an error that
`SimError::is_per_particle_recoverable` admits: a rate expression with no
defined value, a non-finite parameter, a table index out of range, or an initial
state that is negative as a function of the parameters alone. IF2 and the PGAS
conditional filter do not: any particle's step error ends the fit.

Consistency between the filters is not a mathematical justification. Four cases
have to be told apart.

## The four cases, and what produces each

**1. A parameter vector outside its admissible domain.**

- **1a, outside the declared domain.** The IF2 perturbation cannot produce this
  for a scalar parameter. It perturbs on an unconstrained scale and maps back
  through a transform whose range is the declared interval
  (`inference/types.rs`, `Transform::inverse`). The floating-point edges are an
  overflow of `lo + exp(z)` for `z > 709.8`, reported as `NonFiniteParameter`,
  and an exact 0 from a softmax in a simplex group.
- **1b, inside the declared bounds but outside where the model is defined.**
  This is the case that occurs. An expression of the parameters alone is
  undefined or negative: `S = N - I0` with `I0 > N` (`NegativeCount` with cause
  `InitialState`), `log(k)` or `sqrt(R0 - 1)` (`NumericalCollapse`), a
  parameter-dependent table index (`TableLookup`), a negative rate
  (`NegativePropensity`). `NegativePropensity` is not per-particle recoverable,
  so it ends the fit under any filter.

**2. A path with zero probability under the model or the data.** No `SimError`
produces this. It arises when the observation density returns −∞, for example a
positive count where the projected mean is zero. IF2 already gives such a
particle weight −∞ and drops it and its parameters at resampling, as the
bootstrap filter and pomp do.

**3. A valid path whose numerical evaluation fails.** An overflowing `exp` or
power, a non-finite overdispersion. camdl cannot tell this from case 1b today:
`refuse_propensity` labels every non-finite rate `DivByZero`.

**4. A configuration error or a simulator defect.** The errors
`SimError::is_structural` classes as structural. Every filter ends the run on
them.

## What the methodology says

**IF2.** Ionides, Nguyen, Atchadé, Stoev and King (2015), "Inference for dynamic
and latent variable models via iterated, perturbed Bayes maps", PNAS
112(3):719–724. Algorithm IF2 (p. 720) perturbs each particle's parameters,
propagates the state at the perturbed parameters, weights by the measurement
density, and resamples parameters and state jointly. Each iteration is, in the
paper's words, "standard sequential Monte Carlo filtering techniques applied to
an extended model where latent variable space is augmented to include a
time-varying parameter" (p. 721).

Theorem 2, the convergence result, assumes B4: the measurement density is
bounded above and below by positive constants for every state and parameter. B4
excludes zero weights altogether. A count likelihood with zero density already
violates it, and camdl and pomp both accept such likelihoods, so the theory
covers neither killing nor the existing −∞ weights. The paper defines no
handling for a process simulation that cannot be evaluated.

**IF1.** Ionides, Bretó and King (2006), PNAS 103(49):18438–18443, assumes the
model is defined wherever the random walk on the parameters can go and notes
that singularities "can be avoided by reparameterizing". camdl's transforms do
that for case 1a. They cannot for case 1b, which depends on the model's own
expressions.

**What killing computes.** Let `A` be the event that no step on the path fails.
For a bootstrap filter with any non-negative weight function the likelihood
estimate is unbiased (Del Moral 2004, Proposition 7.4.1, as cited in Andrieu,
Doucet and Holenstein 2010, §5.1, p. 298). With failed particles given weight
zero, what it estimates is

`ℓ_A(θ) = p_θ(y, A)`,

the joint probability of the data and of no failure. That is the likelihood of a
defined model: the user's model with a "killed" state whose observation density
is zero. It is not the likelihood conditional on survival.

Killing in IF2 is Algorithm IF2 run on that model. The perturbation is
unchanged, because it precedes the step. At resampling a killed particle's state
and parameters have no descendants, so the swarm's parameter distribution is
multiplied by the probability of surviving the window as well as by the
measurement density. The iteration's fixed point concentrates, heuristically
given that B4 fails, on the maximizer of `ℓ(θ) · P_θ(A | y)`.

- In case 1b, `P_θ(A)` is the indicator of the region `D` where the model is
  defined, so the objective is the maximum likelihood estimate constrained to
  `D`. It equals the unconstrained estimate when that lies inside `D`.
- Where failure depends on the state, the objective gains the term
  `log P_θ(A | y)`. The reproduction below measures this term.

**The present policy has no estimator for such models.** A chain survives only
if none of its particle-windows fails. With 1,000 particles, 52 observations and
100 iterations there are 5.3 million; at a failure probability of one in a
million per window, about 0.5% of chains survive (inferred, assuming
independence).

**camdl already reports `ℓ_A`.** The log-likelihood reported for an IF2 estimate
is computed by the bootstrap filter, which kills particles, and PMMH targets it.
Killing in IF2 would make the objective IF2 searches the objective camdl
reports.

## What pomp does

Read at commit `e7be054f7d16bad16900cdccf846b0f550a669c5` of
`github.com/kingaa/pomp` (DESCRIPTION version 6.5.1.0).

- **Process.** There is no per-particle catch around the process simulation
  (`R/mif2.R:475-482`). The usual compartmental step `reulermultinom` returns
  `NA` transitions with a warning when a rate is non-finite or negative
  (`inst/include/pomp.h:168-172`).
- **Measurement.** A log weight that is NaN or `+∞` stops the run with
  "'dmeasure' with log=TRUE returns illegal value" (`src/pfilter.c:78-83`,
  `R/pfilter.R:344-353`). A log weight of −∞ is legal: the particle gets weight
  zero, and in `mif2` its parameters are not resampled either
  (`src/pfilter.c:99-108`, `:179-198`).
- **Consequence.** An `NA` state usually makes the measurement density NaN,
  which stops the run, unless the user's measurement model maps `NA` to −∞. So
  pomp's default for cases 1b and 3 is to end the run, which is what camdl's IF2
  does today. Killing happens only through a user-written −∞.
- **Every particle at −∞.** The log-likelihood is −∞, the effective sample size
  0, no resampling happens, and `mif2` continues with states and parameters
  unchanged (`src/pfilter.c:89-95`, `:202-213`).
- **`tol` and `max.fail`** were removed in pomp 3.0.0 (`inst/NEWS.Rd:565-607`).
  pomp reports no count of zero-weight particles today.

## camdl today

- **A step error in IF2** returns from `run_if2` (`if2.rs`, the
  `process.step(..)?` in the propagation and `for r in errors { r?; }`), and the
  driver's catch-all arm abandons the method, all chains included
  (`cli/src/fit/runner.rs`). The per-particle initial-state draw and the effects
  at the start time propagate the same way.
- **Every particle at −∞ at an observation** reaches IF2 only through the
  observation model. The increment is left out of the perturbed log-likelihood,
  the swarm is resampled from uniform fallback weights, and after three such
  windows the collapse check skips the chain.
- **Reporting.** No count of dead particles reaches a user in normal output. It
  appears only inside the collapse diagnostic once all weight is lost.
- **Two definitions now coexist.** The prediction work (`pred-death-mask`)
  renormalizes a one-step score over each draw's live particles, which is the
  predictive conditional on survival, while the filter's likelihood is the
  joint. That should be a decision and not a side effect.

## The PGAS conditional filter

A free particle's `step_one` error propagates out of `csmc_as`
(`for r in prop_results { r?; }`), as do errors from
`fill_ancestor_log_weights`, `splice_log_ratio` and `reference_baseline`, and
the driver fails the fit. The initialization pass uses the death mask. The
parameter update already uses the killed model: `theta_proposal_score` maps a
non-structural error to −∞.

**Invariance.** Andrieu, Doucet and Holenstein (2010), JRSS-B 72(3):269–342,
Theorem 5(a) (§4.5): the particle Gibbs update leaves its extended target
invariant for any number of particles, assuming only that resampling is
unbiased, and the construction holds for any target sequence. Lindsten, Jordan
and Schön (2014), JMLR 15:2145–2184, Theorem 1 (§4.1), gives the same for
ancestor sampling.

Killing free particles is conditional SMC for the target `γ · 1_A`. The kernel
leaves it invariant, with the same parameter marginal as PMMH with the
death-masked filter, under three conditions:

1. The ancestor and splice weights use the same killed target: a candidate whose
   transition into the reference, or whose spliced continuation, raises a
   recoverable error gets log weight −∞ and does not end the sweep.
2. The reference is never killed. An error at the reference's own states is case
   4 and still propagates.
3. The parameter update targets the killed model, which it already does.

## Reproduction

An SIR model whose infection rate is defined only while `I < K`:

```camdl
infection : S --> I  @ beta * S * I / N * sqrt((K - I) / N) / sqrt((K - I) / N)
recovery  : I --> R  @ gamma * I
```

with `gamma = 0.2`, `N = 1000`, `I0 = 5` and weekly Poisson case counts. Built
at `e9b2d1c7d`.

**IF2**, `beta` and `K` estimated (`K` starts at 320, bounds `[10, 2000]`; 2
chains, 200 particles, 5 iterations):

```text
running 2 chains × 200 particles × 5 iterations, cooling=0.5, dt=1
chain 0 error: NumericalCollapse { kind: DivByZero, t: 20.0 }        exit=1
```

**PGAS**, `beta` estimated, `K = 320` fixed:

```text
chain 0 50/50  ll(complete)=-623.8   chain 0 done: 0.6s
error running pgas: pgas chain 1 error: numerical collapse (DivByZero) in rate expression at t=8   exit=1
```

One chain completed and the other did not, so whether the fit survives depends
on the random draws.

**Bootstrap filter**, the same model at `K = 320`, 200 particles, with a flat
observation model (log density 0 at 12 weekly stops), so that every lost weight
is a death and each increment is `log(live / 200)`:

```text
bootstrap filter at K = 320: log-likelihood -1.8347
  stop t=14: live particles 184 of 200, ll increment -0.0834
  stop t=21: live particles  39 of 200, ll increment -1.6348
  stop t=28: live particles 178 of 200, ll increment -0.1165
  (all other stops 200 of 200)
IF2 returned Err: NumericalCollapse { kind: DivByZero, t: 11.0 }
  is_per_particle_recoverable = true, is_structural = false
```

`log P(no failure)` against `K`, 2,000 particles:

| `K`   | `log P(no failure)` |
| ----- | ------------------- |
| 280.5 | −5.7882             |
| 300.5 | −3.3527             |
| 320.5 | −1.8266             |
| 340.5 | −0.7068             |
| 360.5 | −0.2139             |
| 400.5 | −0.0055             |
| 2000  | 0.0000              |

This is the term killing would add to IF2's objective on these data.

## Recommendation, by case

| Case                                             | Recommendation                                                                                         | Confidence |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------------ | ---------- |
| 1a, non-finite parameter from overflow           | kill and count                                                                                         | leaning    |
| 1b, parameters outside the model's domain        | kill and count; the fixed point is the constrained estimate                                            | solid      |
| 2, zero probability                              | no change; already a −∞ weight                                                                         | solid      |
| 3, numerical failure on a valid path             | kill and count, and warn when deaths occur at the estimate, since the estimand then has no meaning     | leaning    |
| state-dependent undefined rate (the model above) | kill and count, report the fraction dying at the estimate; the model is undefined on states it reaches | leaning    |
| 4, structural                                    | keep ending the fit                                                                                    | solid      |

Skipping the chain is the same selection applied to whole chains, records no
count, and loses every chain as the number of particle-windows grows. No new
user option is needed: the count is output.

Two decisions this leaves for the maintainer:

- **`NegativePropensity` from a rate that depends on the parameters alone**
  belongs to case 1b and is not per-particle recoverable. Keep it fatal, or make
  it recoverable in every filter.
- **Joint or conditional.** The filter's likelihood is the joint `p(y, A)`. The
  prediction work scores conditional on survival.

## Measurements required before any change lands

1. A case 1b fixture with the estimate inside the domain (`S = N - I0`, `I0`
   estimated). Over many seeds, compare killing-IF2's estimate and
   log-likelihood with the current method run on a copy reparameterized so the
   failure is unreachable. Report the fraction of fits the current method
   abandons and the deaths per iteration.
2. The model above: the estimate moving with `log P_θ(A)`, and the death
   fraction reported at the estimate.
3. A model with no failures: killing-IF2 bit-identical to the current method.
4. For PGAS, an exact-oracle test on a small enumerable model with a killed
   region, and agreement with death-masked PMMH on one fixture.

## What was run, read and inferred

**Run**, in a worktree at `e9b2d1c7d` with both toolchains built: the IF2
abandonment, the PGAS chain failure, and the bootstrap filter's deaths,
increments and the `log P(no failure)` table. The test that produced the filter
output was removed afterwards; the model and the commands are above.

**Read**: the camdl files named above; pomp at the commit given, and
`cran/pomp@2.8` for `tol`; the papers, as downloaded PDFs (Ionides et al. 2015,
Algorithm IF2, Eq. 1, assumptions B1–B6, Theorems 1–2; Ionides et al. 2006; King
et al. 2016, §3.1; Andrieu et al. 2010, Assumptions 1–2, Theorem 5, §5.1;
Lindsten et al. 2014, Eqs. 3 and 17, Theorems 1–2); the `pred-death-mask` diff.

**Inferred**: the chain-survival arithmetic; that transform overflow is
unreachable at the default step sizes; that pomp's `NA` states usually reach its
illegal-value error, which depends on the user's measurement model; the
fixed-point statements for killing-IF2, which are heuristic because B4 does not
hold for any zero weight; that killing in PGAS needs no condition beyond the
three listed.
