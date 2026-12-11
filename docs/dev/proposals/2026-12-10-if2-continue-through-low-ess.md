# IF2 continues through low ESS and filtering failures

Date: 2026-12-10 Status: Implemented Context: He et al. (2010) London measles
320-chain IF2 refit (`london-measles`), follow-up to
`docs/dev/notes/2026-11-28-particle-failure-in-if2-and-pgas.md`.

## Problem

In a 320-chain IF2 fit of He et al.'s (2010) London measles model (574 biweekly
observations, 1,000 particles, 100 iterations, `chain_binomial` backend, default
`starts = "uniform_unconstrained"`), camdl dropped 63 of the first 193 chains
mid-run with messages of the form:

```text
chain 13: ✗ skipped — PF degenerate (EssCollapsed { last_ess: [1.148, 1.053, 1.082] } at obs_window=503)
```

Those chains had already passed `preflight_spread_starts` at their starting
parameter vectors and ran into observation 503 of 574 before aborting. On the
same model, data, and perturbations from He et al.'s published parameter point,
camdl's IF2 and `pomp::mif2` agree on the parameter trajectories and final
log-likelihoods (−2987 to −3052 vs. −2987 to −3060); mid-run chain dropping on
low effective sample size (ESS) is the sole behavioral difference.

### Causal mechanism

`bootstrap_filter` and IF2's inner loop share `check_pf_degeneracy`
(`rust/crates/sim/src/inference/degeneracy.rs:196-220`), which returns
`PFDegenerateKind::EssCollapsed` whenever `ESS_COLLAPSE_WINDOWS = 3` consecutive
assimilation windows have `ESS <= ESS_FLOOR` (`2.0`).

That threshold was calibrated for a single ~200-observation bootstrap filter
pass (1.5% of the series; `degeneracy.rs:34-37`), where sustained ESS collapse
means the returned Monte Carlo log-likelihood estimate $\hat\ell(\theta)$ has
unacceptable variance. In `run_if2_with_progress`
(`rust/crates/sim/src/inference/if2.rs:430, 757-765`), the same detector runs
over a single flat `ess_history` spanning all `n_iterations × n_obs`
assimilation windows without resetting between iterations. On a 574-observation,
100-iteration measles fit, each chain faces 57,400 consecutive-window tests.
Sharp biennial epidemic troughs and peaks routinely produce 3 biweeks of high
weight concentration (`ESS ≈ 1.05–1.5`, with finite observation log-weights),
tripping the watchdog and discarding the entire chain.

Two secondary defects compound this in the current implementation:

1. **Silent dead-particle resurrection on all-`−∞` windows.** When every live
   particle has observation log-likelihood `−∞` (`ESS == 0`),
   `log_weights_all_equal` returns `false` because `log_sum_exp` is not finite
   (`resampling.rs:46-54`). `if2.rs:873-882` then invokes `systematic_resample`,
   whose `normalize_log_weights` falls back to uniform weights `[1/N, …, 1/N]`
   across **all** slots — including any particles marked dead by `DeathMask`
   during that window — and clears `deaths`. Without a dedicated branch for
   all-`−∞` live weights, continuing through filtering failures would copy dead
   particles with invalid state and parameters back into the live swarm.
2. **Misleading `BadInit` reporting.** Every mid-run `PFDegenerate` skip is
   recorded as `DiagnosticKind::BadInit` (`runner.rs:2643-2648`), which
   `fit summary` renders as _"starting parameters were pathological — skipped"_
   even when the chain passed preflight and ran dozens of iterations before
   collapsing at window 503.

## Statistical analysis

### Why continuing in IF2 is sound

IF2 (Ionides et al. 2015, PNAS 112(3):719–724, Algorithm 1) is a stochastic
optimizer whose inner filter is **neither** the reported likelihood estimator
**nor** a posterior MCMC kernel:

- **Independent post-hoc evaluation.** `run_if2_with_progress` leaves
  `IF2IterResult::loglik = NaN`; `runner.rs` re-scores every finished chain's
  final parameter mean $\hat\theta$ with `M` independent, unperturbed,
  high-particle bootstrap particle filter replicates
  (`loglik_eval::run_loglik_eval`). A transient ESS dip at iteration 15, window
  503 does not bias or invalidate the reported log-likelihood or winner
  selection.
- **Active diversity regeneration.** At `0 < ESS <= 2` (finite weights, such as
  `[1.148, 1.053, 1.082]`), systematic resampling selects the highest-likelihood
  particle(s) and their perturbed $\theta$. On the immediately following
  observation window, IF2 perturbs every particle's $\theta$ again
  ($\Theta^P_{n,j} \sim \mathcal{N}(\Theta^F_{n-1,j}, \sigma_n^2)$), and at the
  start of the next iteration it re-draws $X_{0,j}$ for all $N$ particles.
  Continuing is standard Algorithm IF2 and matches `pomp::mif2`
  (`src/pfilter.c:89-95, 202-213`).
- **The strict watchdog stays where the estimate depends on it.**
  `bootstrap_filter`, `loglik_eval`, `pmmh`, `pgas`, and
  `preflight_spread_starts` keep `check_pf_degeneracy` unchanged. If an IF2
  chain's final $\hat\theta$ still sits in a genuinely degenerate region,
  `loglik_eval` maps that chain's score to `−∞` via `ruled_out_or_surface`, so
  it cannot win over a healthy chain, and `no_finite_anchor` still rejects a fit
  where no chain reaches a finite-likelihood basin.

### Why the current drop policy is statistically worse

1. **Search-space survivorship bias.** Chains initialized in poor regions of a
   global search box experience spiky early-iteration weights before IF2 steers
   them into a high-likelihood basin. Dropping them mid-run leaves parts of the
   box unexplored.
2. **Good-chain attrition.** Over $M \times T = 57{,}400$ windows, even a chain
   already near the MLE has a substantial cumulative probability of encountering
   one 3-window low-ESS run and losing all compute invested in it.
3. **Unreported partial search.** Dropping one-third of chains silently shrinks
   the effective multistart ensemble while `compute_chain_agreement` runs only
   on the survivors.

### Three distinct failure regimes inside IF2

Following the classification in
`docs/dev/notes/2026-11-28-particle-failure-in-if2-and-pgas.md`, IF2 separates
three cases at each assimilation window:

| Regime                                                 | Condition                                             | Action in IF2                                                                                                                                                                                                                   |
| ------------------------------------------------------ | ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Low but finite ESS** (`0 < ESS <= 2`)                | At least one live particle has finite obs log-weight  | Resample normally via `systematic_resample`; continue; increment `n_low_ess_windows`                                                                                                                                            |
| **Filtering failure** (`ESS == 0`, live particles > 0) | Every live particle scored `−∞` on the obs model      | Do not resample dead particles: if `deaths == 0`, keep states & params unchanged (matching `pomp`); if `deaths > 0`, replace only dead slots from surviving live particles and clear `deaths`; increment `n_filtering_failures` |
| **Total process failure** (`AllParticlesDead`)         | Every particle hit a recoverable `SimError` step fail | Bail with `PFDegenerateKind::AllParticlesDead` (no valid state exists); chain is skipped by the runner                                                                                                                          |

Structural errors (`SimError::is_structural`) and the deterministic compute
budget (`PFIterationBudget`) continue to abort immediately, unchanged.

## Design decisions

### 1. Unconditional continuation in IF2 — no new `[method] on_degenerate` knob

The request suggested adding `[method] on_degenerate = "continue" | "skip"`. We
**do not** add a config key.

- Adding a key adds a new run-identity axis (`fit.toml`, CAS identity, CLI
  overrides, `camdl-run-spec.md`) solely to preserve a guard that was borrowed
  from `bootstrap_filter` and does not match IF2's contract.
- As argued in `2026-11-28-particle-failure-in-if2-and-pgas.md`, the right
  contract is unconditional continuation through low ESS and observation-only
  filtering failures, paired with explicit diagnostic counts in the output.
- For chains that previously completed with zero filtering failures and never
  tripped `EssCollapsed`, the RNG draw sequence, states, and parameter estimates
  are **bit-identical** to before.

### 2. Per-iteration diagnostics on `IF2IterResult` and CLI reporting

`IF2IterResult` (`rust/crates/sim/src/inference/if2.rs`) gains three fields:

- `n_low_ess_windows: usize` — assimilation windows in this iteration with
  `0 < ESS <= ESS_FLOOR` (`2.0`).
- `n_filtering_failures: usize` — assimilation windows in this iteration where
  every live particle had non-finite (`−∞`) observation log-likelihood
  (`ESS == 0`). Replaces the debug-only `n_skipped_obs` local variable.
- `min_ess: f64` — minimum ESS across assimilation windows in this iteration
  (`f64::NAN` when `n_assimilations == 0`).

In `runner.rs`:

- When any finished IF2 chain experienced filtering failures
  (`total_filtering_failures > 0`), emit a `DiagnosticKind::If2FilteringFailure`
  warning recording the chain id, total filtering-failure windows, total low-ESS
  windows, iterations affected, and `min_ess`. This ensures filtering failures
  are never silent and warns readers that `if2_perturbed_loglik` omitted those
  windows.
- `BadInit` remains for chains that fail at start (preflight or
  `AllParticlesDead`), and `runner.rs` now honours `drawn.refused`: chains whose
  spread-start pre-flight exhausted `MAX_START_ATTEMPTS` are skipped with a
  `BadInit` finding and a header-only `chain_N/parameter_traces.tsv` (matching
  PMMH/PGAS and `If2::outcome_files`) instead of silently running IF2 on a start
  pre-flight already marked `✗ refused`. `refuse_one_based_layout`
  (`chain_index.rs`) also checks `chain_starts.tsv` for `chain_id = 0` so a
  0-based leaf with a refused chain 0 is never mistaken for a legacy 1-based
  leaf.
- `ess_history` is removed from `run_if2_with_progress` (no longer read once
  `EssCollapsed` is not checked there).

### 3. Safe handling of `ESS == 0` with partial `DeathMask`

At an assimilation window in `if2.rs`:

1. If `deaths.all_dead()`, bail immediately with
   `PFDegenerateKind::AllParticlesDead` (unchanged).
2. Compute `ess_now = ess_from_log_weights(&log_weights)` and
   `ll_inc = log_sum_exp(&log_weights) - (n as f64).ln()`.
3. Track `min_ess = min_ess.min(ess_now)`.
4. If `!ll_inc.is_finite()` (every live particle scored `−∞`, i.e. filtering
   failure):
   - Increment `n_filtering_failures`.
   - Do **not** call `systematic_resample` (which would uniformly resample dead
     slots).
   - If `deaths.count() > 0`, replace each dead slot's `states[i]` and
     `particle_params[i]` by cycling over surviving live indices (matching the
     end-of-iteration live-slot replacement already at `if2.rs:923-941`), then
     call `deaths.clear()`.
   - If `deaths.count() == 0`, leave `states` and `particle_params` untouched
     (exact `pomp::mif2` semantics; no RNG draw consumed).
5. Otherwise (`ll_inc.is_finite()`, at least one live particle has finite
   weight):
   - If `ess_now <= ESS_FLOOR`, increment `n_low_ess_windows`.
   - Accumulate `ll_inc` (respecting `skip_first_obs_from_loglik`), compute
     per-parameter diagnostics (`wvr`, `q_k`), and resample via
     `if !log_weights_all_equal(&log_weights)` as before.

Note that step 4 also avoids calling `normalize_log_weights` for `wvr`/`q_k` on
a filtering-failure window where all weights are `−∞` (which previously folded a
meaningless uniform fallback `wvr = 1.0` into the iteration average).

### 4. Paired IF2 and `fit.toml` friction fixes from the same refit

Three small defects surfaced alongside Item 1 in the London measles refit are
fixed in the same sweep:

1. **Bogus `CompressedLogitPosition` (`|z| > 2`) on `[[simplex_groups]]` members
   (`rust/crates/cli/src/fit/runner.rs:1216-1258`).** `print_preflight`
   evaluates `spec.to_transformed(spec.initial)` through the scalar
   `Interval`/`LogInterval` map for every parameter, ignoring `simplex_groups`.
   Simplex members are perturbed jointly in additive log-ratio space
   (`SimplexGroup::perturb`), where `E_0 ≈ 2e-5` is not compressed at all. Fix:
   exclude `simplex_groups` members from `CompressedLogitPosition` and display
   their transform column as `simplex` (log-ratio) rather than
   `interval [0, 1]`.
2. **Missing `[[simplex_groups]]` example in `docs/fit-toml.md`.** Add a
   concrete worked TOML example showing `[[simplex_groups]]`, `[estimate]`
   entries, and `[method.perturbation]`.
3. **Self-contradiction on bounds and priors in `docs/fit-toml.md:5-7`.** Lines
   5–7 claim `.camdl` declares bounds and priors while lines 24–28 declare both
   in `fit.toml`'s `[estimate]`. State the actual rule: bounds and priors may be
   declared in `.camdl`, or declared/overridden in `fit.toml`'s `[estimate]`.

### 5. Follow-ups (deferred out of this change)

Two remaining items from the friction report touch the `starts` grammar, CAS run
identity, and parameter-resolver lifecycle, and are tracked as separate
follow-ups rather than bundled here:

- **Naming raw start tables (`starts = { from_table = "file.tsv" }`).**
  Separating arbitrary search-box TSVs from stored-fit
  `starts = { from_posterior = "@handle" }` changes `fit.toml` syntax, CLI
  `--starts`, and CAS identity (`fit_store`, `profile_store`,
  `camdl-run-spec.md`).
- **Base `start` requirement with sourced `starts` files.** Letting a sourced
  `starts` file satisfy `resolve_fit_parameters` for unbounded flat-prior
  parameters (or clarifying the `UnsetRequired` error when a `starts` file is
  configured) requires reordering or threading `ResolvedStarts` into
  `resolve_fit_parameters`.

## Verification plan

1. **Unit & integration tests in `sim`:**
   - Replace `pf_watchdog::if2_bails_on_ess_collapse` with tests verifying:
     - `run_if2` completes in bounded time on the pathological R₀=50 /
       flat-zero-obs model instead of bailing on `EssCollapsed`, recording
       `n_low_ess_windows` / `n_filtering_failures` and `min_ess`.
     - `run_if2` on an all-`−∞` observation window with partial `DeathMask`
       deaths never resurrects a dead particle's invalid state/parameters and
       leaves all particles valid and finite.
     - `run_if2` still bails with `PFDegenerateKind::AllParticlesDead` when
       every particle hits a recoverable step error, and still bails with
       `PFIterationBudget` on substep blow-up.
     - `bootstrap_filter` still bails on `EssCollapsed` (watchdog unchanged).
   - Verify bit-identical output on a healthy model with no filtering failures
     (existing IF2 parity/determinism tests).
2. **CLI tests:**
   - Update
     `synthetic_fit_grid::fit_run_skips_degenerate_if2_chain_and_continues` to
     reflect that IF2 chains no longer drop on `EssCollapsed` (all chains
     finish) while testing the `If2FilteringFailure` diagnostic and
     `AllParticlesDead` skip path.
   - Add a test pinning that `print_preflight` emits **no**
     `CompressedLogitPosition` warning for a simplex member starting at `2e-5`
     (`|logit(2e-5)| ≈ 10.8 > 2`), while still emitting it for a non-simplex
     interval parameter near its bound.
3. **Full gate:** `make test` green across OCaml, Rust, doc-tests, clippy, and
   CLI drift checks.
