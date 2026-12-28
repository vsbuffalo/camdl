# Multi-Stage Chain Fan-Out (`from_fit`) and Start-Origin Tracking

Status: Implemented (incorporating D1–D4 and Revisions 1–8)

## Summary

Multi-stage optimization and IF2 workflows fit models in two or more stages: a broad stage-1 search from `N` independent starts (e.g. `nl-sbplx` or `if2` with `starts = "lhs"` or `"uniform"`), followed by one or more stage-2/stage-3 refinements started from the best end points of the previous stage. Assessing whether a mode has been repeatedly discovered requires counting how many **distinct independent stage-1 starts** reach within a log-likelihood tolerance of the best estimate — not merely how many stage-2 chains agree, because several stage-2 chains may have been fanned out from the same stage-1 basin (or from a point-start stage-1 fit whose chains all started together).

This proposal specifies:

1. **A `from_fit` starts rule** (`starts = { from_fit = "@scout", top = 8, jitter = 0.05, distinct_origins = false }`) that ranks a stored optimizer or IF2 fit's chains by final finite log-likelihood, optionally deduplicates by origin (`distinct_origins = true`), fans the top `k = min(requested_top_or_all, eligible_count, n_chains)` end points out across the new run's chains (first `k` chains as bit-exact copies, remaining chains jittered through `Transform`'s canonical forward/inverse maps and clipped strictly inside bounds), refuses out-of-bounds exact copies, and keys the source fit's result table into the run's `deps`.
2. **A general optional `[method] starts_seed` (and `--starts-seed`)** defaulting to `[method] seed`, applied uniformly to stochastic start generation (`uniform`, `uniform_unconstrained`, `lhs`, `from_prior`), `from_fit` jitter, and randomized `from_posterior` row selection, while preserving existing run identities and behavior when omitted (or equal to `seed`).
3. **End-to-end lineage and ancestry tracking**:
   - Plain zero-based integer `origin` strings (`"0"`, `"1"`, …) naming the stage-1 start each chain descends from, passed through unchanged across chained `from_fit` stages.
   - Machine-readable `parent_chain` (immediate parent chain id in the source fit) alongside `origin` in `chain_starts.tsv`, `chain_results.tsv` (`nl-*`), `chain_evaluations.tsv` (`if2`), and `fit_state.toml`.
   - Separate root-fit run identity (`root_fit_id`) and start-independence ancestry (`StartAncestry`: `Independent`, `PointShared`, `UnknownExternal`) preserved in provenance so downstream analyses can qualify origins across runs without embedding run IDs in every origin string, and so a point-start (`single` / `from_mle` / `from_params`) or `from_table` fit can never launder non-independent starts into apparent independent-start agreement by passing through `from_fit`.
4. **Origin-aware agreement reporting in `fit summary` and convergence gating**, grouping by origin using each origin's best finite endpoint, reporting both origin-level and chain-level counts, withholding independent multi-start agreement for single-origin or point-start fan-outs, and describing agreement as evidence of repeated discovery rather than established global optimality.

---

## Background and motivation

In factorial epidemic model comparisons (such as the London measles pipeline), each cell is fitted in two or three stages:

- **Stage 1 (scout):** broad exploration from `N` independent drawn starts (`if2` or `nl-sbplx`), where many starts land in poor local optima or fail to converge.
- **Stage 2 (refinement):** take the top `k` finite end points of Stage 1 and fan them out to `M >= k` chains — exact copies of the top `k` plus jittered replicates around them — with tighter perturbations or a larger particle/iteration budget.
- **Stage 3 (optional polish):** refine the top end points of Stage 2 again, optionally with `distinct_origins = true` so one well-performing stage-1 origin cannot crowd out all other origins from the top `k`.

Without native `from_fit` fan-out and lineage propagation:

- External scripts must parse `chain_evaluations.tsv` or `chain_results.tsv`, re-implement parameter transforms for jittering, write temporary TSVs for `starts = { from_table = "..." }`, and maintain a separate sidecar mapping stage-2 chain IDs back to stage-1 chain IDs.
- `camdl`'s own `fit summary` sees only `from_table` and cannot distinguish `M` chains descending from `M` independent stage-1 starts from `M` chains fanned out from a single basin or a point-start fit.

---

## Configuration and CLI syntax

### `fit.toml`

`from_fit` is a sourced spread rule under `[method]`, alongside the general optional `starts_seed`:

```toml
[method]
algorithm = "if2"
chains = 16
seed = 42
starts_seed = 1    # optional; defaults to `seed`
starts = { from_fit = "@scout", top = 8, jitter = 0.05, distinct_origins = true }
```

Allowed keys inside the `starts` inline table when `from_fit` is present:

| Key | Type | Default | Semantics |
|---|---|---|---|
| `from_fit` | string | *(required)* | Fit handle (`@label`, run-id prefix, or run directory) of a completed optimizer or IF2 fit (`if2`, `nl-sbplx`, `nl-bobyqa`, `nl-lbfgs`). |
| `top` | integer (`>= 1`) | all eligible source chains | Maximum number of top-ranked eligible source chains to keep before applying `min(..., n_chains)`. `top = 0` is refused at parse time. |
| `jitter` | float (`>= 0.0`, finite) | `0.0` | Standard deviation of Gaussian jitter applied on each parameter's canonical unconstrained coordinate `z` to chains `i >= k`. `jitter = 0.0` produces exact copies for all chains. Negative, `NaN`, or infinite values are refused. |
| `distinct_origins` | bool | `false` | When `true`, retain only the single best eligible endpoint per distinct `origin` (using the same deterministic tie-breaker) *before* applying `top`. |

Unknown keys in the inline table are refused by name, matching `from_posterior`'s strict table parser in `rust/crates/cli/src/fit/starts.rs`.

### CLI flags

Matching `--starts from_posterior=@handle --starts-chains 0,2`:

```bash
camdl fit run fit.toml \
    --starts from_fit=@scout \
    --starts-top 8 \
    --starts-jitter 0.05 \
    --starts-distinct-origins \
    --starts-seed 1 \
    --seed 42

camdl fit starts fit.toml \
    --starts from_fit=@scout \
    --starts-top 8 \
    --starts-jitter 0.05 \
    --starts-distinct-origins \
    --starts-seed 1
```

- Passing `--starts-top`, `--starts-jitter`, or `--starts-distinct-origins` when the effective starts rule is not `from_fit` is refused with an error naming the active rule (matching `apply_starts_chains` in `rust/crates/cli/src/fit/starts.rs`).
- `--starts-seed <N>` overrides `[method] starts_seed` (and defaults to the effective run seed when omitted). It is valid on `fit run`, `fit starts`, and `profile` wherever a starts rule is drawn.

---

## Ranking, fan-out, and jitter semantics

### 1. Reading, filtering, and ranking source chains

The source fit's per-chain end points and final log-likelihoods are read from its canonical result table (whose digest is recorded in the new run's `deps`):

- **IF2 source:** `chain_evaluations.tsv` (`chain`, optional `origin`, optional `parent_chain`, `loglik`, `se`, estimated parameter columns). Retain both `loglik` and `se` on each loaded source candidate for provenance/diagnostics.
- **`nl-*` source (`nl-sbplx`, `nl-bobyqa`, `nl-lbfgs`):** `chain_results.tsv` (`chain`, optional `origin`, optional `parent_chain`, `loglik`, `status`, estimated parameter columns).
- **Posterior samplers (`pgas`, `pmmh`, `mh`):** refused with a message directing the user to `starts = { from_posterior = "@handle" }` (matching `from_mle`'s refusal of sampler leaves in `rust/crates/cli/src/fit/chain_starts.rs`).

Rows are filtered and ranked deterministically:

1. Drop any row whose `loglik` is non-finite (`NaN`, `±inf`) or whose value for any target estimated parameter present in the source table is non-finite. (For `nl-*`, rows with finite `loglik` and finite parameters are eligible regardless of whether they hit `max_evals`, since stage-1 scouts often stop at an evaluation budget; failed rows with non-finite `loglik` are dropped.)
2. If zero eligible rows remain, fail with a clear error naming the source handle and total/dropped row counts.
3. Sort eligible rows by `loglik` descending (`f64::total_cmp` reversed), breaking exact ties by source `chain` id ascending for full cross-platform determinism.
4. **Optional `distinct_origins = true`:** walk the sorted eligible list and retain only the first (highest-`loglik`, lowest-`chain` on tie) row for each distinct `origin`, preserving sorted order.
5. **Effective `k` when `top > n_chains` or `eligible < top`:**
   ```text
   k = min(requested_top_or_all, eligible_after_dedup, n_chains)
   ```
   Report the effective selection clearly in the startup note (total source rows, dropped non-finite rows, deduplicated origin count when `distinct_origins = true`, requested `top` vs effective `k`, and exact vs jittered chain counts). Document that whenever `n_chains <= top` (and `eligible_after_dedup >= n_chains`), `k == n_chains` so every chain is an exact copy and **no jittered offspring are produced**.

#### Selection bias note for IF2 sources

When ranking IF2 chains by their Monte Carlo clean-eval log-likelihood estimates (`loglik ± se`), selecting the top `k` chains introduces upward **winner's-curse selection bias** whenever evaluation standard errors `se` are non-negligible compared to inter-chain log-likelihood differences. The startup note reports the selected candidates' `loglik` range and maximum `se` when available (from `chain_evaluations.tsv`), and docs explicitly note this selection bias; no automatic reevaluation machinery is added in this change.

### 2. Assignment to target chains (`0..n_chains`) and bounds handling

For target chain `i` in `0..n_chains`:

- Source row is `slot = ranked[i % k]`, with immediate `parent_chain = slot.chain` and inherited `origin = slot.origin`.
- **Exact copies (`i < k` or `jitter == 0.0`):**
  - Every estimated parameter supplied by `slot` is copied **bit-for-bit** (`f64` as parsed from the source table) with no transform forward/inverse round-trip.
  - **Strict bounds check (no silent clipping):** if an inherited exact value falls outside the target parameter's resolved bounds `(lo, hi)` (i.e. `val < lo || val > hi`), **refuse** the start with a clear error naming the parameter, source chain id, inherited value, and target resolved bounds `[lo, hi]`.
- **Jittered offspring (`i >= k` and `jitter > 0.0`):**
  - First apply the same strict bounds check to the parent value `slot[p]` (if the parent itself is outside the target's resolved bounds, refuse rather than silently projecting an incompatible source point into an unrelated box).
  - Draw `ε ~ Normal(0, jitter)` from the parameter-keyed stream `start_rng("from_fit_jitter", starts_seed, &p.name, i, filter_attempt, check_attempt, off_end_attempt)` via Box–Muller on two uniform draws from that stream, so adding or removing an estimated parameter never perturbs other parameters' jitter.
  - **Reuse canonical `sim::inference::types::Transform` directly** (never duplicate transform math):
    - `Transform::Identity`: `z = θ`, `θ' = z + ε`.
    - `Transform::LowerBounded { lo }`: `z = ln(θ - lo)`, `θ' = lo + exp(z + ε)` (`EDGE_START_EPS` inward at `θ == lo`).
    - `Transform::UpperBounded { hi }`: `z = ln(hi - θ)`, `θ' = hi - exp(z + ε)`.
    - `Transform::Interval { lo, hi }`: `z = ln((θ - lo)/(hi - θ))`, `θ' = lo + (hi - lo) * σ(z + ε)`.
    - `Transform::LogInterval { lo, hi }` (`0 < lo < hi`, positive kinds): **verified in `rust/crates/sim/src/inference/types.rs:231-268`** to be logit-on-log-scale `ln θ = ln lo + ln(hi / lo) * σ(z)`, with exact `forward(θ)` and `inverse(z)` already handling `EDGE_START_EPS` at finite ends and evaluating from the nearer end for full relative precision.
  - Perturb `z' = spec.transform.forward(theta) + eps`, clamp `z'` to the finite interior of `Transform`'s domain (`[-z_edge, z_edge]` for `Interval`/`LogInterval`, `[EDGE_START_EPS.ln(), 700.0]` for `LowerBounded`/`UpperBounded`, finite clamp for `Identity`) so `spec.transform.inverse(z')` is strictly finite and strictly interior to `(lo, hi)`.

### 3. Parameter-set differences between source and target

Following the settled decision `d_yli7o3csm5` (for `from_mle` / `from_params`):

- Extra parameters present in the source table that are fixed or absent in the target fit are ignored.
- Any target estimated parameter missing from the source table requires an explicit written `[estimate.<p>] start = X` (otherwise refused at preparation time, naming the missing parameter). A written-start fallback parameter receives its exact written start for `i < k` and canonical `Transform` jitter for `i >= k`, with a startup note.

### 4. Retries on unscoreable starts

- Exact copies (`i < k`, or any chain when `jitter == 0.0`) are not redrawn on filter/preflight failure; jittered offspring (`i >= k` with `jitter > 0.0`) redraw only chain `i`'s jitter around the **same** parent `slot = ranked[i % k]` at incremented `(filter_attempt, check_attempt)`, preserving both `origin` and `parent_chain`.

---

## Source validation and convergence gating

Decision **D3(a)**: `from_fit` performs **structural validation only** and does **not** run `check_source_converged` (preserving the existing convergence gate unchanged for `from_mle` and `from_posterior`):

- Refuse incomplete or failed source runs, non-optimizer/IF2 methods (`pgas`, `pmmh`, `mh`), missing/unparseable result tables, or zero eligible finite chains.
- Emit a concise startup note reporting source convergence status (converged / did not pass gate / not assessed), eligible vs dropped chain counts, `distinct_origins` deduplication when active, effective `k` vs `n_chains` (including noting when `n_chains <= top` yields no jittered offspring), and for IF2 sources the selected candidates' `loglik` range and `max(se)`.

---

## Origin tracking and provenance

### Origin IDs, immediate parent, root fit, and ancestry class

Decision **D1(a)** and Revisions #2 & #6:

1. **`origin` (plain zero-based integer string: `"0"`, `"1"`, …):**
   - For a Stage-1 fit with drawn spread starts (`uniform`, `uniform_unconstrained`, `lhs`, `from_prior`, `from_posterior`, `from_table`), chain `i`'s `origin` is `i.to_string()`.
   - For a Stage-1 **point-start** fit (`single`, `from_mle`, `from_params`), every chain began at one shared point, so every chain carries `"0"` as its shared `origin` (never distinct origins `"0", "1", ...`).
   - For a `from_fit` fit (Stage 2, Stage 3, …), chain `i` copies `slot.origin` **unchanged** from the source row (falling back to `"0"` if the source fit was a legacy point-start leaf, or `slot.chain.to_string()` if it was a legacy spread leaf with no `origin` column).
2. **`parent_chain` (machine-readable immediate parent chain id):**
   - Empty string (`""`) for Stage-1 / non-`from_fit` fits.
   - `slot.chain.to_string()` (0-based integer string) for `from_fit` fits, recording the exact chain in the immediate source run from which chain `i` was copied or jittered, without parsing human-readable `source` strings.
3. **`root_fit_id` (separate root-fit run identity in provenance):**
   - Recorded in `fit_state.toml` (`root_fit_id: Option<String>`) and in the comment header of `chain_starts.tsv` (`root_fit=<hex>` when inherited, or self once stored).
   - For a `from_fit` fit: if the immediate source's `fit_state.toml` already carries `root_fit_id`, pass it through unchanged; otherwise set `root_fit_id` to the immediate source run's `run_id` hex string.
   - Downstream analyses can qualify `(root_fit_id, origin)` across runs without embedding run IDs in every `origin` cell.
4. **`starts_ancestry` (preserving point-start and external-table ancestry across stages — Revision #2):**
   ```rust
   #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
   #[serde(rename_all = "snake_case")]
   pub enum StartAncestry {
       /// Chains descend from distinct, independently drawn starts
       /// (`uniform`, `uniform_unconstrained`, `lhs`, `from_prior`, `from_posterior`).
       Independent,
       /// All chains descend from a single shared starting point
       /// (`single`, `from_mle`, `from_params`), or a `from_fit` chain whose
       /// source ancestry was `PointShared`.
       PointShared,
       /// Chains descend from an analyst-supplied `from_table` whose
       /// row-to-row independence camdl cannot verify.
       UnknownExternal,
   }
   ```
   - Stored in `fit_state.toml` (`starts_ancestry: Option<StartAncestry>`) and propagated unchanged through `from_fit` (inferring `PointShared` from `chain_starts_kind == Some(Point)` and `UnknownExternal` from `chain_init_source.starts_with("from_table")` when reading legacy `fit_state.toml` files without `starts_ancestry`).
   - Result: a `single` or `from_mle` fit passed through one or more `from_fit` stages keeps `StartAncestry::PointShared` and `origin = "0"`, and can never acquire apparent independent multi-start evidence; a `from_table` fit keeps `StartAncestry::UnknownExternal` so `fit summary` never claims verified independence from row IDs alone.

### Table schemas and `FitRun::CONTRACT` (`2 -> 3`)

- **`chain_starts.tsv`** (every method):
  `chain_id  attempt  status  source  origin  parent_chain  <estimated params...>  ess  reason`
- **`chain_results.tsv`** (`nl-sbplx`, `nl-bobyqa`, `nl-lbfgs`):
  `chain  origin  parent_chain  loglik  status  n_evals  <estimated params...>`
- **`chain_evaluations.tsv`** (`if2`):
  `chain  origin  parent_chain  loglik  se  replicate_ess  n_collapsed  n_failed  ess_mean  ess_min  ess_min_step  n_neg_inf_incr  <estimated params...>`
- **`fit_state.toml`** (backward-compatible optional fields):
  - `chain_origins: Vec<String>` (aligned with `chain_eval_ids` for IF2 and chain index order for `nl-*`)
  - `chain_parent_chains: Vec<Option<usize>>` (or `Vec<String>`, aligned with `chain_origins`, omitted when all empty)
  - `root_fit_id: Option<String>`
  - `starts_ancestry: Option<StartAncestry>`
  - `from_fit_source_logliks: Vec<f64>` / `from_fit_source_ses: Vec<f64>` (selected source candidates' `loglik` and `se` for IF2 sources, omitted when empty)
- **`camdl fit starts`**: when run with `from_fit`, emits `point_id  origin  parent_chain  <estimated params...>` so dry-run inspection exposes full lineage.

### Contract bump, cache reuse, and legacy artifact compatibility (Revision #8)

- `FitRun::CONTRACT` in `rust/crates/cli/src/result_files/fit_run.rs` bumps from `2` to `3`, `docs/camdl-run-spec.md` is regenerated via `CAMDL_UPDATE_RESULT_FILE_CONTRACT=1`, and the contract digest pin in `result_files/tests.rs` + golden digests in `fit_command/tests.rs` are updated.
- Because `camdl`'s run store hashes `Engine::build` into every run ID and partitions storage by `<store>/<version>-<ambient>/` (`rust/crates/cli/src/camdl_store.rs`), a `CONTRACT = 3` build never cache-hits a legacy `CONTRACT = 2` fit leaf from an earlier build — new runs always emit the v3 schema.
- Every reader (`from_fit`, `fit summary`, `fit table`, `from_mle`, `from_posterior`, `camdl cat`) parses TSV columns by header name and uses `#[serde(default)]` for new `fit_state.toml` fields, so legacy `CONTRACT = 2` runs remain cleanly readable across builds without crashing or misaligning columns.

---

## Origin-aware agreement in `fit summary`

Decision **D4(a)**:

- In `fit summary` for both `if2` and `nl-*`:
  - Show the `origin` column beside `chain` in the per-chain log-likelihood table (and `parent` when `from_fit`).
  - Group finite chains by `origin`, taking each origin's **best finite endpoint** (highest `loglik`, breaking ties by lowest `chain`).
  - Report both origin-level and chain-level repeated-discovery counts within log-likelihood tolerance (default `2.0` nats, matching the standard ΔLL threshold):
    ```text
    origins: 5/8 distinct origins within 2.0 LL of best (11/16 chains)
    ```
    alongside the existing chain-level diagnostics (Â / parameter range and decibans spread).
  - **Ancestry & single-origin caveats (consistently in `fit summary` and convergence-checking code):**
    - If `starts_ancestry == PointShared` or `distinct_origins == 1` (e.g. `top = 1`, or a `from_fit` chain descending from `single` / `from_mle` / `from_params`, or all surviving chains collapsed to one origin): independent multi-start agreement is **not assessable** — surface an explicit caveat in `fit summary` and refuse to certify independent multi-start convergence in `check_scout_convergence` / `nlopt` convergence verdicts, just as point starts are demoted today.
    - If `starts_ancestry == UnknownExternal` (`from_table` or `from_fit` descending from `from_table`): report the row-origin counts neutrally without claiming verified independent starts.
    - Describe agreement consistently as **evidence of repeated discovery of the same mode**, never claiming established global optimality.

---

## Seeding and reproducibility

Decision **D2(a)**:

- Add optional `[method] starts_seed = <u64>` (and CLI `--starts-seed <u64>`), defaulting to `[method] seed` (or `--seed`).
- Apply `effective_starts_seed = method.starts_seed.unwrap_or(effective_seed)` consistently across:
  - keyed spread draws (`uniform`, `uniform_unconstrained`, `lhs`, `from_prior`),
  - `from_fit` jitter (`start_rng("from_fit_jitter", effective_starts_seed, &spec.name, chain_id, ...)`),
  - randomized `from_posterior` row shuffling (`StatefulRng::new(effective_starts_seed ^ ...)`).
- **Identity preservation:** when `starts_seed` is omitted (or explicitly equal to the run's `seed`), `StartSource` hashes **identically** to before (no identity perturbation for existing configs). When `starts_seed != seed`, `starts_seed` is folded into `StartSource` so differing start seeds key distinct runs while varying `seed` with fixed `starts_seed` keeps start coordinates bit-for-bit identical.
- **Stochastic preflight retry caveat (documented in `docs/fit-toml.md` and `docs/camdl-run-spec.md`):** holding `starts_seed` fixed while changing `seed` guarantees identical *initial* start draws; however, for stochastic filters (`if2`, `pmmh`, `pgas`), a particle-filter preflight failure depends on the run `seed`, so a start that passes preflight under one run seed may trigger a redraw under another run seed.

---

## Rust types and run identity

### `rust/crates/cli/src/fit/starts.rs`

```rust
/// Non-negative finite float with canonical bit equality (`-0.0` normalized to `+0.0`).
#[derive(Debug, Clone, Copy)]
pub struct NonNegFinite(f64);

pub enum Spread {
    UniformUnconstrained,
    Lhs,
    Uniform,
    FromPrior,
    FromPosterior { source: Handle, chains: Option<ChainSelection> },
    FromFit {
        source: Handle,
        top: Option<usize>,
        jitter: Option<NonNegFinite>,
        distinct_origins: bool,
    },
    FromTable { path: PathBuf },
}
```

### `rust/crates/cli/src/fit/chain_starts.rs`

```rust
pub enum InitSource {
    // ... existing variants ...
    /// Chain end point inherited from a stored optimizer or IF2 fit (`from_fit`).
    FitChain {
        source_chain: usize,
        origin: String,
        jittered: bool,
        path: PathBuf,
    },
}

pub struct ChainStart {
    pub chain_id: usize,
    pub origin: String,
    pub parent_chain: Option<usize>,
    pub values: HashMap<String, f64>,
    pub source: InitSource,
}
```

### Run identity (`FitRunIdentity`) and stored scores

- **Existing rules when `starts_seed` is omitted:** `StartSource` identity and `ChainStarts::identity_value()` are **unchanged**; no stored scores for existing fits change.
- **`from_fit`:**
  - Source fit enters `FitRunIdentity::deps` via `StartInput::Run { source: Dep<FitRun> }` carrying the source run id and the digest of its consumed table (`chain_evaluations.tsv` for IF2, `chain_results.tsv` for `nl-*`) and `fit_state.toml`.
  - Non-dep options (`top`, `jitter`, `distinct_origins`) are hashed in `ChainStarts::identity_value()` as a canonical JSON object under `"from_fit"`.
- **`starts_seed`:** normalized via `method.starts_seed.filter(|&s| s != effective_seed)` and folded into `StartSource` only when distinct from `seed`.

---

## Verification plan

1. **Unit tests (`fit::starts::tests`, `fit::chain_starts::tests`, `fit::gating::tests`):**
   - TOML and CLI parsing/refusal for `from_fit` (`top = 0`, negative/NaN `jitter`, `distinct_origins`, unknown keys, `--starts-top`/`--starts-jitter`/`--starts-distinct-origins` on non-`from_fit`).
   - Ranking drops non-finite `loglik`, breaks ties deterministically by `chain`, handles `distinct_origins = true` before `top`, computes `k = min(top_or_all, eligible, n_chains)`, and refuses 0 eligible rows.
   - Exact copies (`0..k`) are bit-equal (`to_bits()`) to source end points and refuse out-of-bounds values naming parameter, source chain, value, and target bounds.
   - Jittered starts (`k..n_chains`) reuse canonical `Transform::forward`/`inverse` (including `LogInterval` verified against `sim::inference::types::Transform`), stay strictly inside bounds even from bound-adjacent source points, and are parameter-name-keyed.
   - `identity_value()` distinguishes `top`, `jitter`, `distinct_origins`, and distinct `starts_seed`, while leaving existing rules unchanged when `starts_seed` is omitted or equals `seed`.
2. **Integration regression tests (`rust/crates/cli/tests/from_fit_starts.rs`):**
   - **Multi-stage origin collapse & lineage reconstruction:** Stage 1 → Stage 2 → Stage 3 chained `from_fit` runs verify `origin`, `parent_chain`, and `root_fit_id` across stages, exact-copy bit equality, and bounded jittered offspring; verifies single-origin collapse is flagged in `fit summary` and gating.
   - **`distinct_origins = true` selection:** when multiple stage-2 chains from one winning origin occupy the top ranks, `distinct_origins = true` preserves one best endpoint per distinct origin before applying `top`.
   - **Point-start ancestry propagation:** a `single` / `from_mle` fit passed through `from_fit` (with jittered fan-out) retains `PointShared` ancestry and `origin = "0"` and cannot establish independent multi-start agreement in `fit summary` or gating; `from_table` retains `UnknownExternal`.
   - **Incompatible target bounds:** narrowing target `[estimate.<p>] bounds` so an inherited exact endpoint lies outside them fails with a clear error naming parameter, source chain, value, and bounds (never silently clipped).
   - **`top > n_chains`:** verifies `k = min(top, eligible, n_chains)`, startup note reports effective selection, and `n_chains <= top` produces exact copies with no jittered offspring.
   - **Fixed `starts_seed` with varying inference `seed`:** running `uniform`, `lhs`, `from_prior`, `from_posterior`, and `from_fit` (with `jitter > 0`) at fixed `--starts-seed` and two different `--seed` values produces bit-identical `chain_starts.tsv` initial draws while using distinct inference seeds; omitting `--starts-seed` matches `--starts-seed <same as seed>` in run identity.
   - **IF2 → IF2 fan-out & legacy v2 compatibility:** verifies IF2 `chain_evaluations.tsv` source `loglik` + `se` retention, origin-aware `fit summary`, `camdl fit starts` parity, and clean reading of legacy v2 artifacts (no `origin`/`parent_chain` columns).
   - **Contract & golden tests:** `result_files::tests::the_contract_section_is_generated`, `every_contract_version_is_pinned_to_its_files`, and `fit_command::tests::each_method_computes_what_it_computed_before_the_move`.
