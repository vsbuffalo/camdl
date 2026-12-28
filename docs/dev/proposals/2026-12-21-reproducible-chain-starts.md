# Reproducible chain starts: explicit draw scales, keyed RNG, and `camdl fit starts`

Date: 2026-12-21. Status: Implemented.

Area: fit and profile chain starts, start identity, CLI. Depends on
`2026-12-21-no-invented-starts.md`, and builds on per-parameter start boxes
(`gh#1452`) and `starts = { from_table = "..." }` (`gh#1453`). The `file:line`
references below are to the code with `2026-12-21-no-invented-starts.md`
applied.

## Problem

A factorial experiment runs a grid of fits ("cells") that vary one factor at a
time: a model variant, a covariate calendar table, a fixed parameter, or an
additional estimated parameter. To attribute differences between two cells to
the factor that changed rather than to initialization luck, every cell must
start its chains from the same values for every parameter the cells share.
Before running multi-chain inference, the analyst also screens those starts by
simulating forward or running particle filters at each start row (a start
predictive check), which requires the start table on disk as a TSV before any
fit runs.

Projects currently work around this by reimplementing camdl's
`uniform_unconstrained` initializer in Python, writing one `starts.tsv`, and
passing it to each cell. That script breaks when model variants declare a shared
parameter with different kinds (for example `probability` in one variant and
`positive` in another), because the script parses `.camdl` declarations to match
camdl's kind-dependent draw scale.

### What already exists in camdl

Four pieces already in the codebase form the foundation for this proposal:

1. **No invented starts (`2026-12-21-no-invented-starts.md`).** Estimated
   parameters stay unbound in `CompiledModel::with_unbound`, `ParameterLayout`
   separates specifications from realised vectors, and the starts rule is the
   sole source of every chain's start. There is no implicit base-point draw
   (`draw_start_in_bounds` / `seed_estimate_starts` / `DefaultHasher` are gone),
   no `chains = 1` fallback to a base point, and no chain-0 special case under
   `uniform`. Every spread rule runs uniformly at any `n_chains >= 1`, and point
   rules (`single`, `from_mle`, `from_params`) never fall back to a box draw.
2. **Per-parameter start boxes (`gh#1452`).** `[estimate.<p>] starts = [lo, hi]`
   is implemented (`EstimateSpecV2::starts` in `fit/config_v2.rs`, validated in
   `runner::validate_start_boxes`, keyed in `fit_store::StartSource::boxes`,
   documented in `docs/fit-toml.md`). Box-spreading rules (`lhs`, `uniform`,
   `uniform_unconstrained`, and `from_prior`'s no-prior fallback) draw inside
   `starts` while search transforms, walls, and prior truncation stay on
   resolved `bounds`.
3. **Analyst-ordered start tables (`gh#1453`).**
   `starts = { from_table = "starts.tsv" }` assigns row `i` to chain `i`
   (0-based, no seed shuffle, no silent redraw on unscoreable starts, extra
   columns ignored, keyed by file bytes; `fit/chain_starts.rs:1152`).
4. **Standalone LHS search-box designs.** `camdl design lhs`
   (`rust/crates/cli/src/design.rs`) writes a parameter table
   (`point_id\t<params...>`) over resolved search `bounds` with no run-store
   writes for `camdl simulate --sweep-file` and `camdl pfilter --sweep-file`.
   *(Amended in `eb451c2aa`: `build_lhs_chain_starts` was subsequently keyed by
   parameter name, so both `starts = "lhs"` and `camdl design lhs` now share
   the parameter-keyed sampler and produce different draws at the same seed
   from `eb451c2aa` on.)*

### Remaining defects

Four concrete defects prevent camdl from serving the factorial workflow:

1. **Sequential per-chain RNG couples unrelated parameters.** In
   `rust/crates/cli/src/fit/init.rs` (`build_uniform_chain_starts` at `:38`,
   `build_lhs_chain_starts` at `:67`, `build_uniform_unconstrained_chain_starts`
   at `:108`) and `rust/crates/cli/src/fit/chain_starts.rs` (`draw_from_prior`
   at `:877`), one `StatefulRng` is created per chain (or once for the whole LHS
   design) and consumed sequentially across parameters. `build_fit_layout` sorts
   estimated parameters by name (`runner.rs:714`), so reordering entries in
   `fit.toml` is already neutral under `fit run`, but adding, removing, or
   renaming one parameter shifts the RNG state seen by every lexicographically
   later parameter and scrambles their starts across cells. Direct callers that
   do not sort specs also depend on slice order.
2. **Whole-chain bound-end redraws couple parameters on edge cases.** In
   `chain_starts::draw_chain_starts` (`chain_starts.rs:662-680`), if any single
   drawn parameter lands `within_rounding_of_an_end` of its search bounds
   (`ctx.layout.estimated()`), the loop re-runs the entire rule at a derived
   seed and replaces every parameter of that chain. Adding a parameter or
   tightening one parameter's `bounds` can therefore alter other parameters'
   starts in the same chain.
3. **Start draw scale is coupled to `ParamKind`.**
   `runner::build_start_draw_specs` (`runner.rs:3941`) derives each parameter's
   start-drawing transform from its `.camdl` kind
   (`derive_transform_with_bounds(estimated_kind(ir_param)?, (s_lo, s_hi))`),
   and `init.rs` reads `spec.transform.log_spaced()`. Two models that share the
   same `[estimate.<p>] starts = [lo, hi]` but declare `<p>` as `probability` in
   one model and `positive` in the other draw on different scales (linear vs.
   log).
4. **No command materializes a `fit.toml`'s starts without fitting.**
   `camdl design lhs` only generates Latin-hypercube designs over search
   `bounds` and does not read `[method].starts`, `[method].chains`, or
   `[estimate.<p>] starts`. Furthermore, even with keyed draws, a bare spread
   rule (`starts = "uniform_unconstrained"`) does not keep cells aligned when a
   start fails preflight in one cell and succeeds in another, because
   `preflight_spread_starts` (`runner.rs:877`), PGAS (`pgas.rs:1149`), and PMMH
   (`pmmh.rs:631`) redraw unscoreable chains per fit. Materializing each cell's
   starts with `camdl fit starts`, screening them, and running each cell with
   `starts = { from_table = ... }` is required for guaranteed cross-cell
   alignment.

---

## Requirements

This proposal covers three parts:

1. **Explicit draw scale on `[estimate.<p>]`.** Keep the shipped
   `[estimate.<p>] starts = [lo, hi]` key and add
   `start_scale = "linear" | "log"`. Require `start_scale` whenever `starts` is
   written so draw scale never depends on `ParamKind` for a start box. Define
   its interaction with `bounds` and with non-box rules (`from_prior`,
   `from_table`, `from_posterior`, `single`, `from_mle`, `from_params`).
2. **Per-`(rule, seed, param_name, chain_id, filter_attempt, check_attempt, off_end_attempt)`
   keyed draws.** Every spread draw must satisfy five invariants, each covered
   by an automated bit-exact test:
   - **2a.** Adding, removing, or reordering estimated parameters leaves every
     other parameter's starts bit-for-bit identical (enforced in the generator
     itself, independent of caller-side sorting).
   - **2b.** Changing `[estimate.<p>] bounds` changes no start when `starts` and
     `start_scale` are unchanged and the drawn starts remain inside `bounds`.
   - **2c.** Changing one parameter's `starts` range changes only that
     parameter, and each chain keeps the same underlying unit-interval draw `u`
     within the new range.
   - **2d.** Chains `0..n-1` are bit-for-bit identical in a fit with `m > n`
     chains, for all `n >= 1`.
   - **2e.** Two models estimating a parameter with the same name, `starts`
     range, and `start_scale` receive bit-for-bit identical starts for it even
     when the models declare different parameter kinds or domains (`probability`
     vs. `positive`).

   The invariants hold for every chain whose first draw passes
   `CompiledModel::check_params`, the check that a parameter vector meets the
   model's value conditions (for example a Fourier forcing period above zero). A
   chain whose draw fails that check is redrawn whole, every parameter at once,
   because the check reports the failed condition and not the parameter that
   caused it. That chain's starts are outside 2a–2e. For example, if cell B
   estimates a parameter that cell A does not, and chain 3's draw of it fails
   the check in cell B, chain 3 of cell B is redrawn and its `R0` no longer
   equals chain 3's `R0` in cell A. `camdl fit starts` and `camdl fit run` name
   every chain redrawn this way (see "Output TSV format and stderr summary").

   The invariants cover `uniform_unconstrained`, `uniform`, and `from_prior`.
   *(Amended in `eb451c2aa`: `starts = "lhs"` and `camdl design lhs` were
   subsequently keyed by parameter name via
   `start_rng("lhs", seed, param_name, n_chains, 0, 0, 0)`, giving parameter-set,
   order, range, and kind/domain invariance at a fixed chain count `n_chains`;
   changing `n_chains` still changes the `n`-stratum partition.)*
3. **Standalone start-table export (`camdl fit starts`).** A command that
   materializes a `fit.toml`'s start table to a TSV (or stdout) without writing
   to the run store or running a particle filter, sharing parameter resolution,
   `ParameterLayout`, and `check_params` validation with `camdl fit run` through
   a common seam, matching `fit run`'s seed and effective chain-count rules, and
   emitting a `point_id`-indexed TSV accepted directly by
   `camdl simulate --sweep-file`, `camdl pfilter --sweep-file`, and
   `starts = { from_table = ... }`.

Out of scope: reproducing any existing external Python start table bit for bit;
and changing `from_posterior` or `from_mle` semantics. (LHS was originally out
of scope here and later brought into parameter-name keying in `eb451c2aa`; see
item 4 below.)

---

## Design

### 1. Config surface: `[estimate.<p>] starts` and `start_scale`

#### Wire syntax and types

Keep `[estimate.<p>] starts = [lo, hi]` (`start = X` remains the explicit scalar
starting value read only by `single` and by `from_mle` / `from_params` for
parameters absent from the source). Add an optional flat key `start_scale` on
`EstimateSpecV2`:

```rust
// rust/crates/cli/src/fit/config_v2.rs

/// Scale on which box-drawing start rules (`uniform_unconstrained`, `uniform`,
/// `lhs`, and `from_prior`'s no-prior fallback) map a unit-interval draw `u`
/// onto `[lo, hi]`. Hashed into a run's identity as this type
/// (`fit_store::StartSource::scales`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize, Serialize, store::Identity)]
#[identity(tag = "fit_start_scale", version = 1)]
#[serde(rename_all = "snake_case")]
pub enum StartScale {
    /// `θ = lo + u * (hi - lo)`.
    Linear,
    /// `θ = lo * (hi / lo).powf(u)`. Requires `lo > 0.0`.
    Log,
}

impl StartScale {
    pub fn as_str(self) -> &'static str {
        match self {
            StartScale::Linear => "linear",
            StartScale::Log => "log",
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EstimateSpecV2 {
    #[serde(default)]
    pub bounds: Option<(f64, f64)>,

    #[serde(default)]
    pub prior: Option<EstimatePriorSpec>,

    #[serde(default)]
    pub start: Option<f64>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub starts: Option<(f64, f64)>,

    /// Draw scale for start-point generation. Required whenever `starts` is
    /// set (so the start distribution is fully stated in `fit.toml` and never
    /// depends on the model's `ParamKind`). When `starts` is omitted and draws
    /// come from `bounds`, `start_scale` is optional and overrides the
    /// kind-derived scale when written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_scale: Option<StartScale>,
}
```

A flat `start_scale` key works in single-line inline tables
(`R0_term = { bounds = [1, 500], starts = [7.1, 82], start_scale = "log" }`),
works when `starts` is omitted and draws come from `bounds`, and keeps
`EstimateSpecV2` strictly typed under `#[serde(deny_unknown_fields)]`.

#### Required `start_scale` beside `starts`; kind-derived default on `bounds`

1. **When `[estimate.<p>] starts = [lo, hi]` is written:** `start_scale` is
   **required**. A config that writes `starts = [lo, hi]` without
   `start_scale = "linear"` or `start_scale = "log"` is refused at validation
   with an error naming the parameter and showing both spellings.
   - A linear default would put ~90% of starts for a rate boxed `[1e-5, 1]` in
     the top decade without an error.
   - A kind-derived default would silently draw on different scales across two
     models that declare one parameter as `probability` and as `positive`, and
     no single fit can detect that mismatch because a fit compiles one model.
   - Requiring `start_scale` beside `starts` makes invariant 2e hold without a
     default or heuristic notice. Existing configs with bare `starts = [lo, hi]`
     stop loading; under alpha posture (`CLAUDE.md`, `VERSIONING.md`), docs and
     the `gh#1452` tests are updated in the same change.
2. **When `[estimate.<p>] starts` is omitted (drawing from `bounds`):**
   - If `start_scale` is written explicitly, it overrides `ParamKind`.
   - If `start_scale` is omitted, the scale stays as today: `Log` for positive
     kinds (`rate`, `positive`, `count`, `duration`) with `lo > 0` under
     `uniform_unconstrained` and `lhs`; `Linear` otherwise (including `uniform`,
     which stays `Linear` unless `start_scale = "log"` is written explicitly).

#### Validation

Validated in `runner::validate_start_boxes` (called by `fit run`, `fit starts`,
`profile --fit`, and `StartSource::of`):

1. If `starts = [s_lo, s_hi]` is given:
   - `start_scale` must be `Some(_)`. If `None`, refuse:
     `parameter '{name}': [estimate.{name}] starts = [{s_lo}, {s_hi}] requires start_scale = "linear" or start_scale = "log"`.
   - `s_lo` and `s_hi` must be finite with `s_lo < s_hi`.
   - `(s_lo, s_hi)` must lie inside the resolved search bounds `(b_lo, b_hi)`
     (which already enforce the model's declared domain and kind support).
2. If `start_scale = Some(StartScale::Log)` is given:
   - The effective draw box `(d_lo, d_hi)` (`starts` if present, else resolved
     `bounds`) must have `d_lo > 0.0`. A `start_scale = "log"` with
     `d_lo <= 0.0` (including `−∞` or `0.0`) is refused with an error naming the
     parameter and interval.

#### Interaction with non-box rules and unused-key notes

Because point rules never fall back to box draws
(`2026-12-21-no-invented-starts.md`), the interaction of `starts` and
`start_scale` with every rule has no fallback special cases:

- **`uniform_unconstrained`, `uniform`, `lhs`:** always read `starts` (else
  `bounds`) and the resolved `StartScale` for every estimated parameter at every
  chain count (`chains >= 1`).
- **`from_prior`:** for a parameter with a sampleable prior, draws from that
  prior truncated to resolved `bounds`, ignoring `starts` and `start_scale` and
  emitting an unused-key startup note if either key was written. For a parameter
  with no sampleable prior (omitted or `flat`), falls back to drawing uniformly
  within `starts` (else `bounds`) using the resolved `StartScale` (replacing the
  linear-only fallback at `chain_starts.rs:902`).
- **`from_table`, `from_posterior`, `single`, `from_mle`, `from_params`:** never
  draw from a box. They ignore `starts` and `start_scale` for every estimated
  parameter and emit the unused-key startup note for any parameter that declares
  either key (parallel to `chain_starts::unused_written_starts` for scalar
  `start`).

---

### 2. Keyed RNG and draw rules (Properties 2a–2e)

#### Internal draw-spec representation

Introduce `StartDrawSpec` so `init.rs` does not derive draw scale from
`Transform::log_spaced()` (which couples scale to `ParamKind`):

```rust
// rust/crates/cli/src/fit/init.rs

/// One estimated parameter's start-drawing specification, decoupled from its
/// search transform, written scalar `start`, model `ParamKind`, and position
/// in the model's parameter list (a drawn start is addressed by name).
#[derive(Debug, Clone)]
pub struct StartDrawSpec {
    pub name: String,
    /// Effective draw box: `[estimate.<p>] starts` if given, else resolved
    /// search `bounds`. Ends may be infinite if neither is finite (refused
    /// before box-spreading builders run).
    pub draw_bounds: (f64, f64),
    /// Effective draw scale (`Linear` or `Log`).
    pub scale: StartScale,
}
```

`StartContext` (`chain_starts.rs:592`) keeps `layout: &'a ParameterLayout`
(search-domain transforms for `within_rounding_of_an_end`, `from_table` bounds
checks, `from_prior` truncation, and written scalar `start` values for `single`
/ incomplete `from_mle` / `from_params`), `priors`, and `check_model`, while its
`draw_specs` field changes type from `&'a [EstimatedSpec]` to
`&'a [StartDrawSpec]`.

Scale resolution lives in one function called by `build_start_draw_specs`,
`StartSource::of`, and `camdl fit starts`'s stderr summary:

```rust
// rust/crates/cli/src/fit/runner.rs

/// Resolve the start-draw scale for one estimated parameter under `rule`.
///
/// - When `spec.start_scale` is written (mandatory when `spec.starts` is set),
///   return it directly regardless of `ParamKind`.
/// - Otherwise (drawing from `bounds` with no explicit `start_scale`):
///   under `Spread::Uniform`, return `StartScale::Linear`; under all other
///   box-drawing rules, return `StartScale::Log` iff the parameter's kind is
///   positive and the resolved lower bound is strictly positive, else
///   `StartScale::Linear`.
pub fn resolve_start_scale(
    spec: &EstimateSpecV2,
    ir_param: &ir::parameter::Parameter,
    rule: &ChainStarts,
) -> Result<StartScale, String>
```

#### Deterministic stream keyed by `(rule, seed, param_name, chain_id, filter_attempt, check_attempt, off_end_attempt)`

Add a 32-byte seed constructor to `sim::rng::StatefulRng`
(`rust/crates/sim/src/rng.rs`, outside the high-risk inference files):

```rust
impl StatefulRng {
    /// Construct a ChaCha8 stream directly from a 32-byte seed digest.
    pub fn from_seed_bytes(seed_bytes: [u8; 32]) -> Self {
        StatefulRng { inner: ChaCha8Rng::from_seed(seed_bytes), algo: DEFAULT_BINOMIAL }
    }
}
```

In `rust/crates/cli/src/fit/init.rs`, derive every per-parameter start stream
with SHA-256 (`sha2` is already a direct dependency of `cli`):

```rust
use sha2::{Digest, Sha256};

const START_RNG_DOMAIN: &[u8] = b"camdl:chain_start:v1";

/// Deterministic, compiler-independent RNG stream keyed solely by
/// `(rule_tag, seed, param_name, chain_id, filter_attempt, check_attempt, off_end_attempt)`.
pub(crate) fn start_rng(
    rule_tag: &str,
    seed: u64,
    param_name: &str,
    chain_id: usize,
    filter_attempt: usize,
    check_attempt: usize,
    off_end_attempt: usize,
) -> StatefulRng {
    let mut h = Sha256::new();
    h.update(START_RNG_DOMAIN);
    h.update((rule_tag.len() as u64).to_le_bytes());
    h.update(rule_tag.as_bytes());
    h.update(seed.to_le_bytes());
    h.update((param_name.len() as u64).to_le_bytes());
    h.update(param_name.as_bytes());
    h.update((chain_id as u64).to_le_bytes());
    h.update((filter_attempt as u64).to_le_bytes());
    h.update((check_attempt as u64).to_le_bytes());
    h.update((off_end_attempt as u64).to_le_bytes());
    let digest: [u8; 32] = h.finalize().into();
    StatefulRng::from_seed_bytes(digest)
}
```

Carrying all three nested retry counters explicitly keeps every retry loop
disjoint under one domain tag with no XOR seed salts:

- `filter_attempt`: `0` on the initial draw (`draw_chain_starts`),
  `1..=MAX_START_ATTEMPTS` on filter-failure retries (`redraw_chain_start`,
  called by IF2 preflight, PGAS, and PMMH).
- `check_attempt`: `0` on the first candidate for a given `filter_attempt`,
  `1..MAX_START_ATTEMPTS` when `CompiledModel::check_params` refuses a candidate
  vector (for example a Fourier forcing with `period <= 0`).
- `off_end_attempt`: `0` on the first draw for a parameter,
  `1..=MAX_START_ATTEMPTS` when that single parameter lands
  `within_rounding_of_an_end` of its search bounds.

Length-prefixing `rule_tag` and `param_name` prevents concatenation collisions.
Using `SHA-256` into `ChaCha8Rng::from_seed` is stable across Rust toolchains
and supplies an arbitrary-length stream for `from_prior` rejection sampling.

#### Mapping `u ∈ [0, 1)` to natural scale

`StatefulRng::uniform()` draws on `[0, 1)` (`rust/crates/sim/src/rng.rs:888`).
One shared helper maps `u` onto `[lo, hi]`:

```rust
fn map_unit_to_box(lo: f64, hi: f64, scale: StartScale, u: f64) -> f64 {
    match scale {
        StartScale::Log => lo * (hi / lo).powf(u),
        StartScale::Linear => lo + u * (hi - lo),
    }
}
```

Under `uniform`, `u == 0.0` maps to `lo` exactly (`lo + 0.0 * (hi - lo) == lo`
and `lo * (hi / lo).powf(0.0) == lo`). When the start box shares `lo` with the
search bounds (`ctx.layout.estimated()`), the per-parameter off-end redraw below
detects `within_rounding_of_an_end` on that parameter alone and redraws it at
`off_end_attempt = 1`. Under `uniform_unconstrained`,
`z = (u0 * 2.0 - 1.0) * 2.0` lies in `[-2, 2)`, so `sigmoid(z)` lies in
`[0.1192, 0.8808)`, strictly interior.

The unit draw `u` is the same on every platform. The mapped value is not
guaranteed to be: `powf` (the log scale) and `exp` (the sigmoid) have
platform-dependent precision. "Testing", "What the tests establish", gives the
consequence.

#### Behavior per rule

| Rule                    | RNG keying (at `(filter_attempt = f, check_attempt = c, off_end_attempt = e)`) | Draw formula                                                                                                                                                                   | 2a  | 2b   | 2c  | 2d  | 2e             |
| ----------------------- | ------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --- | ---- | --- | --- | -------------- |
| `uniform_unconstrained` | `start_rng("uniform_unconstrained", seed, name, chain_id, f, c, e)`            | `z = (rng.uniform() * 2.0 - 1.0) * 2.0` (Stan `init_radius = 2`, Stan Reference Manual, "Initialization"); `u = 1.0 / (1.0 + (-z).exp())`; `map_unit_to_box(lo, hi, scale, u)` | Yes | Yes  | Yes | Yes | Yes            |
| `uniform`               | `start_rng("uniform", seed, name, chain_id, f, c, e)`                          | `u = rng.uniform()`; `map_unit_to_box(lo, hi, scale, u)`                                                                                                                       | Yes | Yes  | Yes | Yes | Yes            |
| `from_prior`            | `start_rng("from_prior", seed, name, chain_id, f, c, e)`                       | Sampleable prior: rejection-sample inside `bounds` (up to `MAX_PRIOR_BOX_REDRAWS`); fallback if exhausted or no prior: `map_unit_to_box(lo, hi, scale, rng.uniform())`         | Yes | Yes* | Yes | Yes | Yes (fallback) |

\*For `from_prior`, changing `bounds` leaves a parameter's draw unchanged
whenever the first prior draw lies inside both old and new bounds; if a
tightened bound rejects that draw, rejection sampling advances only that
parameter's stream.

Key behavioral details:

1. **Uniform behavior at every chain count and chain index.** Because
   `2026-12-21-no-invented-starts.md` removed both the `chains = 1` fallback and
   the `uniform` chain-0 base-point special case, every keyed rule uses one
   formula for every `chain_id >= 0` and every `n_chains >= 1`. Property 2d
   therefore holds for all `n >= 1` under `uniform_unconstrained`, `uniform`,
   and `from_prior`.
2. **Per-parameter bound-end redraw.** In `chain_starts::draw_chain_starts`, if
   parameter `p` of chain `c` (drawn under `uniform_unconstrained`, `uniform`,
   or `from_prior`) lands `within_rounding_of_an_end` of its search bounds
   (`ctx.layout.estimated()`), only `(c, p)` advances
   `off_end_attempt = 1..=MAX_START_ATTEMPTS`. Other parameters in chain `c` are
   untouched. Non-drawn starts (`single`, `from_table`, `from_posterior`,
   `from_mle`, `from_params`) are never redrawn off ends.
3. **Single-chain retries for `check_params` and filter failures.** Under the
   three keyed rules, both the `check_params` retry (`check_attempt`) and
   `redraw_chain_start` (`filter_attempt`) redraw only the single failing chain
   `chain_id` (not all `n_chains` chains). A retry of one chain never alters or
   even draws any other chain. Within that chain, both retries redraw every
   parameter, so a chain that takes either retry is outside invariants 2a–2e
   (see "Requirements", part 2). The off-end redraw of item 2 is the only retry
   that moves one parameter alone.
4. **LHS (amended in `eb451c2aa`).** Originally left on its single sequential
   stream in this proposal, `init::build_lhs_chain_starts` (shared by both
   `starts = "lhs"` and `camdl design lhs`) was subsequently updated in
   `eb451c2aa` so each parameter draws its Fisher-Yates stratum permutation and
   per-stratum jitters from `start_rng("lhs", seed, param_name, n_chains, 0, 0, 0)`.
   Consequences:
   - Adding, removing, or reordering estimated parameters leaves every shared
     parameter's LHS column bit-for-bit identical at a fixed `(n_chains, seed)`.
   - `camdl design lhs` and `starts = "lhs"` still share one implementation and
     match bit-for-bit when drawing from `bounds`, and both produce different
     values at the same seed from `eb451c2aa` on compared to earlier builds.
   - Changing `chains` still changes the `n`-stratum partition by definition;
     workflows that also need chain-count prefix invariance use
     `uniform_unconstrained`, `uniform`, or `from_prior`.
   - `lhs`'s off-end, `check_params`, and filter retries stay on the
     derived-seed whole-design path (`chain_starts.rs`).
5. **`camdl profile --fit` inherits keyed draws automatically.** `profile` draws
   its nuisance starts once through `runner::build_start_draw_specs` and
   `chain_starts::draw_chain_starts` (`profile.rs:1461-1555`), so it picks up
   `start_scale` validation and keyed draws automatically. Profile runs already
   key each stored point by its realised nuisance start values
   (`profile_store.rs`), so stored profiles cannot serve stale results.

#### Run identity and versioning

Changing the start generator changes the starting vectors of existing fits using
`uniform_unconstrained`, `uniform`, and `from_prior`. Fits using `lhs` with no
`start_scale` keep their starts. Per `CLAUDE.md` (alpha posture) and
`VERSIONING.md`, we do not add versioned rule names such as
`uniform_unconstrained_v2`.

Instead:

1. Keep the existing rule names (`uniform_unconstrained`, `uniform`,
   `from_prior`).
2. Bump `fit_store::StartSource` (`rust/crates/cli/src/fit_store.rs:260`) from
   `#[identity(tag = "fit_starts", version = 4)]` (set by
   `2026-12-21-no-invented-starts.md`) to `version = 5`, add `scales`, and pass
   `model: &ir::Model` into `StartSource::of` (already in scope at
   `fit_command.rs:459`):

   ```rust
   #[derive(store::Identity, Clone, Debug)]
   #[identity(tag = "fit_starts", version = 5)]
   pub(crate) struct StartSource {
       pub rule: String,
       pub input: StartInput,
       pub written: BTreeMap<String, Finite>,
       pub boxes: BTreeMap<String, (Finite, Finite)>,
       /// Resolved start-draw scale for every estimated
       /// parameter whose start is drawn from a box under the active rule
       /// (`uniform_unconstrained`, `uniform`, `lhs`, and `from_prior`
       /// parameters without a sampleable prior). Computed via
       /// `runner::resolve_start_scale`, so spelling a `bounds` default
       /// explicitly keys identically to omitting it.
       pub scales: BTreeMap<String, StartScale>,
   }

   impl StartSource {
       pub fn of(
           method: &Method,
           estimate: &IndexMap<String, EstimateSpecV2>,
           model: &ir::Model,
           input: StartInput,
       ) -> Result<StartSource, String>
   }
   ```

   **Scope of `scales` across rules:** Unlike `boxes` (which copies every
   written `starts` box regardless of rule), `scales` is populated **only** for
   parameters that actually draw from a box under the active rule: every
   estimated parameter with a finite draw box under `uniform_unconstrained`,
   `uniform`, and `lhs`, and every parameter with no sampleable prior (and a
   finite draw box) under `from_prior`. For `single`, `from_mle`, `from_params`,
   `from_table`, `from_posterior`, and `from_prior` parameters that have a
   sampleable prior, no box draw occurs — and since
   `2026-12-21-no-invented-starts.md` removed point-rule box fallbacks, those
   rules have no meaningful draw scale to resolve — so `scales` leaves them out.
   Writing `start_scale` explicitly on `bounds` to match the kind-derived
   default hashes identically to omitting it, and changing a live `start_scale`
   always re-keys.
3. Document the `fit_starts` v4 -> v5 bump under _Run identity_ in the release
   notes as a deliberate re-key.

#### Every new input and its class

`docs/engineering/run-identity.md` sorts each input of a stored run into
identity (hashed into the run id), presentation or provenance, and its table
"Where a change lands" says where each kind of input is placed and which test
pins it. This proposal adds one key to the fit file and one command.

| Input                                                                    | Class                                                                                                                          | Where it lands                                               | Pinned by                             |
| ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------- |
| `[estimate.<p>] start_scale` in the fit file                             | Identity of the run, not of the problem: it changes where chains start and nothing about what is fitted, like `start`/`starts` | `StartSource::scales`, as a `StartScale`                     | the three tests below                 |
| `camdl fit starts` and its arguments                                     | None declared: the command stores no result, as `camdl design lhs` stores none                                                 | nowhere in the store                                         | the "No store and no data" test       |
| The table `camdl fit starts` writes, when a fit reads it as `from_table` | Identity of that fit run                                                                                                       | `StartInput::File`, which hashes the file's bytes (existing) | existing `from_table` identity tests  |
| `camdl fit run` flags                                                    | No flag is added                                                                                                               |                                                              | `every_fit_run_argument_is_declared`  |
| `camdl profile --fit`                                                    | Identity (existing): a profile keys the text of the fit file or of the stored `problem.toml` and `method.toml`                 | unchanged, so a changed `start_scale` re-keys the profile    | `every_profile_input_keeps_its_class` |

Two places read `[estimate.<p>]` for identity: `fit_store::problem_estimate`
takes the problem's half (`bounds`, `prior`) and `StartSource::of` takes the
run's half (`start`, `starts`, and now `start_scale`). `problem_estimate`
destructures `EstimateSpecV2` with every field named (`fit_store.rs:877`), so a
new key does not compile until it is named there. `StartSource::of` reads its
half by field access (`fit_store.rs:337-347`), so a key could be named as the
run's at `:877` and then hashed by nothing. This proposal changes
`StartSource::of` to destructure `EstimateSpecV2` with every field named as
well. A key added to `[estimate.<p>]` then fails to compile in both places until
each says whether it takes it.

Tests, in `rust/crates/cli/src/fit_command/tests.rs`, each running the binary
into fresh stores as the class checks do:

- Two `fit run`s that differ only in one parameter's `start_scale`, under
  `uniform_unconstrained`, have the same problem id, different run ids and
  different `chain_starts.tsv`.
- The same pair under `starts = "single"` have the same run id and the same
  stored files, because no box is drawn from.
- Two `fit run`s whose files differ only in writing the kind-derived scale
  explicitly on a parameter drawn from `bounds` have the same run id and the
  same stored files.

---

### 3. `camdl fit starts` command and shared resolution seam

#### Shared seam with `camdl fit run`

Today `fit run` reaches `draw_chain_starts_for` only through
`FitRunConfig::build_with_reparams`
(`rust/crates/cli/src/fit/runner.rs:343-366`), which runs three observation-free
steps (`resolve_fit_parameters`, `build_fit_layout`,
`CompiledModel::with_unbound`) and then loads and validates the observation
streams (`:373-436`). Extracting those three pre-observation steps into a shared
constructor gives `camdl fit starts` exact parity with `camdl fit run` without
loading observation streams when not needed:

```rust
// rust/crates/cli/src/fit/runner.rs

/// Resolved model, `ParameterLayout`, and unbound `CompiledModel` — the exact
/// inputs `draw_chain_starts_from_prepared` needs.
///
/// Built without loading observation streams, except when the model or config
/// declares an observation-anchored start (`obs_anchor::fit_resolves`), in
/// which case `resolve_fit_parameters` resolves that anchor from `[data]`
/// (the same exception `camdl design lhs` documents at `design.rs:108-110`).
pub(crate) struct PreparedStartInputs {
    pub model_declared: ir::Model,
    pub model_ir_json: String,
    pub resolved: crate::params_resolver::ResolvedParameters,
    pub layout: ParameterLayout,
    pub compiled: CompiledModel,
}

pub(crate) fn prepare_start_inputs(
    fit: &super::config_v2::Problem,
) -> Result<PreparedStartInputs, String>
```

Both `FitRunConfig::build_with_reparams` and `camdl fit starts` call
`prepare_start_inputs(fit)` and draw through the same
`draw_chain_starts_from_prepared(&prepared, &fit.estimate, &resolved_starts, n_chains, seed)`
helper (with `draw_chain_starts_for` delegating to the same core). Because
`prepared.compiled` is passed as `check_model: Some(&prepared.compiled)`,
`camdl fit starts` runs the exact same `CompiledModel::check_params` validation
and redraws (e.g. positive Fourier periods) that `camdl fit run` runs before any
filter pass.

Observation-data behavior follows directly from that seam:

- For models without observation anchors (`obs_anchor::fit_resolves` is false),
  `camdl fit starts` never reads `[data.observations]` or `[data].file`.
- For models anchored to their observed window (for example
  `simulate { from = first_obs }` or `[simulate] from = "first_obs"`),
  `resolve_fit_parameters` resolves the anchor from `[data]` just as `fit run`
  and `design lhs` do, so the observation file must be readable.

#### CLI interface

Add `Starts(args::FitStartsArgs)` to `FitCmd` (`rust/crates/cli/src/main.rs`):

```bash
camdl fit starts <FIT_TOML> [--seed <U64>] [-o|--output <PATH>] \
    [--chains <USIZE>] [--starts <RULE>] [--starts-chains <IDS>] \
    [--store <DIR>] [--allow-nonconverged-source]
```

Argument semantics (aligned with `fit run` and `design lhs`):

- `<FIT_TOML>`: path to a `fit.toml` config.
- `--seed <U64>`: matches `fit run`
  (`rust/crates/cli/src/fit/run_config.rs:68,474-482`):
  - If neither `--seed` nor `fit_seeds` is set: default seed is **`1`**.
  - If `--seed` is passed on a file that declares `fit_seeds`: **refused** with
    the same error as `fit run`
    (`--seed sets the single seed of a fit, and <file> declares fit_seeds, which replaces it...`).
  - If `fit_seeds` has length 1: uses `fit_seeds[0]`.
  - If `fit_seeds` has more than 1 seed: **refused** with an error explaining
    that `camdl fit starts` writes one table for one seed (remove `fit_seeds`
    and pass `--seed <N>`, or run on a single-seed config).
- `-o` / `--output <PATH>`: output TSV path (matching `camdl design lhs` at
  `args/mod.rs:3184`). When omitted, writes the TSV to stdout.
- `--chains <USIZE>`: overrides `[method].chains`. Required when the file has no
  `[method]` table and the resolved rule is a spread rule.
- `--starts <RULE>` / `--starts-chains <IDS>`: overrides `[method].starts` using
  the same grammar as `fit run --starts`.
- `--store <DIR>` / `--allow-nonconverged-source`: used only when the resolved
  rule reads a stored-fit handle (`from_posterior = "@scout"`,
  `from_mle = "@mle"`).
- **No `--sweep` flag:** `fit run --sweep` only sweeps parameters in `[fixed]`
  and refuses any parameter in `[estimate]` (`fit_command.rs:204-210`). Every
  sweep cell therefore has identical `[estimate]` parameters, boxes, scales,
  priors, and starts; a single `camdl fit starts fit.toml` produces the start
  table shared across all sweep points.

#### Effective row count and point rules

`sweep::read_sweep_file` refuses duplicate rows (`sweep.rs:137,228,465`), and
the deterministic NLopt optimizers collapse any point rule to 1 chain
(`fit/nlopt_method.rs:132`). `camdl fit starts` therefore emits:

- **Spread rules** (`uniform_unconstrained`, `uniform`, `lhs`, `from_prior`,
  `from_posterior`, `from_table`): `n_chains` rows (`point_id` `0..n_chains-1`),
  where `n_chains` is `--chains` if given, else `method.algorithm.chains()`. (If
  `from_posterior` draws from a file with fewer rows than `n_chains`, the
  existing row-reuse warning fires on stderr and notes that `--sweep-file`
  refuses duplicate rows.)
- **Point rules** (`single`, `from_mle`, `from_params`): **1 row**
  (`point_id = 0`), regardless of `[method].chains`, because every chain starts
  at that one vector. When `[method].chains > 1` (and the method is not an NLopt
  optimizer, which already runs 1 chain), stderr prints a note:
  `note: starts = "<rule>" puts all <K> chains at one point; writing 1 unique row`.
  The emitted 1-row TSV is valid input for `simulate --sweep-file` and
  `pfilter --sweep-file`.

#### Output TSV format and stderr summary

The TSV (stdout or `--output`) has no `#` comment lines, tab-separated fields, a
trailing newline, `point_id` as column 0, and estimated parameters sorted
lexicographically by name:

```tsv
point_id	R0_term	rho
0	18.4239104829102	0.6418293012938
1	41.9023819201483	0.2391029384712
```

Each floating-point value is formatted with `f64::to_string()` (Ryu shortest
round-trip representation, parsing back to the exact IEEE 754 bit pattern).
Using `point_id` matches `camdl design lhs` and works directly with
`camdl simulate --sweep-file`, `camdl pfilter --sweep-file`, and
`starts = { from_table = ... }` with no change to `sweep::read_sweep_file`.

Because the TSV carries no metadata, `camdl fit starts` prints a concise summary
to **stderr** (never stdout):

- resolved starts rule (and why, when defaulted),
- resolved seed and number of rows written,
- unused-`starts` / unused-`start_scale` / unused-`start` notes (same logic as
  `fit run`),
- one note per row that was redrawn after `check_params` refused its first draw,
  giving the row, the refused values and the reason:
  `note: row 3 was redrawn whole: check_params refused its first draw (<reason>); its values do not align with a table drawn for another config`.
  `fit run` prints the same note for the chain and already records the refused
  draw in `chain_starts.tsv`,
- one line per estimated parameter naming its draw source (`starts` box,
  `bounds` box, `prior`, `table`, `posterior`, `mle`, `params`, or written
  `start`) and resolved scale (`linear` or `log`, noting whether explicit or
  kind-derived, when drawn from a box).

`camdl fit starts` writes nothing to the run store and runs no particle filter.

---

### 4. Factorial workflow and before / after `fit.toml`

#### Why a bare spread rule alone is not enough for factorial alignment

Under any bare spread rule (`starts = "uniform_unconstrained"`, `lhs`,
`uniform`, `from_prior`), row `i` of `camdl fit starts fit.toml --seed N` equals
chain `i`'s initial `check_params`-passing start in
`camdl fit run fit.toml --seed N` bit for bit. However, during `fit run`, if
chain `i`'s start cannot be scored by the particle filter
(`preflight_spread_starts` in `runner.rs:877`, PGAS in `pgas.rs:1149`, PMMH in
`pmmh.rs:631`), that cell redraws chain `i` per fit. A start that fails in cell
A and scores in cell B leaves the two cells on different starts for chain `i`,
recorded only in each cell's `chain_starts.tsv`.

A factorial experiment that requires guaranteed cross-cell start alignment uses
the following recipe:

1. Declare shared `[estimate.<p>] starts = [lo, hi]` and
   `start_scale = "linear" | "log"` in each cell's `fit.toml` (plus any
   cell-specific parameters).
2. Materialize each cell's start table at the same seed:

   ```bash
   camdl fit starts cell_a.toml --seed 7 --output starts_a.tsv
   camdl fit starts cell_b.toml --seed 7 --output starts_b.tsv
   ```

   Under `uniform_unconstrained`, `uniform`, and `from_prior` (not `lhs`), by
   invariants 2a–2e every shared parameter column is bit-for-bit identical
   between `starts_a.tsv` and `starts_b.tsv`, even if `cell_b.toml` estimates an
   extra parameter or uses a model variant with a different `ParamKind` for a
   shared parameter. Each cell needs its own TSV when parameter sets differ,
   because `from_table` refuses a missing column.

   The one exception is a row that either command reports as redrawn after
   `check_params` refused its first draw. That row's shared columns differ from
   the other cell's. Either remove the row from every cell's table, or narrow
   the `starts` box of the parameter the reason names so that the first draw
   passes, and materialize again. If neither command prints the note, the shared
   columns are equal.
3. Run start predictive checks before fitting:

   ```bash
   camdl simulate model_a.camdl --fit cell_a.toml --sweep-file starts_a.tsv -o sim_a.tsv
   camdl pfilter  model_a.camdl --fit cell_a.toml --sweep-file starts_a.tsv --particles 1000
   ```

4. Fit every cell from its materialized table so `fit run` never redraws failed
   rows:

   ```bash
   camdl fit run cell_a.toml --starts from_table=starts_a.tsv --seed 7
   camdl fit run cell_b.toml --starts from_table=starts_b.tsv --seed 7
   ```

   Under `from_table`, chain `i` starts at row `i` with no shuffle and no redraw
   (`chain_starts::can_redraw` is false for the rule, `chain_starts.rs:166`). A
   row the method cannot start from is never replaced: PGAS and PMMH refuse that
   chain with a reason that names the row (`pgas.rs:1183`, `pmmh.rs:657`), IF2
   skips its start pre-flight for the rule (`runner.rs:887`) and runs the chain
   from the row, and `chain_starts.tsv` records the outcome for each chain.

#### Before / after `fit.toml`

Before (external Python script parsing `.camdl` + `from_posterior`):

```toml
[estimate.R0_term]
bounds = [1, 500]

[estimate.rho]
bounds = [0.01, 0.99]

[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 20
particles  = 1000
iterations = 100
cooling    = 0.5
starts     = { from_posterior = "starts.tsv" }
```

After (start boxes and explicit scales declared in `fit.toml`):

```toml
[estimate.R0_term]
bounds      = [1, 500]
starts      = [7.1, 82]
start_scale = "log"

[estimate.rho]
bounds      = [0.01, 0.99]
starts      = [0.1, 0.9]
start_scale = "linear"

[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 20
particles  = 1000
iterations = 100
cooling    = 0.5
starts     = "uniform_unconstrained"
# Materialize with `camdl fit starts fit.toml --seed 7 --output starts.tsv`,
# screen with `simulate --sweep-file` / `pfilter --sweep-file`, and run with
# `--starts from_table=starts.tsv` (or set `starts = { from_table = "starts.tsv" }`)
# to prevent per-cell preflight redraws from diverging across factorial cells.
```

---

## Testing

### What the tests establish

The tests support three separate claims, and each needs its own kind of test.

- **Invariance within one build.** A start does not depend on anything outside
  its key
  `(rule, seed, param_name, chain_id, filter_attempt, check_attempt, off_end_attempt)`,
  its draw box, and its scale. Tests of this kind compare two draws made by the
  same binary and assert equal bits.
- **Stability across camdl versions.** The same key gives the same number after
  a refactor or a dependency update. A comparison of two draws from one binary
  cannot show this, because both sides move together. It needs expected values
  committed to the repository.
- **Agreement between `camdl fit starts` and `camdl fit run`.** Every inference
  method draws its starts through its own call site, so parity is tested per
  method.

One limit applies to all three. The unit draw `u` is computed with integer
arithmetic and one multiplication, so it is the same on every platform. The map
to the natural scale is not: the log scale calls `f64::powf` and
`uniform_unconstrained` calls `f64::exp`, and the Rust standard library
documents the precision of both as varying "by platform, Rust version"
(`library/std/src/num/f64.rs`, "Unspecified precision"). A start drawn on the
log scale, or under `uniform_unconstrained`, can therefore differ in its last
bits between two machines or two toolchains. "Bit for bit" in this proposal
means on one platform with one build. A workflow that draws on one machine and
fits on another passes the table with `from_table`, where the file is the
record. `docs/fit-toml.md` states this beside the factorial recipe.

### Known-answer tests

These pin the generator's output, so that a change to the hash layout, to
`sha2`, `rand_chacha`, or `rand`, or to the float conversion fails a test
instead of moving every start.

1. **The unit draw.** For a fixed list of keys (each rule tag, two seeds, two
   parameter names, chain ids 0 and 7, and nonzero values of each of the three
   attempt counters), assert the first `u` of `start_rng` against committed
   `u64` bit patterns. Exact on every platform.
2. **The mapped value.** For the same keys, assert `map_unit_to_box` on a linear
   box against committed bit patterns (exact on every platform), and on a log
   box and through the `uniform_unconstrained` sigmoid to a relative tolerance
   of `1e-15`, a named constant whose doc comment cites the standard library's
   precision note.
3. **A committed table.** `rust/crates/cli/tests/fixtures/` holds a small
   `fit.toml`, its model, and the `starts.tsv` that `camdl fit starts --seed 7`
   writes for it under `uniform_unconstrained`, with linear and log parameters.
   The test parses both tables and compares linear columns by bits and log
   columns to the same tolerance. Regenerating the fixture is a deliberate
   change, reviewed like a golden, and goes with a `START_RNG_DOMAIN` version
   bump and a `fit_starts` identity bump.

### Invariant tests on the draw functions

In `rust/crates/cli/src/fit/init.rs` and `chain_starts.rs`. Each compares draws
by `f64::to_bits`, under `uniform_unconstrained`, `uniform`, and `from_prior`
unless it says otherwise.

1. **2a, parameter set and order.** Draw starts for `{alpha, beta, gamma}`,
   `{gamma, alpha}` (reordered, `beta` removed), and
   `{delta, alpha, gamma, beta}` (`delta` added, the slice passed unsorted to
   `draw_chain_starts`). `alpha` and `gamma` are equal across all three.
2. **2b, `bounds` with `starts` fixed.** Hold `starts = [7.1, 82]` and
   `start_scale = "log"` while `bounds` changes between `[1, 500]` and
   `[5, 200]`. The starts are equal, including when a sibling parameter takes a
   per-parameter off-end redraw.
3. **2c, one range changed.** Change `beta`'s `starts` from `[1, 10]` to
   `[2, 20]` (linear) and from `[1, 100]` to `[10, 1000]` (log). `alpha` is
   unchanged, and the `u` drawn for `beta` is the same in both, asserted on `u`
   itself. The mapped values are checked through their normalised position to
   `1e-14`.
4. **2d, chain count (`n >= 1`).** Draw 1 chain, 4 chains, and 12 chains at one
   seed. Chain `0` agrees across all three, and chains `0..4` agree between 4
   and 12.
5. **2e, kind and domain.** Two models declare `p` as `probability` and as
   `positive` (or `rate in [0.001, 10]`). With `starts = [0.1, 0.5]` and each
   `start_scale` in turn, the starts of `p` are equal under
   `uniform_unconstrained` and `uniform`.
6. **Position in the model.** Two models declare the shared parameter at
   different positions in their parameter lists. Its starts are equal.

### Inputs that must not change a start

In `rust/crates/cli/tests/`, through `camdl fit starts`, which runs no fit and
so makes each case a comparison of two small tables. The unit tests above cover
the draw functions; these cover the path from a config to them (name sorting,
layout construction, box and scale resolution).

Starting from one fixture config, each case changes one thing and asserts that
every shared parameter column is equal by bits:

- an estimated parameter added, and one removed (2a);
- `bounds` widened and narrowed around a fixed `starts` (2b);
- `--chains 1` and `--chains 4` against `--chains 12`, comparing the shared
  prefix rows (2d);
- a model variant that declares a shared parameter with another kind (2e);
- `[method]` changed between `if2`, `pgas`, `pmmh`, `mh`, and an optimiser, with
  the rule held at `uniform_unconstrained`;
- a `[fixed]` value changed;
- the observation file and a `[data.tables]` table replaced by others;
- the scenario changed;
- under `from_prior`, the prior of one parameter changed, comparing the others.

A second group asserts the opposite, so that the first group cannot pass because
nothing reaches the generator: a different `--seed`, a different rule, a
different `starts` range, and a different `start_scale` each change the table.

### Parity with `camdl fit run`

Row `i` of `camdl fit starts fit.toml --seed 7` equals the initial
`check_params`-passing row of chain `i` in `chain_starts.tsv` of
`camdl fit run fit.toml --seed 7`, by bits (including on a Fourier model where
chain 0 takes a `check_params` redraw). The test runs once for each call site of
`draw_chain_starts_for`: IF2 (`fit/mod.rs`), PGAS (`fit/pgas.rs`), PMMH and MH
(`fit/pmmh.rs`), and the optimisers (`fit/nlopt_method.rs`), each with a run
short enough to finish in seconds.

The same file checks the seed rules: the default seed is 1, `--seed` with
`fit_seeds` is refused, and a multi-seed `fit_seeds` is refused.

### Retries

The off-end redraw fires when a draw lands within rounding of a bound, which
needs `u == 0.0` under `uniform`; no search over seeds will produce it. The
redraw loop is therefore written over a function from `off_end_attempt` to a
unit draw, and the tests pass their own.

- With an injected `u == 0.0` at attempt 0 and an interior value at attempt 1,
  the parameter takes the attempt-1 value and every sibling parameter of the
  chain keeps its attempt-0 value.
- With every injected draw on the bound, the loop stops after
  `MAX_START_ATTEMPTS`.
- Draws at distinct `(filter_attempt, check_attempt, off_end_attempt)` triples
  differ, and `(1, 0, 0)`, `(0, 1, 0)`, and `(0, 0, 1)` are pairwise distinct.
- A filter retry or `check_params` retry of one chain draws from that chain's
  own stream and changes no other chain's start.
- On a Fourier model whose period box admits a refused value, the starts command
  prints the redraw note for exactly the rows whose first draw `check_params`
  refused, the note carries the reason, and `camdl fit run` prints it for the
  same chains. A config whose every first draw passes prints no such note.

### Validation and identity

- `[estimate.<p>] starts = [lo, hi]` without `start_scale` is refused, and the
  error names the parameter and both spellings.
- `start_scale = "log"` is refused when the effective draw box has `lo <= 0`.
- `from_prior` ignores `starts` and `start_scale` on a parameter with a prior
  (emitting the unused note), and uses them on a parameter without one.
- Point rules (`single`, `from_mle`, `from_params`) and `from_table` /
  `from_posterior` ignore `starts` and `start_scale` and emit the unused note.
- `StartSource` v5 hashes resolved scales for box-drawing rules: writing the
  kind-derived scale on `bounds` gives the same key as omitting it, changing
  `start_scale` gives another key under a box-drawing rule, and `scales` is
  empty under `single` / `from_table` / `from_posterior` / `from_mle` /
  `from_params` (`fit_store/tests.rs`).
- The fixtures of `start_boxes_and_from_table.rs` that write a `starts` box gain
  an explicit `start_scale`.

### LHS is unchanged

`camdl design lhs` output is equal by bits to its output before the change, and
`starts = "lhs"` with no `starts` box and no `start_scale` gives the starts it
gives today. Both are asserted against values captured before the change.

### The pipeline from a table to a fit

1. **Screening.** The `starts.tsv` that `camdl fit starts` writes is accepted
   unedited by `camdl simulate --fit fit.toml --sweep-file` and
   `camdl pfilter --fit fit.toml --sweep-file`. Under a point rule
   (`starts = "single"`, `chains = 4`) one row is written and both accept it.
2. **Factorial alignment.** For two cells that differ in an added estimated
   parameter and in the kind of a shared parameter, `camdl fit starts` gives
   equal shared columns, and `camdl fit run --starts from_table=...` on each
   records those values in `chain_starts.tsv`, by bits. A third cell adds a
   parameter whose first draw `check_params` refuses in one chain: that row's
   shared columns differ from the other cells', the redraw note names the row,
   and every other row's shared columns are equal.
3. **No store and no data.** On a model with no observation anchor, with a
   `[data.observations]` path that does not exist and no store directory,
   `camdl fit starts` succeeds, prints the box and scale summary to stderr, and
   creates no store directory. On an anchored model with the same missing file
   it fails with the anchor resolver's error.

### Red before green

The 2a test and the added-parameter case of "Inputs that must not change a
start" are written first and shown to fail against the sequential generator,
with the failing output recorded in the implementation's development note. A
test of an invariant that passes on the code it is meant to condemn is not
testing the invariant.

---

## Documentation updates

1. **`docs/fit-toml.md`:**
   - Update `[estimate]` table: document `start_scale = "linear" | "log"`, state
     that it is required whenever `starts = [lo, hi]` is written and optional
     when drawing from `bounds`, and update existing `starts = [lo, hi]`
     examples.
   - Update "Where a chain starts": document the keyed-RNG guarantees (2a–2e,
     including `n >= 1` for 2d), that `lhs` is not covered by them, unused
     `starts` / `start_scale` notes across non-box rules (including
     `from_prior`), and the factorial recipe (`camdl fit starts` ->
     `simulate --sweep-file` / `pfilter --sweep-file` -> `from_table`), stating
     plainly why a bare spread rule does not guarantee alignment if a cell
     triggers a preflight retry and noting platform precision on log / sigmoid
     draws.
2. **`docs/engineering/run-identity.md`:** In "A fit on the run store", add
   `start_scale` to what `StartSource` holds and state that both readers of
   `[estimate.<p>]` destructure it with every field named.
3. **`docs/camdl-run-spec.md`:** Update §6 (`start_scale`, `StartSource` v5,
   `camdl fit starts`, and keyed-RNG specification).
4. **`docs/commands.md`:** Add `fit starts` to the `camdl fit` command table and
   start predictive check workflow.
