# Changelog

All notable changes to camdl. The version covers the DSL + CLI + output/file
formats (see VERSIONING.md); IR-schema changes (ir/VERSION) are noted under
their own heading. Pre-1.0: a MINOR bump may include breaking changes.

## [unreleased]

### Breaking Changes

- _(pfilter,numerics,fit)_ **Replicate log-likelihood combination now uses
  log-mean-exp with jackknife SE (`pomp::logmeanexp` semantics).**
  `camdl pfilter --replicates N` previously reported the arithmetic mean of
  replicate log-likelihoods (biased low when filter variance is non-zero) and an
  unlabeled sample SD as `±` / `loglik_sd`. It now reports
  `loglik = log(mean(exp(x)))`, leave-one-out jackknife `loglik_se`, sample SD
  `replicate_loglik_sd`, and Kish effective sample size `replicate_ess`.
  **Stored `--sweep-file` tables and `loglik.toml` files produced before this
  change are on the old arithmetic-mean scale and are not comparable.** Store
  identities (`pfilter` v2, `fit_loglik_eval` v2, `fit_dt_check` v2) and schemas
  (`camdl.pfilter-loglik/2`, `camdl.fit-state/2`) have been bumped so historical
  stored results are never silently reinterpreted.
- _(pfilter,numerics,fit)_ **Distinguish genuine zero likelihood (`collapsed`)
  from computational failure (`failed`).** Replicates where every live particle
  gets zero observation weight (`L̂ = 0`) enter the likelihood-scale average as
  `0` and are counted in `n_collapsed`; heuristic aborts (`PFDegenerate`),
  domain/NaN errors, and runtime errors are counted in `n_failed` and withhold
  the combined estimate. `replicates.tsv`, `pfilter` stdout under
  `--replicates`, and `--replicates-out` now include a `status` column (`ok`,
  `collapsed`, `failed`).
- _(fit)_ **Removed `[method] algorithm = "pfilter"` (and
  `fit run --record-ancestry` / `--record-prequential`).** Particle filtering at
  a fixed parameter point is not a fitting algorithm; use standalone
  `camdl pfilter MODEL --fit fit.toml --params ... --particles N --replicates M`
  (with `--save-prequential` or `--sweep-file`). Any `fit.toml` writing
  `algorithm = "pfilter"` is refused at load with a direct pointer to
  `camdl pfilter`.
- _(fit,score)_ **Inconclusive diagnostics under undefined or excessive MC SE.**
  Switching `numerics::logmeanexp_with_se` from the delta-method SE (which was
  algebraically bounded above by `1.0`) to jackknife SE removes the ceiling;
  `dt_check`, IF2 clean-eval gating, and `score` evidence now yield an
  inconclusive/incomplete verdict when MC SE is undefined or too large to
  resolve the gate threshold instead of passing automatically.

### Features

- _(predict)_ Accept `--origin TIME` (with `--horizon`) on fixed-point
  `camdl predict MODEL`: without `--holdout-after`, conditioning cuts at `TIME`
  without declaring a training extent; with `--holdout-after`, `--origin` may
  forecast from the cutoff or a later observation boundary while preserving
  declared holdout provenance.
- _(score)_ Add `--from-manifest PATH` to `camdl score`, reading the one
  prediction listed in a `camdl predict --manifest` output manifest with SHA-256
  verification (matching `predict --from-manifest`).
- _(pfilter)_ Add `--replicates-out PATH` to export per-replicate
  log-likelihoods and statuses (`ok`, `collapsed`, `failed`) for `--sweep-file`
  designs and single-point runs (including `--no-store`).

### Bug Fixes

- _(score)_ Create the export directory in `camdl score -o DIR` when its parent
  exists, matching its help text and `camdl predict -o`.
- _(fit)_ Record the applied training window for every method, so PMMH, PGAS, MH
  and NLopt holdout fits can be scored held-out (gh#585)
- _(sim)_ Count Gillespie lineage edges in the sub-dt diagnostic
- _(sim)_ Realize batched events against frozen start-of-step pools
- _(cli)_ Infer --event-log format from output extension
- _(sim)_ Gillespie now re-evaluates rates that depend on bare `t`
- _(compiler)_ Preserve negative lower bounds in parameter declarations
- _(inference)_ Thread observation time into obs likelihood/sample/mean
- _(expander)_ Default output schedule covers negative t_start (snap_at obs-only
  bug)
- _(profile)_ Clean-eval re-pass on IF2 path so mle.toml reports loglik at saved
  MLE
- _(events)_ Parametric `at [param]` schedules honor the parameter (gh#69)
- _(events)_ Fire always_active events under ode/tau_leap/gillespie (gh#67)
- _(profile)_ Apply gh#34 [estimate].start fall-back before resolver
- _(profile,if2)_ --params trap on inference subcommands no longer shadows
  --init from_params companion
- _(profile)_ --init from_params/from_mle seeds resolver base values
- _(scripts)_ Review-zip — fix stale paths and curate per-subsystem test lists
- _(scripts)_ Review-zip — exclude docs/dev/{proposals,incidents}/ from all zips
- _(tree-sitter)_ Match hash_lbracket as a node, not a string literal
- _(parser)_ Hint newline-vs-comma in scenario set/scale blocks
- _(cli)_ Skip camdlc version check in test builds
- _(fit)_ IF2 skips degenerate chains instead of aborting the whole fit
- _(sim)_ Clean error for empty observation data instead of a panic
- _(test)_ Collect_table_lookups recurses into Reduce (heal D-inc2 OCaml break)
- _(parser)_ Block-form transition without a rate is E213, not silent rate=0
- _(sim)_ Workload-scale the PF wall-clock watchdog budget + env override
  (gh#133)
- _(cli)_ Model_hash descends into IR envelope — CAS keys on model (gh#135)
- _(sim)_ Make gh#139 parity test compile (correct IR import paths + trait
  import)
- _(golden)_ Add scenarios to sia_anchored_dates so it passes the smoke test
- _(test)_ Realign batch fixtures with unified scenario-ref rules
- _(test)_ Match current capability-rejection wording in integration skip
- _(compiler)_ Skip leading # comments in read() data files (closes gh#144)
- _(pgas_grad)_ Add gamma-density gradient w.r.t. σ² (gh#20)
- _(pgas_grad)_ Add obs-density gradient w.r.t. obs-model params (gh#76)
- _(pgas)_ Reintroduce narrowed C1 gate for uncovered gradient arms
- _(obs_loglik)_ Erfc-stable prob in disc-normal grad + corrected audit-H2
  branches
- _(pgas)_ Split density-component reporting; demote ancestor-warn noise
- _(sim)_ Gh#81 — structured NonFiniteParameter error replaces misleading
  DivByZero
- _(nuts)_ Gh#81 — reject non-finite proposals; flag NaN energy as divergent
- _(inference)_ Adapt rescued gh81 PGAS-gradient work to current main
- _(runid)_ Box large Lookup variants + per-attempt staging (M1 review)
- _(runid)_ Ir_version is a String, not u32 (matches ir/VERSION)
- _(cli)_ Fold external --table content into the run identity (gh#147)
- _(cli)_ `fit run` announces the real leaf directory (FitDigest basis) (gh#147)
- _(cli)_ Compile the model once + restore ensemble progress (gh#147)
- _(cli)_ Apply --label on a CAS cache hit so it isn't silently dropped (gh#147)
- _(fit)_ Key PGAS/PMMH identity on init_method + survey (silent-wrong-answer)
  (gh#147)
- _(runid)_ Reclaim a Mode B `.lock` held by a dead PID (interrupted-fit
  recovery) (gh#147)
- _(runid)_ Serialize Mode B stale-lock reclaim — close the double-write TOCTOU
  (gh#147)
- _(cli)_ Fold CAMDL_NO_CONSTANT_FOLD into the IR-cache key (gh#147)
- _(sim)_ Refuse hierarchical priors in PGAS+NUTS (gh#175)
- _(cli)_ Reject unknown fit.toml keys (gh#173)
- _(dsl)_ Incidence() over a stratified transition family sums strata
- _(dsl)_ Resolve let-bound identifiers in observation `projected`
- _(runid)_ Hash CumulativeFlowSum at appended index 4, not 1
- _(build)_ Test phases depend on their builds (gh#178)
- _(cli)_ Reject profile-PMMH steps <= burn-in (gh#102)
- _(dsl)_ E267 accepts expanded intervention-instance names (gh#130)
- _(dimcheck)_ Projected carries its projection's dimension, not P

### Build

- _(make)_ Install-camdlc + dev-camdlc for branch dev loops
- _(make)_ Resolve fresh camdlc via PATH-prepend in test-rust
- Git-cliff config + make changelog + 0.2.0 notes draft
- _(cliff)_ Strict release-tag pattern; note prerelease bump caveat

### CI

- Run rust tests with --no-fail-fast
- Remove release.yml — unfinished, never-green, no releases needed
- _(cli)_ Gate inference.md + debugging.md now that their drift is fixed
- Split into per-area workflows for granular status badges

### Documentation

- _(proposal)_ Simulate_with_lineages — line lists and trees
- _(proposal)_ Individual sampling layer (supersedes simulate_with_lineages v1)
- _(proposal)_ Note deferred Cond-branch handling for #[lineage]
- _(proposal)_ Park Tier-5 oracle choice pending landscape survey
- _(proposal)_ Fix Tier-4 coalescent rate (was wrong by I^2/N)
- Add docs/lineages.md — user reference for the lineage layer
- _(proposal)_ Commit the sampling milestone design
- _(proposal)_ Three-layer lineage architecture (resampling + likelihood)
- _(proposal)_ Apply review fixes to the three-layer RFC
- _(proposal)_ Resolve VGsim oracle question; pin MASTER/nosoi; drop all verify
  markers
- Rewrite lineages.md for the three-layer event-log workflow
- _(lineages)_ Document all-individuals + stratified sampling
- _(proposal)_ Seed-timing inference for early-outbreak models
- _(proposal)_ Record seed-timing mechanism-B implementation + bug fix
- _(notes)_ Scaling assessment of the lineage workflow
- _(proposal)_ Human vs pathogen migration + deme trajectory
- _(proposal)_ Calendar time — dated I/O boundary translator
- _(proposal)_ Calendar time — verify engine origin-invariance
- Add docs/dates.md — canonical reference for calendar time
- _(claude.md)_ Alpha-status updates + DSL design principle for agent
  collaboration
- _(spec)_ Correct §2.1 month/year conversion constants to Gregorian
- _(proposal)_ Typed time — anchored vs unanchored, exact vs calendar durations
- _(cheatsheet)_ One-page DSL surface orientation
- _(claude.md)_ Require reading normative docs and verifying code before
  structural proposals
- _(cheatsheet)_ Drop reference to deleted incident report
- _(claude.md)_ Require evidence inline with claims; classify discrepancies;
  tells for self-check
- _(typed-time)_ Address upstream review (A/B/C); land migration walkthrough and
  bare-numeric warning
- _(typed-time)_ Add date_range generator to Phase 2
- _(typed-time)_ Finalize proposal with corpus check + punch-list fixes
- _(typed-time)_ Fix date_range quarterly example (end now lands on cadence)
- _(typed-time)_ Phase 3 — integrate vocabulary into
  dates/spec/features/cheatsheet
- _(claude.md)_ Bug fixes follow TDD discipline (red → green → refactor)
- _(proposals)_ Survival-conditioned likelihood, revised after review
- _(proposals)_ Unified diagnostic surface RFC
- _(proposals)_ Gh#71 stuck-chain diagnostics RFC
- _(proposals)_ Gh#74 Option A — warm-chain init mode for camdl profile
- _(proposals)_ Gh#71 — add LHS-on-posterior-sampling-stage warning (Check A')
- CLI UX proposal — unify chain-start under --init; demote --params
- CLI UX proposal — revision 2 (post-discussion)
- CLI UX proposal rev 2 — fold in doc-agent audit feedback
- Docs: CLI UX proposal rev 2 — split from-point back into
- CLI UX proposal — add full type design + post-impl audit
- _(notes)_ Gh#83/gh#85 — CLI UX rev 2 implementation status
- _(notes)_ Update CLI UX impl status with pfilter migration
- CLI UX proposal — fix precedence + add ScenarioOverridden warning + resolve
  A/B/C/D
- _(notes)_ Update CLI UX impl status — Step 2 (simulate + lineage) done
- _(notes)_ CLI UX impl — audit-checklist snapshot + handoff notes for next
  session
- _(notes)_ CLI UX impl — session handoff (steps 4-5 done, 6-12 deferred)
- CLI UX proposal — addendum on partial-resolution mode
- _(notes)_ CLI UX impl — steps 6 + 9 status update
- _(proposal)_ Adaptive PMMH proposal scale via Robbins-Monro tuning
- _(proposal)_ Incorporate downstream-agent review of PMMH RM proposal
- Docs(proposal): typed-time amendments — reserved-id diag, mode-switch
- Docs(proposal): priors on time-typed parameters — unit-aware sugar
- _(review)_ 2026-05-26 last-week audit (7C/19H/22M/9L)
- _(review)_ 2026-05-26 upstream OCaml-compiler review + comparison (8C/6H/2M)
- _(proposal)_ Typed indexed-reference resolver for OCaml frontend
- _(review)_ 2026-05-26 upstream Rust-engine review + comparison (6C/9H/2M)
- _(incident)_ Profile-PMMH silently MLE-with-flat-priors before 5f658a16
- Tidy repo root — move keepables to docs/dev/, prune stale scratch
- _(types-reference)_ Refresh stale claims; update cross-refs after rename
- Remove agent-channel logs and workspace-rot-scan note
- _(review)_ 2026-05-26 upstream spec review + per-claim assessment
- _(spec)_ Cheap-batch fixes from upstream review (F7, F15, F16, F17, F27, F29,
  F30)
- _(review,spec)_ Restructure spec review + revise F1 disposition; rewrite §1 to
  match design
- _(review,spec)_ Revise spec-review assessment per upstream feedback; remove
  stale --table CLI text
- _(spec)_ Document default output, fix stale observations status
- _(proposal)_ Coordinate-keyed RNG seeding for orchestration determinism
- Fix E before/after figure, figures index, Expr-deserialize maintenance note
- _(proposal)_ Shared per-coordinate bindings + reduction node in the IR
- _(proposal)_ Revise shared-bindings/reduction after adversarial review
- _(proposal)_ Add scope guard, all-backend landing condition, golden build-out
- _(proposal)_ Sharpen the binding-fill granularity invariant
- _(perf)_ Fix D before/after benchmark (IR size + parse cliff)
- _(review)_ Spec-review F9 is code-protected (E500/E501), downgrade off
  Critical
- _(perf)_ Fix B before/after scaling figure + sweep data
- _(perf)_ Record the OOM watchdog panic from benchmarking pre-Fix-B compile
- _(proposal)_ Compiler memory guardrail to prevent host OOM
- _(perf)_ Correct the scaling note's Fix D/B status to match what landed
- _(bench)_ In-context README for benchmarking + the PMMH profiling plan
- _(scaling)_ Refresh the assets README to match disk
- _(perf)_ Inference scaling note + national-scale roadmap
- _(perf)_ Revise the national-scale roadmap to PGAS-centric with measured
  cross-method data
- _(perf)_ De-risk sparse coupling — fold pass + compile-time W, not a sparse-IR
  rewrite
- _(proposals)_ Unified observation-data surface + pinned t_cond
- _(proposal)_ §5.2 — likelihood seam is unified (gh#139), not "lands at :393"
- _(run-spec)_ Reconcile to shipping code (results/sims, tagged run.json,
  model_hash contract)
- _(proposals)_ CLI UX rev 3 — CAS-default I/O, nested progress, finish resolver
  migration
- _(run-spec)_ §4 rewrite — CAS-default output, --stdout opt-out, list/show/cat
  as primary path
- Merge run.json contract (§9.5/§9.6) + defer obs-flag work to bca0360
- _(notes)_ Confirm read-tsv comment crash root cause; link gh#144
- _(perf)_ Compiler profiling baseline — serialize is 97%
- _(perf)_ Flambda is a null result; compact-serialization proposal
- _(perf)_ Streaming-pretty after-sweep + before/after RSS figure
- _(perf)_ Compact-format sweep + before/after & progression figures
- _(proposals)_ Document archive epochs + release-tag scheme
- _(proposals)_ Archive 48 implemented/superseded proposals (triage)
- _(proposals)_ Tidy proposals tree — drop INFLIGHT, relocate notes
- _(proposals)_ Archive 5 partial proposals with disposition notes
- _(proposals)_ Split 2 partials, archive 3 (triage pass 3)
- _(proposals)_ Archive inference-minor-cleanup (implemented)
- _(pgas-grad)_ Post-cleanup status on gh#20+gh#76 derivation note
- _(pgas)_ Gh#80 diagnosis — events/density math is correct as-is
- _(pgas-grad)_ Cross-reference gh#80 — no gradient impact
- _(inference)_ Note PGAS support for discrete-event seeding
- _(proposals)_ Archive malaria-model-features; migrate #5/#5b to reactive
- _(commands)_ Add command taxonomy and workflows map
- _(proposal)_ Content-addressed run identity
- _(proposal)_ Harden CAS run-identity against adversarial review
- _(proposal)_ Round-2 hardening + new-subcommand contract
- _(proposal)_ Fold in upstream review (path identity + obs/exact-set)
- _(proposal)_ Round-4 coherence fixes (converged)
- _(notes)_ PF eval-path profiling — what pre-resolution bought
- _(notes)_ Sparse-coupling fold A/B — O(P^2)->O(P*k), byte-identical
- _(dev)_ CAS path-shape contract for downstream consumers (M4, gh#147)
- Retire `camdl if2` from docs, clear stale module headers + dev-milestone
  archaeology (gh#147)
- _(recovery)_ Describe the harness as manual compare, not auto-assert
- _(cas)_ Sync path-shape contract to code — add sim_ensemble + missing fields
- _(proposal)_ Camdl docs subcommand (embedded, version-locked)
- _(spec)_ De-stale §21 CLI reference
- _(spec)_ Clarify tables are indexed-only; scalars are parameters
- _(proposal)_ Camdl init subcommand (project scaffolding)
- De-stale CLI references in AGENTS.md + language-spec
- _(workflow)_ Canonical fit-workflow runbook (camdl docs workflow)
- _(fit-toml)_ Full fit.toml schema reference (camdl docs fit-toml)
- _(concepts)_ The reasoning behind the fit workflow (camdl docs concepts)
- _(agents)_ Slim workflow / fit.toml / where-docs-live to point at camdl docs
- Document the camdlc<->camdl version guard + make-test workflow
- _(proposal)_ Mark schedule unification A complete; A.3 folds into B
- _(proposal)_ Frame schedule split as two domain objects + the inference join
- _(ir-spec)_ Correct the observation-data join description
- _(dev)_ Verified alpha-issue triage + Gate 3b proposal
- _(dev)_ Batch A inference-gradient triage note
- _(dev)_ Proposal — unify compiler diagnostic/result surface (gh#181)
- _(dev)_ Proposal — observation-data binding (gh#171)
- _(dev)_ Obs-binding — type-flow, malaria scope, summary-stat forward
- _(dev)_ Obs-binding — Counted in scope, column-typing, scorer-in-fit, tests
- _(dev)_ Proposal — unified timeline-effect architecture
- _(dev)_ Unified-arch — ODE in scope (third driver) + type/flow diagram
- _(dev)_ Unified-arch — full Testing section, trait diagram, ODE seam reserved
- _(dev)_ Unified-arch — near-total rewrite to staged three-layer shape
- _(dev)_ Unified-arch — fold round-2 review; oracle-first Stage 0
- _(spec)_ Compiler-verify 21 more blocks; fix 2 doc bugs found
- Expand doctest gate to 6 docs; fix intro age-SIR drift
- _(dev)_ Capture doctest drift findings + CLI run-gate prototype
- Fix CLI command drift in inference.md and debugging.md
- _(dev)_ Mark projected bug + CLI drift resolved in findings note
- _(spec)_ Compiler-verify 5 more feature blocks (49 -> 54)
- _(dev)_ Engineering note on the doc compiler-testing effort
- Versioning policy + agent release-notes pipeline (RFC)
- _(readme)_ Add Docs/license/status/stack badges

### Features

- _(compare)_ Score ODE fits by the exact density of the ODE skeleton, averaged
  over posterior draws, stamped `basis = ode_free_forward` and never differenced
  against a filtered trace (gh#312)
- _(install)_ Linux + macOS install script (#63)
- _(ir)_ #[lineage] foundation — DSL attribute, linearity check, IR fields
- _(ir)_ Bump seir_spatial_5 test fixture to ir_version 0.5
- _(sim)_ Lineage runtime — observer seam, identity tracking, line-list writers,
  offline tree
- _(cli)_ Camdl simulate --lineages + offline camdl lineage tree
- _(sim)_ Stratified parent attribution — real DemeId + parent_deme
- _(sim)_ Lineage tracking on tau-leap + chain-binomial backends
- _(cli)_ Offline lineage sojourn + cohort projections
- _(sim)_ Split lineage tracking into Layer-1 event log + Layer-2 realize
- _(cli)_ Wire event-log recording + `lineage realize`; rework tests
- _(lineage)_ All-individuals sampling with pendant tips at sampling time
- _(cli)_ All-individuals + stratified sampling for lineage tree
- _(sim)_ Smooth-importation seed mechanism + identifiability test
- _(lineage)_ Per-individual deme trajectory; fix migrant sampling
- _(lineage)_ Cross-deme/migration statistics + paired migration goldens
- _(ir)_ Caltime — calendar-date <-> internal-time boundary conversion
- _(cli)_ Dated data loader — calendar-time boundary translator (phase 2)
- _(ir)_ Time parameter-kinds (instant/duration) + numeric origin in IR
  (phase 3)
- _(cli)_ --dates calendar column in simulate output (phase 4)
- _(cli)_ Render instant-kind estimands as calendar dates in fit summary
- _(compiler)_ Typed-time Phase 1 — Rules 1, 2, 4, 5, 7 + W326
- _(compiler)_ Typed-time Phase 2 — calendar primitives + date_range
- _(profile)_ Add PMMH as a per-cell algorithm
- _(tree-sitter)_ Refresh grammar against current DSL surface, commit
- _(cli)_ Unify simulate and batch under one run_job engine
- _(ir)_ Add inert n-ary Reduce expression node (Fix D, increment 1)
- _(compiler)_ Emit Reduce for Mul-tree sums (Fix D inc. 2 — kills parse cliff)
- _(ir)_ Inert shared-binding IR surface (Fix B, increment 1a)
- _(expander)_ Extract state-only lets into shared bindings (Fix B, increment
  1b)
- _(sim)_ Reject param-bearing shared bindings at compile time
- _(bench)_ `make profile-pmmh` — flamegraph the PMMH inference step
- _(cli,sim)_ --pf-wallclock-timeout flag + split PFWallclockTimeout from
  PFDegenerate (closes gh#133)
- _(cli)_ Compile spinner for blocking camdlc subprocess
- _(sim,cli)_ Per-timestep progress bar for single-run simulate
- _(dsl)_ Instant cell-kind tables accept ISO dates via origin
- _(compiler)_ Env-gated per-pass timing (CAMDL_TIME_PASSES)
- _(bench)_ Compiler-only timing harness (bench-compile)
- _(ir)_ Compact IR JSON serialization — 4.6x faster compile, 5x smaller IR
- _(dsl)_ E222 names the parameter seam for scalar read() (0-dim table)
- _(dsl)_ Wire min(a,b) / max(a,b) to BinOp Min/Max
- _(sim)_ CAMDL_EVAL_UNRESOLVED bench/validation switch
- _(compiler)_ Sparse-coupling constant-fold pass (opt-in)
- _(compiler)_ Run sparse-coupling constant-fold by default
- _(runid)_ Canonical hasher, ContentHash, run_id (M1.1)
- _(runid)_ Hand-written ContentAddressed for the ir tree (M1.2)
- _(runid)_ Derive(RunInput) macro + digest/leaf shapes (M1.3)
- _(runid)_ RunRecord/run.json + CasStore commit modes (M1.4)
- _(runid)_ Factored store-path Layout (M2.1)
- _(cli)_ Wire simulate + batch + reader through the new CAS (M2.3-M2.6)
- _(runid)_ Deterministic substep-cap watchdog for PF (M3.1)
- _(runid)_ Recursive exact-set manifest for nested leaf files
- _(runid)_ Fit-stage CAS writer + readers (M3.2 commit 1)
- _(runid)_ Resume on CAS — base read-only, distinct leaf (M3.2 commit 2)
- _(cli)_ Content-address profile runs — writer + reader + ReplicateSet removal
  (M3.3)
- _(cli)_ Content-address pfilter evals — writer + reader (M3.3, gh#147)
- _(cli)_ Content-address survey runs — writer + reader + legacy retirement
  (M3.3, gh#147)
- _(cli)_ Derived run index + `camdl reindex` — fast exact-id lookup, run.json
  is truth (M4, gh#147)
- _(cli)_ Simulate writes CAS by default + per-cell leaves for multi-run
  (gh#147)
- _(cli)_ Store the combined ensemble TSV in CAS; simulate/lineage stop writing
  TSV to stdout (gh#147)
- _(cli)_ Store the lineage event log in CAS alongside traj.tsv (gh#147)
- _(cli)_ Browse-UX — list collapses ensemble members, accepts --root; cached:
  line is rooted (gh#147)
- _(cli)_ Add simulate --stdout opt-out; sync help to CAS-default; banner shows
  run_id (gh#147)
- _(cli)_ Consolidated progress — Reporter/Task + multi-cell simulate bar +
  --no-progress (gh#147)
- _(cli)_ Progress phase 2+3 — fill PGAS/pfilter/survey gaps, migrate
  IF2/PMMH/profile onto Reporter (gh#147)
- _(cli)_ Label progress rate with units (`0.40 cells/s`); ensemble line shows
  the full rooted path (gh#147)
- _(cli)_ Tidy unified status messages — status module + compile banner +
  storing/ensemble/stored (gh#147)
- _(cli)_ Unify the store banner across survey/pfilter/fit (gh#147)
- _(cli)_ Concise compile banner — drop the temp IR path, source shown
  project-relative (gh#147)
- _(cli)_ Content-addressed compiled-IR cache — compile a .camdl once, reuse
  across runs (gh#147)
- _(cli)_ Compact byte sizes (no space) + IR-vs-source expansion ratio on the
  compile banner (gh#147)
- _(cli)_ Add `fit run --parallel N` to cap the Rayon pool (gh#162)
- _(compiler)_ Add model linter pass + L402 dead-compartment lint (gh#168)
- _(compiler)_ --json-errors structures warnings/lints too (gh#170)
- _(cli)_ `camdl docs <topic>` — embedded version-locked usage guides (v1)
- _(cli)_ Docs nudge in `camdl --help` footer (agent discoverability)
- _(cli)_ Serve workflow / fit-toml / concepts topics
- _(dsl)_ Wire output trajectory cadence, at-times, and format
- _(dsl)_ Accept dt in the simulate block (gh#161)
- _(sim)_ BetaBinomial obs-density gradient helper (gh#76)
- _(sim)_ Wire BetaBinomial obs gradient into NUTS (gh#76)
- _(sim)_ Narrow C1 gate to parametric DerivedExpr only (gh#76)
- _(cli)_ Warn on single-init multi-chain posterior fits (gh#71)
- _(cli)_ Warn when instant params have no origin (gh#103)
- _(cli)_ Hint on simulate --fit config-load error (gh#158)
- _(cli)_ Emit draws TSV for simulate --draws (gh#157)
- _(sim)_ Trace all intervention action arms (gh#106)
- _(doctest)_ Camdlc doctest — gate spec code blocks on the compiler
- _(doctest)_ Context= preamble, classifier self-test, doc CI gate
- _(doctest)_ Self-contained in-doc preamble + data via HTML comments
- _(cli)_ Permanent CLI-doc drift gate via parse-only __check-args
- _(cli)_ Camdl doctest subcommand; camdlc --help; cross-pointers

### Miscellaneous

- Purge stale examples/ + output/ ; collapse .gitignore patterns
- _(scaling)_ Ignore all flamegraph_*.svg, not just flamegraph_real
- _(bench)_ Remove stale `inference` criterion bench (superseded by `scaling`)
- _(golden)_ Regenerate sia_anchored_dates in compact IR format
- _(cli)_ Gitignore + untrack committed CAS run output under results/
- _(golden)_ Re-version sir_dt.ir.json to ir 0.9

### Other

- Gh#51 v2: PMMH supports init_method = "survey_top_k"
- Gh#51 v2: PGAS supports init_method = "survey_top_k"
- Gh#51 v2 follow-up: align gh#51 comments with the v2 / v3 split
- Honor priors in profile --algorithm pmmh (precedence + --fit + warning)
- Integration tests + warning-text polish for profile priors
- Docs(inference) — profile and priors precedence section
- Docs(cli) — profile --help PRIORS section
- Gh#74 Option B: failing integration tests for per-cell diagnostics
- Gh#74 Option B: per-cell diagnostics infra + PMMH wiring
- Gh#74 Option B: wire IF2 per-cell diagnostic capture
- Gh#74 Option B: docs — Per-cell diagnostics in inference.md + --help
- Extend gh#73 prior-precedence chain to fit run / fit where
- Integration tests for fit-run prior precedence (TDD red)
- Lift profile_priors → fit/priors_precedence for sharing
- Wire three-tier prior precedence + explicit-flat opt-in for fit run
- Docs — Priors and precedence + camdl fit run --help
- Install.sh PREFIX env var for per-branch testing
- Surface per-chain ESS alongside gated joint ESS
- Params_resolver — unified value-resolution chain (rev 2)
- Migrate pfilter to params_resolver
- Fix precedence — scenario must beat --fixed-file per spec §1.3
- Resolver — ScenarioOverridden + FixedEstimateOverlap warnings
- Migrate simulate + lineage to params_resolver
- Migrate survey to params_resolver (step 4)
- Migrate if2 to params_resolver (step 5a)
- Migrate profile to params_resolver (step 5b)
- Document partial-resolution exceptions in main.rs (step 5c)
- Migrate fit run (fit/runner.rs) to params_resolver (step 5d)
- Gh#83/gh#85 step 6a: extend InitMethod ADT with warm-start variants
- Gh#83/gh#85 steps 6b+9: chain_starts loaders + run.json provenance
- Gh#83/gh#85 step 12a: fit.toml schema — rename init_method/starts_from
- Gh#83/gh#85 step 12b: align comments + user-facing strings with new toml keys
- Gh#83/gh#85 step 12c: migrate integration-test inline fit.toml fixtures
- Gh#83/gh#85 step 7: M-1 break — `--fixed NAME=VALUE`, `--init <mode>`, drop
  `--params`/`--starts-from`
- Gh#83/gh#85 step 7: wire warm-start --init through pgas/pmmh stages + IF2
  dispatch
- Gh#83/gh#85 step 8: update after_help examples for new CLI surface
- Gh#83/gh#85 step 7: parse-layer regression tests for M-1 removed flags
- Gh#83/gh#85 step 10: doc churn — rename --init-method/starts_from across
  normative docs
- Gh#83/gh#85 step 11.1: docs/inference.md — rewrite 4-way precedence list
- Gh#83/gh#85 step 11.2: camdl-language-spec — name-only --fixed removal
- Gh#83/gh#85 steps 11.3 + 11.4: handoff notes for camdl-book repo
- Gh#83/gh#85 step 12d: proposal snake_case alignment
- Failing tests for --draws prior IR-prior fallback (TDD red)
- --draws prior honours model-IR `~` priors via precedence fallback
- Docs(run-spec) — describe --draws prior IR-tier fallback
- Include --pmmh-steps, --pmmh-particles, --pmmh-rho, --algorithm in profile CAS
  key
- InitMethod Display emits snake_case for every variant
- DataSpec + resolve_data_specs — polymorphic --data flag
- Wire multi-stream --data into profile + pfilter
- Integration tests for polymorphic --data on pfilter
- Expose log_posterior alongside loglik in profile TSV + mle.toml
- Survey resolver — [estimate].start fall-back (analogue of gh#34/profile)
- Include focal-parameter priors in profile log_posterior
- _(init)_ Warn loudly that survey_top_k ranks by likelihood, not posterior
- _(init)_ Wire gh#129 issue ref into rank-by-likelihood warning
- Gh#116 dimcheck: strict dim-check on known-contract observation
- Gh#115 expander: validate scenario enable/disable/compose/set/scale
- Add SimError::PFDegenerate + PFDegenerateKind
- Add check_pf_degeneracy() shared helper
- Wire PF degeneracy watchdog into bootstrap_filter
- Wire PF degeneracy watchdog into IF2 inner loop
- Skip PMMH chains whose init triggers PFDegenerate
- _(sim)_ Eval_ab A/B microbench + end-to-end harness
- _(sim)_ Register eval_ab as a tracked [[bench]]
- _(dsl)_ Remove phantom output sub-blocks and experiment/compare
- Output trajectory customization (cadence, format, quantities)
- Unifying the scheduling surfaces
- Key the camdlc<->camdl guard on IR schema version
- Gate camdlc guard on schema-surface hash, not ir/VERSION
- Fold adversarial review into schedule unification
- _(ir)_ Delete dead schedule variants from_data/match_observations/external
- _(ir)_ Remove unselectable table out-of-bounds policies Clamp/Wrap

### Performance

- _(lineage)_ Chunk event-log Parquet writer into row groups
- _(lineage)_ Don't retain IDs in write-only identity pools
- _(lineage)_ Stream the event log into realize (bounded memory)
- _(ir)_ Deserialize Expr in one pass, dropping serde untagged buffering
- _(compiler)_ Stream IR JSON to channel, 2.8x less compiler RAM

### Refactor

- _(fit)_ Extract resolve_per_chain_starts_from_method for survey_top_k v2
- _(cli)_ Single home for the per-cell seed mix
- _(dsl)_ Remove the unimplemented transition tag field
- Genericize Kano-specific identifiers introduced by Fix B
- _(ir)_ Delete vestigial ObservationModel.data_stream field
- _(sim)_ Unify the two likelihood loops into one seam (gh#139)
- _(sim)_ Thread wall-clock watchdog disable through config
- _(cli)_ Content-address the synthetic fit-grid — defer roll-ups to M4 (M3.3,
  gh#150)
- _(cli)_ Remove the `camdl if2` subcommand — IF2 is a one-stage fit (M3.3,
  gh#147)
- _(cli)_ Retire the legacy Run fit readers — read RunRecord+sidecar via FitView
  (step F, M3.3, gh#147)
- _(cli)_ Pre-merge CLI cleanup — drop fit where/status, label all kinds, retire
  manifest.json, sim→fit lineage (gh#147)
- _(compiler)_ Unify the front-end pipeline into one core (gh#170)
- _(dsl)_ Extract shared schedule_core; migrate output onto it
- _(dsl)_ Migrate observations onto schedule_core (A.2)
- _(compiler)_ Route check through collect_diagnostics (gh#170)

### Tests

- _(sim,cli)_ Lineage acceptance tiers + end-to-end pipeline
- _(sim)_ Tier 2b — stratified contact-weighted parent attribution
- _(sim)_ Tier 5 external-oracle scaffold for stratified attribution
- _(sim)_ Tier 4 — coalescent-interval validation of the transmission tree
- _(sim)_ Offspring-distribution check vs realized effective-R
- _(golden)_ First anchored fixture exercising Phase 1+2 typed-time surface
- _(profile-pmmh)_ Cross-method log_posterior invariant suite
- Test(invariants): asymmetric widths + 1e-9 tolerance for the
- Test(dimcheck): negative goldens for the four remaining observation
- _(cli)_ Heal gh#110-degenerate fit fixtures
- _(cli)_ Rebuild the multitz tz-offset test to be non-vacuous
- _(sim)_ FOI scaling-bench harness + profiling note
- _(sim)_ Byte-identical trajectory baseline gate for the B/D refactor
- _(golden)_ Mixed int/real aggregate gate model (Fix B trap #1)
- _(ir)_ Round-trip coverage for binding-bearing IR; document ir/golden v0.3 pin
- _(sim)_ Pin ODE in the trajectory gate (four-backend landing condition)
- _(sim)_ Characterization test pinning PF/PGAS likelihood-path parity (gh#139)
- _(cli)_ Descend into IR envelope in 3 model_hash test-mirrors (gh#135
  follow-up)
- _(cli)_ Finish the model_hash envelope descent in the 2 survey mirrors (gh#135
  follow-up)
- _(gate)_ Add sia_anchored_dates trajectory baselines
- _(pgas)_ Integration smoke for gh#20 + gh#76 gradient terms
- _(pgas)_ Multi-overdispersed-transition lockstep FD coverage (gh#76)
- _(obs)_ FD coverage for the Binomial obs dispatch arm (gh#76)
- _(pgas)_ Gh#80 smoke — PGAS+NUTS runs cleanly on SEIR + discrete event
- _(constant-fold)_ A/B gate proving the sparse-coupling fold is byte-identical
- Collision-free unique_temp_dir for unit tests (gh#153)
- _(runid)_ Re-enable survey top-k tests on CAS (M3.3, gh#151)
- _(recovery)_ Add synthetic-data parameter-recovery harness (tests/recovery/)
- _(integration)_ Count CAS sim leaves, not retired sims/manifest.json (gh#147)
- _(compiler)_ Auto-test every diagnostic via fixture harness (gh#168)
- _(sim)_ Scipy-anchor the gamma multiplier-density value (gh#20)
- _(cli)_ Fail loud when the release camdl binary is missing (gh#105)

## [0.1.0-alpha] - 2026-05-15

### Bug Fixes

- _(spec)_ Replace N[a, p] with N_local[a, p] in §9.3 guard example
- _(ocaml)_ Implement coupling sugar, fix unit constants, add unknown-ident
  error
- _(ocaml)_ Flatten multi-dimensional table indices to single linear index
- _(golden)_ Baseline scenario carries defaults, others inherit via store
- _(cli)_ Update summarize + unused_mut after run_path rename
- _(cli)_ Delegate run_simulate to util::run_simulation; fix enable+disable
- _(experiment)_ Correct point_id tracking; add response curves; refresh golden
- _(cli)_ Consolidate TOML parsing; fix binomial sampler; document LCG
- _(summarize)_ Rename cum_X → integral_X; add polio_es README
- _(sim)_ Use multiplicative overdispersion (He et al. 2010)
- _(chain-binomial)_ Apply overdispersion to rate before probability conversion
- _(chain-binomial)_ Convert total propensity to per-capita rate before p
- _(chain-binomial)_ Use true Binomial draws instead of Poisson approximation
- _(sim)_ Guard NaN propagation in expr eval; validate spline inputs
- _(test)_ Correct statistical test constants to match golden file parameters
- _(chain-binomial)_ Defer state updates until all draws complete
- _(pfilter)_ Match pomp's likelihood tolerance floor (1e-18)
- _(pfilter)_ Add --flow flag for projection selection; fix hardcoded infection
  projection
- _(if2)_ Match pomp cooling schedule and rw_sd scale semantics
- _(if2)_ Use scaled logit for parameters with finite bounds
- _(if2)_ Parallel multi-chain via std::thread::scope; update todo
- Interventions fire during pfilter/IF2; fix regime sentinel detection
- Review #10 bugs — chain output, profiles, fit_state, dedup, ESS
- Resolve CI warnings-as-errors (clippy -D warnings)
- _(pfilter)_ --trace accepts both bare flag and file path
- Auto rw_sd uses fixed transformed-scale SD at current value
- _(fit)_ Apply fit.toml parameter values before model compilation
- _(scout)_ Conservative defaults + degenerate filter detection
- _(scout)_ Always write output, even when auto_rw_sd fails
- Review 10b — RNG isolation, overflow, alloc, fallback removal
- Gamma sampler handles extreme sigma_se without panicking
- All RNG samplers handle invalid inputs without panicking
- NaN panics in MAD, rename ekrng→rng, add sampler stress tests
- Profile --rw-sd auto; consolidate transform derivation (DRY)
- Cooling matches pomp's cooling.fraction.50 semantics
- Review-external batch fixes + loglik naming rename
- _(if2)_ Include loglik column in camdl if2 --output parameter_traces
- _(chain-binomial)_ Match pomp's reulermultinom — fixes 2128 nat loglik gap
- _(events)_ Apply event actions atomically with transitions
- _(events)_ Snap fire times to integer grid at model init
- _(cpm)_ Correlate binomial draws via stored z-values
- _(pmmh)_ Extract dt from config, disambiguate float literal in correlation
  check
- _(cpm)_ Track particle identity through resampling for z-value sync
- _(pgas)_ Initial proposal SD from parameter bounds, not rw_sd
- _(pgas)_ Revert to exact complete-data LL for θ updates
- _(pgas)_ Use initial_state(params) in complete-data LL for IVP constraint
- _(pgas)_ Correct IVP handling — detect, skip MH, back-solve from trajectory
- _(nuts)_ Three critical bugs from code review
- Remaining code review items + gradient/NUTS tests
- Move autodiff pass into Compiler.compile, fixing OCaml golden tests
- _(ci)_ Pin Rust toolchain + fix clippy warnings
- _(nuts)_ Two-phase warmup — re-adapt step size after mass matrix
- _(ci)_ Match local build to CI — warnings-as-errors everywhere
- _(nuts)_ Dense mass matrix momentum draw — L^{-T} not L^{-1}
- _(ci)_ Clean all test warnings — unused imports, dead code, unused vars
- _(pgas)_ Zero-rate flow check + spatial -inf diagnosis
- _(pgas)_ Diagnostic for spatial -inf — zero-rate flow check + init LL warning
- _(pgas)_ Found spatial -inf root cause — n_exit > n_src from clamping
- _(pgas)_ Spatial -inf — clamping fix + gamma density disabled
- _(pgas)_ Snapshot counts_before in SubstepRecord for spatial density
- _(pgas)_ Reference particle counts_before mismatch in CSMC-AS
- _(pgas)_ Handle near-zero rate/flow mismatch gracefully in density
- _(pgas)_ Separate deterministic check from rate check in density
- _(pgas)_ IVP density uses per-patch population for spatial models
- _(cli)_ Multi-stream data loading reads correct column per stream
- _(pgas)_ --resume no longer requires --force, trace overwrite prevented
- _(pgas)_ Validate and recompute transforms on resume
- _(pgas)_ Store param_names in resume state, sort if2_params by name
- Multi-stream pfilter + extract shared log_jacobian
- _(pmmh)_ Correct log_posterior, remove double-write, fix steps_per_obs
- _(test)_ Update pmmh tests for run_pmmh resume args + steps_per_obs
- Unused observations param + missing obs_at_substep in gradient test
- _(compiler)_ Unify calendar constant to 365.2425 (Gregorian)
- _(autodiff)_ Apply simplify to fixed point as documented
- _(pgas)_ Disable gamma density gradient to match disabled gamma density
- _(cpf)_ Document σ² state-independence assumption, validate uniform obs
  spacing
- _(validate)_ Use true PF loglik for profile likelihood evaluation
- _(pgas)_ Re-enable gamma multiplier density
- _(sim)_ Use cached IntState/RealState in log_likelihood_from_flows
- _(dimcheck)_ Union-find linking, read-only check, E303, parser errors
- _(engine)_ Review round 2 quick fixes (#1, #4, #5, #7, #9, #11)
- _(engine)_ Review items #2, #3, #8, #12
- _(ci)_ Add qcheck deps, fix mdBook install, unblock artifacts
- _(ci)_ Continue-on-error for OCaml tests, debug artifact packaging
- _(ci)_ Regenerate golden files with param_dim, build cli explicitly
- Diagnostics.report_and_exit raises exception instead of exit(1)
- Add param_dim: None to all Parameter struct literals
- _(lexer)_ Warn on 10_00 digit grouping (was only catching 3+ groups)
- _(expander)_ Extend is_const_expr and eval_const_expr for arithmetic
- _(parser)_ Error on unit literal as right operand of division
- Restore standalone camdl pfilter command
- _(fit)_ Trailing-tab bug in draws.tsv + tolerant reader (review #4/#5/#25)
- Hash/seed review items (#6/#7/#14/#15)
- Design and UX review items (#8/#10/#11/#13/#16/#18/#22/#23/#24)
- Unify provenance + robust rename (review #1/#2/#3/#17)
- Remaining review items (#12/#20/#21)
- Re-review items N1-N8 (all 8 minor issues)
- _(compiler)_ Indexed observation expansion + resolve_float_expr (review #1/#2)
- _(compiler)_ ProjDerived disambiguates compartment vs transition (#4)
- _(compiler)_ Hashtbl for keyword lookup (review #6)
- _(compiler)_ Convert failwith calls to Diagnostics.error (review #3)
- _(compiler)_ Drain lexer pending_warnings at compilation start (review #7)
- _(cli)_ Error on unknown --param, info-level override logging
- _(cli)_ Validate --params files, info-log stacked overrides
- _(compiler)_ Const-eval log/exp/sqrt/abs/floor/ceil as EFuncCall
- _(compiler)_ Strict prior arg validation + param-qualified diagnostics
- _(prior)_ Normal normalization + fit.toml parse_prior covers all 7 dists
- _(cli)_ Rejection-sample priors to bounds instead of silent clamping
- _(cli)_ --scenario pins parameter values for --draws prior coverage
- _(sim)_ Sort source_groups to eliminate HashMap nondeterminism
- _(cas)_ Pin VERSION_SHORT into scen_hash + compute_config_hash
- _(cli)_ Clean error when a flag is missing its value, not a panic
- _(cas)_ Sweep_point in run.json + manifest; camdl list shows values
- _(inference)_ Intervention off by default in fit + pfilter (spec §14.4)
- _(sim)_ Chain_binomial no longer fires scheduled interventions twice
- _(ci)_ Update integration script for simulate batch; upgrade pre-push
- _(docs)_ Relative symlinks in docs/book/src; add mdbook to pre-push
- _(compiler)_ Prevalence(X) on stratified X sums over all strata
- _(compiler)_ Poisson(rate = expr) parses; silent 0.0 defaults are errors
- _(cli)_ Unify SEED_MIX_OBS between --obs-only and [synthetic]
- _(fit)_ Starts_from = "scout" was silently discarded at iter 0
- _(if2)_ Per-chain random starts actually reach IF2
- _(fit)_ Resolve upstream stage hash for StartsFromRef
- Record wall_time_seconds + reuse parent fit hash across stages
- _(cas)_ Hash-aware simulate cache check
- _(fit)_ Guard PGAS rename with error-on-collision instead of silent clobber
- _(run_meta)_ StartsFromRef.stage_hash → Option<String>, stop silent chain
  corruption
- _(hashing)_ Widen fit_content_hash + fit_input_hash to full 64-char hex
- _(fit)_ Mle_params.toml.input_hash uses full fit Run.hash
- _(hashing)_ Canonicalise TOML before hashing fit_content_hash + fit_input_hash
- _(run_meta)_ Atomic run.json write via .tmp + rename
- _(ocaml)_ Diagnostics order + CLI hygiene + pp_expr integer rendering
- _(compiler)_ Emit ODE equations + wire Validate.validate (C5, M1)
- _(expander)_ Validate overdispersed/deterministic/transfer kwarg shapes (C1,
  C6)
- _(expander, autodiff)_ Stop silent 0/"?" fallbacks on bad inputs (C2, C7, M4)
- _(expander)_ Stop silent 0.0 fallbacks for UnOp in eval_const and list/range
  in rates (M14, m17)
- _(expander)_ Under-indexed stoich + longest-prefix base match (C3, M15)
- _(expander)_ Shape_index length mismatch emits diagnostic, not stack trace
  (M20)
- _(compiler)_ Fd leak, multi-dim param panic, read() kwarg check, IR cleanup
- _(expander)_ Numerator_pops descent + diag-channel info + positional path arg
  (M7, M16, m22)
- _(dimcheck)_ Allow any-dim Cond predicates + Pow read-phase parity (M18, M19)
- _(inspect, camdlc)_ Delete dead --expansion + inspect fixups (M22-M26, M30,
  m28, n11-n13)
- _(compiler)_ Don't double-render expansion warnings (M3)
- _(compiler)_ Don't re-print 'Error: Compile_error(...)' after diagnostics (m5)
- _(autodiff)_ Emit finite derivative for |f| at f=0 (n1)
- _(expander)_ Scrub NaN sentinels from table arrays after dense-check (M6)
- _(compiler)_ Propagate Compile_error payload to callers (m5 follow-up)
- _(compiler)_ E266 on missing obs block fields instead of silent defaults (m12)
- _(parser)_ Buffer action errors as diagnostics instead of failwith (n3)
- _(sim)_ Hard-fail on FromDistribution initial conditions (RC3)
- _(tau_leap)_ Multinomial competing-risks for shared sources (RM1)
- _(ode)_ Use fractional int state during RK4 substeps (RM8)
- _(ode_integrator)_ Cap RK4 step to dt_max, sub-step longer gaps (RM7)
- _(eval)_ Align evaluators on edge cases + eval_stats counters (RM2/RM3/RM6)
- _(cli)_ Rewire camdl profile subcommand (agent-channel Issue 1)
- _(fit)_ Sweep continues past per-cell gate failures (agent-channel Issue 2)
- _(obs)_ Document Normal-as-count + warn on fractional data (IC2)
- _(inference)_ Per-particle RNGs via ChaCha8 stream counter (IM1)
- _(if2)_ Skip non-finite ll_inc instead of poisoning iteration (IM4)
- _(pgas_grad)_ Gamma_idx per transition + RATE_EPSILON threshold (IM7, IM9)
- _(prior)_ TransformedNormal returns natural-scale density — no more
  double-Jacobian (IC3)
- _(fit)_ Hash starts_from in legacy compute_config_hash (IM10)
- _(pmmh)_ Geyer pair-sum ESS truncation (IM11)
- _(fit)_ Gate ESS on R-hat + equal-chain-length check (IM12, IM13, Im24)
- _(seeds)_ Full u64 default seed + decorrelated replicate seeding (Im19, Im20)
- _(log_sum_exp)_ Distinguish +inf from -inf (Im2)
- _(rhat)_ Per-chain last-half window instead of uniform n_iterations (Im25)
- _(pgas)_ Correct CSMC-AS ancestor sampling weights (IM6)
- _(cli)_ Align integration tests + Backend enum with clap 4 API
- _(fit)_ Build_v1_fit_run / build_fit_run panic on .camdl sources (gh #3)
- _(expander)_ Table unit annotations now actually convert values
- _(cli)_ Scenario set/scale must override --params, not vice versa
- _(spec)_ Restore 53 malformed fenced-block closers
- _(batch)_ Default output_dir now matches canonical root ("results/")
- _(obs)_ Evaluate likelihood arg expressions against actual state (GH #5, #6)
- _(obs)_ Actually fix GH #6 — compile_obs_sample_pf was the wrong path
- _(obs)_ Third-strike GH #6 — pfilter log_likelihood trait impl path
- _(dim)_ Camdl check runs Dimcheck; duration unit literals carry T
- _(sim)_ Clear gamma_used inside step_one (GH #10)
- _(harness)_ Deterministic summary, regen round-trip passes
- _(harness)_ Don't commit local renv symlink in he2010_pfilter_loglik
- _(cli)_ --progress plain auto-bumps --verbosity to info (GH #14)
- _(cli)_ --progress plain now emits for pmmh/validate/profile too (GH #14)
- _(evidence)_ Correct attribution of dB tier scale
- _(fit)_ Mle/start_values use clean-eval winner θ̂; final_params under
  [provenance] (closes #16, #17)
- _(test)_ Repo_root path + brace-aware path truncator + stage rename
- _(cli)_ List / show / cat / simulate-cas defaults follow DEFAULT_OUTPUT_ROOT
- _(cli)_ Output_root honors CAMDL_OUTPUT_DIR (fit run + profile)
- _(fit)_ Resolve toml-relative paths against the toml's directory (closes #22)
- _(fit)_ Summary prose — clean-eval → loglik-eval; "winner" → "selected"
- _(compare)_ Direction suffix on evidence; sort table by Δelpd ascending
- _(fit/list)_ Clean_ll/winner → loglik/selected in md+latex; --parent expands
  ReplicateSet umbrellas; loglik-eval progress prose
- _(sim)_ Clamp Bernoulli p to [0,1] before log/sample (review C1)
- _(fit)_ Validate tempering ladder β ∈ (0, 1] (review H4)
- _(fit)_ SeedsSpec::to_vec returns Result, fail loud on malformed range
- _(ir)_ Enforce prior ⊕ hierarchical invariant in deserializer + validate
- _(inference)_ Unify log-weight normalization, repair NaN-poison path
- _(cli)_ Detect shadowed `camdl` install in version-mismatch error
- _(make)_ Warn at install time when another camdl shadows on PATH
- _(review)_ Resolve M2/M3/M5 design findings from 2026-04-30
- _(ir)_ Move validate.rs test module to end of file
- _(profile)_ Adopt option-A schema for cross-seed summary.tsv (gh#30)
- _(cli)_ Validate parameter values against declared bounds (gh#31)
- _(cli)_ Camdl fit where runs the same validation depth as camdl fit run
  (gh#35)
- _(profile)_ Walk full indexed observation family for joint loglik (gh#38)
- _(profile)_ Include --data file contents in cache hash (gh#39)
- _(fit)_ Suppress chain_agreement Â when W collapses under cold cooling
- _(survey)_ Pair-plot color-by miscalibration for loglik and loglik_se
- _(survey)_ Smaller pair-plot points + lower default top-K cutoff (10% → 5%)
- _(ode-inference)_ Cumulative flow accumulation + downstream renderers
- _(profile)_ Wire NLopt orchestration for --algorithm nl-* --backend ode
  (closes gh#47)
- _(ode-inference)_ Close model-capability silent-fail at three dispatch sites
- _(parser)_ Accept transfer(count = EXPR, ...) as documented
- _(ir)_ Hand-write bitwise PartialEq on ConstExpr (audit M9)
- _(sim)_ Drop Trajectory::default — empty trajectory is degenerate (audit M10)
- _(if2)_ Mle = last_iter, not argmax(perturbed_loglik) (audit C2)
- _(cli)_ Error on --record-prequential off PFilter; wire --parallel into
  pfilter (audit H12+H13)
- _(pgas)_ Surface NUTS divergent / treedepth / swap-rate diagnostics (audit
  C7+M18+H4)
- _(cli)_ Wire H4 unwired DiagnosticKind variants (DegenerateAS, LowESSAtMLE,
  ParamNearBound, LowTrajectoryRenewal)
- _(cli)_ Surface EvalStats counters at end of every cmd_* run (audit H5)
- _(sim)_ Typed errors for numerical-collapse rate paths (audit C6+S1)
- _(sim)_ Negative-count clamp → typed SimError::NegativeCount (audit C5+S2)
- _(sim)_ BALANCE capability stops silent balance{} drop on
  tau-leap/gillespie/ode (audit C3)
- _(pgas)_ Refuse to run with implicit improper-uniform priors (audit C4)
- _(pgas)_ Preflight gate for obs-likelihood / σ² gradient coverage (audit C1)
- _(nuts)_ Outer-tree combine matches H&G Algorithm 6 (audit H1)
- _(obs_loglik)_ Libm::erfc + tail-stable interval (audit H2)
- _(sim)_ Stable prob_q_from_rate_dt primitive (audit H3)
- _(pgas)_ Ancestor sampling uses pre-resample state cache (audit H8)
- _(inference)_ IF2 cooling off-by-one + PMMH post-burn acceptance (audit M2+M4)

### Build

- Add Makefile; fix parser warnings and make install
- Add nlopt dep behind ode feature (Phase 1 prep)

### CI

- Update integration shim + artifact paths for batch/binary renames
- Gate mac/win runs behind tags; skip CI on doc-only changes
- Disable docs.yml workflow (Pages deployments handled in camdl-book)

### Documentation

- Rewrite README with DSL examples, camdlc commands, and test instructions
- _(CLAUDE.md)_ Update RNG/CRN section to reflect current EkRng status
- _(web)_ Add README explaining web app role and agent handoff
- Rename --set/--set-vec to --param/--param-vec in specs
- _(experiment)_ Update spec to v0.5 with sweep, design, and analyze sections
- _(experiment)_ Replace VOI framing with sensitivity characterization
- Add 'no loose semantics' design principle to CLAUDE.md
- Add user-features.md — catalog of DSL ergonomics and capabilities
- Add side-by-side pomp vs camdl comparison to user-features.md
- Inference guide — PF, IF2, profiles, diagnostics, future directions
- Update language spec and experiment spec to match code
- Close profiling session — summary, deferred items, final scan
- Update benchmark plot with post-optimization numbers
- Rewrite README to reflect current capabilities
- Provenance system implementation plan
- Explain numerical fallback rationale in sampler guards
- Explain design rationale in code comments
- Update all specs for OOS validation, prediction quantiles, new CLI features
- Simplex plan — all members explicit, match pomp barycentric
- Complete dev blog post — all three bugs documented
- Add proposals directory and events-block proposal
- Mark events-block proposal as implemented
- Add events, add(), at_day, and balance to language spec (§14.5-14.8)
- Add integer-grid fire times and final result to blog post
- Add PGAS proposal (Particle Gibbs with Ancestor Sampling)
- Update agent channel with adaptive proposal SD
- Update agent channel with random starts
- Update channel with initial SD fix analysis
- Update channel with PF-based θ update + trajectory renewal diagnostic
- Update channel — reverted to exact complete-data LL for θ updates
- Update channel with IVP fix for s0 bound saturation
- Update channel — corrected IVP fix, previous was mathematically wrong
- Update channel — stochastic IVP for true s0 estimation
- Update autodiff proposal with implementation status + gradient gaps
- Update README, CLAUDE.md, inference guide for PGAS/NUTS/autodiff
- Dense mass matrix bug writeup + agent channel notification
- Update channel — prior specification implemented
- File review #17 (resume/multi-stream/alpha) + architecture review
- Marginal split density proposal for spatial PGAS
- Channel update — spatial density test passes, bug is model-specific
- Channel — Gamma hypothesis debunked, requesting I[p5] counts at failing
  substep
- Channel — disambiguating initial vs CSMC trajectory -inf
- Channel — requesting compiled IR to reproduce spatial -inf
- Channel — downstream model PASSES round-trip, -inf is config issue
- Channel — same code path, difference is params not simulation
- Channel — sanity check added, three possible outcomes
- Channel — 100/100 seeds pass, requesting indexed param dump
- Incident report for spatial PGAS -inf bug
- Channel — gamma density confirmed disabled, rebuild from 19ac52c
- Channel — found CSMC reference counts_before mismatch (b15cb39)
- Update incident report with second bug (CSMC reference mismatch)
- Channel — analysis of remaining -inf sources, debug assertions added
- Channel — near-zero rate fix and iota detection (faffe8f)
- Spatial iota guidance in inference.md + incident report updated
- Channel — deterministic check fix + upgraded assertions (9547ef9)
- Channel — fix already in, verify build is current
- Dev idea — step_one returning SubstepRecord for pairing safety
- Channel — IVP density fix + iota requirement for spatial model
- Channel — observation density is the -inf source, not transitions
- Channel — root cause was data loader column mismatch
- Complete incident report — six bugs, full resolution
- Applicability analysis — which fixes generalize beyond spatial
- Channel — resume fix and log_posterior column
- Channel — s0 bounds enforced, request clarification on which model
- Channel — resume transform validation fix
- Channel — resume z-value ordering fix
- Update incident hardening checklist with remaining TODOs
- Channel — parallel tempering ready for testing
- Channel — tempering diagnosis, informative priors recommended
- Channel — max_treedepth and swap rate clarification
- Channel — tempering test plan approved with caveats
- Channel — treedepth warnings and async rungs answer
- Channel — proposed cross-basin tempering test options
- Channel — spatial tempering analysis + standardized logging request
- Channel — kill tempering, IF2 test, wrong-basin finding
- Channel — trajectory diagnostics + warm-up coming
- Channel — LL decomposition + trajectory warm-up ready
- Channel — csmc_sweeps_per_nuts ready
- Document eval_table_expr construction-time constraint
- Add standardized YAML frontmatter to all review and proposal files
- Add frontmatter to inference review (10/13 items done)
- Algorithm relationship overview in inference.md
- Clarify PMMH can produce trajectories (low quality)
- Add MCMC initialization strategy section
- Update dimensional analysis proposal
- Document dimensional analysis in language spec
- Add mdBook setup with GitHub Pages deployment
- Add MathJax for math rendering in mdBook
- Add round 2 compiler review (18 items)
- Add error quality philosophy to CLAUDE.md
- Update compiler review frontmatter (8/18 done)
- Compiler review complete (11/18 done, 7 deferred)
- Add round 2 engine review (12 items)
- Engine review complete (10/12 done, 2 by-design)
- Add round 2 inference CLI review (8 items, reformatted)
- Inference review complete (6/8 done, 2 deferred)
- Add Windows support proposal, replace 'special user' with 'Windows user'
- Revise experiment spec → unified run spec (v0.4-draft)
- _(run-spec)_ Fix review items — ObsOutput enum, ConfigHasher, SBC, designs
- Add run system review (25 items, 5 critical)
- Mark run system review 23/25 complete, 2 deferred
- Add compiler review (8 items, 1 critical — indexed observations)
- Update compiler review — 4/8 fixed (#1/#2/#4/#6)
- _(spec)_ Mark coupling sugar §10 as not yet implemented (review #8)
- _(review)_ Mark compiler review as complete (8/8 items done)
- Priors belong with parameter declarations, not in fit.toml
- Docs + test(cas): run-spec §4.4/§4.5 + end-to-end integration tests
- Docs + diagnostic: observation semantics for state-snapshot projections
- _(proposal)_ Mark Erlang implicit-sum as shipped in initial review
- _(proposal)_ Synthetic-data fits + fit-seed replicates
- _(proposal)_ Unify fit output shape under fit_<seed>/
- _(proposal)_ Add real/ subdirectory, analogous to synthetic/
- _(proposal)_ Incorporate downstream feedback + LOC comparison record
- Docs + test: replicate fits section + end-to-end grid tests
- Update for `simulate batch` rename + synthetic fit fields
- Drop migration guidance; file future-model-overrides stub
- _(proposal)_ IC-free inference (conditioning on y_1)
- _(proposal)_ Gate refine on scout convergence
- _(proposal)_ Unify simulate and fit output trees
- Update output-path references to unified tree
- Cleanup.md — audit of unified-output-tree shipping
- _(fit/provenance)_ Clarify hash vocabulary boundaries
- Update to content-hashed output tree (D1-D4)
- _(inference)_ Filtering-vs-smoothing section + 'the diagnostic plot' guide
- Single-writer-per-fit-dir contract + mark hardening proposal implemented
- _(review)_ Clean up 2026-04-19 compiler review + add front matter
- _(ir-spec)_ Align wire format with emitter (M12, M13, m15)
- _(review)_ Mark 2026-04-19 compiler review mostly addressed
- _(review)_ Mark 2026-04-19 compiler review fully addressed
- _(review)_ Reformat 2026-04-19 engine review + front matter
- _(review)_ Mark 2026-04-19 engine review addressed
- Align docs with current CLI + cleanups (RC2/M17/m24 followup)
- _(review)_ Reformat 2026-04-19 inference review + front matter
- _(inference)_ Cooling approximation, reset_flows invariant, likelihood corner
  tests (IM5/Im5/In4 + IC1 regression)
- _(review)_ Mark 2026-04-19 inference batch 1 addressed
- _(review)_ Append batch 2 (NUTS, pgas_grad, correlated_pf, PMMH)
- _(review)_ Batch 2 resolution status
- _(review)_ Append batch 3 inference review (diagnostics + CLI)
- _(review)_ Batch 3 resolution status
- Pfilter single-stream note + Hinnant link (Im22, Im23)
- _(pgas)_ Clarify heated-rung re-warmup on resume (Im18)
- _(review)_ Follow-up pass resolution status (IM6, Im18, Im22, Im23, Im25, Im2)
- _(reviews)_ Add 2026-04-20 design review suite
- _(spec)_ Fix IR spec drift — Sd1-Sd14 (compartmental-ir-spec.md)
- _(proposal)_ REPL/inspector mode for IR exploration (proposed, deferred)
- _(book)_ Add cross-dimension features guide with seir_cross_dim example
- _(proposal)_ Prequential out-of-sample evaluation
- _(spec)_ Tag camdl fenced blocks + remove deferred data {} block
- _(spec)_ Fix tagging misses + projection indexing comment
- _(cli)_ Add Examples block to every subcommand's --help
- _(cli)_ Note camdlc delegation + real flag set in compile/check/inspect help
- _(review)_ Audit spec claims vs test coverage
- Docs/dev/testing.md — test architecture + runbook
- _(dev)_ Rewrite observations-system.md to reflect shipped reality
- _(spec)_ Add §2.3 three-tier dimensional overview; flag GH #8 in §7
- Incident report for iota TOML unit miscast (GH #11, #12)
- Incident report for forcing rescale double-conversion (GH #11, #13)
- _(testing)_ Add L9 external validation layer
- _(testing)_ Book now external at ../camdl-book
- _(harness)_ Sabotage-procedure section in tests/external/README.md
- Correct IF2 cooling semantics; create docs/methods/ + cooling.md
- Stage cooling work + inflight proposal index
- _(dev)_ If2 unit a handoff note for session resume
- Rhat → chain_agreement (Â) in MLE-pipeline spec; document clean-eval keys +
  compound gate (unit a step 9 follow-up)
- _(channel)_ Bring downstream up to date on Unit A + summary proposal; rename
  effective→resolved gate config
- _(channel)_ Summary command shipped — schema + migration notes for downstream
- Fit-command audit + sharpen CLAUDE.md "delete dead code" policy
- Workspace dead-code scan inventory (pre-cleanup)
- _(inference-spec)_ Delete <stage>_summary.json claims; per-stage JSON files no
  longer exist
- _(methods)_ Particle-methods.md — bootstrap PF, IF2, CSMC-AS, correlated PF
- Fit experiment-management audit + proposal
- Clean-eval strip rationale + audit trail
- Post-strip sweep — audit table + particle-methods §7
- _(typed-cas)_ Check off camdl list profile surfacing in proposal
- _(types)_ Regenerate TYPES-REFERENCE.md for post-v1-cleanup state
- _(types)_ Mark four-PriorSpec smell resolved; delete CLEANUP note
- _(proposal)_ Prior types consolidation, 2026-04-30
- _(review)_ 2026-04-30 full-codebase correctness and design audit
- _(review)_ Mark M1-M5 resolved in 2026-04-30-design.md
- _(cli)_ Help-text quality sweep — umbrella examples, top-level workflows,
  fixed `fit new` bug
- _(language-spec)_ Surface consecutive(dim) as the
  aging-across-stratified-models primitive
- Reply on typhoid-issues.md — three of four shipped, one was a docs gap
- Per-chain init_method (gh#42)
- Restore camdl survey proposal lost in PR #44 squash
- ODE inference proposal — three phases (NLopt / MH / NUTS)
- Refine ODE inference proposal — round 2 review feedback
- ODE proposal — integrate survey rewiring into Phase 1
- ODE proposal — clarify stage names are user-chosen
- ODE proposal — fold in tuple schema, METHODS registry, nl-* renaming
- CLAUDE.md — book handoff note for the fit.toml schema rename
- _(review)_ 2026-05-12 full-codebase audit (8C/14H/21M)
- _(handoff)_ Camdl-book agent briefing for audit remediation
- AGENTS.md + README updates + EVSI proposal
- _(readme)_ Add Prerequisites + fix dune test-stanza ambiguity
- _(readme)_ IDM/Gates attribution; honest about ir/VERSION + schema.json
- _(readme)_ Fix quickstart so commands actually run from fresh clone (closes
  gh#61)

### Features

- _(ir)_ Implement IR layer — types, golden files, schema, tests
- _(rust)_ Implement sim runtime against real ir crate
- _(ocaml)_ Implement camdl DSL compiler + CLI; extend Rust CLI with simulate
  command
- _(ocaml)_ Implement inspect commands and accurate error diagnostics
- Implement IR expression extensions and full compile-to-simulate pipeline
- _(compiler)_ Add indexed parameters (R0[patch] : positive = 2.5)
- Strip param defaults from DSL; add layered --params TOML files
- Add parameter bounds (in [lo, hi]) to DSL, IR, and spec
- Browser-based visual editor (web app + WASM sim crate)
- Add scenarios {} block and embed presets in IR
- _(web)_ Experiment redesign with multi-scenario ensemble visualization
- _(web)_ Three-column experiment layout, consistent ensemble modes
- _(ir)_ Add model_structure field for structural view building
- _(web)_ Base model canvas with swim lanes and birth/death stubs
- _(web)_ Add preset scenario menu to experiment sidebar
- _(web)_ Dark/light/auto theme, dynamic brush window, golden t_end updates
- _(web)_ Split pane, run all button, brush margin, Monaco keyboard fix
- Scenario enable/disable, infectious_compartments fix, Layer 2 model
- _(ocaml/golden)_ Add Phase 1 model ladder — Layers 1, 3, 4
- Rename IR field presets → scenarios, add new models to web
- _(cli)_ Add camdl experiment run/status with content-addressed output
- _(cli)_ Add camdl serve — static file server for experiment output
- Remote experiment connect — load camdl serve results in web editor
- _(cli)_ Add camdl experiment summarize — per-seed scalar summaries
- _(web)_ Add MapPanel — choropleth for patch-stratified models
- Add sir_patches_5 golden model + example for map panel demo
- _(cli)_ Geo pipeline for experiment serve; suppress flow cols by default
- Indexed interventions, typed scenarios, family enable resolution
- Add bernoulli likelihood, fix observations syntax, per-patch timing
- _(sim)_ Add ODE/RK4 backend; add intro.md and runtimes.md docs
- _(compiler)_ Fix time_unit normalization; add underscore literals + W100
- _(compiler)_ Replace read_csv/read_tsv with read_long + defines()
- _(compiler)_ Dimensions{} block, read(), origin/date(), indexed time functions
- _(experiment)_ Add sweep, design sampling, and analyze subcommand (v0.5)
- Add camdl-analysis Python package and seir_age_sobol golden example
- _(voi)_ Add prior spec to design parameters; add VOI specification
- _(voi)_ Add camdl voi run command; add polio_es EVSI example
- _(sim)_ Add overdispersed() rate syntax and backend capabilities system
- _(dsl)_ Make t (simulation time) available in expressions
- Wire math functions into expander; add cubic spline interpolation
- _(cli)_ Add camdl eval command for expression inspection
- _(cli)_ Add eval to unified camdl script; support .camdl input
- _(chain-binomial)_ Multinomial competing risks for shared source compartments
- _(inference)_ Stage 0-1 — module structure, obs loglik, resampling, PF
- _(inference)_ Stage 2 — step_one(), ChainBinomialProcess, camdl pfilter CLI
- _(inference)_ Stage 3 — IF2 (iterated filtering for MLE)
- _(inference)_ Discretized Normal observation model (He et al. 2010)
- _(dsl)_ Range-based periodic forcing (on = [7:100, 115:199, ...])
- _(pfilter)_ One-step-ahead prediction diagnostics in --trace output
- _(dsl)_ W301 warning for misaligned periodic range endpoints
- _(pfilter)_ Expose likelihood tolerance as --tol CLI flag
- _(inference)_ Camdl if2 CLI + fix iteration feedback loop
- _(inference)_ Camdl profile — parallel profile likelihoods with indicatif
- _(if2)_ Multi-chain with Rhat diagnostics and regime presets
- _(profile)_ 2D profile likelihood grids
- _(if2)_ IVP support + 3 integration tests
- Camdl fit workflow, auto rw_sd, indicatif progress, --save-final-state
- _(golden)_ Add sir_spatial_sum — 4-patch spatial coupling via compile-time
  sum() expansion
- _(profile)_ Add --output/-o flag for file output
- --output/-o on all data subcommands; clippy clean; CI
- _(if2)_ Variance ratio diagnostic (r_k) and --trace long-format output
- Compile observation model from IR; remove --obs-model flag
- _(pfilter)_ Observation-space predictive quantiles via rmeasure
- _(fit)_ Per-stage configuration in fit.toml
- Pfilter --replicates N; validate writes pfilter_trace.tsv
- Provenance system — input_hash in fit_state, output manifest, experiment audit
- Param_kind in IR; type-driven transforms replace bounds heuristic
- Transform carries bounds; cooling_target = n_iterations; /20 log auto rw_sd
- Boundary-hit diagnostic, preflight transform report, plan update
- _(profile)_ Add --fixed flag to exclude params from optimization
- Deny_unknown_fields on fit.toml; Rhat basin-finding diagnostic
- _(scout)_ Seeded chains from start values + start_chains config
- Out-of-sample validation via [holdout] in fit.toml + camdl data split
- _(data split)_ --fraction, --time-col, auto-detect time column
- Warn when cooling exhausts before run ends
- True (unperturbed) loglik evaluation in IF2 trace
- Simplex (barycentric) parameter groups — softmax transform
- Add balance compartment support (IR + runtime + OCaml)
- _(dsl)_ Add balance {} block parser
- Add method = "constant" for piecewise-constant covariate interpolation
- Add CAMDL_TRACE_STEPS=1 env var for per-substep diagnostics
- Embed git hash + build date in all outputs, detect stale binaries
- Add events {} block with add() action and at_day scheduling
- Add PMMH posterior sampling (camdl fit pmmh)
- Correlated pseudo-marginal MCMC (Deligiannidis et al. 2018)
- _(pmmh)_ Streaming traces + non-TTY progress
- _(pmmh)_ --check-variance now includes CPM correlation diagnostic
- _(pgas)_ Implement Particle Gibbs with Ancestor Sampling
- _(pgas)_ Add Robbins-Monro adaptive proposal SD
- _(pgas)_ Parallelize chains via rayon
- _(pgas)_ Random starts for chains (overdispersed initialization)
- _(pgas)_ PF marginal likelihood for θ updates + trajectory renewal diagnostic
- _(pgas)_ Stochastic initial states for IVP posterior sampling
- _(autodiff)_ Symbolic differentiation pass + rate_grad in IR
- _(autodiff)_ Rust gradient evaluation + compiler wiring
- _(autodiff)_ NUTS sampler + PGAS integration
- _(pgas)_ Add --no-nuts flag for MH-within-Gibbs fallback
- _(autodiff)_ Close gradient gaps — gamma density, obs model, eval_expr_deriv
- _(nuts)_ Diagonal mass matrix adaptation from burn-in samples
- _(pgas)_ Posterior trajectory output
- _(nuts)_ Dense mass matrix for correlated posteriors
- _(fit)_ Prior specification in fit.toml [estimate] section
- _(fit)_ Add Beta prior support
- _(pgas)_ Chain resume infrastructure — serializable state + bincode
- _(pgas)_ --resume flag with config hash safety + bincode state
- _(fit)_ Multi-stream observation support
- _(cli)_ --verbosity flag for structured logging
- TraceWriter + shared config hash, PGAS refactored
- PMMH --resume + FitState loglik_type/acceptance_rate
- _(sim)_ Add ResolvedExpr — pre-resolved expression trees for hot-path eval
- _(sim)_ Add ResolvedModel to CompiledModel, resolve all Expr at construction
- _(pgas)_ Parallel tempering (replica exchange) for NUTS parameter updates
- _(pgas)_ Periodic swap rate logging during tempering
- _(pgas)_ Configurable max_treedepth for NUTS
- _(pgas)_ NUTS treedepth/divergence warnings + configurable max_treedepth
- _(pgas)_ LL decomposition in trace + trajectory warm-up
- _(pgas)_ Csmc_sweeps_per_nuts — multiple trajectory updates per param step
- Review-zip.sh — targeted zips for external code review
- _(sim)_ Typed inference diagnostics — DiagnosticKind + DiagnosticCollector
- _(cli)_ Migrate inference diagnostics to typed DiagnosticCollector
- _(inference)_ Add ProcessModel, DensityProcess, ObservationModel traits
- _(compiler)_ Dimensional analysis checker
- _(dimcheck)_ Promote dimension errors to compilation errors
- _(dimcheck)_ Phase 2 — explicit [dim] annotations on parameters
- _(ir)_ Add param_dim field to Rust Parameter struct
- _(dsl)_ Support indexed syntax in scenario set/scale blocks
- _(compiler)_ Inspect --dims, W200 guard warning, seasonal docs
- Windows support + single entry point (Phase 1+2)
- Add pre-push hook for cargo check + dune build
- Add clippy + OCaml tests to pre-push hook
- _(dsl)_ Typed let bindings for dimensional constants
- _(parser)_ Support (expr) 'unit syntax, error on ambiguous division
- _(cli)_ Synthetic observations for camdl simulate
- _(fit)_ New FitConfigV2 types + camdl fit run command
- _(fit)_ Provenance.json + config_hash staleness detection
- _(fit)_ Wire PGAS/PMMH dispatch through camdl fit run
- _(cli)_ --draws flag for posterior/prior predictive simulation
- _(fit)_ --sweep on camdl fit run for profile likelihood and grids
- _(fit)_ Camdl fit status for v2 configs and result directories
- _(cli)_ --batch flag on simulate, delegates to experiment runner
- _(fit)_ Write draws.tsv with complete parameter vectors (PGAS + PMMH)
- _(cli)_ --seeds and --scenario batch flags on simulate
- _(cli)_ --draws uniform for space-filling exploration
- _(fit)_ PFilter dispatch through camdl fit run
- _(fit)_ Camdl fit diff and camdl fit new utilities
- _(cli)_ Help system with examples and dim comments
- _(cli)_ --dry-run for simulate shows resolved parameters with provenance
- _(dsl)_ ~ prior syntax for parameter declarations
- _(prior)_ Wire IR priors through Rust runtime + simulate --draws prior
- _(dsl)_ Recurring intervention syntax — `{ every, from, until }` block
- _(cas)_ New cas module — canonical CAS layout + meta types
- _(cas)_ --cas flag on `camdl simulate` — opt-in trajectory caching
- _(cas)_ Camdl list / show / cat — browse the content-addressable store
- _(wrapper)_ Route list/show/cat through camdl-sim + update --help
- _(dsl)_ `extends` for scenario inheritance (single-parent)
- _(cli)_ Simulate batch subcommand, retire --batch flag and experiment
- _(inference)_ State-snapshot projections in the particle filter
- _(fit)_ Add [synthetic] block + fit_seeds to FitConfigV2
- _(fit)_ Wrap all fit outputs under real/fit_<seed>/
- _(fit)_ Synthetic-data generator for [synthetic] fit configs
- _(fit)_ Replicate-grid dispatch for synthetic + fit_seeds
- _(fit)_ Summary.tsv + coverage.tsv for grid runs
- _(fit)_ Warn when priors are declared but no stage consumes them
- _(fit)_ Record pre-filter chain starts in chain_starts.tsv
- _(fit)_ IC-free inference via [fit] ic_free = true
- _(fit)_ Gate refine on scout convergence + loglik regression
- _(run_meta)_ Add unified Run/RunKind ADT types
- _(run_paths)_ Canonical output-path construction module
- Unify output tree — output/sims/ and output/fits/
- _(cas)_ Human-readable dir names — <stem>-<hash[:8]> for fits and sims
- _(fit,list)_ Write Run::Fit at fit root + surface fits in camdl list
- _(list)_ --kind sim|fit|both filter (cleanup.md L2)
- _(fit,batch)_ V1 fit writes unified tree + manifest moves to sims/
- _(show,cat)_ Resolve fits by path or short-hash prefix
- _(sim/inference)_ Ancestor-trace primitive + opt-in recording in bootstrap PF
- _(cli/pfilter)_ --save-paths + --save-filtering flags
- _(fit)_ `camdl fit where FIT.toml [--seed N]`
- _(fit)_ --starts-from accepts short-hash prefix in addition to path
- _(simulate)_ Backend-provenance guardrail for --params from a fit MLE
- _(diagnostics)_ Add Info severity level (M5)
- _(expander)_ Warn when indexed obs has no data_stream (W203, m25)
- _(expander)_ E265 on intervention ASet to unknown compartment (m13)
- _(expander)_ E233 hints at mean/mu typo in priors (m19/C4/C10)
- _(compiler)_ Thread source locations into decl-level diagnostics (M9)
- _(cli)_ Run ir::validate on model load (RC1)
- _(inference)_ Implement BetaBinomial observation likelihood (IC1)
- _(correlated_pf)_ Preflight-reject multi-overdispersion CPM (IM8)
- _(fit)_ Prior × transform compatibility validator (IC4)
- _(compiler)_ Thread obs_decl.oloc + intervention_decl.ivloc into diagnostics
  (M9)
- _(compiler)_ Add init_entry.iloc field (M9 continuation)
- _(inspect)_ Add --tables flag to show loaded table values
- _(book+inspect)_ Add dimensions/data guide with working examples
- _(inference)_ Prequential trace + scoring kernels (Part I scaffolding)
- _(sim)_ SMCConfig.record_prequential flag
- _(sim)_ PF prequential sample recording + trace builder
- _(cli)_ Default backend is now chain_binomial
- _(pfilter)_ --save-prequential / --no-save-samples
- _(fit)_ Prequential trace for PFilter stage
- _(cli)_ Camdl compare — multi-model prequential table
- _(compare)_ E_T column + column-definition block in --help
- _(wave1/#1)_ Multi-source transitions — `A + B --> C + D` DSL syntax
- _(wave1/#4)_ Diagnostic_test likelihood sugar
- _(wave2/#2)_ Probabilistic branching `X --> {A:p, B:1-p} @ r`
- _(wave2/#3 gate 1)_ Hierarchical priors — parse + IR classification
- _(wave2/#3 gate 2)_ Hierarchical log-prior evaluator + scipy-oracle tests
- _(wave2/#3 gate 3a)_ Wire hierarchical priors into PMMH log-posterior
- _(obs)_ Multi-compartment prevalence() — GH #7 + proposal update
- _(inspect)_ Kind-grouped parameter summary + --parameters detail view
- _(forcing)_ Required tier-3 unit literal on every forcing declaration (GH #8)
- _(dim)_ Unchecked_dim per-expression dimensional escape
- _(cli)_ --progress {auto,pretty,plain,none} flag (GH #14)
- _(harness)_ External-validation harness v1 with sir_analytical case
- _(harness)_ He2010_forward case with R+pomp reference (regen path)
- _(harness)_ Boarding_school_sir case — pomp canonical SIR
- _(harness)_ Run-all mode + cargo test integration (L9 gate)
- _(harness)_ He2010_pfilter_loglik case + batch-replicated mode
- _(run_meta)_ Add RunKind::Profile + FitStage profile backrefs
- _(run_paths)_ Profile_run_dir / profile_point_dir / profile_point_start_dir
- _(profile)_ CAS integration for resume/mid-run-plotting (GH #15, v1)
- _(list)_ --parent HASH to enumerate a profile's grid-point runs
- _(compare)_ Evidence in decibans alongside nats (item 1 of 4)
- _(evidence)_ Add logmeanexp + sample_sd helpers for clean-eval PF replicates
- _(fit)_ Add CleanEvalConfig + GateConfig to IF2 stage (unit A step 3)
- _(fit)_ Plumb clean_eval / gate config through CLI + FitRunConfig (unit A
  step 4)
- _(fit)_ Clean_eval module — candidate construction + replicate scoring (unit A
  step 5)
- _(fit)_ Wire clean_eval into chain selection (unit A step 6)
- _(fit)_ Chain_evaluations.tsv + run-root final_params.toml (unit A step 7)
- _(fit)_ Compound scout-convergence gate (Â + decibans-spread, SE-aware floor)
  (unit A step 8)
- _(fit)_ Per-chain clean-eval keys in summary JSON + status decibans line (unit
  A step 9)
- _(fit)_ Persist resolved gate / clean-eval config in fit_state.toml (phase 3)
- _(fit)_ Camdl fit summary — single-fit interpretation surface (phase 1, closes
  #18)
- _(fit)_ Plumb ESS through clean-eval into chain_evaluations.tsv + summary JSON
  (phase 2)
- _(fit)_ Summary --format json|md|latex + --params-only (phases 4 + 5); spec
  docs
- _(fit)_ Foundation walker, MethodResult ADT, and v2 summary swap
- _(evidence)_ Add logmeanexp_with_se — delta-method SE on log scale
- _(fit)_ Cmd_fit_summary method-aware refactor + fit table + ConfigDiff +
  Deliverable C
- _(fit)_ Step 6 — archive fit.toml.original; fit table reads from archive
- _(fit)_ Step 8 — labels (--label, fit label, fit table/list integration)
- _(camdlc)_ -o / --output FILE writes IR JSON to file (closes #23)
- _(profile)_ --sweep accepts lin(min,max,n) and log10(min,max,n)
- _(cas)_ Typed CasInputs trait + ReplicateSet + profile migration with --seeds
- _(cas)_ Migrate simulate --cas to CasInputs
- _(cas)_ Migrate batch run to CasInputs; delete legacy run_hash
- _(cas)_ Migrate fit run to CasInputs (FitInputs + StageInputs)
- _(cas)_ Camdl show/cat handle RunKind::ReplicateSet umbrellas
- _(list)_ Surface profiles + replicate-set umbrellas in camdl list
- _(fit/config_v2)_ Add Gamma + Exponential to PriorSpec (parity with IR + sim)
- _(fit)_ --resume for PGAS / PMMH; identity vs. extension hash split
- _(fit)_ IF2 cooling_target_iters + simplex_groups (top-level)
- _(fit)_ Surface lost PGAS / PMMH / PFilter knobs in v2 schema + CLI
- _(fit)_ Default record_prequential = true for Stage::PFilter
- _(cli)_ Styled --help output (colorize after_help, clap structural styles,
  term-width cap)
- _(fit)_ [data] file = "..." shorthand for stratified models with one wide TSV
- _(fit)_ [estimate] start = defaults from bounds when omitted (gh#34)
- _(dsl)_ :rate (and other dim) cell-type annotations on tables (gh#32)
- _(fit)_ [fixed] from_scenario = "name" shorthand (gh#33)
- _(fit)_ Stream IF2 parameter_traces.tsv during run for tail -f diagnostics
- _(pfilter)_ Include observation projections in --save-paths output
- Phase 1 ODE-inference — NLopt MLE + tuple-schema migration
- _(fit)_ Make [estimate.X].bounds optional, defaulting from model file
- _(fit)_ Default init_method = "lhs" across IF2 / PGAS / PMMH / NLopt
- _(fit)_ Transform-aware uniform start when [estimate] omits start

### Miscellaneous

- Gitignore output/ and diagnostics.tsv artifacts
- Docs refresh, golden file cleanup, web formatter pass
- Move proposals to docs/dev/proposals/
- Move dev-blog to docs/dev/blog/
- Tidy pass — trace OnceLock, remove stale dead_code, wire PMMH status
- _(pmmh)_ Add experimental warning for long time series
- Clean up root — 65 .md files → 3
- Add zip-for-review-with-docs.sh for comprehensive review packages
- Add Apache 2.0 license + NOTICE
- Remove dead compile_joint_obs_loglik + dead_code suppression
- Move web/ to web-archive branch — not a priority, eats context
- Update golden files for autodiff simplifier fixpoint
- _(fit)_ Drop the 3-line iter-0 preamble from parameter_traces.tsv
- _(compiler)_ Delete dead Source_cache.load (m6)
- _(parser)_ Delete empty tag_opt from inline transition (m14)
- _(inference)_ Batch 2 minor cleanups (Im14, Im15, Im17)
- Delete observe/ crate (stub, never built out)
- _(gitignore)_ Fix .claire/ → .claude/ typo; untrack settings.local.json
- _(harness)_ Re-bootstrap pfilter_loglik MANIFEST after .gitignore edit
- _(ci)_ Untrack stray .claude/worktrees/* gitlinks
- _(fit)_ Delete v1 FitToml schema; v2 is the only fit-config path
- _(fit)_ Silence too_many_arguments on run_stage entry points
- Remove camdl-wasm crate + web-editor Makefile targets
- _(cli)_ Clean up stale doc-string references after RunStatus + run_meta
  migrations
- Remove dead camdl-analysis / VOI / sensitivity-experiment subgraph

### Other

- Initial import
- Normalize formatting across IR schema, spec, golden files, and Cargo configs
- Merge inference-v0: particle filter, IF2, profiles, DSL improvements
- Merge worktree-profile: 3-4x inference speedup via scratch buffers + rayon
  particles
- Remove EkRng dead code + ahash dependency
- Add CAMDL_TRACE_STEPS logging to event Add actions
- Revert "fix(cpm): track particle identity through resampling for z-value sync"
- _(pgas)_ Sanity check LL immediately after simulate_reference
- _(pgas)_ Enhanced spatial -inf diagnostics + targeted step_one test
- _(pgas)_ Definitive diagnostics for spatial -inf
- _(pgas)_ Add consistency assertions for counts_before/flows pairing
- _(pgas)_ Observation density is the -inf source, not transitions
- IF2Param → EstimatedParam throughout
- Remove ObsStreamSpec and joint_obs_weight
- _(pgas)_ Pre-allocate ancestor weights, swap gamma buffers
- Remove resolved issue file, gitignore parser artifacts
- Camdl experiment and camdl profile with migration notes
- Remove camdl experiment analyze, deprecation notes
- Remove deprecated CLI commands, tidy dispatch
- _(ir)_ Remove dead error variants WrongIndexCount and
  UnknownCompartmentInInitialConditions (review #5)
- _(prior)_ Self-review of prior-syntax PR with bugs + test gaps
- Spec wording + PIndexed catch-all is an internal invariant
- _(list)_ Switch to borderless layout for readability at scale
- _(browse,fit)_ Drop dead shim, mark incomplete stages explicitly
- Tick L5 (book fit paths migrated to stem-glob helpers)
- Three-stage review zip bundlers for external code-review agent
- Drop diff-scoped review zips in favor of canonical scripts/review-zip.sh
- Canonical review-zip.sh + scripts/README.md
- Review-request.md — paste-ready reviewer prompt + staging order
- Expose PF latent trajectories + the (1-vs-2) diagnostic
- _(pf)_ Reframe --save-filtering as PF-diagnostic tool, not 'less-useful
  alternative'
- _(pf-traj)_ Mark implemented + record shipping commits
- Output-tree hardening (addresses post-ship review findings)
- Default output root back to 'results/' (post-ship review)
- Proposal + incident: backend-provenance guardrail for simulate --params
- _(backend-provenance)_ Mark implemented, record shipping commit
- _(sim)_ Minor review cleanups (RM10, Rm4, Rm5, Rm8, Rn2)
- Permissive mode inside observation likelihoods (gh #4)
- Scrub remaining experiment / --batch references (gh #2)
- Scrub stale CLI refs for alpha (sweep)
- DSL features for first-class malaria modelling
- _(malaria)_ Add verified pre-proposal fixture + show inspect output
- _(demography)_ Split vital dynamics into separate proposal
- _(malaria)_ Document already-shipped features; add #5b state-read
- _(malaria)_ Waves + checkboxes; #3 stays in parameters{}
- _(wave1/#1)_ Design note + failing TDD tests for multi-source
- _(wave1)_ Check off #1 multi-source — landed d88eb7f
- _(wave1)_ Check off #4 diagnostic_test — landed 674c451
- Request Ross-Macdonald fit vignette (Wave 1 demo)
- _(wave2)_ Check off #2 branching — landed 9c6530a
- _(wave2/#3 gate 2)_ Hierarchical log-prior evaluation — risk catalog + test
  battery
- Check off Wave 2 #3 Gates 1+2+3a; notify book agent
- Obs sampler evaluated likelihood args against zero scratch (GH #5, #6)
- Update with meta-incident (first fix missed the actual path)
- Update with third strike + audit-technique lesson
- Verify perf intact after helper deletion
- _(note)_ Defer --no-dim-check hardening (require reason + loud warn)
- _(note)_ Defer unchecked_dim per-expression dimensional escape
- External validation harness (post-GH #11 lessons)
- Revise external-validation harness after design review
- Nightly external-validation regen CI (deferred)
- Evidence in decibans for model-comparison output
- Camdl profile CAS integration (supersedes GH #15 approach)
- IF2 scout findings + remediation (silent-wrong-answer class)
- Camdl fit summary — single-fit interpretation surface
- Clean_eval → loglik_eval (file, types, fields, CLI flags, TOML key)
- Typed CAS runs, replicate sets, profile-as-stage (2026-04-28)
- _(typed-cas)_ Scope to single push; drop migration tool; Phase 2 → future work
- _(typed-cas)_ Mark Implemented; check off implementation checklist
- Init_method = single | uniform | lhs for IF2 chain starts
- Extend init_method to PGAS and PMMH
- Per-start init draws in camdl profile
- Gh42 follow-up: honour fit.toml [estimate].bounds in IF2/LHS/transform
- Camdl survey — likelihood-landscape diagnostic (#44)
- Gh43 follow-up: --eval auto picks pfilter/simulate from model capabilities
- Gh43 follow-up: bound-clustering + start-rank silent-miss diagnostics
- Gh43 follow-up: auto-scale --n-points and bump --eval-replicates 3 → 5
- Gh43 fix: pairplot subplot axis assignment off-by-one
- Gh43 fix: pair-plot diagonal histograms — overlay subsets, not partitions
- Gh43 fix: pair-plot 1:1 aspect ratio
- Gh43 fix: color-coord normalisation uses displayed top-K, not all rows
- Merge Phase 1 ODE-inference into main
- Add InitMethod::SurveyTopK variant + proposal
- Stage config fields survey_path + survey_top_k_n
- SurveyTopK reader + IF2 dispatch wiring
- CLI overrides --survey-path and --survey-top-k
- Chain_init_source provenance + chain_starts.tsv sidecar
- Cross_check + end-to-end survey-top-k unit tests
- Richardson dt-convergence check at θ̂ + IF2 wiring
- CLI overrides --no-dt-check / --dt-check-strict / --dt-check-halvings
- Render dt-check verdict in `camdl fit summary`
- Proposal — record v1 ship status + deferred work
- Gh#53: dt-check verdict text — flag high-magnitude failures (≥100·τ) as
- Gh#53 fix: store dt-invariant fire_times on CompiledModel; resolve
- Gh#53 incident report — cohort fire-step dt misalignment
- Gh#53 audit: consolidate the 5 remaining inline time-to-step
- Gh#53 incident report — seed-resampling test results + audit findings
- Gh#53 audit: 2 new ladder-dimension regression tests
- Proposal for dt primitive + L401 lint + warning catalog
- OCaml side — Ir.Dt variant + reserved name + dim/expander wiring
- Rust side — Expr::Dt + EvalCtx threading
- L401 lint — Euler-correction with fixed time literal
- Round-trip + runtime tests for dt primitive
- Mark proposal v1 complete + cross-repo hand-off
- Proposal — trig primitives (sin/cos/tanh + pi/e)
- Add Sin / Cos / Tanh + pi / e (trig primitives)
- Tests + end-to-end smoke for trig primitives
- Proposal + forcing-kinds taxonomy doc
- Add Fourier + PeriodicSpline forcings
- Tests + DSL smoke for Fourier + PeriodicSpline forcings
- Gh#59 follow-up: proposal — proper periodic B-spline algorithm
- Gh#59 v2: proper periodic B-spline algorithm (de Boor)
- Gh#59 v2: cross-validate periodic B-spline + Fourier against external oracles
- Bump to 0.4 with envelope + version handshake (audit C8)

### Performance

- _(sim)_ Add sparse incremental propensity updates to Gillespie
- _(web)_ Fix Connect hang + Map tab crash for slug-based patch models
- Add criterion benchmark suite for simulation and inference
- Pre-allocate scratch buffers in step_one, eliminating 4.2M allocs/run
- Rayon parallel particle propagation in bootstrap_filter and IF2
- Cache check, double-buffer resampling, initial_loglik pfilter
- _(cpm)_ Parallelize correlated PF + seed RNG from gamma noise
- _(sim)_ Migrate eval_propensities to pre-resolved expressions
- _(sim)_ Migrate chain_binomial overdispersion to pre-resolved expressions
- _(sim)_ Migrate gillespie, tau-leap, ODE backends to pre-resolved expressions
- _(sim)_ Migrate all inference code to pre-resolved expressions
- _(expander)_ Fix O(n^2) list append in collect_declarations
- _(expander)_ Add Hashtbl lookups in resolve_expr for O(1) name resolution
- _(expander)_ Incremental scenario bindings fold, O(N) not O(N²) (m23)
- _(obs)_ Thread-local scratch IntState eliminates hot-loop alloc (IM2)

### Refactor

- Restructure defaults/ presets and update experiment spec
- _(web)_ Auto-discover golden examples via import.meta.glob
- _(cli)_ Extract resolve_ir_path; add enable/disable to experiments
- _(experiment)_ Hierarchical run dirs + correct cache invalidation
- _(sim)_ Introduce EvalCtx; replace 6-arg eval_expr signature
- _(dsl)_ Rename functions {} to forcing {}
- _(ir)_ Replace overdispersion field with DrawMethod enum; add deterministic()
  and mod()
- Unify threading — one rayon pool for all parallelism
- _(if2)_ Replace r_k with weighted-variance ratio + q_ratio diagnostics
- _(pfilter)_ Predictions are Option; state quantiles on obs scale
- ParamSpec + build_if2_params_from_specs (Phase 0-1)
- If2 + profile use compiled dmeasure from IR (Phase 5)
- Reuse compute_rhat (Phase 6); scout_best_params.toml (Phase 7)
- Unify model loading + flow resolution + error handling (Phase 3-4, 8)
- Remove MAD auto-calibration; loud auto rw_sd with source tracking
- Rename dmeasure → obs_loglik, rmeasure → obs_sample
- _(obs)_ ObsStreamSpec + joint_obs_weight — one function for all pipelines
- _(pgas)_ Centralize RATE_EPSILON, clean up debug diagnostics
- Shared mcmc_diagnostics + rename if2_params → estimated_params
- Run_chain_binomial calls step_one instead of inline copy
- _(pgas)_ Extract patch_population helper
- _(inference)_ Extract restore_z_values helper
- _(pgas)_ Extract sample_categorical_log helper
- _(inference)_ Consolidate transform_deriv into EstimatedParam
- _(pgas)_ Delegate prior density to Prior::log_density
- _(pgas)_ Precompute obs_at_substep mapping
- _(pgas)_ Extract RungState struct for parallel tempering
- _(inspect)_ Remove dead code — pp_one and unused neq binding
- _(expander)_ Deduplicate strides computation in load_table_data
- _(inspect)_ Extract read_file helper, eliminating duplicate file reads
- _(expander)_ Extract read_csv_rows helper for CSV/TSV file loading
- _(ir)_ Merge serialize.ml + deserialize.ml into serde.ml
- _(expander)_ Make expanded_comp_cache non-optional
- _(inference)_ Extract shared cholesky_lower to linalg.rs, add log::warn
- _(obs_model)_ Use binom_logpmf for Binomial observation likelihood
- _(runner)_ Extract median/MAD utility functions
- _(inference)_ Rewrite PF + IF2 to use trait-based API
- _(pgas)_ Replace ObsStreamSpec with MultiStreamObsModel
- _(cli)_ Build helpers, collector non-optional, auto_rw_sd dedup
- Trait-ify correlated PF, finish PMMH migration, delete compat fields
- _(sim)_ Extract Prior to shared inference/prior.rs
- _(list)_ Use comfy-table + strip model path to basename
- _(hashing)_ Consolidate hash helpers into crate::hashing
- _(cas)_ Simulate writes Run/RunKind::Simulate, drop cas::RunMeta
- _(fit)_ Stage writes Run::FitStage, drop StageProvenance
- _(cas)_ Wire run_paths helpers into production, drop duplicated path code
- _(run_meta,browse)_ Collapse duplicated loader + drop redundant stage_hash
- Delete dead data_contract field (m20)
- Delete dead simplex parameter_groups plumbing (M17/m24)
- Scrub stale EKRNG design references (RC2)
- _(inference)_ Propagate resolve_likelihood errors (IM3) + reject mismatched
  obs_times (Im3)
- _(cli)_ Delete dead legacy fit entry points
  (cmd_fit_scout/refine/validate/pmmh/pgas)
- _(ocaml)_ Design quality fixes from 2026-04-20 review
- _(cli)_ Migrate to clap 4 derive API and consolidate inference types
- Cargo clippy --fix sweep across sim + cli
- _(cli)_ Util helpers for chain-seed derive, dir-create, die
- _(obs)_ Revert prevalence(x,y) sugar; support DerivedExpr emission (GH #7)
- _(progress)_ Extract DEFAULT_THROTTLE constant + Throttle::default
- _(fit)_ Rename rhat → chain_agreement (Â) in MLE pipeline only
- _(cli)_ Collapse duplicate args::Cli/Command/FitCommand into main.rs's tree
- _(fit)_ Delete v1 stage entry points + helpers (~2,000 lines)
- _(fit)_ Delete fit/status.rs — dead v1 status printer (~360 lines)
- _(fit)_ Rename fit/summary.rs → fit/grid_summary.rs
- _(fit)_ Remove all #[allow(dead_code)] in fit/; delete fields and methods that
  aren't read
- Workspace-wide dead-code cleanup (~1,400 lines + 0 #[allow(dead_code)])
- _(fit)_ Strip clean-eval to FinalIter + clean re-evaluation
- _(fit)_ Typed-prior helpers; resolve_prior takes v2 estimate map
- _(fit)_ FitRunConfig::build + build_if2_params take v2 types
- _(fit)_ Pgas/pmmh as v2-native run_stage; drop to_legacy_toml +
  compute_config_hash
- _(run)_ Lift label from FitMeta to Run; add --label to simulate/profile
- _(cli)_ Rename `camdl fit label` → `camdl label`; add HASH column
- _(profile)_ Collapse single-seed Profile into ReplicateSet-of-1
- _(browse)_ Collapse Resolved enum; cover all kinds in show
- _(types)_ Swap stringly-typed backend / method for typed enums
- _(run)_ Replace wall_time_seconds==0.0 sentinel with RunStatus
- _(cli)_ Replace v2 PriorSpec enum with re-export of ir::PriorDist
- _(cli)_ Delete prior_spec_to_prior; resolve_prior calls Prior::from_ir
  directly
- _(cli)_ Replace sampling::PriorSpec with ir::PriorDist
- _(ir)_ Replace stringly-typed HierarchicalPrior.kind with enum (M1)
- _(fit)_ Rename internal format-dispatch helpers cmd_* → format_*
- _(run-meta)_ Drop legacy empty-string stage_hash deserialize shim

### Tests

- Add experiment pipeline integration tests + fixture TOMLs
- _(cli)_ Extract plan_runs ADT + cache invalidation tests
- _(sim)_ Add unit tests for all UnOp variants (neg, log, sqrt, abs, floor,
  ceil)
- _(chain-binomial)_ Add invariant tests (conservation, non-negativity, large-N
  regression)
- _(sim)_ Validate CubicSpline against scipy.interpolate.CubicSpline
- _(sim)_ Add external validation tests
- _(inference)_ Particle filter validation tests
- _(if2)_ Tighten convergence test with loglik stability check
- _(autodiff)_ Gradient check — analytical vs finite differences
- Resume hash + multi-stream observation tests
- Joint_obs_weight tests with actual ObsStreamSpec
- Spatial density reproduction tests — all pass
- Downstream SEIR spatial model round-trip — PASSES with realistic params
- Multi-seed spatial density — 0/100 seeds produce -inf
- Golden spatial SEIR model for inference density round-trip
- _(sim)_ Add resolved_expr unit tests — 13 tests covering all variants
- Diagnostic collector severity + JSON round-trip
- Update all sim tests for trait-based inference API
- Add obs-level parameter tests
- _(dimcheck)_ 56 tests + 6 negative golden files
- _(dimcheck)_ Add QCheck property-based tests
- Add 25 tests for run system (65 → 90 total)
- 14 parameter precedence tests (90 → 104 total)
- _(compiler)_ 7 prior-syntax tests + sir_priors golden fixture
- _(cli)_ Prior-draws integration + resolve_prior precedence chain
- _(compiler)_ E230–E235 prior validation error codes
- _(compiler)_ Uniform/normal/exponential parse + const arithmetic in prior args
- _(cli)_ Prior draws bounds/scenarios/seeds + parse_prior coverage
- _(cli)_ Moment-matching sanity check for sample_from_prior_raw
- _(cli)_ End-to-end prior round-trip through golden IR
- _(inference)_ Regression tests for state-snapshot projections
- Close gaps around prevalence-on-stratified-compartment fix
- Regression guards for unified output tree + show-for-fits
- _(pfilter)_ Integration tests for --save-paths and --save-filtering
- _(backend_provenance)_ Behavior tests that read run.json, not just stderr
- _(compiler)_ Register 12 unlisted golden fixtures (C8)
- Assert W310 actually fires in extends-dedup test (T4)
- _(golden)_ Regenerate IR golden files after OcM3 zero-grad filter
- _(compiler)_ P1.5 + P3.1 / P3.2 / P3.5 spec-claim regression tests
- _(compiler)_ P3.4 consecutive(k) → k-1 adjacent pairs
- _(sim)_ Numpy/scipy-reference tests for linear + constant interp
- _(sim)_ P1.3 Erlang-k statistical test + runtime-test design doc
- _(wave1/#1)_ Close multi-source coverage gaps
- _(fit)_ Spec sweep + Deliverables A & B for the v2 layout bug
- _(fit)_ Empirical anchor for clean-eval's bias-reduction claim
- Add 11 missing tests + fix 3 bugs surfaced by them
- _(fit)_ Unit tests for nlopt_stage convergence gate + config extraction
- Fix make test post-audit (envelope + degenerate-rates fallout)
