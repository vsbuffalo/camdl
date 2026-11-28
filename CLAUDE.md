@AGENTS.md

# CLAUDE.md

`AGENTS.md`, imported above, routes each kind of agent to its guidance and holds
no rules. This file holds what applies to every change inside the repository:
the stakes, the prohibitions, the approvals that belong to the maintainer, and
where the more specific guidance lives. Subsystem rules load by path and
procedures are skills; see [Rules and skills](#rules-and-skills).

## Stakes

This software informs major public health decisions. **A plausible-looking wrong
answer is the worst outcome available; a red test is cheap by comparison.**

- **Correct before clean.** Verify logic against the derivation or spec before
  refactoring for style. Don't batch multiple semantic changes into one commit
  without an intermediate green run.
- When implementing from a `docs/dev/proposals/` document, follow the accepted
  design. Document and justify necessary deviations in the proposal or
  accompanying development record. Seek maintainer review for substantive design
  deviations. Do not improvise architecture mid-implementation.
- **Surface uncertainty.** If a change touches inference math or numerics and
  you are not certain it is correct, say so explicitly and propose the test that
  would settle it. "Plausible" is not "verified."
- The maintainer welcomes scrutiny over speed: a found bug or a flagged dubious
  design is more valuable than a fast green diff.
- **Distinguish specification, implementation, and evidence.** Mathematical
  derivations and specifications establish intended semantics; the compiler
  establishes implemented language behavior; tests provide evidence of
  correctness. When these disagree, investigate rather than assuming any one is
  correct. Prefer executable invariants and regression tests over assumptions
  about behavior.
- **High-risk surfaces.** In `rust/crates/sim/src/`: `inference/pgas.rs`,
  `inference/pgas_grad.rs`, `inference/obs_loglik.rs`, `inference/obs_model.rs`,
  `inference/if2.rs`, `inference/particle_filter.rs` and `chain_binomial.rs`. A
  change to any of them is high-risk **regardless of how mechanical it looks**.
  Read the full function before editing any part of it. This is the only copy of
  the list; `scripts/hooks/high-risk-edit-guard.sh` enforces it for batch work.

## Architectural discipline

Code quality is a correctness property. The system must remain understandable
and maintainable as it grows, particularly under concurrent agentic development.

- **Make illegal states unrepresentable.** Prefer algebraic data types, opaque
  types, validated constructors, and exhaustive pattern matching over
  combinations of flags, optional fields, and documented invariants.
- **Types should pay for themselves.** Introduce a type or abstraction when it
  eliminates a meaningful class of errors, simplifies an interface, or reduces
  reasoning burden. Prefer straightforward algebraic data types and concrete
  implementations over elaborate generic machinery. Stronger typing should
  simplify the system, not merely relocate its complexity.
- **One fact, one authoritative representation.** Derive secondary views rather
  than maintaining synchronized representations. Do not duplicate domain logic,
  defaults, validation, or classification.
- **Validate at boundaries.** Distinguish unvalidated external inputs from
  validated internal values. Downstream code should consume established
  guarantees rather than repeatedly check them.
- **Understand before extending.** Before introducing a new abstraction, trace
  the existing implementation and its consumers. Identify whether the
  responsibility already belongs to an existing type or module. Prefer
  strengthening the existing abstraction over introducing a parallel one. Do not
  confuse adding a capability with adding a new architectural concept.
- **Prefer simplicity and deletion.** Do not introduce abstractions for
  hypothetical future requirements. Remove superseded implementations rather
  than wrapping them in compatibility layers.
- **Respect abstraction boundaries.** Expose the smallest necessary interface.
  Callers should not need to understand or maintain another module's internal
  invariants.
- **Reduce non-local reasoning.** A correct local change should require
  understanding as little unrelated code as possible.
- **Comments describe the present system.** Explain contracts, mathematical
  reasoning, invariants, and non-obvious design choices. Do not narrate
  implementation history, migration phases, PR chronology, or previous
  architectures. That history belongs in Git and development documents.
- **Do not perpetuate a poor design for the sake of a small diff.** When a task
  exposes a structural problem, identify it and propose the appropriate fix
  rather than adding another workaround. Do not silently expand the scope of the
  task.
- **Optimize for lifetime complexity, not immediate diff size.** Migration cost
  is a legitimate engineering consideration, but it does not make an inferior
  architecture preferable by itself. Evaluate recurring maintenance costs
  against one-time implementation costs. Where approval is required, seek it
  rather than engineering around it.

For substantial changes, explain what complexity is introduced, what complexity
is removed, and which invariants are enforced by construction. A passing test
suite is necessary but not sufficient evidence of a good design.

The same properties hold for documentation and for these instructions. Their
Rust form (the existing seam, a primitive wired to a consumer, parsing at the
boundary, named tolerances) is `.claude/rules/rust-conventions.md`; the comment
guide is `docs/_code-comments.md`; the questions a review asks of a change's
structure are in the `review-report` skill, "Architectural review".

## The gate

`make build` builds both toolchains. The fast tier is for iterating; the full
`make test` (or CI, which mirrors every phase) is the authoritative gate before
a change lands.

```bash
make test-fast        # inner loop: whole Rust workspace — NOT authoritative
make test             # authoritative, slow: every phase; mirrors CI
```

The per-language tiers, single-test commands, the test layers and the
machine-wide queue ("waiting for a test slot" is that queue, not a hang) are in
`docs/engineering/testing.md`. `cargo-nextest` is not used; do not introduce it.

**Never lower the bar to make something pass.** No `--no-verify`, no weakening
an assertion, no skipping a check, no widening a tolerance to get green. If
something fails, find the cause.

## "camdlc version mismatch" is environmental, not your diff

`camdl` refuses a `camdlc` built from a different commit, and in a test run that
is almost always the shared `~/.local/bin/camdlc` left at another commit by a
parallel checkout. Run tests through `make`, which uses the freshly built
compiler; for a run by hand set `CAMDL_SKIP_VERSION_CHECK=1`. Never run
`make install` / `make install-camdlc` to clear it: that replaces the compiler
other worktrees rely on. Runbook: `docs/engineering/testing.md`, "Layer 5: the
command-line program".

## Goldens and `ir/VERSION` are a human-loop change, never collateral

- **Stage goldens explicitly.** Never `git add -A` / `git commit -a` when golden
  or doc files are dirty — a formatter that reformats `*.ir.json` or reflows
  markdown must not ride along. Review `git status` / `git diff --stat` first.
- **A golden diff is reviewed by a human.** If a golden changed, that is the
  commit's subject, not a footnote
  (`docs/dev/incidents/2026-06-09-golden-format-reverted-by-autoformat.md`).
- `ir/golden/` is a **separate frozen set**, not regenerated by
  `make update-golden`.
- **An `ir/VERSION` bump, or an edit to `ocaml/lib/ir/` or
  `rust/crates/ir/src/`**, breaks every golden and requires the atomic
  OCaml+Rust+golden update — flag it and confirm before proceeding. Procedure:
  `.claude/rules/ir-schema.md`; mechanics: the `golden-update` skill.
- **That confirmation is care, not avoidance.** A bump costs a confirmation and
  a sequencing decision; it is never a reason to prefer a worse design. Do not
  contort a schema to stay hash-neutral or defer a structural fix because it
  re-keys. State what the bump invalidates, confirm, and do the better thing;
  when several re-keying changes are pending, propose landing them in one bump.
  (`VERSIONING.md`.)

## Alpha posture

Breaking changes are expected pre-1.0. Do not add backwards-compatibility shims,
`alias` attributes, fallback deserialization paths, or deprecated field names.
Rename atomically and update all goldens. Policy: `VERSIONING.md`.

A multi-word option value (`chain-binomial`, `free-forward`) is spelled with a
dash on the command line and an underscore in files, and each place accepts
both. That is two spellings of one value, not a deprecated name; keep both.

**Publishing is maintainer-gated.** An agent may run `make release-suggest` /
`make release-prep` and draft notes; tagging and publishing are never an agent's
call. Runbook: the `releasing` skill.

## Commits and tracking

**No AI/Claude trailers in commit messages or squash-merge bodies — ever**: no
`Co-Authored-By: Claude…`, `Claude-Session:`, `Generated with…`, `🤖` line or
session URL. Rewrite a PR's message that carries one before merging. The
`commit-msg` hook rejects these; do not `--no-verify` past it.

**One commit is one thing.** Dead code found while doing other work gets deleted
in its own commit first. Message conventions: `docs/dev/commit-style.md`.

**Respect concurrent work.** Before undertaking a cross-cutting change, inspect
active proposals, branches, and PRs for overlapping responsibilities. Establish
ownership of shared interfaces before modifying them. Keep opportunistic cleanup
separate from feature work. Do not treat another agent's unfinished migration as
established architecture or accidental dead code.

Small, well-scoped work → a GitHub issue, referenced `gh#NN` in the commit
subject. Bigger lifts (schema/IR changes, new inference methods, anything
cross-cutting) → a `docs/dev/proposals/` doc first. The `docs/dev/` layout is in
`CONTRIBUTING.md`.

**A new inference feature lands with its measurement.** A new algorithm, sampler
option, tempering or variance-reduction scheme arrives on a branch, never
directly on main, and merges only with a `docs/dev/notes/` note that measures
the claimed improvement against the existing method on a committed fixture,
cited from the merge commit (`docs/dev/agent-verification-conventions.md`).

## Rules and skills

Path-scoped rules in `.claude/rules/` load when you open a matching file, and
each carries that area's required reading. If you are about to work in an area
without having opened a file in it, read its rule first.

| Rule                   | Loads for                                                                                  |
| ---------------------- | ------------------------------------------------------------------------------------------ |
| `rust-conventions.md`  | all Rust: crate layout, seams, dead code, tolerances                                       |
| `sim-and-inference.md` | `sim`, `cli/src/fit`: backend × method matrix, capabilities, RNG, the existing diagnostics |
| `ir-schema.md`         | `ir/`, both IR libraries: the atomic schema change                                         |
| `run-identity.md`      | the run store and model hash: what re-keys a run                                           |
| `dsl-surface.md`       | the compiler and language docs: no loose semantics, error quality, migrations              |
| `calendar-time.md`     | calendar and date code                                                                     |
| `proposals.md`         | `docs/dev/proposals/`: no open questions in a shipped proposal                             |
| `code-comments.md`     | Rust and OCaml source: doc and implementation comments                                     |
| `spec-style.md`        | `docs/*-spec.md`                                                                           |
| `markdown.md`          | any `.md`: formatting with `dprint`, and the one file never formatted                      |
| `prose-style.md`       | always loaded: explaining technical problems; prose in docs, comments, commits and replies |

Skills: `review-report` (the numbered issue list and design calls),
`incident-report` (the reproduction bar), `burn-down` (fixing issues: sibling
sweep, design radar), `triage`, `golden-update`, `releasing`, `release-notes`.
Agent issue fixing (`camdl-fixer` → `camdl-reviewer` → maintainer):
`docs/dev/agentic-burn-down.md`.

How an agent establishes and reports what is true (paste-the-command
verification, inference vs verified, red→green TDD, the "gate" vocabulary rule):
`docs/dev/agent-verification-conventions.md`.
