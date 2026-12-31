SHELL := bash
.SHELLFLAGS := -euo pipefail -c
.DEFAULT_GOAL := build

# ── Paths ─────────────────────────────────────────────────────────────────────

CAMDLC  := ocaml/_build/default/bin/camdlc.exe
CAMDL   := rust/target/release/camdl
INSTALL_DIR ?= $(HOME)/.local/bin

OCAML_GOLDENS := $(wildcard ocaml/golden/*.camdl)

# ── Build ─────────────────────────────────────────────────────────────────────

.PHONY: build build-ocaml build-rust build-benches

build: build-ocaml build-rust

# gh#audit-C8 follow-up. ir/VERSION is the canonical IR schema version
# (Rust reads it via include_str! at compile time). OCaml's dune project
# root is `ocaml/`, which puts ir/VERSION outside dune's source tree —
# so we generate a tiny .ml constant module from the file *before* dune
# runs, guaranteeing both languages bake the same value at build time.
# The generated file is .gitignore'd; bumping ir/VERSION + `make build`
# re-emits it.
OCAML_IR_VERSION_GEN := ocaml/lib/ir/ir_version_generated.ml

$(OCAML_IR_VERSION_GEN): ir/VERSION
	@printf '(* GENERATED from ir/VERSION by Makefile — do not edit. *)\nlet value = "%s"\n' \
	    "$$(tr -d '[:space:]' < ir/VERSION)" > $@

build-ocaml: $(OCAML_IR_VERSION_GEN)
	cd ocaml && dune build

build-rust:
	cd rust && cargo build --release --workspace --bins

# Compile-only build of every bench target so bench bit-rot fails fast (gh#222).
# Benches are NOT built by `cargo test` or `cargo build --bins`, and — verified
# empirically — `cargo clippy --all-targets` does NOT catch a bench that fails to
# type-check (a criterion bench supplies its own `main`, which clippy's check
# pass leaves unlinted). So a bench that has rotted against a signature change is
# dead code that still reads as live until someone runs this. No run needed; the
# benchmark fixtures and timings are irrelevant — we only need the compiler to
# prove the bench still matches the API it benchmarks.
build-benches:
	cd rust && cargo build --workspace --benches

# ── Install ───────────────────────────────────────────────────────────────────

.PHONY: install uninstall

# Git hash embedded in both binaries for version-skew detection.
GIT_HASH := $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)

install: build
	@mkdir -p $(INSTALL_DIR)
	@# camdlc: dune uses .exe on all platforms; install without the suffix.
	@# Also install as camdlc-<hash> so camdl can confirm an exact version
	@# match via a filesystem stat (no subprocess needed).
	install -m 755 $(CAMDLC) $(INSTALL_DIR)/camdlc
	install -m 755 $(CAMDLC) $(INSTALL_DIR)/camdlc-$(GIT_HASH)
	install -m 755 $(CAMDL)  $(INSTALL_DIR)/camdl
	@echo "Installed to $(INSTALL_DIR)  [camdlc-$(GIT_HASH)]"
	@# Prune stale hash-named camdlc copies (keeps the just-installed live hash
	@# + a recent buffer); without this they accumulate one-per-commit forever.
	@INSTALL_DIR=$(INSTALL_DIR) scripts/gc_camdlc.sh
	@echo "Make sure $(INSTALL_DIR) is on your PATH."
	@# Postflight: detect when another `camdl` (typically a leftover
	@# `cargo install --path crates/cli` in ~/.cargo/bin/) wins on PATH
	@# ahead of the binary we just wrote. Without this check the user
	@# only finds out at first invocation, and the runtime error tells
	@# them to "run make install" — which they just did. Catch it now.
	@expected=$(INSTALL_DIR)/camdl; \
	first=$$(command -v camdl 2>/dev/null || true); \
	if [ -n "$$first" ] && [ "$$first" != "$$expected" ]; then \
	  echo ""; \
	  echo "warning: another \`camdl\` is shadowing this install on your PATH."; \
	  echo "  Resolves first on PATH: $$first"; \
	  echo "  Just installed:         $$expected"; \
	  echo "  Fix: \`rm $$first\`, or put $(INSTALL_DIR) ahead of $${first%/*} on your PATH."; \
	fi

uninstall:
	rm -f $(INSTALL_DIR)/camdlc $(INSTALL_DIR)/camdl
	rm -f $(INSTALL_DIR)/camdlc-$(GIT_HASH)
	@echo "Removed from $(INSTALL_DIR)"

.PHONY: install-camdlc dev-camdlc clean-camdlc

# Manually prune stale hash-named camdlc copies from the install dir (the same
# GC that `install` runs automatically). `make clean-camdlc DRY=1` previews.
clean-camdlc:
	@INSTALL_DIR=$(INSTALL_DIR) scripts/gc_camdlc.sh $(if $(DRY),--dry-run,)

# Sync ONLY camdlc to the current HEAD (rebuilds OCaml, not Rust; does not
# install camdl). Use when the installed/`cargo run` camdl reports a camdlc
# version mismatch after a commit — realigns the installed camdlc with HEAD.
install-camdlc: build-ocaml
	@mkdir -p $(INSTALL_DIR)
	install -m 755 $(CAMDLC) $(INSTALL_DIR)/camdlc
	install -m 755 $(CAMDLC) $(INSTALL_DIR)/camdlc-$(GIT_HASH)
	@echo "Installed camdlc to $(INSTALL_DIR)  [camdlc-$(GIT_HASH)]"
	@INSTALL_DIR=$(INSTALL_DIR) scripts/gc_camdlc.sh

# Branch dev loop: drop a hash-matched camdlc beside the cargo-built camdl so
# `cargo run -p cli -- ...` resolves it via the exact-match path (find_camdlc
# rule 1a in util.rs: a `camdlc-<hash>` in the running binary's directory IS the
# version check — no subprocess, no global install, no ~/.local/bin clobber).
# Re-run after each commit (HEAD's hash changes, so camdl looks for a new name).
dev-camdlc: build-ocaml
	@mkdir -p rust/target/debug rust/target/release
	install -m 755 $(CAMDLC) rust/target/debug/camdlc-$(GIT_HASH)
	install -m 755 $(CAMDLC) rust/target/release/camdlc-$(GIT_HASH)
	@echo "camdlc-$(GIT_HASH) placed beside the cargo binaries — \`cargo run -p cli\` exact-matches it (no install needed)."

# ── Test ──────────────────────────────────────────────────────────────────────

# Machine-wide queue for the heavy targets (docs/engineering/testing.md, "Sharing a machine").
# When several checkouts share one machine, unqueued `make test` runs
# overload it (seven at once drove a 16-core machine to a load of ~145).
# `test`, `test-rust`, `test-inference` and `test-integration` therefore each
# run inside one of CAMDL_TEST_SLOTS slots held by scripts/test-slot.sh,
# waiting while all are taken; test-fast and targeted cargo runs are not
# queued. The default, one slot, gives each gate the whole machine; a machine
# where several gates should run at once sets CAMDL_TEST_SLOTS in its
# environment.
#
# Nesting takes one slot, not one per sub-target: the queued form of a target
# re-runs `make <target>` inside the slot, and test-slot.sh exports
# CAMDL_TEST_SLOT_HELD=1 to it, under which the real rules (each guarded by
# `ifeq ($(TEST_SLOT_QUEUED),)` below) apply and run straight through, so
# `test`'s own test-rust, test-inference and test-integration share its slot.
# The prerequisites (builds included) run inside the slot too.
#
# CAMDL_TEST_SLOTS=0 disables the queue; CI sets it, one job per machine.
#
# Each gate uses its share of the machine, the cores divided by the slots
# (all of them with the queue off), at least one:
#   - cargo builds with that many jobs (CARGO_BUILD_JOBS). Not `build.jobs` in
#     rust/.cargo/config.toml, which would fix one number for every machine.
#   - the test recipes (test-fast, test-rust, test-inference, test-integration)
#     run each test binary on that many test threads (RUST_TEST_THREADS,
#     overriding the 4 in rust/.cargo/config.toml, which caps plain
#     `cargo test` runs), and with RAYON_NUM_THREADS at half of it, so each
#     test binary and each `camdl` it spawns uses that many Rayon threads.
#     Half, because a binary running several tests at once starts a Rayon
#     pool per test. Tests that compare thread counts build their own pools of
#     an explicit size. Not in rust/.cargo/config.toml's [env]: cargo applies
#     that to `cargo run` and `cargo bench` too, which would silently time
#     parallel code on fewer threads.
# An explicit value in the environment wins for all three.
CAMDL_TEST_SLOTS ?= 1
TEST_SLOT_QUEUED := $(if $(CAMDL_TEST_SLOT_HELD),,$(filter-out 0,$(CAMDL_TEST_SLOTS)))
QUEUED_TESTS := test test-rust test-inference test-integration
ifneq ($(TEST_SLOT_QUEUED),)
$(QUEUED_TESTS):
	@bash scripts/test-slot.sh $(CAMDL_TEST_SLOTS) $(MAKE) $@
endif
NPROC := $(shell getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
GATE_SHARE := $(shell s=$(or $(filter-out 0,$(CAMDL_TEST_SLOTS)),1); n=$$(( $(NPROC) / s )); [ $$n -lt 1 ] && n=1; echo $$n)
ifeq ($(origin CARGO_BUILD_JOBS),undefined)
CARGO_BUILD_JOBS := $(GATE_SHARE)
endif
export CARGO_BUILD_JOBS
GATE_RAYON := $(shell n=$$(( $(GATE_SHARE) / 2 )); [ $$n -lt 1 ] && n=1; echo $$n)
TEST_ENV := RAYON_NUM_THREADS=$(or $(RAYON_NUM_THREADS),$(GATE_RAYON)) RUST_TEST_THREADS=$(or $(RUST_TEST_THREADS),$(GATE_SHARE))

.PHONY: test lint test-ocaml test-rust test-inference test-integration test-docs test-cli-docs test-data-spec test-dates-doc test-install test-slot-queue test-gate-stamp

# `make test` runs the full surface. The Rust suite is split into two groups so
# CI can run and badge them independently (see .github/workflows/): test-rust =
# everything except the sim crate; test-inference = the sim crate (simulation
# engine + the inference stack). Their union is the whole workspace.
#
# A passing run records the source tree it tested (scripts/gate-stamp.sh), and
# the pre-push hook skips its own run for a commit whose tree is recorded.
# GATE_TREE is read when this make starts, before any prerequisite runs, and
# is empty if the checkout has uncommitted changes, in which case no stamp is
# written.
ifeq ($(TEST_SLOT_QUEUED),)
GATE_TREE := $(if $(filter test,$(MAKECMDGOALS)),$(shell bash scripts/gate-stamp.sh tree))
test: lint test-ocaml check-reactive-golden check-quantities-golden check-contrasts-golden check-declared-names-golden check-hoisted-identity-golden check-diff-pairs-golden test-rust test-inference test-integration test-docs test-cli-docs test-install test-slot-queue test-gate-stamp
	@bash scripts/gate-stamp.sh write "$(GATE_TREE)"
endif

# Clippy, the same invocation CI's `test` job runs as its second step. Kept in
# `make test` because CI aborts that job on a lint error before a single test
# runs: a red clippy there hides the Rust suite, the golden determinism check
# and the integration suite, so a lint we cannot reproduce locally costs the
# whole downstream gate.
#
# `--workspace` is required, not decoration. `rust/Cargo.toml` declares the
# workspace root as a package of its own (`camdl-tests`), so a bare
# `cargo clippy` lints only that package and compiles `sim`, `cli` and `io` as
# dependencies, which clippy-driver never inspects (gh#743).
#
# Two passes, because `rust/clippy.toml`'s `disallowed-methods` (the guard
# against reads of a run's inputs behind the store's back) applies to the code
# that computes results and not to tests, which read output files to check
# them, and clippy has no per-target setting. The first pass lints libraries,
# binaries and build scripts with the guard on; the second lints every target,
# tests and benches included, with the guard allowed.
lint:
	cd rust && $(CARGO_WRAP) cargo clippy --workspace --lib --bins -- -D warnings
	cd rust && $(CARGO_WRAP) cargo clippy --workspace --all-targets -- -D warnings -A clippy::disallowed_methods

# The `score` crate builds for a browser target (scoring-report proposal, test
# 16): it shows the crate and its dependencies compile for
# wasm32-unknown-unknown. It is not a check on file or thread access — std
# compiles those calls for that target and fails them at run time; the crate's
# own tests/source.rs is that check. Needs the target installed for the
# toolchain pinned in rust/rust-toolchain.toml
# (`cd rust && rustup target add wasm32-unknown-unknown`), so it is run by CI's
# `test` job and not by `make test`.
.PHONY: check-score-wasm
check-score-wasm:
	cd rust && $(CARGO_WRAP) cargo check -p score --target wasm32-unknown-unknown

# Inner-loop gate: the whole Rust workspace (unit + integration + doctests) via
# `cargo test`. Deliberately SKIPS the slow cross-language / doc phases
# (test-ocaml's dune runtest, check-reactive-golden, test-integration's OCaml→Rust
# shell suite, test-docs, test-cli-docs). Use it while iterating; it is NOT the
# authoritative gate. The full `make test` — and CI, which mirrors every phase
# (see .github/workflows/ + docs/engineering/testing.md, "How `make test` runs") — must pass before
# a change lands. Anything test-fast skips is therefore still caught by CI.
# (cargo-nextest was tried as the runner but its parallel test-list enumeration
# spawns a burst of process launches that wedges macOS syspolicyd / code-signing,
# hanging every launch in dyld; `cargo test` runs binaries sequentially and is
# unaffected. sccache stays — it wraps rustc, no process burst.)
.PHONY: test-fast
test-fast: build-ocaml build-rust
	@mkdir -p $(CAMDLC_BIN)
	@ln -sf $(CAMDLC_ABS) $(CAMDLC_BIN)/camdlc
	cd rust && PATH="$(CAMDLC_BIN):$$PATH" CAMDL_SKIP_VERSION_CHECK=1 \
	  CAMDL="$(abspath $(CAMDL))" $(CARGO_WRAP) $(TEST_ENV) \
	  cargo test --no-fail-fast --workspace

# build-ocaml regenerates the gitignored ir_version_generated.ml from
# ir/VERSION; without this dep, `dune runtest` runs against a stale version
# constant after an ir/VERSION bump (emits the old version, mismatches the
# regenerated goldens) — the OCaml-side instance of the gh#178 staleness.
test-ocaml: build-ocaml
	cd ocaml && dune runtest

# List the invariant each diagnostic model tests, grouped by area
# (ocaml/golden/README.md). Read-only.
.PHONY: diagnostics-invariants
diagnostics-invariants:
	@cd ocaml/golden/diagnostics && find . -name '*.camdl' | sort | while read -r f; do \
	  printf '%-62s %s\n' "$${f#./}" "$$(sed -n 's/^# invariant: //p' "$$f" | head -1)"; done

# Resolve the freshly-built camdlc by putting it FIRST on PATH (not via the
# CAMDLC env var): several tests (compile_once, ir_cache) inject their own
# camdlc shim through PATH, and a CAMDLC env (find_camdlc priority 2) would
# override them. PATH-prepend works WITH that design — a test that prepends
# its own shim still wins. This shadows any stale shared ~/.local/bin/camdlc,
# so camdl uses the compiler under test, never a stale PATH fallback (no
# divergence). Skip the version handshake too: it is an end-user safeguard
# against drifted *installed* binaries; with the fresh camdlc pinned on PATH
# it would only false-red on a cargo-cached stale camdl binary — which, having
# unchanged Rust, is schema-compatible by construction. See docs/engineering/testing.md, layer 5.
CAMDLC_BIN := $(abspath rust/target/_camdlc_bin)
# Optional compile cache (sccache): used only when it's on PATH; empty otherwise,
# which cargo treats as unset — so CI and contributors without it are unaffected.
# Shares artifacts across reruns AND across git worktrees (each has its own
# target/), which directly speeds the worktree-parallel workflow. `brew install
# sccache` to enable. (sccache wraps rustc only — no process-spawn burst, so it
# is safe on macOS, unlike cargo-nextest; see test-fast's note.)
SCCACHE := $(shell command -v sccache 2>/dev/null)
CARGO_WRAP := $(if $(SCCACHE),RUSTC_WRAPPER=$(SCCACHE),)
# build-rust is required: `cargo test` builds debug artifacts, but tests that
# spawn the binary (e.g. cli/tests/simulate_dt_knob.rs) use the *release*
# rust/target/release/camdl. Without this dep `make test` runs them against a
# stale release binary (false red/green — gh#178). build-rust is shared with
# test-integration's `build`, so make runs it once.
ifeq ($(TEST_SLOT_QUEUED),)
test-rust: build-ocaml build-rust
	@mkdir -p $(CAMDLC_BIN)
	@ln -sf $(CAMDLC_ABS) $(CAMDLC_BIN)/camdlc
	cd rust && PATH="$(CAMDLC_BIN):$$PATH" CAMDL_SKIP_VERSION_CHECK=1 \
	  CAMDL="$(abspath $(CAMDL))" $(CARGO_WRAP) $(TEST_ENV) \
	  bash ../scripts/no_stray_stores.sh -- cargo test --no-fail-fast --workspace --exclude sim
endif

# The sim crate — simulation engine (Gillespie/tau-leap/ODE/chain-binomial) plus
# the inference stack (particle filter, IF2, PGAS, PMMH, NUTS, gradient checks)
# — is the heaviest, highest-stakes test group, so CI gives it its own workflow
# and badge. Same camdlc-on-PATH shim as test-rust (some sim tests compile .camdl
# fixtures via camdlc). `make test` runs this alongside test-rust.
ifeq ($(TEST_SLOT_QUEUED),)
test-inference: build-ocaml build-rust
	@mkdir -p $(CAMDLC_BIN)
	@ln -sf $(CAMDLC_ABS) $(CAMDLC_BIN)/camdlc
	cd rust && PATH="$(CAMDLC_BIN):$$PATH" CAMDL_SKIP_VERSION_CHECK=1 $(CARGO_WRAP) $(TEST_ENV) \
	  cargo test --no-fail-fast -p sim
endif

ifeq ($(TEST_SLOT_QUEUED),)
test-integration: build
	$(TEST_ENV) CAMDLC="$(CAMDLC)" CAMDL="$(CAMDL)" bash tests/test_ocaml_to_rust.sh
endif

# Compile every ```camdl block in the specs against the real compiler and gate
# on any complete-model block that fails (drift detector for documented
# examples). Fragments / legends / data-dependent blocks are auto-skipped by
# the compiler's verdict; see `camdlc doctest --help`. Catches code changes
# (grammar churn) that break documented models; a doc-only-PR gate needs a
# separate doc-triggered CI job since ci.yml ignores docs/** paths.
DOCTEST_DOCS := docs/camdl-language-spec.md docs/intro.md docs/user-features.md \
                docs/dsl-cheatsheet.md docs/dates.md docs/camdl-run-spec.md \
                docs/agents.md docs/inference.md
test-docs: build-ocaml
	$(CAMDLC) doctest --gate $(DOCTEST_DOCS)

# Gate every documented `camdl …` invocation in CLI_DOCS against the real CLI
# parser (the binary's hidden `camdl __check-args` parse-only mode). Fails on
# DRIFT — a documented subcommand/flag/arg shape the binary does not expose —
# while tolerating EXPECTED input-layer failures (missing file, placeholder
# path), which the parse-only check never even reaches. The script's
# `--selftest` is the NON-VACUOUS guard: it asserts the gate catches synthetic
# drift AND does not over-flag valid-but-input-missing commands, so this target
# can never silently degrade into a no-op.
#
# CLI_DOCS is every markdown page the website publishes (`project.render` in
# docs/_quarto.yml); the .qmd tutorials run their commands on every site build.
# A block showing a command camdl refuses is fenced ```bash cli-check=refused.
CLI_DOCS := docs/install.md docs/intro.md docs/workflow.md docs/dates.md \
            docs/camdl-data-spec.md docs/diagnosing-fits.md docs/debugging.md \
            docs/methods/model-comparison.md docs/mre.md docs/concepts.md \
            docs/inference.md docs/runtimes.md docs/camdl-language-spec.md \
            docs/dsl-cheatsheet.md docs/user-features.md docs/fit-toml.md \
            docs/camdl-run-spec.md docs/language-changes.md docs/agents.md \
            docs/documentation-style.md
test-cli-docs: build-rust
	bash scripts/check_cli_docs.sh --selftest
	bash scripts/check_cli_docs.sh $(CLI_DOCS)

# Bind every observation-file example in docs/camdl-data-spec.md through the
# loader `fit run` uses, and check it covers the periods the document says it
# does (gh#879). The data spec cannot join DOCTEST_DOCS: its examples are TSV
# files that only mean something under the stream declaration printed beside
# them, so proving one loads is a run through the real reader, not a compile.
#
# The harness is a cargo test, so `make test-rust` (and ci.yml) already run it.
# This target exists so a DOC-ONLY change can be gated too — ci.yml ignores
# docs/**, which is how a documented format shipped unloadable in the first
# place. Mirrored by .github/workflows/data-spec.yml; needs both toolchains
# (camdlc compiles the document's stream, camdl binds its file).
test-data-spec: build
	cd rust && CAMDL_SKIP_VERSION_CHECK=1 $(CARGO_WRAP) \
	  cargo test --release -p cli --test data_spec_examples

# Run every `simulate` output table printed in docs/dates.md and compare its
# time and date columns with what the command prints (gh#1089). Each table's
# fence names its fixture model and command; count columns are seed-dependent
# and not compared. A Rust harness rather than `camdlc doctest`: the check runs
# the Rust runtime, and the OCaml doctest builds without it.
#
# Like test-data-spec, the harness is a cargo test, so `make test-rust` (and
# so `make test` and ci.yml) already run it. This target exists so a DOC-ONLY
# change is gated too: ci.yml ignores docs/**. Mirrored by
# .github/workflows/dates-doc.yml.
test-dates-doc: build
	cd rust && CAMDL_SKIP_VERSION_CHECK=1 $(CARGO_WRAP) \
	  cargo test --release -p cli --test dates_doc_examples

# install.sh fast tier: shellcheck (if present) + offline unit tests
# (version_ge, the cmake>=3.13 gate, cmake_plat, and the no-sudo contract — a
# sudo shim aborts if any ensure_* reaches for root). Fast and offline, so it
# rides in the authoritative `make test`. The full end-to-end build is the
# container test, tests/install/Dockerfile.ubuntu1804 (amd64, run in CI/nightly).
test-install:
	@if command -v shellcheck >/dev/null 2>&1; then \
	  shellcheck install.sh tests/install_sh_test.sh tests/install/run-install-test.sh; \
	else \
	  echo "shellcheck not found — skipping lint (CI installs it)"; \
	fi
	bash tests/install_sh_test.sh

# The machine-wide test queue (scripts/test-slot.sh, see the top of this
# section): concurrency, release on SIGKILL, exit status, bypass. Offline,
# about six seconds, private slot directories only. CI's `test` job runs it
# on Linux, which exercises the flock path; locally it exercises lockf.
test-slot-queue:
	bash tests/test_slot_test.sh

# The record of trees that passed `make test` (scripts/gate-stamp.sh), which
# the pre-push hook reads to skip a second run: a stamp is written only for a
# clean checkout that did not change during the run, and found from any
# worktree. Offline, under a second, in private scratch repositories.
test-gate-stamp:
	bash tests/gate_stamp_test.sh

# `make test`, with the start and end of every recipe line and every line of
# output timestamped (scripts/timed_shell.py, passed to make as its SHELL and
# so to the nested make inside the test slot), then a report of where the time
# went: slot wait, each recipe line, cargo's compile time against time inside
# test harnesses, and each test binary's launch overhead
# (scripts/gate_timing_report.py). TARGET=<name> times another target. The log
# is kept in rust/target/gate-timing/; the exit status is the timed target's.
GATE_TIMING_DIR := $(abspath rust/target/gate-timing)
TARGET ?= test
.PHONY: gate-timing
gate-timing:
	@mkdir -p $(GATE_TIMING_DIR)
	@log=$(GATE_TIMING_DIR)/$$(date +%Y%m%dT%H%M%S)-$(TARGET).tsv; rc=0; \
	CAMDL_GATE_TIMING_LOG=$$log $(MAKE) $(TARGET) SHELL=$(abspath scripts/timed_shell.py) || rc=$$?; \
	echo; python3 scripts/gate_timing_report.py $$log; \
	echo "log: $$log"; exit $$rc

# ── Golden file management ────────────────────────────────────────────────────

.PHONY: update-golden update-ocaml-golden update-corner-golden update-step-size-golden update-regression-golden update-reactive-golden update-quantities-golden check-quantities-golden update-contrasts-golden check-contrasts-golden update-gradient-golden update-bspline-inference-golden update-declared-names-golden check-declared-names-golden update-hoisted-identity-golden check-hoisted-identity-golden update-diff-pairs-golden check-diff-pairs-golden

# Recompile all DSL fixtures → ocaml/golden/*.ir.json
update-ocaml-golden: build-ocaml
	@echo "Recompiling OCaml golden files..."
	@for src in $(OCAML_GOLDENS); do \
		out="$${src%.camdl}.ir.json"; \
		echo "  $$src → $$out"; \
		$(CAMDLC) "$$src" > "$$out"; \
	done

update-golden: update-ocaml-golden update-corner-golden update-step-size-golden update-regression-golden update-reactive-golden update-quantities-golden update-contrasts-golden update-gradient-golden update-bspline-inference-golden update-declared-names-golden update-hoisted-identity-golden update-diff-pairs-golden

# Recompile the corner-case fixtures (params baked via --set) →
# tests/fixtures/corner_cases/ir/*.ir.json. These pin the off-grid /
# coincident / fractional / lifecycle FORWARD trajectories in
# gate_corner_case_baseline.rs. Re-run after a schema bump, then re-capture
# the gate (CAMDL_CAPTURE_BASELINE=1).
CORNER_DIR := tests/fixtures/corner_cases
update-corner-golden: build-ocaml
	@echo "Recompiling corner-case fixtures..."
	@$(CAMDLC) $(CORNER_DIR)/off_grid_intervention.camdl       --set beta=1.0 --set gamma=0.2 --set cull=0.5               -o $(CORNER_DIR)/ir/off_grid_intervention.ir.json
	@$(CAMDLC) $(CORNER_DIR)/coincident_obs_intervention.camdl --set beta=1.0 --set gamma=0.2 --set cull=0.5               -o $(CORNER_DIR)/ir/coincident_obs_intervention.ir.json
	@$(CAMDLC) $(CORNER_DIR)/fractional_output_end.camdl       --set beta=1.0 --set gamma=0.2                              -o $(CORNER_DIR)/ir/fractional_output_end.ir.json
	@$(CAMDLC) $(CORNER_DIR)/off_grid_obs.camdl                --set beta=1.0 --set gamma=0.2                              -o $(CORNER_DIR)/ir/off_grid_obs.ir.json
	@$(CAMDLC) $(CORNER_DIR)/all_lifecycle.camdl               --set beta=1.0 --set gamma=0.2 --set cull=0.5 --set N0=1000 -o $(CORNER_DIR)/ir/all_lifecycle.ir.json
	@$(CAMDLC) $(CORNER_DIR)/seasonal_drift.camdl              --set beta=0.6 --set gamma=0.4 --set alpha=0.4 -o $(CORNER_DIR)/ir/seasonal_drift.ir.json
	@$(CAMDLC) $(CORNER_DIR)/event_intervention_agree.camdl    --set k=0.0 --set keep=0.5 -o $(CORNER_DIR)/ir/event_intervention_agree.ir.json
	@$(CAMDLC) $(CORNER_DIR)/gh70_absorbing_importation.camdl  --set k=0.0 -o $(CORNER_DIR)/ir/gh70_absorbing_importation.ir.json
	@$(CAMDLC) $(CORNER_DIR)/multi_effect_same_time.camdl      --set k=0.0 -o $(CORNER_DIR)/ir/multi_effect_same_time.ir.json
	@$(CAMDLC) $(CORNER_DIR)/event_drain_fusion.camdl          --set k=0.3 --set f=0.2 -o $(CORNER_DIR)/ir/event_drain_fusion.ir.json
	@$(CAMDLC) $(CORNER_DIR)/dt_rate.camdl                     --set beta=1.0 --set gamma=0.2 --set tau=1.0 -o $(CORNER_DIR)/ir/dt_rate.ir.json
	@$(CAMDLC) $(CORNER_DIR)/origin_effects.camdl              --set k=0.0 --set keep=0.5 -o $(CORNER_DIR)/ir/origin_effects.ir.json
	@$(CAMDLC) $(CORNER_DIR)/recurring_default_from.camdl      --set k=0.0 -o $(CORNER_DIR)/ir/recurring_default_from.ir.json
	@$(CAMDLC) $(CORNER_DIR)/offset_origin.camdl               --set k=0.0 -o $(CORNER_DIR)/ir/offset_origin.ir.json
	@$(CAMDLC) $(CORNER_DIR)/inflow_drain_origin.camdl         --set k=0.0 -o $(CORNER_DIR)/ir/inflow_drain_origin.ir.json

# Recompile the step-size fixtures (params baked via --set) →
# tests/fixtures/step_size/ir/*.ir.json, read by the sim tests
# step_size_noise_scaling.rs (gamma-noise scaling with dt) and
# step_size_deterministic_limit.rs (chain-binomial vs ODE as dt shrinks).
STEP_SIZE_DIR := tests/fixtures/step_size
update-step-size-golden: build-ocaml
	@echo "Recompiling step-size fixtures..."
	@mkdir -p $(STEP_SIZE_DIR)/ir
	@$(CAMDLC) $(STEP_SIZE_DIR)/death_overdispersed.camdl  --set mu=0.5 --set sigma_sq=0.25 --set X0=1000000000 -o $(STEP_SIZE_DIR)/ir/death_overdispersed.ir.json
	@$(CAMDLC) $(STEP_SIZE_DIR)/seir_seasonal_births.camdl --set beta=4.25 --set sigma=0.2 --set gamma=0.25 --set mu=0.0000548 --set alpha=0.04 --set N0=33000000000 -o $(STEP_SIZE_DIR)/ir/seir_seasonal_births.ir.json

# Recompile the gradient regression fixtures → tests/fixtures/gradient/ir/*.ir.json.
# These exercise the compiler-emitted rate_grad on hard cases (a lagged forcing
# with an estimated coefficient — incident 2026-07-05) via the finite-difference
# gradient checks in rust/crates/sim/tests/gradient_check.rs.
GRADIENT_DIR := tests/fixtures/gradient
update-gradient-golden: build-ocaml
	@echo "Recompiling gradient fixtures..."
	@mkdir -p $(GRADIENT_DIR)/ir
	@$(CAMDLC) $(GRADIENT_DIR)/seir_seasonal_lagged.camdl -o $(GRADIENT_DIR)/ir/seir_seasonal_lagged.ir.json
	@$(CAMDLC) $(GRADIENT_DIR)/sir_pow_zero_base.camdl -o $(GRADIENT_DIR)/ir/sir_pow_zero_base.ir.json
	@$(CAMDLC) $(GRADIENT_DIR)/bspline_forcing_grad.camdl -o $(GRADIENT_DIR)/ir/bspline_forcing_grad.ir.json
	@$(CAMDLC) $(GRADIENT_DIR)/sir_bspline_fit.camdl -o $(GRADIENT_DIR)/ir/sir_bspline_fit.ir.json
	@$(CAMDLC) $(GRADIENT_DIR)/bspline_smooth_grad.camdl -o $(GRADIENT_DIR)/ir/bspline_smooth_grad.ir.json
	@$(CAMDLC) $(GRADIENT_DIR)/sir_smooth_fit.camdl -o $(GRADIENT_DIR)/ir/sir_smooth_fit.ir.json

# Recompile the B-spline R3 inference fixtures → tests/fixtures/bspline_inference/ir/
# (rust/crates/sim/tests/bspline_inference.rs; proposal 2026-10-27-estimable-bsplines §8.1).
BSPLINE_INFERENCE_DIR := tests/fixtures/bspline_inference
update-bspline-inference-golden: build-ocaml
	@echo "Recompiling B-spline inference fixtures..."
	@mkdir -p $(BSPLINE_INFERENCE_DIR)/ir
	@for f in seir_bspline_small seir_bspline_recovery prior_only_smooth seir_smooth_recovery sbc_smooth prior_only_explicit seir_k12_explicit seir_k12_truth; do \
	  $(CAMDLC) $(BSPLINE_INFERENCE_DIR)/$$f.camdl -o $(BSPLINE_INFERENCE_DIR)/ir/$$f.ir.json; \
	done

# Recompile the regression fixtures (params baked via --set) →
# tests/fixtures/regression/ir/*.ir.json. These reproduce specific fixed bugs;
# unlike the corner-case corpus they are NOT auto-discovered by a baseline gate
# (a sim error must not break baseline capture), only loaded by their own
# regression tests. Re-run after a schema bump.
REGRESSION_DIR := tests/fixtures/regression
update-regression-golden: build-ocaml
	@echo "Recompiling regression fixtures..."
	@$(CAMDLC) $(REGRESSION_DIR)/gh208_sparse_negative_rate.camdl --set beta=2.0 --set gamma=0.2 --set omega=1.0 --set cap=9 -o $(REGRESSION_DIR)/ir/gh208_sparse_negative_rate.ir.json

# Recompile the reactive (gh#204) compiler/IR goldens →
# tests/fixtures/reactive/ir/*.ir.json. Compile-only: the runtime rejects an
# active reactive policy, so these pin the IR SHAPE (FireSource::Reactive,
# TriggerExpr, stratified expansion), deserialised cross-language by
# rust/crates/ir reactive_golden tests. No --set (params stay estimated; the IR
# emits without values). Re-run after a schema bump.
REACTIVE_DIR := tests/fixtures/reactive
update-reactive-golden: build-ocaml
	@echo "Recompiling reactive fixtures..."
	@mkdir -p $(REACTIVE_DIR)/ir
	@$(CAMDLC) $(REACTIVE_DIR)/reactive_sir_observed_threshold.camdl -o $(REACTIVE_DIR)/ir/reactive_sir_observed_threshold.ir.json
	@$(CAMDLC) $(REACTIVE_DIR)/reactive_indexed_patch_sia.camdl      -o $(REACTIVE_DIR)/ir/reactive_indexed_patch_sia.ir.json

# model_ir_hash of every compiled golden model, as a committed reference table
# (rust/crates/ir/tests/fixtures/golden_model_hashes.tsv). The test
# rust/crates/ir/tests/golden_model_hashes.rs recomputes each hash from the
# goldens and compares, so a change that re-keys a golden model fails unless
# this target is run on purpose. Not part of update-golden: regenerating the
# goldens must not move the identities they are checked against.
.PHONY: update-golden-model-hashes
update-golden-model-hashes:
	cd rust && CAMDL_CAPTURE_GOLDEN_MODEL_HASHES="$$(git rev-parse --short HEAD)" \
	  cargo test -p ir --test golden_model_hashes

# Add rows to that table for goldens it does not hold yet, and nothing else:
# every existing row, and the commit the table was recorded at, stay as they
# are. For a new golden file; never for a golden whose identity moved.
.PHONY: add-golden-model-hashes
add-golden-model-hashes:
	cd rust && CAMDL_ADD_GOLDEN_MODEL_HASHES="$$(git rev-parse --short HEAD)" \
	  cargo test -p ir --test golden_model_hashes

# The cross-language declared-model fixture: one hand-written value
# (ocaml/test/declared_fixture.ml) written through the OCaml codec. The OCaml
# test (test_declared) checks the committed file against that value and the
# Rust test (crates/declared/tests/ocaml_fixture.rs) reads it through the Rust
# types. Not part of update-golden: it does not come from the compiler.
DECLARED_FIXTURE := rust/crates/declared/tests/fixtures/all_variants.json
.PHONY: update-declared-fixture
update-declared-fixture: build-ocaml
	cd ocaml && dune exec --no-print-directory ./test/gen_declared_fixture.exe > ../$(DECLARED_FIXTURE)

# Recompile the declared-section name-kind fixtures →
# tests/fixtures/declared_names/ir/*.ir.json. Compile-only: each is a small
# model whose declared section holds a name of a kind no other golden has (an
# observation anchor, a data column, a dimension named by a forcing argument),
# checked by the golden walk in ocaml/test/test_declared_emit.ml and read
# through the Rust types by crates/declared/tests/golden_sections.rs.
DECLARED_NAMES_DIR := tests/fixtures/declared_names
DECLARED_NAMES := obs_anchor aux_data_column table_time_dimension
update-declared-names-golden: build-ocaml
	@echo "Recompiling declared-names fixtures..."
	@mkdir -p $(DECLARED_NAMES_DIR)/ir
	@for f in $(DECLARED_NAMES); do \
	  $(CAMDLC) $(DECLARED_NAMES_DIR)/$$f.camdl -o $(DECLARED_NAMES_DIR)/ir/$$f.ir.json; \
	done

# Drift gate: each declared-names .camdl must still compile byte-for-byte to
# its committed .ir.json. Runs in `make test`.
check-declared-names-golden: build-ocaml
	@echo "Checking declared-names goldens match their .camdl..."
	@fail=0; for f in $(DECLARED_NAMES); do \
	  $(CAMDLC) $(DECLARED_NAMES_DIR)/$$f.camdl -o $(DECLARED_NAMES_DIR)/ir/$$f.ir.json.tmp; \
	  if ! diff -q $(DECLARED_NAMES_DIR)/ir/$$f.ir.json $(DECLARED_NAMES_DIR)/ir/$$f.ir.json.tmp >/dev/null 2>&1; then \
	    echo "  DRIFT: $$f.camdl no longer compiles to the committed .ir.json — run: make update-declared-names-golden"; \
	    fail=1; \
	  fi; \
	  rm -f $(DECLARED_NAMES_DIR)/ir/$$f.ir.json.tmp; \
	done; \
	if [ $$fail -ne 0 ]; then exit 1; fi; \
	echo "  declared-names goldens in sync"

# The hoisted-identity fixture (gh#1046): one model compiled twice, in full and
# with --no-state-grad. Its recovery rate has a parameter-only factor that the
# compiler hoists and numbers differently in the two compiles;
# rust/crates/ir/tests/hoisted_identity.rs checks the two files are one
# model. Compile-only.
HOISTED_DIR := tests/fixtures/hoisted_identity
update-hoisted-identity-golden: build-ocaml
	@echo "Recompiling the hoisted-identity fixture..."
	@mkdir -p $(HOISTED_DIR)/ir
	@$(CAMDLC) $(HOISTED_DIR)/hoisted_rate.camdl -o $(HOISTED_DIR)/ir/hoisted_rate.ir.json
	@$(CAMDLC) $(HOISTED_DIR)/hoisted_rate.camdl --no-state-grad -o $(HOISTED_DIR)/ir/hoisted_rate.no_state_grad.ir.json

# Drift gate: the source must still compile byte-for-byte to both committed
# files. Runs in `make test`.
check-hoisted-identity-golden: build-ocaml
	@echo "Checking the hoisted-identity goldens match their .camdl..."
	@$(CAMDLC) $(HOISTED_DIR)/hoisted_rate.camdl -o $(HOISTED_DIR)/ir/full.tmp
	@$(CAMDLC) $(HOISTED_DIR)/hoisted_rate.camdl --no-state-grad -o $(HOISTED_DIR)/ir/lean.tmp
	@fail=0; \
	diff -q $(HOISTED_DIR)/ir/hoisted_rate.ir.json $(HOISTED_DIR)/ir/full.tmp >/dev/null 2>&1 || fail=1; \
	diff -q $(HOISTED_DIR)/ir/hoisted_rate.no_state_grad.ir.json $(HOISTED_DIR)/ir/lean.tmp >/dev/null 2>&1 || fail=1; \
	rm -f $(HOISTED_DIR)/ir/full.tmp $(HOISTED_DIR)/ir/lean.tmp; \
	if [ $$fail -ne 0 ]; then \
	  echo "  DRIFT: hoisted_rate.camdl no longer compiles to its committed files — run: make update-hoisted-identity-golden"; \
	  exit 1; \
	fi; \
	echo "  hoisted-identity goldens in sync"

# The `camdl diff` fixture pairs: three reference models and, for each, variants
# that change one thing (each file's header says what). Compile-only. The tests
# in rust/crates/diff/tests state what the diff of each variant against its
# reference must report, and tests/rendered.rs pins the text report of each as
# $(DIFF_PAIRS_DIR)/expected/<variant>.txt. `base` is also compiled with a
# compile-time `--set`, the one variant that is not a source file.
DIFF_PAIRS_DIR := tests/fixtures/diff_pairs
DIFF_PAIRS := base reformatted let_renamed constant_let_renamed let_body_changed \
  let_inlined rate_changed parameter_added transitions_reordered prior_changed \
  observation_family_changed scenario_added simulation_end_changed \
  quantity_changed age_base age_level_added guard_base guard_table_changed \
  cohort_base cohort_place_changed
update-diff-pairs-golden: build-ocaml
	@echo "Recompiling the diff fixture pairs..."
	@mkdir -p $(DIFF_PAIRS_DIR)/ir
	@for f in $(DIFF_PAIRS); do \
	  $(CAMDLC) $(DIFF_PAIRS_DIR)/$$f.camdl -o $(DIFF_PAIRS_DIR)/ir/$$f.ir.json; \
	done
	@$(CAMDLC) $(DIFF_PAIRS_DIR)/base.camdl --set beta=0.3 -o $(DIFF_PAIRS_DIR)/ir/base.set_beta.ir.json
	cd rust && CAMDL_UPDATE_DIFF_EXPECTED=1 $(CARGO_WRAP) cargo test -p diff --test rendered

# The run spec's result-file contract (§2.9) is rendered from the file enums
# of rust/crates/cli/src/result_files. This writes it; the test
# `the_contract_section_is_generated` fails when the committed section differs.
.PHONY: update-result-file-contract
update-result-file-contract:
	cd rust && CAMDL_UPDATE_RESULT_FILE_CONTRACT=1 $(CARGO_WRAP) cargo test -p cli --bin camdl -- result_files::tests::the_contract_section_is_generated
	dprint fmt docs/camdl-run-spec.md

# Drift gate: each source must still compile byte-for-byte to its committed
# file. Runs in `make test`. The text reports are checked by the Rust test.
check-diff-pairs-golden: build-ocaml
	@echo "Checking the diff fixture pairs match their .camdl..."
	@fail=0; for f in $(DIFF_PAIRS); do \
	  $(CAMDLC) $(DIFF_PAIRS_DIR)/$$f.camdl -o $(DIFF_PAIRS_DIR)/ir/$$f.ir.json.tmp; \
	  if ! diff -q $(DIFF_PAIRS_DIR)/ir/$$f.ir.json $(DIFF_PAIRS_DIR)/ir/$$f.ir.json.tmp >/dev/null 2>&1; then \
	    echo "  DRIFT: $$f.camdl no longer compiles to the committed .ir.json — run: make update-diff-pairs-golden"; \
	    fail=1; \
	  fi; \
	  rm -f $(DIFF_PAIRS_DIR)/ir/$$f.ir.json.tmp; \
	done; \
	$(CAMDLC) $(DIFF_PAIRS_DIR)/base.camdl --set beta=0.3 -o $(DIFF_PAIRS_DIR)/ir/base.set_beta.ir.json.tmp; \
	if ! diff -q $(DIFF_PAIRS_DIR)/ir/base.set_beta.ir.json $(DIFF_PAIRS_DIR)/ir/base.set_beta.ir.json.tmp >/dev/null 2>&1; then \
	  echo "  DRIFT: base.camdl with --set beta=0.3 no longer compiles to the committed .ir.json — run: make update-diff-pairs-golden"; \
	  fail=1; \
	fi; \
	rm -f $(DIFF_PAIRS_DIR)/ir/base.set_beta.ir.json.tmp; \
	if [ $$fail -ne 0 ]; then exit 1; fi; \
	echo "  diff fixture pairs in sync"

# Drift gate (gh#204): each reactive .camdl must still compile BYTE-FOR-BYTE to
# its committed .ir.json. `update-reactive-golden` regenerates; this FAILS if
# source and golden have diverged (a grammar/expander change that moved the IR
# without re-running update). Runs in `make test`.
.PHONY: check-reactive-golden
check-reactive-golden: build-ocaml
	@echo "Checking reactive goldens match their .camdl..."
	@fail=0; for src in reactive_sir_observed_threshold reactive_indexed_patch_sia; do \
	  $(CAMDLC) $(REACTIVE_DIR)/$$src.camdl -o $(REACTIVE_DIR)/ir/$$src.ir.json.tmp; \
	  if ! diff -q $(REACTIVE_DIR)/ir/$$src.ir.json $(REACTIVE_DIR)/ir/$$src.ir.json.tmp >/dev/null 2>&1; then \
	    echo "  DRIFT: $$src.camdl no longer compiles to the committed .ir.json — run: make update-reactive-golden"; \
	    fail=1; \
	  fi; \
	  rm -f $(REACTIVE_DIR)/ir/$$src.ir.json.tmp; \
	done; \
	if [ $$fail -ne 0 ]; then exit 1; fi; \
	echo "  reactive goldens in sync"

# Recompile the generated-quantities showcase fixture →
# tests/fixtures/quantities/ir/*.ir.json. Compile-only: pins the IR SHAPE of
# every quantity variant (state/observation source, value/time reductions,
# integral, Derived, stratified expansion), deserialised cross-language by the
# `rust/crates/ir quantities_golden` test. The quantity OUTPUT values are pinned
# separately by `quantities_surface.rs`. Re-run after a schema/grammar change.
QUANTITIES_DIR := tests/fixtures/quantities
update-quantities-golden: build-ocaml
	@echo "Recompiling quantities fixtures..."
	@mkdir -p $(QUANTITIES_DIR)/ir
	@$(CAMDLC) $(QUANTITIES_DIR)/quantities_showcase.camdl -o $(QUANTITIES_DIR)/ir/quantities_showcase.ir.json

# Drift gate: the showcase .camdl must still compile BYTE-FOR-BYTE to its
# committed .ir.json. `update-quantities-golden` regenerates; this FAILS if
# source and golden diverged. Runs in `make test`.
.PHONY: check-quantities-golden
check-quantities-golden: build-ocaml
	@echo "Checking quantities goldens match their .camdl..."
	@fail=0; for src in quantities_showcase; do \
	  $(CAMDLC) $(QUANTITIES_DIR)/$$src.camdl -o $(QUANTITIES_DIR)/ir/$$src.ir.json.tmp; \
	  if ! diff -q $(QUANTITIES_DIR)/ir/$$src.ir.json $(QUANTITIES_DIR)/ir/$$src.ir.json.tmp >/dev/null 2>&1; then \
	    echo "  DRIFT: $$src.camdl no longer compiles to the committed .ir.json — run: make update-quantities-golden"; \
	    fail=1; \
	  fi; \
	  rm -f $(QUANTITIES_DIR)/ir/$$src.ir.json.tmp; \
	done; \
	if [ $$fail -ne 0 ]; then exit 1; fi; \
	echo "  quantities goldens in sync"

# Recompile the counterfactual-contrasts showcase fixture →
# tests/fixtures/contrasts/ir/*.ir.json. Compile-only: pins the IR SHAPE of the
# `contrasts` node (run-rooted operands, the `over [from, to]` window) and the #5
# stored quantity `dimension` field, deserialised cross-language by the
# `rust/crates/ir contrasts_golden` test. Re-run after a schema/grammar change.
CONTRASTS_DIR := tests/fixtures/contrasts
update-contrasts-golden: build-ocaml
	@echo "Recompiling contrasts fixtures..."
	@mkdir -p $(CONTRASTS_DIR)/ir
	@$(CAMDLC) $(CONTRASTS_DIR)/contrasts_showcase.camdl -o $(CONTRASTS_DIR)/ir/contrasts_showcase.ir.json

# Drift gate: the showcase .camdl must still compile BYTE-FOR-BYTE to its
# committed .ir.json. `update-contrasts-golden` regenerates; this FAILS if
# source and golden diverged. Runs in `make test`.
.PHONY: check-contrasts-golden
check-contrasts-golden: build-ocaml
	@echo "Checking contrasts goldens match their .camdl..."
	@fail=0; for src in contrasts_showcase; do \
	  $(CAMDLC) $(CONTRASTS_DIR)/$$src.camdl -o $(CONTRASTS_DIR)/ir/$$src.ir.json.tmp; \
	  if ! diff -q $(CONTRASTS_DIR)/ir/$$src.ir.json $(CONTRASTS_DIR)/ir/$$src.ir.json.tmp >/dev/null 2>&1; then \
	    echo "  DRIFT: $$src.camdl no longer compiles to the committed .ir.json — run: make update-contrasts-golden"; \
	    fail=1; \
	  fi; \
	  rm -f $(CONTRASTS_DIR)/ir/$$src.ir.json.tmp; \
	done; \
	if [ $$fail -ne 0 ]; then exit 1; fi; \
	echo "  contrasts goldens in sync"

# ── B-spline reference fixtures ───────────────────────────────────────────────

.PHONY: fixtures-bspline

# Regenerate the oracle TSVs the B-spline evaluator is checked against
# (rust/crates/sim/tests/bspline_reference_fixtures.rs and
# periodic_bspline_oracle.rs; proposal 2026-10-27-estimable-bsplines §8.1 R1).
# They are references, never inputs; CI reads the committed files offline.
# Networked only through uv's first fetch of the pinned scipy/numpy; needs R
# with `splines` (base) and `pomp`. Byte-identical on re-run: `git status` is
# clean afterwards.
BSPLINE_FIXTURES := rust/crates/sim/tests/fixtures
BSPLINE_PY := uv run --quiet --with scipy==1.18.1 --with numpy==2.5.4 python
fixtures-bspline:
	$(BSPLINE_PY) scripts/gen_bspline_scipy_fixtures.py --out-dir $(BSPLINE_FIXTURES)
	$(BSPLINE_PY) scripts/gen_periodic_bspline_scipy_fixture.py --out $(BSPLINE_FIXTURES)/periodic_bspline_scipy.tsv
	Rscript scripts/gen_bspline_splines_fixture.R $(BSPLINE_FIXTURES)
	Rscript scripts/gen_periodic_bspline_pomp_fixture.R

# ── B-spline validation harness ───────────────────────────────────────────────

.PHONY: validate-bspline

# Every committed check of proposal 2026-10-27-estimable-bsplines §8.1 (R1–R4),
# the heavy R3 PGAS+NUTS runs included (release build; they are #[ignore]d in
# `make test` for time). Offline: the reference TSVs are committed (regenerate
# with `make fixtures-bspline`). R5 (simulation-based calibration) is not here.
validate-bspline: build-ocaml build-rust
	@mkdir -p $(CAMDLC_BIN)
	@ln -sf $(CAMDLC_ABS) $(CAMDLC_BIN)/camdlc
	cd ocaml && dune exec test/test_compiler.exe -- test bspline_forcing
	cd rust && cargo test -p sim --lib bspline
	cd rust && cargo test -p sim --lib spline_penalty
	cd rust && cargo test -p sim --test bspline_reference_fixtures --test bspline_recursion_oracle \
	  --test periodic_bspline_oracle --test bspline_forcing --test bspline_gradient_check --test bspline_harness \
	  --test smooth_prior_calibration
	cd rust && cargo test -p ir --test forcing_basis_validate --test schema_validates_goldens
	cd rust && cargo test -p ir --lib ir_spline_link_changes_hash
	cd rust && cargo test -p ir --lib ir_forcing_basis_hashes_its_forcing_and_index
	cd rust && PATH="$(CAMDLC_BIN):$$PATH" CAMDL_SKIP_VERSION_CHECK=1 cargo test -p cli --test bspline_e2e
	cd rust && cargo test --release -p sim --test bspline_inference --test bspline_harness -- --ignored --skip sweeps_to_convergence

# ── Release / changelog ───────────────────────────────────────────────────────

.PHONY: changelog version-bump release-suggest release-prep release-publish

# Cutting a release — the short path (full runbook: RELEASING.md, policy:
# VERSIONING.md). Three steps:
#   make release-suggest                 # what changed since last tag + suggested bump
#   make release-prep VERSION=0.2.0      # bump manifests + regenerate changelog (review it)
#   ... draft RELEASE_NOTES-0.2.0.md (/release-notes skill), run `make test` ...
#   make release-publish VERSION=0.2.0   # commit + tag + push + gh release (irreversible)
release-suggest:
	@scripts/release.sh suggest
release-prep:
	@test -n "$(VERSION)" || { echo "usage: make release-prep VERSION=0.2.0"; exit 1; }
	@scripts/release.sh prep "$(VERSION)"
release-publish:
	@test -n "$(VERSION)" || { echo "usage: make release-publish VERSION=0.2.0"; exit 1; }
	@scripts/release.sh publish "$(VERSION)"

# Deterministic changelog spine from Conventional Commits (last tag -> HEAD).
# git-cliff is the renderer: `brew install git-cliff` or `cargo install git-cliff`.
# The /release-notes skill turns this spine into user-facing notes. See
# VERSIONING.md and cliff.toml.
changelog:
	@command -v git-cliff >/dev/null || { \
	  echo "git-cliff not found — install it: brew install git-cliff (or cargo install git-cliff)"; \
	  exit 1; }
	git-cliff -o CHANGELOG.md
	@echo "wrote CHANGELOG.md (embedded into \`camdl docs changelog\`; regenerate before a release/build)"

# Print the SemVer version git-cliff recommends from the unreleased commits.
version-bump:
	@command -v git-cliff >/dev/null || { echo "install git-cliff first"; exit 1; }
	@git-cliff --bumped-version

# ── Quick simulation helpers ──────────────────────────────────────────────────

.PHONY: sim

# Usage: make sim MODEL=ir/golden/sir_basic.ir.json ARGS="--set beta=0.3 ..."
sim: build-rust
	$(CAMDL) simulate $(MODEL) $(ARGS)

# ── Known-profile fixtures ────────────────────────────────────────────────────
#
# K1/K2 of the parameter-roles proposal (§11.1): data, fit configs and exact
# profile answers under tests/external/known_profiles/, written by a stdlib
# Python script, deterministic. Committed; the tests read only the files.

.PHONY: known-profiles
known-profiles:
	cd tests/external/known_profiles && python3 gen/known_profiles.py

# ── Reweighting oracle ────────────────────────────────────────────────────────
#
# The exact answers the draw-weight measurement of the prediction-requests
# proposal is scored against (tests/external/reweighting_oracle/README.md).
# reweighting-oracle-data simulates data/cases.tsv with camdl at a fixed seed;
# reweighting-oracle writes ref/ from it with numpy, offline; both are
# byte-identical on re-run. check-reweighting-oracle compares the oracle's
# stepping and observation density against camdl's simulate and pfilter
# (about 6 minutes, most of it the run store's writes of 4000 simulated cells);
# it is not part of `make test`.
RW_DIR  := tests/external/reweighting_oracle
RW_SEED := 33
RW_PY   := uv run --quiet --with numpy==2.5.4 --with scipy==1.18.1 python
RW_ENV  = CAMDLC=$(CAMDLC_ABS) CAMDL_SKIP_VERSION_CHECK=1 CAMDL=$(abspath $(CAMDL))

.PHONY: reweighting-oracle-data reweighting-oracle check-reweighting-oracle
reweighting-oracle-data: build-ocaml build-rust
	@tmp=$$(mktemp -d) && \
	  $(RW_ENV) $(CAMDL) simulate $(RW_DIR)/models/sir20.camdl \
	    --params $(RW_DIR)/params/fixed.toml --params $(RW_DIR)/params/truth.toml \
	    --seed $(RW_SEED) --store $$tmp/store --obs-only-dir $$tmp/obs --progress none && \
	  $(RW_PY) $(RW_DIR)/gen/oracle.py --data-from $$tmp/obs/cases.tsv; \
	  status=$$?; rm -rf $$tmp; exit $$status
reweighting-oracle:
	$(RW_PY) $(RW_DIR)/gen/oracle.py
# The scan of 192 data sets the committed one was chosen from, and the exact
# answers for those of them with at least 3 training and 5 conditioning
# cases (about 1 minute).
.PHONY: reweighting-oracle-scan-data reweighting-oracle-datasets
reweighting-oracle-scan-data: build-ocaml build-rust
	@tmp=$$(mktemp -d) && \
	  $(RW_ENV) $(CAMDL) simulate $(RW_DIR)/models/sir20.camdl \
	    --params $(RW_DIR)/params/fixed.toml --params $(RW_DIR)/params/truth.toml \
	    --seeds 1:192 --store $$tmp/store --obs-only-dir $$tmp/obs --progress none && \
	  $(RW_PY) $(RW_DIR)/gen/oracle.py --scan-data-from $$tmp/obs/cases.tsv; \
	  status=$$?; rm -rf $$tmp; exit $$status
reweighting-oracle-datasets:
	$(RW_PY) $(RW_DIR)/gen/oracle.py --datasets
# The measurement of estimators E0-E4 against the oracle
# (docs/dev/notes/2026-11-28-reweighting-measurement.md). reweighting-measure
# writes every table of measured/ but runs_*.tsv offline (about 3 minutes),
# from those and the oracle, with camdl's PSIS and weighted quantiles through
# the score crate's reweighting_bridge example; criteria.tsv is the verdict.
RW_BRIDGE := rust/target/release/examples/reweighting_bridge
.PHONY: reweighting-measure reweighting-measure-crps
reweighting-measure:
	cd rust && cargo build --release -p score --example reweighting_bridge
	$(RW_PY) $(RW_DIR)/gen/measure.py score --bridge $(abspath $(RW_BRIDGE))
# The same, and measured/crps_excess.tsv: the comparisons of criteria 2 and 4
# by the expected CRPS excess, a measure no criterion reads.
reweighting-measure-crps:
	cd rust && cargo build --release -p score --example reweighting_bridge
	$(RW_PY) $(RW_DIR)/gen/measure.py score --bridge $(abspath $(RW_BRIDGE)) --crps-excess
# The runs of camdl's one-step prediction on the exact posterior draws (E3,
# E3z, E4, E4_0): the 50 replicates of the committed data set at 50 to 5000
# particles and 10 replicates of each usable data set at 500, through the
# harness in rust/crates/cli/src/fit/predict/reweighting_harness.rs, an
# ignored test of the camdl binary that calls the components `camdl predict`
# calls. RW_SHARDS processes of one thread each, under nice, take the jobs
# of RW_RUNS/jobs.tsv one at a time; each finished replicate is a file in
# RW_RUNS (the harness's fixed directory), so a stopped run resumes. About
# 30 minutes at 8 shards. `collect` then writes measured/runs_*.tsv.
RW_RUNS   := rust/target/reweighting-runs
RW_SHARDS ?= 8
RW_HARNESS = fit::predict::reweighting_harness::reweighting_measurement_runs
.PHONY: reweighting-measure-runs
reweighting-measure-runs: build-ocaml
	$(RW_PY) $(RW_DIR)/gen/measure.py jobs --out $(RW_RUNS)
	rm -f $(RW_RUNS)/*.claim
	cd rust && cargo test --release -p cli --bin camdl --no-run
	@mkdir -p $(CAMDLC_BIN) && ln -sf $(CAMDLC_ABS) $(CAMDLC_BIN)/camdlc
	@pids=""; for i in $$(seq 0 $$(($(RW_SHARDS) - 1))); do \
	  (cd rust && PATH="$(CAMDLC_BIN):$$PATH" CAMDL_SKIP_VERSION_CHECK=1 RAYON_NUM_THREADS=1 \
	    nice -n 10 cargo test --release -p cli --bin camdl -- --ignored --exact $(RW_HARNESS)) \
	    > $(RW_RUNS)/shard$$i.log 2>&1 & pids="$$pids $$!"; \
	done; status=0; for p in $$pids; do wait $$p || status=1; done; \
	if [ $$status -ne 0 ]; then echo "a shard failed: see $(RW_RUNS)/shard*.log"; exit 1; fi
	$(RW_PY) $(RW_DIR)/gen/measure.py collect --runs $(RW_RUNS)
check-reweighting-oracle: build-ocaml build-rust
	$(RW_ENV) $(RW_PY) $(RW_DIR)/gen/check.py

# The PGAS state-source measurement
# (docs/dev/notes/2026-11-29-pgas-state-source-measurement.md): forecasts
# from a PGAS fit's stored states, from a filter per draw and from exact
# pairs, against the oracle. state-source-oracle writes ref/state_source_*.tsv
# (about 30 s). state-source-measure-runs writes the jobs and the training
# rows into SS_RUNS, runs the 78 PGAS fits (SS_SHARDS at a time, two threads
# each, a completed fit not again), then the forecasts through the harness
# in rust/crates/cli/src/fit/state_source_harness.rs, an ignored test that
# calls the components `camdl predict --horizon` calls: SS_SHARDS processes
# of one thread each, under nice, each taking jobs by claim file, so a stopped
# run resumes. state-source-measure writes measured/state_source_*.tsv from
# them, offline; state_source_criteria.tsv is the verdict.
SS_RUNS   := rust/target/state-source-runs
SS_SHARDS ?= 6
SS_HARNESS = fit::state_source_harness::state_source_measurement_runs
.PHONY: state-source-oracle state-source-measure-runs state-source-measure
state-source-oracle:
	$(RW_PY) $(RW_DIR)/gen/state_source.py oracle
state-source-measure-runs: build-ocaml build-rust
	$(RW_PY) $(RW_DIR)/gen/state_source.py jobs --runs $(abspath $(SS_RUNS))
	$(RW_ENV) $(RW_PY) $(RW_DIR)/gen/state_source.py fits --runs $(abspath $(SS_RUNS)) \
	  --camdl $(abspath $(CAMDL)) --shards $(SS_SHARDS)
	mkdir -p $(SS_RUNS)/results && rm -f $(SS_RUNS)/results/*.claim
	cd rust && cargo test --release -p cli --bin camdl --no-run
	@pids=""; for i in $$(seq 0 $$(($(SS_SHARDS) - 1))); do \
	  (cd rust && CAMDLC=$(CAMDLC_ABS) CAMDL_SKIP_VERSION_CHECK=1 RAYON_NUM_THREADS=1 \
	    nice -n 10 cargo test --release -p cli --bin camdl -- --ignored --exact $(SS_HARNESS)) \
	    > $(SS_RUNS)/shard$$i.log 2>&1 & pids="$$pids $$!"; \
	done; status=0; for p in $$pids; do wait $$p || status=1; done; \
	if [ $$status -ne 0 ]; then echo "a shard failed: see $(SS_RUNS)/shard*.log"; exit 1; fi
state-source-measure:
	$(RW_PY) $(RW_DIR)/gen/state_source.py score --runs $(abspath $(SS_RUNS))

# ── Benchmarks & profiling (FOI scaling study) ────────────────────────────────
#
# See docs/dev/notes/2026-05-29-foi-scaling-bench.md. The toy model generator
# is scripts/gen_scaling_models.py; macro sweep scripts/bench_scaling.py.

.PHONY: bench-scaling bench-compile bench-micro bench-micro-fixtures flamegraph-real flamegraph-bench

CAMDLC_ABS := $(abspath $(CAMDLC))
GEN        := scripts/gen_scaling_models.py
FX         := rust/crates/sim/benches/fixtures/scaling
PROFILE_CAMDL := rust/target/profiling/camdl

# Real model timed alongside the synthetic ladder by bench-compile. Default is
# the main-checkout-relative path to the playpen Kano SEIRV model; from a git
# worktree (deeper tree) pass an absolute KANO_MODEL=... instead. The harness
# skips it cleanly with a message if the path is absent.
KANO_MODEL ?= ../playpen-camdl-measles/projects/nga/getting-started-simple/model/kano_lga_seirv.camdl

# (P,A,coupling) grid for the micro-bench fixtures — matches GRID in scaling.rs.
MICRO_GRID := 4/1/on 8/1/on 16/1/on 32/1/on 4/1/off 8/1/off 16/1/off 32/1/off \
              8/7/on 16/7/on 32/7/on 8/7/off 16/7/off 32/7/off

# Macro sweep: full compile→simulate pipeline across scales → TSV + plot.
bench-scaling: build
	CAMDLC="$(CAMDLC_ABS)" python3 scripts/bench_scaling.py
	uv run --with matplotlib --with numpy scripts/plot_scaling.py

# Compiler-only sweep: time camdlc.exe alone (parse→expand→dimcheck→autodiff→
# serialize), no Rust runtime — the compile-side analogue of bench-scaling.
# Writes docs/dev/notes/assets/compile/compile_baseline.tsv + curves. Override
# OUT=... to record a labelled variant (e.g. _flambda) for before/after plots.
OUT ?= docs/dev/notes/assets/compile/compile_baseline.tsv
bench-compile: build-ocaml
	CAMDLC="$(CAMDLC_ABS)" python3 scripts/bench_compile.py --out "$(OUT)" --real "$(KANO_MODEL)"
	uv run --with matplotlib --with numpy scripts/plot_compile.py

# Generate the (gitignored) IR fixtures the micro-bench loads.
bench-micro-fixtures: build
	@mkdir -p $(FX)
	@for spec in $(MICRO_GRID); do \
	  P=$${spec%%/*}; rest=$${spec#*/}; A=$${rest%%/*}; C=$${rest##*/}; \
	  out=$(FX)/P$${P}_A$${A}_$${C}_minimal.ir.json; \
	  python3 $(GEN) -P $$P -A $$A --coupling $$C --grad minimal -o /tmp/_micro.camdl 2>/dev/null; \
	  CAMDL_SKIP_VERSION_CHECK=1 CAMDLC="$(CAMDLC_ABS)" $(CAMDL) compile /tmp/_micro.camdl --no-dim-check -o $$out >/dev/null; \
	done
	@echo "fixtures → $(FX)"

# Per-step eval / load micro-benchmarks (criterion): the `scaling` bench.
bench-micro: bench-micro-fixtures
	cd rust && cargo bench -p sim --bench scaling

# Flamegraph the real-model regime: generate the anchor (P=44,A=21,coupling=on,
# grad=full ≈ the Kano model), then profile `simulate`. Produces a static SVG
# (macOS `sample` → inferno; no sudo) that serves cleanly over HTTP, plus a
# samply profile for interactive exploration. Point at a different IR (e.g. the
# real Kano model) to profile that instead.
# Prereqs: `cargo install inferno samply`.
FG_SVG := docs/dev/notes/assets/scaling/flamegraph_real.svg
flamegraph-real: build-ocaml
	cd rust && cargo build --profile profiling -p cli --bin camdl
	python3 $(GEN) -P 44 -A 21 --coupling on --grad full -o /tmp/fg_anchor.camdl
	CAMDL_SKIP_VERSION_CHECK=1 CAMDLC="$(CAMDLC_ABS)" $(PROFILE_CAMDL) \
	  compile /tmp/fg_anchor.camdl --no-dim-check -o /tmp/fg_anchor.ir.json
	@echo "sampling simulate (~12s)..."
	@TMPDIR=/tmp CAMDL_SKIP_VERSION_CHECK=1 CAMDLC="$(CAMDLC_ABS)" $(PROFILE_CAMDL) \
	   simulate /tmp/fg_anchor.ir.json --backend chain-binomial --scenario baseline \
	   -o /tmp/fg_traj.tsv & \
	 PID=$$!; sample $$PID 12 -file /tmp/camdl_sample.txt >/dev/null 2>&1; wait $$PID
	inferno-collapse-sample /tmp/camdl_sample.txt | \
	  inferno-flamegraph --title "camdl simulate anchor (P=44,A=21,on,full)" > $(FG_SVG)
	@echo "wrote $(FG_SVG)  (also: samply record -- $(PROFILE_CAMDL) simulate … for interactive)"

# Flamegraph the per-step hot path via the scaling bench binary.
flamegraph-bench: bench-micro-fixtures
	cd rust && cargo build --profile profiling -p sim --bench scaling
	@echo "run: samply record -- rust/target/profiling/deps/scaling-* --bench --profile-time 10 eval_propensities"

# ── Tree-sitter / Neovim ──────────────────────────────────────────────────────

TS_DIR      := tree-sitter
NVIM_PARSER := $(HOME)/.local/share/nvim/lazy/nvim-treesitter/parser/camdl.so
NVIM_QUERIES := $(HOME)/.config/nvim/after/queries/camdl

.PHONY: install-nvim-ts

# Compile the camdl tree-sitter parser and install it into Neovim.
# Requires: a C compiler on PATH.
install-nvim-ts:
	@echo "Compiling tree-sitter parser..."
	cc -shared -fPIC -o $(TS_DIR)/camdl.so -I $(TS_DIR)/src $(TS_DIR)/src/parser.c
	install -m 644 $(TS_DIR)/camdl.so $(NVIM_PARSER)
	@echo "Installing queries..."
	@mkdir -p $(NVIM_QUERIES)
	install -m 644 $(TS_DIR)/queries/highlights.scm $(NVIM_QUERIES)/highlights.scm
	install -m 644 $(TS_DIR)/queries/locals.scm     $(NVIM_QUERIES)/locals.scm
	@echo "Done. Restart Neovim and open a .camdl file."

# ── Documentation website ─────────────────────────────────────────────────────
#
# Renders docs/*.md (the same files `camdl docs` embeds) plus the tutorial
# pages docs/guide/*.qmd to docs/_site/ with Quarto; config in
# docs/_quarto.yml. The reference pages execute nothing (their examples are
# gated by test-docs / test-cli-docs / test-data-spec /
# test-dates-doc). The tutorial pages run
# their `camdl` commands at render time (docs/_web/camdl-run.lua) against this
# checkout's own build, so the output shown is the output of the code being
# documented. Deployed to GitHub Pages by .github/workflows/docs-site.yml.
# Requires `quarto` on PATH.

.PHONY: docs-site docs-site-preview docs-first-fit-screenshots readme-figure social-card

DOCS_SITE_PORT ?= 4321
DOCS_SITE_ENV  := PATH="$(CURDIR)/rust/target/release:$$PATH" CAMDLC="$(CURDIR)/$(CAMDLC)"

# Quarto logs a Lua filter's error and keeps going, exiting 0, so a broken
# executed example (docs/_web/camdl-run.lua) would not fail the build. Keep the
# log and fail on any ERROR line in it.
docs-site: docs-internals
	cd docs && $(DOCS_SITE_ENV) bash -o pipefail -c 'quarto render 2>&1 | tee .render.log'
	@if grep -q 'ERROR' docs/.render.log; then \
	  echo "docs-site: the render logged errors (docs/.render.log):" >&2; \
	  grep 'ERROR' docs/.render.log >&2; exit 1; fi

docs-site-preview: docs-internals
	cd docs && $(DOCS_SITE_ENV) quarto preview --port $(DOCS_SITE_PORT) --host 0.0.0.0 --no-browser

# Internals pages: the compiler's types, generated from the source. The OCaml
# extractor (ocaml/tools/typedoc) writes one JSON description of every type
# and its doc comments; the renderer (rust/crates/typedoc) turns it into
# docs/internals/compiler/*.qmd. The index page's title, prose and module
# groups come from the odoc page ocaml/lib/compiler/index.mld, which must list
# every module once. Each source file is also shown whole, on
# docs/internals/compiler/src/<file>.qmd, its type names linked to their
# documentation; which declaration a name refers to is read from the .cmt
# files the build writes (TYPEDOC_CMT), never guessed from the name. Those
# pages show the working tree; the "on GitHub" links are pinned to HEAD's
# commit, so uncommitted edits still link to HEAD's lines there.
# docs/internals/ is generated, never committed. Docs:
# docs/documentation-style.md, section 10.
.PHONY: docs-internals
TYPEDOC_OCAML     := ocaml/_build/default/tools/typedoc/typedoc_ocaml.exe
TYPEDOC           := rust/target/release/typedoc
TYPEDOC_CMT       := --cmt-dir ocaml/_build/default/lib/compiler/.compiler.objs/byte \
                     --cmt-dir ocaml/_build/default/lib/ir/.ir.objs/byte
COMPILER_OVERVIEW := ocaml/lib/compiler/index.mld
# ir_version_generated.ml is written by the build, not authored; leave it out.
COMPILER_ML   := $(sort $(filter-out %/ir_version_generated.ml, \
                   $(wildcard ocaml/lib/compiler/*.ml) $(wildcard ocaml/lib/ir/*.ml)))
#
# The runtime's pages, docs/internals/runtime/*.qmd, come the same way from
# the Rust crates: rustdoc writes each crate's items as JSON, every path
# resolved, and `typedoc extract-rust` turns that into the renderer's input.
# rustdoc's JSON output is unstable, so RUSTC_BOOTSTRAP=1 enables it on the
# pinned stable toolchain for this step only, and the extractor refuses any
# format version but the one it was written for (bump the `rustdoc-types` pin
# in rust/crates/typedoc/Cargo.toml with rust/rust-toolchain.toml). The index
# comes from rust/docs-overview.md, which must list every crate once. The
# `cli` crate is the `camdl` binary, so its JSON is camdl.json. rustdoc's
# lint warnings (unresolved doc links and the like) are silenced here: they
# are the comments' faults, which `cargo doc` reports, not this build's.
#
# The engineering pages, docs/internals/engineering/*.qmd, are rendered from
# the hand-written docs/engineering/<topic>.md, each explaining one
# engineering feature. `typedoc engineering` resolves their `rust:` and
# `ocaml:` references against both JSON inputs above, embeds the declarations
# their `<!-- decl: ... -->` lines name, and fails on a reference that names
# nothing. Without any pages it writes none and succeeds. Docs:
# docs/dev/documentation.md, "Engineering pages".
ENGINEERING_PAGES := docs/engineering
RUNTIME_CRATES    := ir declared io numerics score sim diff store
RUNTIME_OVERVIEW  := rust/docs-overview.md
RUSTDOC_JSON      := RUSTC_BOOTSTRAP=1 cargo rustdoc --quiet
RUSTDOC_JSON_ARGS := -- -Z unstable-options --output-format json --document-private-items \
                     -A warnings
docs-internals: build $(COMPILER_OVERVIEW) $(RUNTIME_OVERVIEW)
	mkdir -p docs/internals
	$(TYPEDOC_OCAML) $(TYPEDOC_CMT) $(COMPILER_ML) > docs/internals/compiler.json
	$(TYPEDOC) render --overview $(COMPILER_OVERVIEW) \
	  --input docs/internals/compiler.json --out docs/internals/compiler \
	  --commit $(shell git rev-parse HEAD)
	cd rust && for c in $(RUNTIME_CRATES); do \
	  $(RUSTDOC_JSON) -p $$c --lib $(RUSTDOC_JSON_ARGS) || exit 1; done
	cd rust && $(RUSTDOC_JSON) -p cli --bin camdl $(RUSTDOC_JSON_ARGS)
	$(TYPEDOC) extract-rust --workspace rust \
	  $(foreach c,$(RUNTIME_CRATES),--crate $(c)=rust/target/doc/$(c).json) \
	  --crate cli=rust/target/doc/camdl.json --out docs/internals/runtime.json
	$(TYPEDOC) render --overview $(RUNTIME_OVERVIEW) \
	  --input docs/internals/runtime.json --out docs/internals/runtime \
	  --order 1000 --commit $(shell git rev-parse HEAD)
	$(TYPEDOC) engineering --pages $(ENGINEERING_PAGES) --out docs/internals/engineering \
	  --site docs/internals/compiler=$(COMPILER_OVERVIEW),docs/internals/compiler.json \
	  --site docs/internals/runtime=$(RUNTIME_OVERVIEW),docs/internals/runtime.json \
	  --commit $(shell git rev-parse HEAD)

# The camdl-scope screenshots on guide/first-fit.qmd need a running viewer, so
# they are committed images rather than render output. Re-run after a change
# to that page's fits or to camdl-scope. Needs camdl-scope, uv and Chrome.
docs-first-fit-screenshots: build
	$(DOCS_SITE_ENV) scripts/docs_first_fit_screenshots.sh

# The boarding-school fit figure at the top of README.md, a committed file
# because GitHub cannot run the fit. Re-run after a change to that fit.
readme-figure: build
	$(DOCS_SITE_ENV) scripts/readme_figure.sh

# The link-preview card docs/_quarto.yml names, rendered from its SVG sources.
social-card:
	scripts/social_card.sh

# ── Housekeeping ──────────────────────────────────────────────────────────────

.PHONY: clean

clean:
	cd ocaml && dune clean
	cd rust && cargo clean

# Agent worktrees under .claude/worktrees/ each carry their own rust/target.
# Nothing reaps them, so they accumulate: 26 worktrees reached 260 GB and filled
# the disk mid-gate (`ld: write() failed, errno=28`). Only build cache is
# touched -- never a worktree, never source, never a branch. DAYS guards against
# deleting under a running build; raise it if agents are working slowly.
.PHONY: reap-caches reap-caches-force

# Worktrees live under the MAIN checkout, so derive it from the common git
# dir rather than the cwd -- run from a linked worktree, a relative path
# silently finds nothing and reports success.
MAIN_ROOT := $(patsubst %/.git,%,$(shell git rev-parse --path-format=absolute --git-common-dir))
WORKTREES := $(MAIN_ROOT)/.claude/worktrees
DAYS      ?= 2

reap-caches:
	@test -d "$(WORKTREES)" || { echo "no worktree dir at $(WORKTREES) — nothing to reap"; exit 0; }
	@echo "Build caches under $(WORKTREES)/ idle more than $(DAYS) day(s):"
	@found=0; total=0; \
	for t in $$(find $(WORKTREES) -mindepth 3 -maxdepth 3 -type d -path '*/rust/target' 2>/dev/null); do \
	  if [ -z "$$(find $$t -maxdepth 1 -newermt "-$(DAYS) days" -print -quit 2>/dev/null)" ]; then \
	    sz=$$(du -sk "$$t" 2>/dev/null | cut -f1); total=$$((total+sz)); found=$$((found+1)); \
	    printf "  %6s  %s\n" "$$(du -sh "$$t" 2>/dev/null | cut -f1)" "$$t"; \
	  fi; \
	done; \
	if [ $$found -eq 0 ]; then echo "  (none)"; else \
	  echo "  ---"; echo "  $$found cache(s), $$((total/1024/1024)) GB reclaimable"; \
	  echo "  Run 'make reap-caches-force' to delete, or raise DAYS=<n> to be stricter."; \
	fi

reap-caches-force:
	@test -d "$(WORKTREES)" || { echo "no worktree dir at $(WORKTREES) — nothing to reap"; exit 0; }
	@if pgrep -qf 'cargo (build|test|check|clippy)' 2>/dev/null; then \
	  echo "refusing: a cargo build is running — wait for it, or reap by hand"; exit 1; fi
	@freed=0; \
	for t in $$(find $(WORKTREES) -mindepth 3 -maxdepth 3 -type d -path '*/rust/target' 2>/dev/null); do \
	  if [ -z "$$(find $$t -maxdepth 1 -newermt "-$(DAYS) days" -print -quit 2>/dev/null)" ]; then \
	    sz=$$(du -sk "$$t" 2>/dev/null | cut -f1); rm -rf "$$t" && freed=$$((freed+sz)) && echo "  removed $$t"; \
	  fi; \
	done; \
	echo "freed $$((freed/1024/1024)) GB"
