---
paths:
  - "rust/**/*.rs"
description: Rust code conventions — crate layout, dead code, existing seams, wiring primitives, named tolerances, parse-at-the-boundary
---

<!-- This glob matches nearly all Rust work, so treat this file as close to
     always-on for a Rust session. Keep it tight; anything narrower belongs in
     sim-and-inference.md, ir-schema.md, or run-identity.md. -->

# Rust conventions

These are the Rust form of `CLAUDE.md`, "Architectural discipline".

## Crate layout

Intra-workspace dependencies. The `Cargo.toml` files are the authority; check
them, or `ls rust/crates`, before repeating a dependency claim.

```
cli  → declared, diff, io, ir, numerics, score, sim, store
io   → ir, sim
sim  → ir, numerics, score
store → store-derive
ir   → declared, differentiate-derive
score → numerics
diff → declared, ir
external-harness → numerics
declared, numerics, differentiate-derive, store-derive, typedoc  → (leaves)
```

`declared` holds the types of the declared-model section of the IR envelope (the
model as the author wrote it) and nothing else; it stays a leaf so a reader of a
published declared-model document never needs `ir`. `ir` is pure types + serde,
no simulation logic. `sim` holds the backends (Gillespie, ODE, chain-binomial),
and the propensity evaluator, and defines the `Simulate` trait. `cli` is arg
parsing + orchestration. There is no `observe` crate: projection and likelihood
scoring live in `sim` and `cli`.

## Delete dead code on sight

Unused functions and modules, a "v1" path beside its "v2" rewrite, and code kept
"in case we need it" are deleted, not preserved. There is no consumer to
placate; `git log -S '<symbol>'` recovers anything that comes back.

- `#[allow(dead_code)]` hides which items are dead. Prove the item is reachable
  from a live entry point, or delete it.
- When a rewrite lands, the old path is deleted in the same commit.
- Dead code met while doing other work is deleted in its own commit, before the
  substantive change.

## Reach for the existing seam before adding a parallel one

This is "Understand before extending" for Rust. Before adding a primitive,
helper, method or constant, `rg` the type for one that already answers the
question, read it, and call or extend it. A second function that answers the
same question slightly differently is a fork that the two sides drift across:
"where does the integrator stop next" was at one time answered by four accessors
on `Schedule` that disagreed.

If a new one is needed, the commit says _why the existing seam could not serve_.
That sentence is the review bar.

## A shared primitive ships wired into a consumer, or as a named step of a committed arc

A unit-tested function with no callers is unexercised on every path that
matters, and its tests confirm the author's intent, not the system's behaviour.
Two ways to land a primitive:

1. **Wired now.** The change routes at least one real consumer through it. The
   default.
2. **A named step of a committed arc.** A tracked proposal or issue names the
   consumer that will wire it, the commit says
   `foundation for <arc>; wired by <next step>`, and the primitive is exercised
   by its own tests meanwhile.

A primitive with no committed consumer does not land, and neither does one
described as if the consolidation it enables were already done.

## Name tolerances and magic numbers once; never inline a bare epsilon

A bare literal in control flow (`if dt <= 1e-15`, `(iv - t).abs() < 1e-10`) does
not say whether it is a step floor, a due-tolerance or a rate floor, and the
same concept drifts in value across call sites.

Define each threshold once, as a named `const` in the module that owns the
concept (time tolerances in `schedule.rs`), with a doc comment saying what the
check means. Distinct concepts that share a value keep distinct names:
`schedule::MIN_STEP_EPS` and `chain_binomial::RATE_EPSILON` are both `1e-15` and
are not the same thing.

## Parse at the boundary; don't pass raw and validate

The aim is that a wrong wiring does not compile. At a trust boundary, where
loosely typed data enters the typed core (`Vec<f64>`, `String`,
`&CompiledModel`, CLI args, JSON), parse it once into a type whose constructor
is the only way to make it and whose existence proves the invariant ("parse,
don't validate", Alexis King 2019). Downstream receives the parsed type and
never re-checks. Prefer a fallible constructor that produces, validates and
role-tags in one place: `OutputTimes::from_model(model)?` is the producer, the
sort/finite check, and the "output axis, not effect axis" tag.

Cues to promote a value to a parsed type:

- a `debug_assert!` of an invariant on a public constructor (the type still
  permits the illegal value in release builds);
- a comment carrying an invariant ("must be sorted", "caller guarantees
  finite");
- the same check repeated at several call sites;
- adjacent parameters with distinct meanings and the same underlying type
  (`fn(…, Vec<f64>, Vec<f64>)`), where a swap compiles.

**The pragmatic line.** Wrap a value when its instances mean different things
and can be swapped into the same slot. Do not wrap values that are usually the
same number or already validated elsewhere; that costs noisier signatures and
tests for nothing. `OutputTimes` / `EffectTimes` / `ObsTimes` over a checked
`SortedFiniteTimes` (`sim/src/boundary_times.rs`) earn their place: three
`Vec<f64>` axes meaning record, fire and score. Scalar newtypes for a step and a
grid that are equal at nearly every site would not. Keep wrappers at the
construction boundary and unwrap to the primitive for the hot path.
