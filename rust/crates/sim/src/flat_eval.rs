//! A flat-bytecode evaluator for transition rates, the default path of
//! `propensity::eval_propensities`, executing the same expressions as the
//! recursive `eval_resolved` tree-walk with less dispatch.
//!
//! A `ResolvedExpr` tree is flattened once (off the hot path, the analogue of
//! `resolve_expr`) into a contiguous `Vec<Op>` plus side-tables, then executed
//! with a stack machine:
//!
//! 1. **Full flatten for the common nodes.** `IntPopSum` / `MixedPopSum`
//!    become dedicated ops over a side-table of index lists; a `BindingRef`
//!    compiles its body to its own tape (`binding_progs`), so a binding never
//!    re-enters the tree-walk. `TableLookup` is delegated to `eval_resolved`
//!    so the table-OOB recording stays in one place (see the `emit` match).
//! 2. **Superinstruction arithmetic.** The dominant binary ops (`+ - * /`) get
//!    dedicated opcodes (`Op::Add`/`Sub`/`Mul`/`Div`) with direct executor arms,
//!    so the hot path dispatches once instead of twice (opcode, then
//!    `match BinOp`). The remaining binary ops fall to `Op::BinOther` →
//!    `apply_bin`.
//! 3. **Bounds-check-free stack.** The tape's max stack depth is computed at
//!    flatten time; the executor runs over a pre-sized raw buffer with
//!    `get_unchecked`, so the inner loop has no push/pop bookkeeping and no
//!    bounds checks.
//! 4. **`&mut` binding cache.** A generation-stamped cache threaded by `&mut`
//!    rather than held in a thread-local, so a `Binding` op reads fields
//!    directly instead of paying a thread-local access (`_tlv_get_addr` on
//!    macOS) each time.
//!
//! `eval_flat` must return a value bit-identical to `eval_resolved` for every
//! rate, not merely close: f64 addition is not associative and `+0.0`/`-0.0`
//! differ in bits, so a regrouped fold or a flipped sum seed would move
//! trajectories. `tests/flat_eval_byte_identity.rs` checks this. The
//! arithmetic below therefore duplicates `eval_resolved`'s operator semantics
//! and must be kept in step with it.
//!
//! Every `CompiledModel` builds its `FlatVm` at construction, and
//! `eval_propensities` runs each rate's tape with the same per-rate
//! NaN/table-OOB/negative-rate guard as every other rate evaluation.
//! `eval_resolved` remains the evaluator for everything evaluated outside
//! `eval_propensities`, including the ODE right-hand side (`ode.rs`).

use ir::expr::{BinOp, UnOp};

use crate::propensity::EvalCtx;
use crate::resolved_expr::{degenerate, eval_resolved, ResolvedExpr};

/// A flat opcode. Kept small (tag + payload) so the tape is dense and
/// cache-friendly. Index-list ops (`IntPopSum`/`MixedPopSum`), bindings, and
/// delegated sub-trees carry a `u32` index into a side-table on `FlatProg`.
#[derive(Clone, Debug)]
pub enum Op {
    Const(f64),
    Param(u32),
    IntPop(u32),
    RealPop(u32),
    Time,
    Dt,
    /// `ctx.projected.unwrap_or(0.0)` (observation-likelihood context only).
    Projected,
    /// Forcing evaluation; payload indexes `ctx.model.time_func_cache`.
    TimeFunc(u32),
    /// Sum of integer compartments; payload indexes `FlatProg::isets`.
    IntPopSum(u32),
    /// Sum mixing int + real compartments; payload indexes `FlatProg::msets`.
    MixedPopSum(u32),
    // Superinstruction arithmetic: each pops 2, pushes 1, dispatched directly.
    Add,
    Sub,
    Mul,
    Div,
    /// Remaining binary ops (Pow/Mod/Min/Max/Eq/Neq/Lt/Gt/Le/Ge) → `apply_bin`.
    BinOther(BinOp),
    Un(UnOp), // pops 1, pushes 1
    SumN(u32), // pops N, pushes left-fold sum (Reduce)
    /// A condition's branch on the predicate it pops: fall through to the
    /// then branch when it is positive, jump to `else_` when it is not, and
    /// when it is NaN push NaN as the condition's value and jump to `end`.
    JumpIfFalse { else_: u32, end: u32 },
    Jump(u32),
    /// Inlined binding cache lookup; payload is the binding slot. On a hit the
    /// cached value is pushed; on a miss `FlatProg::binding_progs[slot]` runs.
    Binding(u32),
    /// A per-eval (LICM-hoisted) binding read; payload is the per-eval slot.
    /// Pushes the staged value when the caller lent one (`EvalCtx::per_eval`),
    /// else evaluates the body on demand, as `ResolvedExpr::PerEvalRef` does.
    PerEval(u32),
    /// Push `eval_resolved(&subs[i], ctx)`. Used for `TableLookup`, whose
    /// table-OOB recording lives in `eval_resolved`, and for the nodes a rate
    /// never contains (`ForcingBasis`, `ObsColumnRef`).
    Delegate(u32),
}

/// Index lists for `MixedPopSum`.
#[derive(Clone, Debug)]
pub struct MixedSet {
    pub int_indices: Vec<u32>,
    pub real_indices: Vec<u32>,
}

/// A compiled rate (or binding body) op tape plus its side-tables.
#[derive(Clone, Debug, Default)]
pub struct FlatProg {
    pub ops: Vec<Op>,
    /// Sub-trees for `Op::Delegate`.
    pub subs: Vec<ResolvedExpr>,
    /// Index lists for `IntPopSum` ops.
    pub isets: Vec<Vec<u32>>,
    /// Index lists for `MixedPopSum` ops.
    pub msets: Vec<MixedSet>,
    /// Max stack depth this tape needs (computed at flatten time; drives the
    /// bounds-check-free stack buffer sizing).
    pub max_depth: u32,
}

/// The flat form of a compiled model's rates: one tape per rate, one per
/// binding body, and the binding count (for cache sizing). Stored as
/// `ResolvedModel::flat_vm`.
#[derive(Clone, Debug, Default)]
pub struct FlatVm {
    pub rates: Vec<FlatProg>,
    pub binding_progs: Vec<FlatProg>,
    pub n_bindings: usize,
}

/// Generation-stamped binding cache, threaded by `&mut` through the executor:
/// the flat counterpart of `resolved_expr::BindingCache`, read by direct field
/// access rather than through a thread-local per `Binding` op. When `active` is
/// false every binding runs its body tape, which gives the same value as a hit.
pub struct FlatCache {
    val: Vec<f64>,
    stamp: Vec<u32>,
    gen: u32,
    active: bool,
    /// Lifetime hit count on this thread, the flat counterpart of
    /// `resolved_expr::BindingCache::hits`. Read (and reset) by the binding-cache
    /// A/B gate through `resolved_expr::take_binding_cache_hits`, which shows the
    /// cache served reuse, so the gate's byte-identity result is not vacuous.
    hits: u64,
}

impl FlatCache {
    pub fn new(n_bindings: usize) -> Self {
        FlatCache { val: vec![0.0; n_bindings], stamp: vec![0; n_bindings], gen: 0, active: false, hits: 0 }
    }

    /// Run the next propensity-vector evaluation with the cache off, so every
    /// binding is recomputed on demand. `CAMDL_NO_BINDING_CACHE` and the A/B
    /// gate's `set_binding_cache_disabled(true)` land here,
    /// mirroring `CacheScope::enter`'s no-op when the cache is disabled.
    #[inline]
    pub fn deactivate(&mut self) {
        self.active = false;
    }

    /// Read and reset this cache's lifetime hit count.
    pub fn take_hits(&mut self) -> u64 {
        std::mem::take(&mut self.hits)
    }

    /// True iff this cache is sized for exactly `n` bindings. The per-thread
    /// cache is rebuilt (via `FlatCache::new`) when this returns false, mirroring
    /// `CacheScope::enter`'s `c.val.len() != n_bindings` re-alloc guard.
    #[inline]
    pub fn is_sized(&self, n: usize) -> bool {
        self.val.len() == n
    }

    /// Activate the cache for one propensity-vector evaluation: bump the
    /// generation (invalidating the prior state's cached values) and mark active.
    /// Mirrors `resolved_expr::CacheScope::enter`, so the binding hit/miss
    /// protocol, and therefore the values returned, match the `eval_resolved`
    /// path bit-for-bit. The caller sizes the cache to the model's binding
    /// count first (see `is_sized`).
    #[inline]
    pub fn activate(&mut self) {
        let n = self.val.len();
        if self.stamp.len() != n {
            self.stamp = vec![0; n];
            self.gen = 0;
        }
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            // Generation wrapped: clear stamps so no stale slot aliases gen 0.
            self.stamp.iter_mut().for_each(|s| *s = 0);
            self.gen = 1;
        }
        self.active = true;
    }
}

/// Compile a `ResolvedExpr` rate tree into a flat tape.
pub fn flatten(e: &ResolvedExpr) -> FlatProg {
    let mut f = FlatProg::default();
    emit(e, &mut f);
    f.max_depth = compute_max_depth(&f);
    f
}

/// Build the full `FlatVm` from a compiled model's resolved surface.
///
/// `bindings` are the ordinary (per-state) bindings, each flattened to its own
/// tape. The per-eval bindings are deliberately not flattened: a `PerEvalRef`
/// compiles to `Op::PerEval`, which reads the caller's staged values and falls
/// back to `eval_resolved` on the body only when nothing was staged.
pub fn build(rates: &[ResolvedExpr], bindings: &[ResolvedExpr]) -> FlatVm {
    FlatVm {
        rates: rates.iter().map(flatten).collect(),
        binding_progs: bindings.iter().map(flatten).collect(),
        n_bindings: bindings.len(),
    }
}

/// Lower one `ResolvedExpr` node onto the tape.
///
/// Exhaustive by design, with no catch-all arm: a new `ResolvedExpr` variant
/// is a compile error until it gets an arm here, so an unhandled node cannot
/// silently fall through to a delegate.
fn emit(e: &ResolvedExpr, f: &mut FlatProg) {
    match e {
        ResolvedExpr::Const(v) => f.ops.push(Op::Const(*v)),
        ResolvedExpr::Param(i) => f.ops.push(Op::Param(*i as u32)),
        ResolvedExpr::IntPop(i) => f.ops.push(Op::IntPop(*i as u32)),
        ResolvedExpr::RealPop(i) => f.ops.push(Op::RealPop(*i as u32)),
        ResolvedExpr::Time => f.ops.push(Op::Time),
        ResolvedExpr::Dt => f.ops.push(Op::Dt),
        ResolvedExpr::Projected => f.ops.push(Op::Projected),
        ResolvedExpr::TimeFunc(idx) => f.ops.push(Op::TimeFunc(*idx as u32)),
        ResolvedExpr::IntPopSum(indices) => {
            let idx = f.isets.len() as u32;
            f.isets.push(indices.iter().map(|&i| i as u32).collect());
            f.ops.push(Op::IntPopSum(idx));
        }
        ResolvedExpr::MixedPopSum { int_indices, real_indices } => {
            let idx = f.msets.len() as u32;
            f.msets.push(MixedSet {
                int_indices: int_indices.iter().map(|&i| i as u32).collect(),
                real_indices: real_indices.iter().map(|&i| i as u32).collect(),
            });
            f.ops.push(Op::MixedPopSum(idx));
        }
        ResolvedExpr::BinOp { op, left, right } => {
            emit(left, f);
            emit(right, f);
            // Superinstructions for the hot arithmetic; the rest go via apply_bin.
            f.ops.push(match op {
                BinOp::Add => Op::Add,
                BinOp::Sub => Op::Sub,
                BinOp::Mul => Op::Mul,
                BinOp::Div => Op::Div,
                other => Op::BinOther(other.clone()),
            });
        }
        ResolvedExpr::UnOp { op, arg } => {
            emit(arg, f);
            f.ops.push(Op::Un(op.clone()));
        }
        ResolvedExpr::Reduce(terms) => {
            for t in terms {
                emit(t, f);
            }
            f.ops.push(Op::SumN(terms.len() as u32));
        }
        ResolvedExpr::Cond { pred, then_, else_ } => {
            emit(pred, f);
            let jf = f.ops.len();
            f.ops.push(Op::JumpIfFalse { else_: 0, end: 0 }); // backpatched
            emit(then_, f);
            let j = f.ops.len();
            f.ops.push(Op::Jump(0)); // backpatched
            let else_at = f.ops.len() as u32;
            emit(else_, f);
            let end = f.ops.len() as u32;
            f.ops[jf] = Op::JumpIfFalse { else_: else_at, end };
            f.ops[j] = Op::Jump(end);
        }
        ResolvedExpr::UncheckedDim { inner } => emit(inner, f), // transparent
        ResolvedExpr::BindingRef(slot) => f.ops.push(Op::Binding(*slot as u32)),
        // A per-eval binding becomes a dedicated op whose executor arm mirrors
        // `eval_resolved`'s `PerEvalRef` arm (staged read, else on-demand body
        // eval). The body itself is not flattened: the on-demand arm delegates
        // it to `eval_resolved`, which makes the two paths byte-identical
        // without a second tape kind.
        ResolvedExpr::PerEvalRef(slot) => f.ops.push(Op::PerEval(*slot as u32)),
        // TableLookup is delegated as a whole sub-tree to eval_resolved, so the
        // OOB thread-local recording and the per-policy handling exist in one
        // place rather than being reimplemented as opcodes for a rare node.
        ResolvedExpr::TableLookup { .. } => {
            let idx = f.subs.len() as u32;
            f.subs.push(e.clone());
            f.ops.push(Op::Delegate(idx));
        }
        // A basis function appears only in gradient expressions, which the
        // propensity tape never holds; delegated like `ObsColumnRef` below.
        ResolvedExpr::ForcingBasis { .. } => {
            let idx = f.subs.len() as u32;
            f.subs.push(e.clone());
            f.ops.push(Op::Delegate(idx));
        }
        // `ObsColumnRef` reads a per-observation aux value from `ctx.aux` and
        // appears only in likelihood expressions, not in transition rates, so a
        // rate tape does not emit this op. Delegated rather than given a
        // dedicated opcode, which keeps `emit` exhaustive without executor
        // machinery for a node the propensity path does not reach. If it did
        // appear, `Op::Delegate` evaluates the exact `eval_resolved` semantics
        // (aux lookup, 0.0 when absent).
        ResolvedExpr::ObsColumnRef(_) => {
            let idx = f.subs.len() as u32;
            f.subs.push(e.clone());
            f.ops.push(Op::Delegate(idx));
        }
    }
}

/// Symbolically execute the tape's stack effect to find the peak depth. The tape
/// is a postorder tree serialization, so a single linear pass gives a safe upper
/// bound: both arms of a `Cond` net +1 from the same base and are laid out
/// sequentially, so the linear max bounds the true runtime max. Safety (not
/// tightness) is what the pre-sized buffer needs.
fn compute_max_depth(f: &FlatProg) -> u32 {
    let mut depth: i64 = 0;
    let mut max: i64 = 0;
    for op in &f.ops {
        match op {
            Op::Const(_) | Op::Param(_) | Op::IntPop(_) | Op::RealPop(_)
            | Op::Time | Op::Dt | Op::Projected | Op::TimeFunc(_)
            | Op::IntPopSum(_) | Op::MixedPopSum(_)
            | Op::Binding(_) | Op::PerEval(_) | Op::Delegate(_) => depth += 1, // push 1
            Op::Add | Op::Sub | Op::Mul | Op::Div | Op::BinOther(_) => depth -= 1, // pop 2, push 1
            Op::Un(_) => {}                  // pop 1, push 1
            Op::SumN(n) => depth -= *n as i64 - 1, // pop n, push 1
            // Pop the predicate. A NaN predicate is left in place as the
            // condition's value, one slot, as either branch would push.
            Op::JumpIfFalse { .. } => depth -= 1,
            Op::Jump(_) => {}
        }
        if depth > max {
            max = depth;
        }
    }
    // +2 slack guards any off-by-one in the Cond branch accounting.
    (max + 2).max(1) as u32
}

/// Remaining binary ops (everything except + - * /). Returns the same values
/// as `eval_resolved`'s BinOp arm for these operators, without its
/// `eval_stats` counter increments.
#[inline(always)]
fn apply_bin(op: &BinOp, a: f64, b: f64, allow: bool) -> f64 {
    match op {
        // The four superinstruction ops are handled inline and do not reach
        // here; they are listed so the match stays exhaustive.
        BinOp::Add => a + b,
        BinOp::Sub => a - b,
        BinOp::Mul => a * b,
        BinOp::Div => {
            if b == 0.0 {
                degenerate(allow, crate::eval_stats::inc_div_by_zero)
            } else {
                a / b
            }
        }
        BinOp::Pow => {
            let r = a.powf(b);
            if r.is_nan() || r.is_infinite() {
                degenerate(allow, crate::eval_stats::inc_pow_nan_inf)
            } else {
                r
            }
        }
        BinOp::Mod => {
            if b == 0.0 {
                degenerate(allow, crate::eval_stats::inc_div_by_zero)
            } else {
                a.rem_euclid(b)
            }
        }
        // NaN for a NaN operand, as in `eval_resolved` (gh#1382).
        BinOp::Min | BinOp::Max | BinOp::Eq | BinOp::Neq | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge
            if a.is_nan() || b.is_nan() => f64::NAN,
        BinOp::Min => a.min(b),
        BinOp::Max => a.max(b),
        BinOp::Eq => if a == b { 1.0 } else { 0.0 },
        BinOp::Neq => if a != b { 1.0 } else { 0.0 },
        BinOp::Lt => if a < b { 1.0 } else { 0.0 },
        BinOp::Gt => if a > b { 1.0 } else { 0.0 },
        BinOp::Le => if a <= b { 1.0 } else { 0.0 },
        BinOp::Ge => if a >= b { 1.0 } else { 0.0 },
    }
}

#[inline(always)]
fn apply_un(op: &UnOp, a: f64, allow: bool) -> f64 {
    let result = match op {
        UnOp::Neg => -a,
        UnOp::Exp => a.exp(),
        // NaN for an argument outside the domain, so the check below coerces
        // and counts it, as `eval_resolved` does.
        UnOp::Log => if a > 0.0 { a.ln() } else { f64::NAN },
        UnOp::Sqrt => if a >= 0.0 { a.sqrt() } else { f64::NAN },
        UnOp::Abs => a.abs(),
        UnOp::Floor => a.floor(),
        UnOp::Ceil => a.ceil(),
        UnOp::Sin => a.sin(),
        UnOp::Cos => a.cos(),
        UnOp::Tanh => a.tanh(),
    };
    if result.is_nan() {
        degenerate(allow, crate::eval_stats::inc_unop_nan)
    } else {
        result
    }
}

/// Read an integer compartment count as f64, honoring the ODE float override.
#[inline(always)]
fn int_val(ctx: &EvalCtx<'_>, i: usize) -> f64 {
    match ctx.int_float_override {
        Some(fl) => fl[i],
        None => ctx.int_s.counts[i] as f64,
    }
}

/// Total scratch capacity to reserve before a top-level eval, so the buffer
/// never reallocates mid-evaluation (the executor holds a raw pointer across the
/// whole tape). A binding-body eval runs above the caller's frame, so the worst
/// case is the rate's depth plus, for each nesting level, the deepest binding
/// body. Binding nesting is bounded by the binding count (a binding only
/// references earlier ones, so the references form a DAG), so
/// `rate + n_bindings * max_binding` is a safe, loose ceiling.
pub fn scratch_capacity(vm: &FlatVm) -> usize {
    let max_rate = vm.rates.iter().map(|p| p.max_depth as usize).max().unwrap_or(0);
    let max_bind = vm.binding_progs.iter().map(|p| p.max_depth as usize).max().unwrap_or(0);
    max_rate + vm.n_bindings.max(1) * max_bind + 8
}

/// Top-level rate evaluation. `scratch` must have capacity ≥
/// `scratch_capacity(vm)`. The executor holds a raw pointer for the whole eval;
/// capacity is pre-reserved so no realloc occurs.
#[inline]
pub fn eval_flat(
    vm: &FlatVm,
    prog: &FlatProg,
    ctx: &EvalCtx<'_>,
    scratch: &mut Vec<f64>,
    cache: &mut FlatCache,
) -> f64 {
    let allow = ctx.model.eval.allow_degenerate_rates;
    // SAFETY: caller guarantees capacity ≥ scratch_capacity(vm); no op grows the
    // buffer, so the base pointer stays valid for the whole eval. The executor
    // returns the top value and never relies on the buffer's logical len.
    unsafe {
        let buf = scratch.as_mut_ptr();
        run(vm, prog, ctx, allow, buf, 0, cache)
    }
}

/// Bounds-check-free executor over a raw buffer. `base` is the frame's stack
/// base; the tape pushes above it and the result is the single value at `base`
/// on exit.
///
/// SAFETY: `buf` must have ≥ `base + (this frame's depth)` slots available; the
/// top-level caller pre-reserves the global ceiling via `scratch_capacity`.
unsafe fn run(
    vm: &FlatVm,
    prog: &FlatProg,
    ctx: &EvalCtx<'_>,
    allow: bool,
    buf: *mut f64,
    base: usize,
    cache: &mut FlatCache,
) -> f64 {
    let mut sp = base;
    let ops = &prog.ops;
    let mut pc = 0usize;
    let n = ops.len();
    macro_rules! push {
        ($v:expr) => {{
            *buf.add(sp) = $v;
            sp += 1;
        }};
    }
    while pc < n {
        match ops.get_unchecked(pc) {
            Op::Const(v) => push!(*v),
            Op::Param(i) => push!(*ctx.params.get_unchecked(*i as usize)),
            Op::IntPop(i) => push!(int_val(ctx, *i as usize)),
            Op::RealPop(i) => push!(*ctx.real_s.values.get_unchecked(*i as usize)),
            Op::Time => push!(ctx.t),
            Op::Dt => push!(ctx.dt),
            Op::Projected => push!(ctx.projected.unwrap_or(0.0)),
            Op::TimeFunc(idx) => {
                // Apply the same evaluation-time shift as `eval_resolved`'s
                // `TimeFunc` arm (and `propensity::eval_expr`'s), so this path
                // stays byte-identical for lagged forcings.
                let tf = &ctx.model.time_func_cache[*idx as usize];
                let t_eff = match &tf.lag {
                    Some(lag) => ctx.t - eval_resolved(lag, ctx),
                    None => ctx.t,
                };
                let v = tf.value_at(t_eff, ctx);
                push!(v);
            }
            Op::IntPopSum(idx) => {
                let set = prog.isets.get_unchecked(*idx as usize);
                // Seed -0.0 to mirror `Iterator::sum::<f64>()` in
                // eval_resolved (std folds from -0.0, so empty → -0.0 and a
                // lone element keeps its sign-of-zero).
                let mut s = -0.0;
                for &i in set {
                    s += int_val(ctx, i as usize);
                }
                push!(s);
            }
            Op::MixedPopSum(idx) => {
                let set = prog.msets.get_unchecked(*idx as usize);
                // Mirror eval_resolved exactly: two separate partial sums
                // (each seeded -0.0) added as `int_sum + real_sum`. A single
                // continuous fold would regroup the terms and diverge by ULPs
                // (f64 add is non-associative) once both sides are non-empty.
                let mut int_s = -0.0;
                for &i in &set.int_indices {
                    int_s += int_val(ctx, i as usize);
                }
                let mut real_s = -0.0;
                for &i in &set.real_indices {
                    real_s += *ctx.real_s.values.get_unchecked(i as usize);
                }
                push!(int_s + real_s);
            }
            Op::Add => {
                let b = *buf.add(sp - 1);
                let a = *buf.add(sp - 2);
                sp -= 2;
                push!(a + b);
            }
            Op::Sub => {
                let b = *buf.add(sp - 1);
                let a = *buf.add(sp - 2);
                sp -= 2;
                push!(a - b);
            }
            Op::Mul => {
                let b = *buf.add(sp - 1);
                let a = *buf.add(sp - 2);
                sp -= 2;
                push!(a * b);
            }
            Op::Div => {
                let b = *buf.add(sp - 1);
                let a = *buf.add(sp - 2);
                sp -= 2;
                let r = if b == 0.0 {
                    degenerate(allow, crate::eval_stats::inc_div_by_zero)
                } else {
                    a / b
                };
                push!(r);
            }
            Op::BinOther(op) => {
                let b = *buf.add(sp - 1);
                let a = *buf.add(sp - 2);
                sp -= 2;
                push!(apply_bin(op, a, b, allow));
            }
            Op::Un(op) => {
                let a = *buf.add(sp - 1);
                *buf.add(sp - 1) = apply_un(op, a, allow);
            }
            Op::SumN(nn) => {
                let cnt = *nn as usize;
                let at = sp - cnt;
                // Mirror Reduce's `Iterator::sum::<f64>()` (seeds -0.0); an
                // empty Reduce must yield -0.0, not +0.0, for byte-identity.
                let mut s = -0.0f64;
                for k in 0..cnt {
                    s += *buf.add(at + k);
                }
                sp = at;
                push!(s);
            }
            Op::JumpIfFalse { else_, end } => {
                let pred = *buf.add(sp - 1);
                // Matching `eval_resolved`: the then branch for a positive
                // predicate, the else branch for zero or a negative, and NaN
                // for a NaN predicate, so a degenerate operation in it reaches
                // the rate guard (gh#1382). The NaN arm is explicit because
                // `pred <= 0.0` is false for NaN.
                if pred <= 0.0 {
                    sp -= 1;
                    pc = *else_ as usize;
                    continue;
                }
                if pred.is_nan() {
                    *buf.add(sp - 1) = f64::NAN;
                    pc = *end as usize;
                    continue;
                }
                sp -= 1;
            }
            Op::Jump(t) => {
                pc = *t as usize;
                continue;
            }
            Op::Binding(slot) => {
                let s = *slot as usize;
                let v = if cache.active && s < cache.stamp.len() && cache.stamp[s] == cache.gen {
                    cache.hits = cache.hits.wrapping_add(1);
                    cache.val[s]
                } else {
                    let body = &vm.binding_progs[s];
                    // The body runs above this frame, at base `sp`.
                    let r = run(vm, body, ctx, allow, buf, sp, cache);
                    if cache.active && s < cache.val.len() {
                        cache.val[s] = r;
                        cache.stamp[s] = cache.gen;
                    }
                    r
                };
                push!(v);
            }
            Op::PerEval(slot) => {
                // Mirrors both arms of `eval_resolved`'s `PerEvalRef` arm.
                // `Some`: the caller staged the per-eval values for this
                // θ-stable span, so the read is one array index. `None`: nothing
                // was staged, so evaluate the body on demand; `eval_resolved`
                // handles the body's own references to earlier per-eval slots,
                // and does not touch `buf`, so calling it mid-tape is safe (as
                // for `Op::Delegate`). Indexing is bounds-checked, matching
                // `scratch[*slot]` on the resolved path: a staged prefix slice is
                // shorter than the full scratch, so an out-of-range slot must
                // panic, not read past the end.
                let s = *slot as usize;
                let v = match ctx.per_eval {
                    Some(scratch) => scratch[s],
                    None => eval_resolved(&ctx.model.resolved.per_eval_bindings[s], ctx),
                };
                push!(v);
            }
            Op::Delegate(i) => {
                // eval_resolved does not touch `buf`, so it is safe to call
                // mid-tape.
                let v = eval_resolved(prog.subs.get_unchecked(*i as usize), ctx);
                push!(v);
            }
        }
        pc += 1;
    }
    *buf.add(sp - 1)
}

/// Diagnostic: count ops by category across the whole VM (reported by
/// `benches/flat_eval.rs`).
pub fn op_histogram(vm: &FlatVm) -> OpHistogram {
    let mut h = OpHistogram::default();
    let mut tally = |progs: &[FlatProg]| {
        for p in progs {
            for op in &p.ops {
                match op {
                    Op::Add | Op::Sub | Op::Mul | Op::Div => h.superinstr += 1,
                    Op::BinOther(_) => h.bin_other += 1,
                    Op::Delegate(_) => h.delegate += 1,
                    Op::Binding(_) => h.binding += 1,
                    Op::PerEval(_) => h.per_eval += 1,
                    Op::IntPopSum(_) => h.int_pop_sum += 1,
                    Op::MixedPopSum(_) => h.mixed_pop_sum += 1,
                    Op::TimeFunc(_) => h.time_func += 1,
                    Op::Projected => h.projected += 1,
                    _ => h.other += 1,
                }
            }
        }
    };
    tally(&vm.rates);
    tally(&vm.binding_progs);
    h
}

#[derive(Default, Debug)]
pub struct OpHistogram {
    /// Add/Sub/Mul/Div superinstructions.
    pub superinstr: usize,
    /// Remaining binary ops (Pow/Mod/Min/Max/comparisons).
    pub bin_other: usize,
    pub int_pop_sum: usize,
    pub mixed_pop_sum: usize,
    pub time_func: usize,
    pub projected: usize,
    pub binding: usize,
    /// Per-eval binding reads (`Op::PerEval`).
    pub per_eval: usize,
    pub delegate: usize,
    /// Const/Param/Pop/Un/SumN/Jump/etc.
    pub other: usize,
}
