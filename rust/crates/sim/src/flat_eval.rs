//! A flat-bytecode evaluator for transition rates, shared by
//! `propensity::eval_propensities` (chain-binomial, Gillespie) and the ODE
//! derivative path (`ode.rs`), executing the same expressions as the recursive
//! `eval_resolved` tree-walk with less dispatch and cross-rate CSE.
//!
//! A model's `ResolvedExpr` rate trees are compiled once at `CompiledModel::new`
//! (off the hot path) into a `FlatVm`:
//!
//! 1. **Cross-rate structural CSE.** Identical pure subexpressions shared across
//!    transition rates (shared forces of infection, shared forcing lookups,
//!    shared demographic rate terms) are interned into a DAG and promoted to
//!    `cse_progs` slots when they are referenced at least twice in the DAG and
//!    appear unconditionally (outside any `Cond` branch) at least once.
//!    `TableLookup` is never hoisted so per-rate OOB attribution stays exact.
//! 2. **Specialized linear/scalar rate kernels.** After CSE, most transitions in
//!    compartmental models reduce to `factor * IntPop(comp)` (mass-action /
//!    first-order) or a bare scalar. `RateKernel::LinearInt` and
//!    `RateKernel::Scalar` execute directly without entering the stack-machine
//!    loop; general rates fall through to `RateKernel::Tape`.
//! 3. **Full flatten + superinstruction arithmetic.** `IntPopSum`/`MixedPopSum`
//!    become dedicated ops over side-tables; `BindingRef` and `Cse` compile to
//!    their own tapes (`binding_progs`, `cse_progs`); `+ - * /` get dedicated
//!    opcodes; `TableLookup` delegates to `eval_resolved`.
//! 4. **Bounds-check-free stack + `&mut` cache + monotonic forcing hints.**
//!    The executor runs over a pre-sized raw buffer with `get_unchecked`,
//!    threads a generation-stamped `FlatCache` by `&mut` (zero per-op TLS
//!    overhead), and keeps per-forcing bracket hints for O(1) sequential table
//!    lookups.
//!
//! `eval_flat` and the batch path (`eval_all_rates`) must return values
//! bit-identical to `eval_resolved` for every rate, not merely close: f64
//! addition is not associative and `+0.0`/`-0.0` differ in bits, so a regrouped
//! fold or a flipped sum seed would move trajectories.
//! `tests/flat_eval_byte_identity.rs` checks this. The arithmetic below
//! therefore mirrors `eval_resolved`'s operator semantics and must stay in step
//! with it.

use std::collections::HashMap;
use std::sync::atomic::Ordering;

use ir::expr::{BinOp, UnOp};

use crate::propensity::EvalCtx;
use crate::resolved_expr::{degenerate, eval_resolved, ResolvedExpr};

/// A flat opcode. Kept small (tag + payload) so the tape is dense and
/// cache-friendly. Index-list ops (`IntPopSum`/`MixedPopSum`), bindings, CSE
/// slots, and delegated sub-trees carry a `u32` index into a side-table.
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
    /// cached value is pushed; on a miss `FlatVm::binding_progs[slot]` runs.
    Binding(u32),
    /// Cross-rate CSE slot lookup; payload indexes `FlatVm::cse_progs`. On a
    /// hit the cached value is pushed; on a miss (or when cache is inactive)
    /// `FlatVm::cse_progs[slot]` runs.
    Cse(u32),
    /// A per-eval (LICM-hoisted) binding read; payload is the per-eval slot.
    /// Pushes the staged value when the caller lent one (`EvalCtx::per_eval`),
    /// else evaluates the body on demand, as `ResolvedExpr::PerEvalRef` does.
    PerEval(u32),
    /// Push `eval_resolved(&subs[i], ctx)`. Used for `TableLookup`, whose
    /// table-OOB recording lives in `eval_resolved`, and for the nodes a rate
    /// never contains (`ForcingBasis`, `ObsColumnRef`).
    Delegate(u32),
}

/// A scalar rate factor recognized by [`RateKernel`]: O(1) evaluation with no
/// VM stack manipulation.
#[derive(Clone, Copy, Debug)]
pub enum ScalarSource {
    Const(f64),
    Param(u32),
    PerEval(u32),
    Binding(u32),
    Cse(u32),
    TimeFunc(u32),
}

/// Fast per-transition dispatch plan derived from each CSE-rewritten rate.
/// Executes bit-identically to `FlatVm::rates[i]` when the cache is active.
#[derive(Clone, Copy, Debug)]
pub enum RateKernel {
    /// `factor * int_val(comp)` (or `int_val(comp) * factor`; IEEE-754 `f64`
    /// multiplication is bit-for-bit commutative for all finite/infinite values).
    /// `factor_slot` indexes [`FlatVm::linear_factors`].
    LinearInt { factor: ScalarSource, factor_slot: u32, comp: u32 },
    /// Bare scalar rate (`Const`/`Param`/`PerEval`/`Binding`/`Cse`/`TimeFunc`).
    Scalar(ScalarSource),
    /// General bytecode tape at `FlatVm::rates[idx]`.
    Tape(u32),
}

/// Index lists for `MixedPopSum`.
#[derive(Clone, Debug)]
pub struct MixedSet {
    pub int_indices: Vec<u32>,
    pub real_indices: Vec<u32>,
}

/// A compiled rate (or binding/CSE body) op tape plus its side-tables.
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
    /// True iff this tape delegates at least one `TableLookup`, so callers must
    /// clear the thread-local table-OOB record before evaluating it.
    pub has_table_lookup: bool,
}

/// The flat form of a compiled model's rates: one tape per rate, one per
/// binding body, cross-rate CSE prologues, specialized fast-rate kernels, and
/// precomputed scratch sizing. Stored as `ResolvedModel::flat_vm`.
#[derive(Clone, Debug, Default)]
pub struct FlatVm {
    pub rates: Vec<FlatProg>,
    pub binding_progs: Vec<FlatProg>,
    pub n_bindings: usize,
    /// Cross-rate CSE slot bodies in bottom-up topological order (slot `s` only
    /// references CSE slots `< s`). Evaluated once per state+time in batch mode.
    pub cse_progs: Vec<FlatProg>,
    /// For each CSE slot `s`, `(unconditional_tree_uses - 1)`: how many extra
    /// times this slot would have been evaluated across unconditional rate
    /// expressions without CSE. Used on the cold degenerate path under
    /// `allow_degenerate_rates` to preserve exact `eval_stats` counts.
    pub cse_extra_uses: Vec<u32>,
    /// True iff `cse_progs[s]` contains an op that can produce a degenerate
    /// result (`Div`, `Mod`, `Pow`, `Log`, `Sqrt`, `Sin`, `Cos`, `Tanh`).
    pub cse_can_degenerate: Vec<bool>,
    /// Sum of `cse_extra_uses` across all CSE slots (cache reuse credit per
    /// batch evaluation when the cache is active).
    pub cse_hit_credit: u64,
    /// Specialized per-transition execution kernels (same length as `rates`).
    pub fast_rates: Vec<RateKernel>,
    /// Deduplicated scalar factors referenced by [`RateKernel::LinearInt`],
    /// evaluated once per stage into a flat slice by the ODE fast path.
    pub linear_factors: Vec<ScalarSource>,
    /// Precomputed ceiling for the executor scratch buffer (avoids an O(n_tr)
    /// scan on every propensity evaluation).
    pub scratch_capacity: usize,
}

/// Generation-stamped binding + CSE cache and monotonic forcing lookup hints,
/// threaded by `&mut` through the executor. When `active` is false every
/// binding and CSE slot runs its body on demand, giving the same value as a hit.
pub struct FlatCache {
    val: Vec<f64>,
    stamp: Vec<u32>,
    cse_val: Vec<f64>,
    cse_stamp: Vec<u32>,
    tf_hints: Vec<usize>,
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
        FlatCache {
            val: vec![0.0; n_bindings],
            stamp: vec![0; n_bindings],
            cse_val: Vec::new(),
            cse_stamp: Vec::new(),
            tf_hints: Vec::new(),
            gen: 0,
            active: false,
            hits: 0,
        }
    }

    /// Size the cache for `vm` and `n_time_funcs`, reallocating only when any
    /// dimension differs (e.g. first use or a model swap on this thread).
    #[inline]
    pub fn ensure_sized(&mut self, n_bindings: usize, n_cse: usize, n_time_funcs: usize) {
        if self.val.len() != n_bindings {
            self.val = vec![0.0; n_bindings];
            self.stamp = vec![0; n_bindings];
            self.gen = 0;
        }
        if self.cse_val.len() != n_cse {
            self.cse_val = vec![0.0; n_cse];
            self.cse_stamp = vec![0; n_cse];
            self.gen = 0;
        }
        if self.tf_hints.len() != n_time_funcs {
            self.tf_hints = vec![0; n_time_funcs];
        }
    }

    /// Run the next propensity-vector evaluation with the cache off, so every
    /// binding and CSE slot is recomputed on demand. `CAMDL_NO_BINDING_CACHE`
    /// and the A/B gate's `set_binding_cache_disabled(true)` land here.
    #[inline]
    pub fn deactivate(&mut self) {
        self.active = false;
    }

    /// Read and reset this cache's lifetime hit count.
    pub fn take_hits(&mut self) -> u64 {
        std::mem::take(&mut self.hits)
    }

    /// Merge hits from a workspace-local cache into this thread-local tally.
    #[inline]
    pub(crate) fn add_hits(&mut self, n: u64) {
        self.hits = self.hits.wrapping_add(n);
    }

    /// True iff this cache is sized for exactly `n` bindings.
    #[inline]
    pub fn is_sized(&self, n: usize) -> bool {
        self.val.len() == n
    }

    /// Activate the cache for one propensity-vector evaluation: bump the
    /// generation (invalidating the prior state's cached values) and mark active.
    #[inline]
    pub fn activate(&mut self) {
        let n = self.val.len();
        if self.stamp.len() != n {
            self.stamp = vec![0; n];
            self.gen = 0;
        }
        let nc = self.cse_val.len();
        if self.cse_stamp.len() != nc {
            self.cse_stamp = vec![0; nc];
            self.gen = 0;
        }
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            // Generation wrapped: clear stamps so no stale slot aliases gen 0.
            self.stamp.fill(0);
            self.cse_stamp.fill(0);
            self.gen = 1;
        }
        self.active = true;
    }
}

/// Degenerate-op counters recorded inside a single CSE slot evaluation when
/// `allow_degenerate_rates == true` (used only on the cold degenerate path).
#[derive(Default, Clone, Copy)]
struct DegenDelta {
    div0: u32,
    pow: u32,
    unop: u32,
}

impl DegenDelta {
    #[inline(always)]
    fn any(&self) -> bool {
        (self.div0 | self.pow | self.unop) != 0
    }
}

// ── Cross-rate structural CSE ────────────────────────────────────────────────

fn bin_op_key(op: &BinOp) -> u8 {
    match op {
        BinOp::Add => 0,
        BinOp::Sub => 1,
        BinOp::Mul => 2,
        BinOp::Div => 3,
        BinOp::Pow => 4,
        BinOp::Mod => 5,
        BinOp::Min => 6,
        BinOp::Max => 7,
        BinOp::Eq => 8,
        BinOp::Neq => 9,
        BinOp::Lt => 10,
        BinOp::Gt => 11,
        BinOp::Le => 12,
        BinOp::Ge => 13,
    }
}

fn un_op_key(op: &UnOp) -> u8 {
    match op {
        UnOp::Neg => 0,
        UnOp::Exp => 1,
        UnOp::Log => 2,
        UnOp::Sqrt => 3,
        UnOp::Abs => 4,
        UnOp::Floor => 5,
        UnOp::Ceil => 6,
        UnOp::Sin => 7,
        UnOp::Cos => 8,
        UnOp::Tanh => 9,
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum InternKey {
    Const(u64),
    Param(usize),
    IntPop(usize),
    RealPop(usize),
    IntPopSum(Vec<usize>),
    MixedPopSum(Vec<usize>, Vec<usize>),
    Time,
    Dt,
    Projected,
    TimeFunc(usize),
    BinOp(u8, u32, u32),
    UnOp(u8, u32),
    Cond(u32, u32, u32),
    Reduce(Vec<u32>),
    BindingRef(usize),
    PerEvalRef(usize),
    /// Non-internable nodes (`TableLookup`, `ForcingBasis`, `ObsColumnRef`):
    /// unique id prevents sharing or hoisting.
    Unique(u32),
}

struct InternNode<'a> {
    expr: &'a ResolvedExpr,
    children: Vec<u32>,
    /// True iff this node or any descendant is `Unique` (table/basis/aux).
    has_unique: bool,
    /// True iff promoting this node saves work (`TimeFunc`, sums, compound ops).
    hoistable_kind: bool,
    /// Number of times this subtree occurs unconditionally across all rates.
    uncond_tree_uses: u32,
}

struct CseBuilder<'a> {
    map: HashMap<InternKey, u32>,
    nodes: Vec<InternNode<'a>>,
    next_unique: u32,
}

impl<'a> CseBuilder<'a> {
    fn new() -> Self {
        CseBuilder { map: HashMap::new(), nodes: Vec::new(), next_unique: 0 }
    }

    fn intern(&mut self, expr: &'a ResolvedExpr, in_cond: bool) -> u32 {
        // Unwrap transparent dimensional escape so `unchecked(x)` shares with `x`.
        if let ResolvedExpr::UncheckedDim { inner } = expr {
            return self.intern(inner, in_cond);
        }
        let (key, children, has_unique, hoistable_kind) = match expr {
            ResolvedExpr::Const(v) => (InternKey::Const(v.to_bits()), Vec::new(), false, false),
            ResolvedExpr::Param(i) => (InternKey::Param(*i), Vec::new(), false, false),
            ResolvedExpr::IntPop(i) => (InternKey::IntPop(*i), Vec::new(), false, false),
            ResolvedExpr::RealPop(i) => (InternKey::RealPop(*i), Vec::new(), false, false),
            ResolvedExpr::IntPopSum(is) => (InternKey::IntPopSum(is.clone()), Vec::new(), false, true),
            ResolvedExpr::MixedPopSum { int_indices, real_indices } => (
                InternKey::MixedPopSum(int_indices.clone(), real_indices.clone()),
                Vec::new(),
                false,
                true,
            ),
            ResolvedExpr::Time => (InternKey::Time, Vec::new(), false, false),
            ResolvedExpr::Dt => (InternKey::Dt, Vec::new(), false, false),
            ResolvedExpr::Projected => (InternKey::Projected, Vec::new(), false, false),
            ResolvedExpr::TimeFunc(i) => (InternKey::TimeFunc(*i), Vec::new(), false, true),
            ResolvedExpr::BindingRef(i) => (InternKey::BindingRef(*i), Vec::new(), false, false),
            ResolvedExpr::PerEvalRef(i) => (InternKey::PerEvalRef(*i), Vec::new(), false, false),
            ResolvedExpr::BinOp { op, left, right } => {
                let l = self.intern(left, in_cond);
                let r = self.intern(right, in_cond);
                let hu = self.nodes[l as usize].has_unique || self.nodes[r as usize].has_unique;
                (InternKey::BinOp(bin_op_key(op), l, r), vec![l, r], hu, true)
            }
            ResolvedExpr::UnOp { op, arg } => {
                let a = self.intern(arg, in_cond);
                let hu = self.nodes[a as usize].has_unique;
                (InternKey::UnOp(un_op_key(op), a), vec![a], hu, true)
            }
            ResolvedExpr::Cond { pred, then_, else_ } => {
                // `pred` is evaluated whenever the `Cond` itself is; `then_`
                // and `else_` are conditional (may not be taken).
                let p = self.intern(pred, in_cond);
                let t = self.intern(then_, true);
                let e = self.intern(else_, true);
                let hu = self.nodes[p as usize].has_unique
                    || self.nodes[t as usize].has_unique
                    || self.nodes[e as usize].has_unique;
                (InternKey::Cond(p, t, e), vec![p, t, e], hu, true)
            }
            ResolvedExpr::Reduce(terms) => {
                let mut cs = Vec::with_capacity(terms.len());
                let mut hu = false;
                for term in terms {
                    let c = self.intern(term, in_cond);
                    hu |= self.nodes[c as usize].has_unique;
                    cs.push(c);
                }
                (InternKey::Reduce(cs.clone()), cs, hu, true)
            }
            ResolvedExpr::TableLookup { .. }
            | ResolvedExpr::ForcingBasis { .. }
            | ResolvedExpr::ObsColumnRef(_) => {
                let u = self.next_unique;
                self.next_unique += 1;
                (InternKey::Unique(u), Vec::new(), true, false)
            }
            ResolvedExpr::ObsFlowRef(_) => {
                unreachable!("ObsFlowRef is observation-only and must never enter flat_eval")
            }
            ResolvedExpr::UncheckedDim { .. } => unreachable!("handled above"),
        };

        let id = if let Some(&existing) = self.map.get(&key) {
            existing
        } else {
            let id = self.nodes.len() as u32;
            self.nodes.push(InternNode {
                expr,
                children,
                has_unique,
                hoistable_kind,
                uncond_tree_uses: 0,
            });
            self.map.insert(key, id);
            id
        };
        if !in_cond {
            self.nodes[id as usize].uncond_tree_uses =
                self.nodes[id as usize].uncond_tree_uses.saturating_add(1);
        }
        id
    }
}

/// Emit node `id` from the interned DAG into `f`, replacing any promoted
/// descendant (never `id` itself when `skip_root` is true) with `Op::Cse`.
fn emit_dag(
    id: u32,
    skip_root: bool,
    nodes: &[InternNode<'_>],
    cse_slot: &[Option<u32>],
    f: &mut FlatProg,
) {
    if !skip_root {
        if let Some(slot) = cse_slot[id as usize] {
            f.ops.push(Op::Cse(slot));
            return;
        }
    }
    let node = &nodes[id as usize];
    match node.expr {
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
        ResolvedExpr::BinOp { op, .. } => {
            emit_dag(node.children[0], false, nodes, cse_slot, f);
            emit_dag(node.children[1], false, nodes, cse_slot, f);
            f.ops.push(match op {
                BinOp::Add => Op::Add,
                BinOp::Sub => Op::Sub,
                BinOp::Mul => Op::Mul,
                BinOp::Div => Op::Div,
                other => Op::BinOther(other.clone()),
            });
        }
        ResolvedExpr::UnOp { op, .. } => {
            emit_dag(node.children[0], false, nodes, cse_slot, f);
            f.ops.push(Op::Un(op.clone()));
        }
        ResolvedExpr::Reduce(_) => {
            for &c in &node.children {
                emit_dag(c, false, nodes, cse_slot, f);
            }
            f.ops.push(Op::SumN(node.children.len() as u32));
        }
        ResolvedExpr::Cond { .. } => {
            emit_dag(node.children[0], false, nodes, cse_slot, f);
            let jf = f.ops.len();
            f.ops.push(Op::JumpIfFalse { else_: 0, end: 0 });
            emit_dag(node.children[1], false, nodes, cse_slot, f);
            let j = f.ops.len();
            f.ops.push(Op::Jump(0));
            let else_at = f.ops.len() as u32;
            emit_dag(node.children[2], false, nodes, cse_slot, f);
            let end = f.ops.len() as u32;
            f.ops[jf] = Op::JumpIfFalse { else_: else_at, end };
            f.ops[j] = Op::Jump(end);
        }
        ResolvedExpr::BindingRef(slot) => f.ops.push(Op::Binding(*slot as u32)),
        ResolvedExpr::PerEvalRef(slot) => f.ops.push(Op::PerEval(*slot as u32)),
        ResolvedExpr::TableLookup { .. } => {
            let idx = f.subs.len() as u32;
            f.subs.push(node.expr.clone());
            f.has_table_lookup = true;
            f.ops.push(Op::Delegate(idx));
        }
        ResolvedExpr::ForcingBasis { .. } | ResolvedExpr::ObsColumnRef(_) => {
            let idx = f.subs.len() as u32;
            f.subs.push(node.expr.clone());
            f.ops.push(Op::Delegate(idx));
        }
        ResolvedExpr::ObsFlowRef(_) => {
            unreachable!("ObsFlowRef is observation-only and must never enter flat_eval")
        }
        ResolvedExpr::UncheckedDim { .. } => unreachable!("unwrapped during intern"),
    }
}

fn prog_can_degenerate(prog: &FlatProg) -> bool {
    prog.ops.iter().any(|op| {
        matches!(
            op,
            Op::Div
                | Op::BinOther(BinOp::Mod | BinOp::Pow)
                | Op::Un(UnOp::Log | UnOp::Sqrt | UnOp::Sin | UnOp::Cos | UnOp::Tanh)
        )
    })
}

fn as_scalar_source(id: u32, nodes: &[InternNode<'_>], cse_slot: &[Option<u32>]) -> Option<ScalarSource> {
    if let Some(s) = cse_slot[id as usize] {
        return Some(ScalarSource::Cse(s));
    }
    match nodes[id as usize].expr {
        ResolvedExpr::Const(v) => Some(ScalarSource::Const(*v)),
        ResolvedExpr::Param(i) => Some(ScalarSource::Param(*i as u32)),
        ResolvedExpr::PerEvalRef(i) => Some(ScalarSource::PerEval(*i as u32)),
        ResolvedExpr::BindingRef(i) => Some(ScalarSource::Binding(*i as u32)),
        ResolvedExpr::TimeFunc(i) => Some(ScalarSource::TimeFunc(*i as u32)),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum ScalarSourceKey {
    Const(u64),
    Param(u32),
    PerEval(u32),
    Binding(u32),
    Cse(u32),
    TimeFunc(u32),
}

fn scalar_source_key(src: ScalarSource) -> ScalarSourceKey {
    match src {
        ScalarSource::Const(v) => ScalarSourceKey::Const(v.to_bits()),
        ScalarSource::Param(i) => ScalarSourceKey::Param(i),
        ScalarSource::PerEval(i) => ScalarSourceKey::PerEval(i),
        ScalarSource::Binding(i) => ScalarSourceKey::Binding(i),
        ScalarSource::Cse(i) => ScalarSourceKey::Cse(i),
        ScalarSource::TimeFunc(i) => ScalarSourceKey::TimeFunc(i),
    }
}

fn intern_linear_factor(
    src: ScalarSource,
    map: &mut HashMap<ScalarSourceKey, u32>,
    out: &mut Vec<ScalarSource>,
) -> u32 {
    let key = scalar_source_key(src);
    if let Some(&slot) = map.get(&key) {
        slot
    } else {
        let slot = out.len() as u32;
        out.push(src);
        map.insert(key, slot);
        slot
    }
}

fn classify_rate_kernel(
    rate_idx: usize,
    root_id: u32,
    nodes: &[InternNode<'_>],
    cse_slot: &[Option<u32>],
    factor_map: &mut HashMap<ScalarSourceKey, u32>,
    linear_factors: &mut Vec<ScalarSource>,
) -> RateKernel {
    if let Some(src) = as_scalar_source(root_id, nodes, cse_slot) {
        return RateKernel::Scalar(src);
    }
    let node = &nodes[root_id as usize];
    if let ResolvedExpr::BinOp { op: BinOp::Mul, .. } = node.expr {
        let l = node.children[0];
        let r = node.children[1];
        if let (Some(factor), ResolvedExpr::IntPop(comp)) =
            (as_scalar_source(l, nodes, cse_slot), nodes[r as usize].expr)
        {
            if cse_slot[r as usize].is_none() {
                let factor_slot = intern_linear_factor(factor, factor_map, linear_factors);
                return RateKernel::LinearInt { factor, factor_slot, comp: *comp as u32 };
            }
        }
        if let (ResolvedExpr::IntPop(comp), Some(factor)) =
            (nodes[l as usize].expr, as_scalar_source(r, nodes, cse_slot))
        {
            if cse_slot[l as usize].is_none() {
                let factor_slot = intern_linear_factor(factor, factor_map, linear_factors);
                return RateKernel::LinearInt { factor, factor_slot, comp: *comp as u32 };
            }
        }
    }
    RateKernel::Tape(rate_idx as u32)
}

/// Compile a single `ResolvedExpr` tree into a flat tape (without cross-rate CSE).
pub fn flatten(e: &ResolvedExpr) -> FlatProg {
    let mut f = FlatProg::default();
    emit(e, &mut f);
    f.max_depth = compute_max_depth(&f);
    f
}

/// Build the full `FlatVm` from a compiled model's resolved rates and bindings,
/// discovering cross-rate common subexpressions and classifying fast rate kernels.
pub fn build(rates: &[ResolvedExpr], bindings: &[ResolvedExpr]) -> FlatVm {
    let binding_progs: Vec<FlatProg> = bindings.iter().map(flatten).collect();

    // 1. Intern every rate subtree into a structural DAG.
    let mut builder = CseBuilder::new();
    let root_ids: Vec<u32> = rates.iter().map(|r| builder.intern(r, false)).collect();
    let n_nodes = builder.nodes.len();

    // 2. Count distinct parent uses in the deduplicated DAG + rate roots.
    // A node with `dag_uses >= 2` is shared across distinct parents (or twice
    // within one parent) — this performs maximal CSE without emitting redundant
    // intermediate slots for subexpressions used only inside one larger CSE slot.
    let mut dag_uses = vec![0u32; n_nodes];
    for node in &builder.nodes {
        for &c in &node.children {
            dag_uses[c as usize] = dag_uses[c as usize].saturating_add(1);
        }
    }
    for &r in &root_ids {
        dag_uses[r as usize] = dag_uses[r as usize].saturating_add(1);
    }

    // 3. Assign CSE slots in bottom-up topological order (intern order guarantees
    // every child has a smaller id than its parent).
    let mut cse_slot: Vec<Option<u32>> = vec![None; n_nodes];
    let mut cse_nodes: Vec<u32> = Vec::new();
    for id in 0..n_nodes {
        let node = &builder.nodes[id];
        if node.hoistable_kind
            && !node.has_unique
            && node.uncond_tree_uses >= 1
            && dag_uses[id] >= 2
        {
            let slot = cse_nodes.len() as u32;
            cse_slot[id] = Some(slot);
            cse_nodes.push(id as u32);
        }
    }

    // 4. Lower CSE prologues, rate tapes, and fast rate kernels.
    let mut cse_progs = Vec::with_capacity(cse_nodes.len());
    let mut cse_extra_uses = Vec::with_capacity(cse_nodes.len());
    let mut cse_can_degenerate = Vec::with_capacity(cse_nodes.len());
    let mut cse_hit_credit = 0u64;
    for &nid in &cse_nodes {
        let mut prog = FlatProg::default();
        emit_dag(nid, true, &builder.nodes, &cse_slot, &mut prog);
        prog.max_depth = compute_max_depth(&prog);
        let can_degen = prog_can_degenerate(&prog);
        let extra = builder.nodes[nid as usize].uncond_tree_uses.saturating_sub(1);
        cse_hit_credit = cse_hit_credit.wrapping_add(extra as u64);
        cse_progs.push(prog);
        cse_extra_uses.push(extra);
        cse_can_degenerate.push(can_degen);
    }

    let mut compiled_rates = Vec::with_capacity(rates.len());
    let mut fast_rates = Vec::with_capacity(rates.len());
    let mut factor_map = HashMap::new();
    let mut linear_factors = Vec::new();
    for (i, &root_id) in root_ids.iter().enumerate() {
        let mut prog = FlatProg::default();
        emit_dag(root_id, false, &builder.nodes, &cse_slot, &mut prog);
        prog.max_depth = compute_max_depth(&prog);
        fast_rates.push(classify_rate_kernel(
            i, root_id, &builder.nodes, &cse_slot, &mut factor_map, &mut linear_factors,
        ));
        compiled_rates.push(prog);
    }

    let mut vm = FlatVm {
        rates: compiled_rates,
        binding_progs,
        n_bindings: bindings.len(),
        cse_progs,
        cse_extra_uses,
        cse_can_degenerate,
        cse_hit_credit,
        fast_rates,
        linear_factors,
        scratch_capacity: 0,
    };
    vm.scratch_capacity = compute_scratch_capacity(&vm);
    vm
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
            f.ops.push(Op::JumpIfFalse { else_: 0, end: 0 });
            emit(then_, f);
            let j = f.ops.len();
            f.ops.push(Op::Jump(0));
            let else_at = f.ops.len() as u32;
            emit(else_, f);
            let end = f.ops.len() as u32;
            f.ops[jf] = Op::JumpIfFalse { else_: else_at, end };
            f.ops[j] = Op::Jump(end);
        }
        ResolvedExpr::UncheckedDim { inner } => emit(inner, f),
        ResolvedExpr::BindingRef(slot) => f.ops.push(Op::Binding(*slot as u32)),
        ResolvedExpr::PerEvalRef(slot) => f.ops.push(Op::PerEval(*slot as u32)),
        ResolvedExpr::TableLookup { .. } => {
            let idx = f.subs.len() as u32;
            f.subs.push(e.clone());
            f.has_table_lookup = true;
            f.ops.push(Op::Delegate(idx));
        }
        ResolvedExpr::ForcingBasis { .. } | ResolvedExpr::ObsColumnRef(_) => {
            let idx = f.subs.len() as u32;
            f.subs.push(e.clone());
            f.ops.push(Op::Delegate(idx));
        }
        ResolvedExpr::ObsFlowRef(_) => {
            unreachable!("ObsFlowRef is observation-only and must never enter flat_eval")
        }
    }
}

/// Symbolically execute the tape's stack effect to find the peak depth.
fn compute_max_depth(f: &FlatProg) -> u32 {
    let mut depth: i64 = 0;
    let mut max: i64 = 0;
    for op in &f.ops {
        match op {
            Op::Const(_) | Op::Param(_) | Op::IntPop(_) | Op::RealPop(_)
            | Op::Time | Op::Dt | Op::Projected | Op::TimeFunc(_)
            | Op::IntPopSum(_) | Op::MixedPopSum(_)
            | Op::Binding(_) | Op::Cse(_) | Op::PerEval(_) | Op::Delegate(_) => depth += 1,
            Op::Add | Op::Sub | Op::Mul | Op::Div | Op::BinOther(_) => depth -= 1,
            Op::Un(_) => {}
            Op::SumN(n) => depth -= *n as i64 - 1,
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

/// Compute the exact peak stack depth across nested CSE + binding calls (via
/// bottom-up DAG DP so even thousands of CSE slots keep scratch compact).
fn compute_scratch_capacity(vm: &FlatVm) -> usize {
    // Bindings are topologically ordered (slot i references only < i).
    let mut bind_need = vec![0usize; vm.binding_progs.len()];
    for (i, p) in vm.binding_progs.iter().enumerate() {
        let mut child_max = 0usize;
        for op in &p.ops {
            if let Op::Binding(s) = op {
                child_max = child_max.max(bind_need.get(*s as usize).copied().unwrap_or(0));
            }
        }
        bind_need[i] = p.max_depth as usize + child_max;
    }
    // CSE slots are topologically ordered (slot i references only CSE < i, plus bindings).
    let mut cse_need = vec![0usize; vm.cse_progs.len()];
    for (i, p) in vm.cse_progs.iter().enumerate() {
        let mut child_max = 0usize;
        for op in &p.ops {
            match op {
                Op::Cse(s) => child_max = child_max.max(cse_need.get(*s as usize).copied().unwrap_or(0)),
                Op::Binding(s) => child_max = child_max.max(bind_need.get(*s as usize).copied().unwrap_or(0)),
                _ => {}
            }
        }
        cse_need[i] = p.max_depth as usize + child_max;
    }
    let mut peak = cse_need.iter().copied().max().unwrap_or(0);
    for p in &vm.rates {
        let mut child_max = 0usize;
        for op in &p.ops {
            match op {
                Op::Cse(s) => child_max = child_max.max(cse_need.get(*s as usize).copied().unwrap_or(0)),
                Op::Binding(s) => child_max = child_max.max(bind_need.get(*s as usize).copied().unwrap_or(0)),
                _ => {}
            }
        }
        peak = peak.max(p.max_depth as usize + child_max);
    }
    peak + 8
}

/// Total scratch capacity to reserve before a top-level eval, so the buffer
/// never reallocates mid-evaluation (the executor holds a raw pointer across the
/// whole tape).
#[inline]
pub fn scratch_capacity(vm: &FlatVm) -> usize {
    if vm.scratch_capacity > 0 {
        vm.scratch_capacity
    } else {
        compute_scratch_capacity(vm)
    }
}

/// Remaining binary ops (everything except + - * /).
#[inline(always)]
fn apply_bin<const TRACK_DEGEN: bool>(
    op: &BinOp,
    a: f64,
    b: f64,
    allow: bool,
    degen: &mut DegenDelta,
) -> f64 {
    match op {
        BinOp::Add => a + b,
        BinOp::Sub => a - b,
        BinOp::Mul => a * b,
        BinOp::Div => {
            if b == 0.0 {
                if TRACK_DEGEN { degen.div0 += 1; }
                degenerate(allow, crate::eval_stats::inc_div_by_zero)
            } else {
                a / b
            }
        }
        BinOp::Pow => {
            let r = a.powf(b);
            if r.is_nan() || r.is_infinite() {
                if TRACK_DEGEN { degen.pow += 1; }
                degenerate(allow, crate::eval_stats::inc_pow_nan_inf)
            } else {
                r
            }
        }
        BinOp::Mod => {
            if b == 0.0 {
                if TRACK_DEGEN { degen.div0 += 1; }
                degenerate(allow, crate::eval_stats::inc_div_by_zero)
            } else {
                a.rem_euclid(b)
            }
        }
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
fn apply_un<const TRACK_DEGEN: bool>(
    op: &UnOp,
    a: f64,
    allow: bool,
    degen: &mut DegenDelta,
) -> f64 {
    let result = match op {
        UnOp::Neg => -a,
        UnOp::Exp => a.exp(),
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
        if TRACK_DEGEN { degen.unop += 1; }
        degenerate(allow, crate::eval_stats::inc_unop_nan)
    } else {
        result
    }
}

/// Read an integer compartment count as f64, honoring the ODE float override.
#[inline(always)]
fn int_val(ctx: &EvalCtx<'_>, i: usize) -> f64 {
    match ctx.int_float_override {
        Some(fl) => unsafe { *fl.get_unchecked(i) },
        None => unsafe { *ctx.int_s.counts.get_unchecked(i) as f64 },
    }
}

#[inline(always)]
fn eval_time_func(idx: usize, ctx: &EvalCtx<'_>, tf_hints: &mut [usize]) -> f64 {
    let tf = &ctx.model.time_func_cache[idx];
    let t_eff = match &tf.lag {
        Some(lag) => ctx.t - eval_resolved(lag, ctx),
        None => ctx.t,
    };
    if let Some(hint) = tf_hints.get_mut(idx) {
        tf.value_at_hinted(t_eff, ctx, hint)
    } else {
        tf.value_at(t_eff, ctx)
    }
}

/// Top-level single-rate evaluation. `scratch` must have capacity ≥
/// `scratch_capacity(vm)`.
#[inline]
pub fn eval_flat(
    vm: &FlatVm,
    prog: &FlatProg,
    ctx: &EvalCtx<'_>,
    scratch: &mut Vec<f64>,
    cache: &mut FlatCache,
) -> f64 {
    let allow = ctx.model.eval.allow_degenerate_rates;
    let mut degen = DegenDelta::default();
    // SAFETY: caller guarantees capacity ≥ scratch_capacity(vm); no op grows the
    // buffer, so the base pointer stays valid for the whole eval.
    unsafe {
        let buf = scratch.as_mut_ptr();
        run::<false>(vm, prog, ctx, allow, buf, 0, cache, &mut degen)
    }
}

/// Evaluate all cross-rate CSE slots once at the start of a state+time
/// evaluation (`cache.active` must be true and `cache` sized via `ensure_sized`).
#[inline]
pub(crate) fn prepare_cse(
    vm: &FlatVm,
    ctx: &EvalCtx<'_>,
    scratch: &mut Vec<f64>,
    cache: &mut FlatCache,
) {
    if vm.cse_progs.is_empty() {
        return;
    }
    let allow = ctx.model.eval.allow_degenerate_rates;
    let buf = scratch.as_mut_ptr();
    let gen = cache.gen;
    if !allow {
        let mut degen = DegenDelta::default();
        for s in 0..vm.cse_progs.len() {
            // SAFETY: caller reserved `scratch_capacity(vm)`.
            let v = unsafe {
                run::<false>(vm, vm.cse_progs.get_unchecked(s), ctx, false, buf, 0, cache, &mut degen)
            };
            unsafe {
                *cache.cse_val.get_unchecked_mut(s) = v;
                *cache.cse_stamp.get_unchecked_mut(s) = gen;
            }
        }
    } else {
        for s in 0..vm.cse_progs.len() {
            let v = if vm.cse_can_degenerate[s] {
                let mut degen = DegenDelta::default();
                let v = unsafe {
                    run::<true>(vm, vm.cse_progs.get_unchecked(s), ctx, true, buf, 0, cache, &mut degen)
                };
                if degen.any() {
                    let extra = vm.cse_extra_uses[s] as u64;
                    if extra > 0 {
                        if degen.div0 > 0 {
                            crate::eval_stats::DIV_BY_ZERO.fetch_add(degen.div0 as u64 * extra, Ordering::Relaxed);
                        }
                        if degen.pow > 0 {
                            crate::eval_stats::POW_NAN_INF.fetch_add(degen.pow as u64 * extra, Ordering::Relaxed);
                        }
                        if degen.unop > 0 {
                            crate::eval_stats::UNOP_NAN.fetch_add(degen.unop as u64 * extra, Ordering::Relaxed);
                        }
                    }
                }
                v
            } else {
                let mut degen = DegenDelta::default();
                unsafe {
                    run::<false>(vm, vm.cse_progs.get_unchecked(s), ctx, true, buf, 0, cache, &mut degen)
                }
            };
            unsafe {
                *cache.cse_val.get_unchecked_mut(s) = v;
                *cache.cse_stamp.get_unchecked_mut(s) = gen;
            }
        }
    }
    cache.hits = cache.hits.wrapping_add(vm.cse_hit_credit);
}

#[inline(always)]
unsafe fn eval_scalar_cached(
    src: ScalarSource,
    vm: &FlatVm,
    ctx: &EvalCtx<'_>,
    allow: bool,
    buf: *mut f64,
    cache: &mut FlatCache,
) -> f64 {
    match src {
        ScalarSource::Cse(s) => *cache.cse_val.get_unchecked(s as usize),
        ScalarSource::Param(i) => *ctx.params.get_unchecked(i as usize),
        ScalarSource::PerEval(s) => match ctx.per_eval {
            Some(pe) => pe[s as usize],
            None => eval_resolved(&ctx.model.resolved.per_eval_bindings[s as usize], ctx),
        },
        ScalarSource::Const(v) => v,
        ScalarSource::Binding(slot) => {
            let s = slot as usize;
            if *cache.stamp.get_unchecked(s) == cache.gen {
                cache.hits = cache.hits.wrapping_add(1);
                *cache.val.get_unchecked(s)
            } else {
                let mut degen = DegenDelta::default();
                let r = run::<false>(vm, vm.binding_progs.get_unchecked(s), ctx, allow, buf, 0, cache, &mut degen);
                *cache.val.get_unchecked_mut(s) = r;
                *cache.stamp.get_unchecked_mut(s) = cache.gen;
                r
            }
        }
        ScalarSource::TimeFunc(idx) => eval_time_func(idx as usize, ctx, &mut cache.tf_hints),
    }
}

/// Evaluate all deduplicated linear-rate factors once per stage into `out`,
/// returning `(all_nonneg_finite, max_factor)` so callers can prove every
/// `factor * x` multiplication is finite and non-negative in O(n_factors).
#[inline]
pub(crate) fn eval_linear_factors(
    vm: &FlatVm,
    ctx: &EvalCtx<'_>,
    scratch: &mut Vec<f64>,
    cache: &mut FlatCache,
    out: &mut [f64],
) -> (bool, f64) {
    let allow = ctx.model.eval.allow_degenerate_rates;
    let buf = scratch.as_mut_ptr();
    let mut all_ok = true;
    let mut max_f = 0.0_f64;
    for (k, &src) in vm.linear_factors.iter().enumerate() {
        let v = unsafe { eval_scalar_cached(src, vm, ctx, allow, buf, cache) };
        unsafe { *out.get_unchecked_mut(k) = v; }
        if v.is_finite() && v >= 0.0 {
            if v > max_f { max_f = v; }
        } else {
            all_ok = false;
        }
    }
    (all_ok, max_f)
}

/// Evaluate transition `i`'s rate using its fast kernel when `cache.active` is
/// true and `prepare_cse` has been called for the current state+time.
#[inline(always)]
pub(crate) fn eval_rate_prepared(
    vm: &FlatVm,
    rate_idx: usize,
    ctx: &EvalCtx<'_>,
    scratch: &mut Vec<f64>,
    cache: &mut FlatCache,
) -> f64 {
    let allow = ctx.model.eval.allow_degenerate_rates;
    let buf = scratch.as_mut_ptr();
    unsafe {
        match *vm.fast_rates.get_unchecked(rate_idx) {
            RateKernel::LinearInt { factor, comp, .. } => {
                let f = eval_scalar_cached(factor, vm, ctx, allow, buf, cache);
                f * int_val(ctx, comp as usize)
            }
            RateKernel::Scalar(src) => eval_scalar_cached(src, vm, ctx, allow, buf, cache),
            RateKernel::Tape(idx) => {
                let prog = vm.rates.get_unchecked(idx as usize);
                if prog.has_table_lookup {
                    crate::resolved_expr::clear_table_oob();
                }
                let mut degen = DegenDelta::default();
                run::<false>(vm, prog, ctx, allow, buf, 0, cache, &mut degen)
            }
        }
    }
}

/// Bounds-check-free executor over a raw buffer. `base` is the frame's stack
/// base; the tape pushes above it and the result is the single value at `base`
/// on exit.
///
/// SAFETY: `buf` must have ≥ `base + (this frame's depth)` slots available; the
/// top-level caller pre-reserves the global ceiling via `scratch_capacity`.
unsafe fn run<const TRACK_DEGEN: bool>(
    vm: &FlatVm,
    prog: &FlatProg,
    ctx: &EvalCtx<'_>,
    allow: bool,
    buf: *mut f64,
    base: usize,
    cache: &mut FlatCache,
    degen: &mut DegenDelta,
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
                let v = eval_time_func(*idx as usize, ctx, &mut cache.tf_hints);
                push!(v);
            }
            Op::IntPopSum(idx) => {
                let set = prog.isets.get_unchecked(*idx as usize);
                // Seed -0.0 to mirror `Iterator::sum::<f64>()` in eval_resolved.
                // Hoist the `int_float_override` branch outside the sum loop.
                let mut s = -0.0;
                match ctx.int_float_override {
                    Some(fl) => {
                        for &i in set {
                            s += *fl.get_unchecked(i as usize);
                        }
                    }
                    None => {
                        let counts = &ctx.int_s.counts;
                        for &i in set {
                            s += *counts.get_unchecked(i as usize) as f64;
                        }
                    }
                }
                push!(s);
            }
            Op::MixedPopSum(idx) => {
                let set = prog.msets.get_unchecked(*idx as usize);
                let mut int_s = -0.0;
                match ctx.int_float_override {
                    Some(fl) => {
                        for &i in &set.int_indices {
                            int_s += *fl.get_unchecked(i as usize);
                        }
                    }
                    None => {
                        let counts = &ctx.int_s.counts;
                        for &i in &set.int_indices {
                            int_s += *counts.get_unchecked(i as usize) as f64;
                        }
                    }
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
                    if TRACK_DEGEN { degen.div0 += 1; }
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
                push!(apply_bin::<TRACK_DEGEN>(op, a, b, allow, degen));
            }
            Op::Un(op) => {
                let a = *buf.add(sp - 1);
                *buf.add(sp - 1) = apply_un::<TRACK_DEGEN>(op, a, allow, degen);
            }
            Op::SumN(nn) => {
                let cnt = *nn as usize;
                let at = sp - cnt;
                let mut s = -0.0f64;
                for k in 0..cnt {
                    s += *buf.add(at + k);
                }
                sp = at;
                push!(s);
            }
            Op::JumpIfFalse { else_, end } => {
                let pred = *buf.add(sp - 1);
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
                    // Never attribute a binding's degenerate ops to an enclosing CSE
                    // slot's multiplicity: a shared IR binding is counted once per state.
                    let mut no_degen = DegenDelta::default();
                    let r = run::<false>(vm, body, ctx, allow, buf, sp, cache, &mut no_degen);
                    if cache.active && s < cache.val.len() {
                        cache.val[s] = r;
                        cache.stamp[s] = cache.gen;
                    }
                    r
                };
                push!(v);
            }
            Op::Cse(slot) => {
                let s = *slot as usize;
                let v = if cache.active && s < cache.cse_stamp.len() && cache.cse_stamp[s] == cache.gen {
                    cache.cse_val[s]
                } else {
                    let body = &vm.cse_progs[s];
                    let mut no_degen = DegenDelta::default();
                    let r = run::<false>(vm, body, ctx, allow, buf, sp, cache, &mut no_degen);
                    if cache.active && s < cache.cse_val.len() {
                        cache.cse_val[s] = r;
                        cache.cse_stamp[s] = cache.gen;
                    }
                    r
                };
                push!(v);
            }
            Op::PerEval(slot) => {
                let s = *slot as usize;
                let v = match ctx.per_eval {
                    Some(scratch) => scratch[s],
                    None => eval_resolved(&ctx.model.resolved.per_eval_bindings[s], ctx),
                };
                push!(v);
            }
            Op::Delegate(i) => {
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
                    Op::Cse(_) => h.cse += 1,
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
    tally(&vm.cse_progs);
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
    /// Cross-rate CSE reads (`Op::Cse`).
    pub cse: usize,
    /// Per-eval binding reads (`Op::PerEval`).
    pub per_eval: usize,
    pub delegate: usize,
    /// Const/Param/Pop/Un/SumN/Jump/etc.
    pub other: usize,
}
