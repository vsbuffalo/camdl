//! Compiled fit reparameterizations: expression evaluation, dense LU
//! determinant and inverse-transpose, determinant gradients, point reports
//! (`camdl eval --reparameterization`), and runtime map validation.
//!
//! See `docs/dev/proposals/2026-12-14-fit-parameterizations.md` §§4–6.

use std::collections::HashMap;

use ir::expr::{BinOp, UnOp};
use ir::parameter::ParamKind;
use ir::reparam::{
    MapDerivative, MapExpr, MapSecondDerivEntry, Reparameterization,
};

use super::types::Transform;

/// Tolerance for forward and reverse round-trip checks in unconstrained
/// coordinates (`|z' - z| <= round_trip_tol(z, c, C'(z))`), matching §4
/// (`tau_rt = 1e-9`).
pub const ROUND_TRIP_TOL: f64 = 1e-9;

/// Float64 rounding allowance (in units of `f64::EPSILON`) for constrained-space
/// rounding pulled back through `1 / |C'(z)|`. Negligible (`<< ROUND_TRIP_TOL`)
/// on interior points while preventing spurious halts at extreme probability
/// coordinates (`|z| >= 20`, where `1 - sigmoid(z)` loses mantissa bits).
pub const ROUND_TRIP_PREC_ULPS: f64 = 64.0;

/// Effective condition-4 round-trip tolerance in unconstrained coordinate `z`,
/// combining `ROUND_TRIP_TOL * (1 + |z|)` with the float64 rounding floor
/// `ROUND_TRIP_PREC_ULPS * f64::EPSILON * (1 + |c|) / |C'(z)|`.
///
/// The `1` in `1 + |c|` is an absolute rounding scale: a map that adds or
/// subtracts values of order one returns `c` with absolute error of order
/// `f64::EPSILON` however small `c` is. The cost is that the check loses
/// resolution for a positive coordinate below about `1e-6`, where the floor
/// exceeds `ROUND_TRIP_TOL`; at `c = 1e-12` it admits a relative error of
/// about 1.4%.
pub fn round_trip_tol(z: f64, c: f64, c_deriv: f64) -> f64 {
    let base = ROUND_TRIP_TOL * (1.0 + z.abs());
    let prec = if c_deriv.is_finite() && c_deriv.abs() > 0.0 {
        ROUND_TRIP_PREC_ULPS * f64::EPSILON * (1.0 + c.abs()) / c_deriv.abs()
    } else {
        0.0
    };
    base + prec
}

/// Step factor in unconstrained `z` coordinates for central finite-difference
/// verification of the compiled Jacobian (`h = FD_Z_STEP * (1 + |z_j|)`),
/// matching §4 (`eta = 1e-6`).
pub const FD_Z_STEP: f64 = 1e-6;

/// Tolerance for the central finite-difference check on the unit-free matrix
/// `S_ij = J_ij * C'_j(z_j) / T'_i(w_i)` (`|S_fd - S| <= FD_JAC_TOL * (1 + |S|)`),
/// matching §4 (`tau_fd = 1e-6`).
pub const FD_JAC_TOL: f64 = 1e-6;

/// Minimum acceptable reciprocal condition number of the unit-free matrix `S`
/// during validation, matching §4 (`tau_cond = 1e-12`).
pub const RCOND_FLOOR: f64 = 1e-12;

/// Minimum pivot magnitude below which an LU factor is treated as singular.
pub const SINGULAR_PIVOT_EPS: f64 = 1e-300;

/// Full open-interior domain `(lo, hi)` of a `ParamKind`, matching
/// `docs/camdl-language-spec.md` §4.1.
pub fn kind_domain(kind: ParamKind) -> (f64, f64) {
    match kind {
        ParamKind::Real | ParamKind::Instant => (f64::NEG_INFINITY, f64::INFINITY),
        ParamKind::Positive | ParamKind::Rate | ParamKind::Duration | ParamKind::Count => {
            (0.0, f64::INFINITY)
        }
        ParamKind::Probability => (0.0, 1.0),
    }
}

/// Scalar constraint map `C_j : R -> dom(kind)` for one coordinate.
pub fn transform_for_kind(kind: ParamKind) -> Transform {
    let (lo, hi) = kind_domain(kind);
    Transform::for_domain(lo, hi, false).expect("every ParamKind has a valid domain")
}

/// Whether `v` lies strictly inside the open interior `(lo, hi)`.
#[inline]
pub fn in_open_domain(v: f64, lo: f64, hi: f64) -> bool {
    v.is_finite() && v > lo && v < hi
}

/// Whether a target's effective bounds `(eff_lo, eff_hi)` are strictly
/// narrower than the full domain of `kind`.
pub fn is_narrower_box(kind: ParamKind, eff_lo: f64, eff_hi: f64) -> bool {
    let (k_lo, k_hi) = kind_domain(kind);
    eff_lo > k_lo || eff_hi < k_hi
}

/// A compiled map expression with every `ConstRef` already resolved to a
/// constant `f64`, so evaluation does zero map lookups and zero allocations.
#[derive(Clone, Debug)]
pub enum CompiledMapExpr {
    Const(f64),
    Var(usize),
    Shared(usize),
    BinOp {
        op: BinOp,
        left: Box<CompiledMapExpr>,
        right: Box<CompiledMapExpr>,
    },
    UnOp {
        op: UnOp,
        arg: Box<CompiledMapExpr>,
    },
    Cond {
        pred: Box<CompiledMapExpr>,
        then: Box<CompiledMapExpr>,
        else_: Box<CompiledMapExpr>,
    },
}

impl CompiledMapExpr {
    pub fn compile(
        expr: &MapExpr,
        constants: &HashMap<&str, f64>,
        arity: usize,
        max_shared: usize,
    ) -> Result<Self, String> {
        match expr {
            MapExpr::Const(v) => Ok(Self::Const(*v)),
            MapExpr::Var(i) => {
                if *i >= arity {
                    return Err(format!("local variable index {i} out of range (arity {arity})"));
                }
                Ok(Self::Var(*i))
            }
            MapExpr::Shared(i) => {
                if *i >= max_shared {
                    return Err(format!(
                        "shared subexpression index {i} out of range (limit {max_shared})"
                    ));
                }
                Ok(Self::Shared(*i))
            }
            MapExpr::ConstRef(name) => {
                let &v = constants
                    .get(name.as_str())
                    .ok_or_else(|| format!("unknown model constant `{name}` in reparameterization"))?;
                Ok(Self::Const(v))
            }
            MapExpr::BinOp(b) => Ok(Self::BinOp {
                op: b.op.clone(),
                left: Box::new(Self::compile(&b.left, constants, arity, max_shared)?),
                right: Box::new(Self::compile(&b.right, constants, arity, max_shared)?),
            }),
            MapExpr::UnOp(u) => Ok(Self::UnOp {
                op: u.op.clone(),
                arg: Box::new(Self::compile(&u.arg, constants, arity, max_shared)?),
            }),
            MapExpr::Cond(c) => Ok(Self::Cond {
                pred: Box::new(Self::compile(&c.pred, constants, arity, max_shared)?),
                then: Box::new(Self::compile(&c.then, constants, arity, max_shared)?),
                else_: Box::new(Self::compile(&c.else_, constants, arity, max_shared)?),
            }),
        }
    }

    #[inline]
    pub fn eval(&self, vars: &[f64], shared: &[f64]) -> f64 {
        match self {
            Self::Const(v) => *v,
            Self::Var(i) => vars[*i],
            Self::Shared(i) => shared[*i],
            Self::UnOp { op, arg } => {
                let a = arg.eval(vars, shared);
                match op {
                    UnOp::Neg => -a,
                    UnOp::Exp => a.exp(),
                    UnOp::Log => a.ln(),
                    UnOp::Sqrt => a.sqrt(),
                    UnOp::Abs => a.abs(),
                    UnOp::Floor => a.floor(),
                    UnOp::Ceil => a.ceil(),
                    UnOp::Sin => a.sin(),
                    UnOp::Cos => a.cos(),
                    UnOp::Tanh => a.tanh(),
                }
            }
            Self::BinOp { op, left, right } => {
                let l = left.eval(vars, shared);
                let r = right.eval(vars, shared);
                match op {
                    BinOp::Add => l + r,
                    BinOp::Sub => l - r,
                    BinOp::Mul => l * r,
                    BinOp::Div => l / r,
                    BinOp::Pow => l.powf(r),
                    BinOp::Mod => l.rem_euclid(r),
                    BinOp::Min => l.min(r),
                    BinOp::Max => l.max(r),
                    BinOp::Eq => if l == r { 1.0 } else { 0.0 },
                    BinOp::Neq => if l != r { 1.0 } else { 0.0 },
                    BinOp::Lt => if l < r { 1.0 } else { 0.0 },
                    BinOp::Gt => if l > r { 1.0 } else { 0.0 },
                    BinOp::Le => if l <= r { 1.0 } else { 0.0 },
                    BinOp::Ge => if l >= r { 1.0 } else { 0.0 },
                }
            }
            Self::Cond { pred, then, else_ } => {
                if pred.eval(vars, shared) > 0.0 {
                    then.eval(vars, shared)
                } else {
                    else_.eval(vars, shared)
                }
            }
        }
    }
}

/// Evaluate a topologically ordered shared DAG slice into a flat buffer.
#[inline]
fn eval_shared_dag(exprs: &[CompiledMapExpr], vars: &[f64]) -> Vec<f64> {
    let mut vals = Vec::with_capacity(exprs.len());
    for e in exprs {
        let v = e.eval(vars, &vals);
        vals.push(v);
    }
    vals
}

/// One compiled Jacobian entry: structural zero or compiled expression.
#[derive(Clone, Debug)]
pub enum CompiledDerivative {
    Zero,
    Expr(CompiledMapExpr),
}

/// One compiled sparse upper-triangular (`col <= wrt`) second derivative.
#[derive(Clone, Debug)]
pub struct CompiledSecondDeriv {
    pub row: usize,
    pub col: usize,
    pub wrt: usize,
    pub expr: CompiledMapExpr,
}

/// Metadata for one coordinate of a [`CompiledJointMap`].
#[derive(Clone, Debug)]
pub struct CompiledCoordinate {
    pub name: String,
    pub qualified_name: String,
    pub kind: ParamKind,
    pub transform: Transform,
}

/// One compiled `reparameterizations` block ready for runtime evaluation,
/// LU log-determinant computation, validation, and gradient pullback.
#[derive(Clone, Debug)]
pub struct CompiledJointMap {
    pub name: String,
    pub targets: Vec<String>,
    pub target_kinds: Vec<ParamKind>,
    /// Effective fit bounds `(lo, hi)` for each target.
    pub target_boxes: Vec<(f64, f64)>,
    /// Scalar transforms mapping `R -> target_boxes[i]` (used to place
    /// model-side validation probes strictly inside every target's box).
    pub target_box_transforms: Vec<Transform>,
    /// Scalar transforms mapping `R -> kind_domain(target_kinds[i])` (the
    /// full-kind maps `T_i` used to form the unit-free matrix
    /// `S_ij = J_ij * C'_j(z_j) / T'_i(w_i)`).
    pub target_kind_transforms: Vec<Transform>,
    /// Whether any target has a box narrower than its kind's full range.
    pub any_target_boxed: bool,
    pub coordinates: Vec<CompiledCoordinate>,
    pub to_model_shared: Vec<CompiledMapExpr>,
    pub to_model: Vec<CompiledMapExpr>,
    pub from_model_shared: Vec<CompiledMapExpr>,
    pub from_model: Vec<CompiledMapExpr>,
    /// Row-major `k x k` Jacobian `J[row * k + col] = dR_row / dq_col`.
    pub jacobian: Vec<CompiledDerivative>,
    /// Sparse upper-triangular second derivatives (`col <= wrt`).
    pub second_derivatives: Vec<CompiledSecondDeriv>,
    /// First unsupported second-derivative reason, if any (blocks gradient
    /// samplers like PGAS/NUTS while allowing PMMH, MH, IF2, NLopt).
    pub unsupported_second_deriv: Option<String>,
}

/// Result of factoring a `k x k` matrix `P * A = L * U` with partial pivoting.
#[derive(Clone, Debug)]
pub struct LuFactor {
    pub k: usize,
    /// Packed `L` (unit diagonal, stored below diagonal) and `U` (diagonal
    /// and above) in row-major order.
    lu: Vec<f64>,
    /// Row permutation: `(P x)[r] = x[perm[r]]`.
    perm: Vec<usize>,
    /// `sum_i ln |U[i, i]|`.
    pub log_abs_det: f64,
    /// Sign of `det(A)`: `+1` or `-1`.
    pub det_sign: i8,
}

/// Dense LU factorization with partial pivoting.
///
/// Computes `log |det A| = sum_i ln |U_{ii}|` without ever multiplying pivots
/// before taking logarithms, and tracks the determinant sign from the pivot
/// parity and diagonal signs.
pub fn lu_factor(k: usize, a: &[f64]) -> Result<LuFactor, String> {
    if a.len() != k * k {
        return Err(format!("LU expected {}x{} matrix, got {} entries", k, k, a.len()));
    }
    if k == 0 {
        return Err("LU cannot factor a 0x0 matrix".to_string());
    }
    for (idx, &v) in a.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!(
                "non-finite Jacobian entry at ({}, {}): {v}",
                idx / k,
                idx % k
            ));
        }
    }
    let mut lu = a.to_vec();
    let mut perm: Vec<usize> = (0..k).collect();
    let mut parity: i8 = 1;

    for col in 0..k {
        let mut piv_row = col;
        let mut piv_abs = lu[col * k + col].abs();
        for r in (col + 1)..k {
            let v = lu[r * k + col].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = r;
            }
        }
        if !piv_abs.is_finite() || piv_abs <= SINGULAR_PIVOT_EPS {
            return Err(format!(
                "singular Jacobian at column {col} (max pivot {piv_abs:.3e})"
            ));
        }
        if piv_row != col {
            for c in 0..k {
                lu.swap(col * k + c, piv_row * k + c);
            }
            perm.swap(col, piv_row);
            parity = -parity;
        }
        let diag = lu[col * k + col];
        for r in (col + 1)..k {
            let factor = lu[r * k + col] / diag;
            lu[r * k + col] = factor;
            for c in (col + 1)..k {
                lu[r * k + c] -= factor * lu[col * k + c];
            }
        }
    }

    let mut log_abs_det = 0.0;
    let mut det_sign = parity;
    for i in 0..k {
        let d = lu[i * k + i];
        if !d.is_finite() || d.abs() <= SINGULAR_PIVOT_EPS {
            return Err(format!("singular Jacobian: U[{i},{i}] = {d:.3e}"));
        }
        log_abs_det += d.abs().ln();
        if d < 0.0 {
            det_sign = -det_sign;
        }
    }

    Ok(LuFactor { k, lu, perm, log_abs_det, det_sign })
}

impl LuFactor {
    /// Solve `A * x = b` using the cached `P * A = L * U` factorization.
    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        let k = self.k;
        let mut y = vec![0.0; k];
        for r in 0..k {
            let mut sum = b[self.perm[r]];
            for c in 0..r {
                sum -= self.lu[r * k + c] * y[c];
            }
            y[r] = sum;
        }
        let mut x = vec![0.0; k];
        for r in (0..k).rev() {
            let mut sum = y[r];
            for c in (r + 1)..k {
                sum -= self.lu[r * k + c] * x[c];
            }
            x[r] = sum / self.lu[r * k + r];
        }
        x
    }

    /// Solve `A^T * W = I`, returning `W = A^{-T}` in row-major `k x k` order.
    ///
    /// Since `P * A = L * U`, `A^T = U^T * L^T * P`. For each column `j` of
    /// `I`, solve `U^T y = e_j`, then `L^T v = y`, then `w[perm[r]] = v[r]`.
    pub fn solve_transpose_identity(&self) -> Vec<f64> {
        let k = self.k;
        let mut w_mat = vec![0.0; k * k];
        let mut y = vec![0.0; k];
        let mut v = vec![0.0; k];
        for j in 0..k {
            // Forward-substitute U^T * y = e_j
            for r in 0..k {
                let mut sum = if r == j { 1.0 } else { 0.0 };
                for c in 0..r {
                    sum -= self.lu[c * k + r] * y[c];
                }
                y[r] = sum / self.lu[r * k + r];
            }
            // Back-substitute L^T * v = y (L has unit diagonal)
            for r in (0..k).rev() {
                let mut sum = y[r];
                for c in (r + 1)..k {
                    sum -= self.lu[c * k + r] * v[c];
                }
                v[r] = sum;
            }
            // Apply P^T: w[perm[r]] = v[r], placed into column j of W.
            for r in 0..k {
                w_mat[self.perm[r] * k + j] = v[r];
            }
        }
        w_mat
    }

    /// Explicit inverse `A^{-1}` in row-major order, for computing exact
    /// infinity-norm reciprocal condition numbers on small blocks.
    pub fn invert(&self) -> Vec<f64> {
        let k = self.k;
        let mut inv = vec![0.0; k * k];
        let mut e = vec![0.0; k];
        for j in 0..k {
            e.fill(0.0);
            e[j] = 1.0;
            let col = self.solve(&e);
            for i in 0..k {
                inv[i * k + j] = col[i];
            }
        }
        inv
    }
}

fn mat_inf_norm(k: usize, m: &[f64]) -> f64 {
    let mut max_row = 0.0_f64;
    for r in 0..k {
        let mut s = 0.0;
        for c in 0..k {
            s += m[r * k + c].abs();
        }
        if s > max_row {
            max_row = s;
        }
    }
    max_row
}

/// Unit-free Jacobian `S_ij = d(w_i)/d(z_j) = J_ij * C'_j(z_j) / T'_i(w_i)`
/// where `T_i` is the scalar constraint map onto target `i`'s full kind domain
/// and `w_i = T_i^{-1}(theta_i)` (§4, conditions 5–6).
pub fn unit_free_jacobian(
    k: usize,
    jac_q: &[f64],
    c_prime: &[f64],
    t_prime: &[f64],
) -> Result<Vec<f64>, String> {
    let mut s = vec![0.0; k * k];
    for r in 0..k {
        let tp = t_prime[r];
        if !tp.is_finite() || tp.abs() <= SINGULAR_PIVOT_EPS {
            return Err(format!(
                "target transform derivative T'_{r}(w_{r}) = {tp:.3e} is degenerate"
            ));
        }
        for c in 0..k {
            let v = jac_q[r * k + c] * c_prime[c] / tp;
            if !v.is_finite() {
                return Err(format!(
                    "non-finite unit-free Jacobian entry S[{r},{c}] = {v}"
                ));
            }
            s[r * k + c] = v;
        }
    }
    Ok(s)
}

/// Infinity-norm reciprocal condition number `1 / (||S||_inf * ||S^{-1}||_inf)`
/// of the unit-free matrix `S_ij = J_ij * C'_j(z_j) / T'_i(w_i)` (§4,
/// condition 6).
pub fn unit_free_rcond(
    k: usize,
    jac_q: &[f64],
    c_prime: &[f64],
    t_prime: &[f64],
) -> Result<f64, String> {
    let s = unit_free_jacobian(k, jac_q, c_prime, t_prime)?;
    let norm_s = mat_inf_norm(k, &s);
    let lu = match lu_factor(k, &s) {
        Ok(f) => f,
        Err(_) => return Ok(0.0),
    };
    let inv = lu.invert();
    let norm_inv = mat_inf_norm(k, &inv);
    if !norm_s.is_finite() || !norm_inv.is_finite() || norm_s == 0.0 || norm_inv == 0.0 {
        return Ok(0.0);
    }
    Ok(1.0 / (norm_s * norm_inv))
}

/// Deterministic validation design in `k` unconstrained coordinates (§4):
/// origin, `4k` axis points with one entry `+-1` or `+-3`, and for `k <= 6`
/// the `2^k` corners with every entry `+-2`.
fn validation_design_points(k: usize) -> Vec<Vec<f64>> {
    let mut pts = Vec::new();
    // Origin
    pts.push(vec![0.0; k]);
    // 4k axis points: +-1, +-3 on each axis
    for j in 0..k {
        for &v in &[-3.0_f64, -1.0, 1.0, 3.0] {
            let mut p = vec![0.0; k];
            p[j] = v;
            pts.push(p);
        }
    }
    // 2^k corners with every entry +-2 for k <= 6
    if k <= 6 {
        let n_corners = 1usize << k;
        for mask in 0..n_corners {
            let mut p = Vec::with_capacity(k);
            for j in 0..k {
                p.push(if (mask >> j) & 1 == 0 { -2.0 } else { 2.0 });
            }
            pts.push(p);
        }
    }
    pts
}

/// Evaluation report at a single model point, for `camdl eval --reparameterization`.
#[derive(Clone, Debug)]
pub struct MapPointReport {
    pub map_name: String,
    pub targets: Vec<String>,
    pub coordinates: Vec<String>,
    pub model_input: Vec<f64>,
    pub q: Vec<f64>,
    pub z: Vec<f64>,
    pub model_round_trip: Vec<f64>,
    pub q_round_trip: Vec<f64>,
    pub model_round_trip_err: f64,
    pub q_round_trip_err: f64,
    pub det_sign: i8,
    pub log_abs_det_joint: f64,
    pub log_det_constraints: Vec<f64>,
    pub log_abs_det_combined: f64,
    pub unit_free_rcond: f64,
    pub fd_max_err: f64,
    pub jacobian: Vec<f64>,
}

/// Summary of runtime validation for one selected reparameterization map (§4):
/// the number of points checked and the largest unconstrained round-trip error
/// observed across forward and reverse checks.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MapValidationStats {
    pub map_name: String,
    pub points_checked: usize,
    pub max_round_trip_err: f64,
}

/// Error returned when a reparameterization fails runtime validation or
/// evaluation inside its asserted domain.
#[derive(Clone, Debug)]
pub struct MapValidationError {
    pub map_name: String,
    pub message: String,
}

impl std::fmt::Display for MapValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "reparameterization `{}`: {}", self.map_name, self.message)
    }
}

impl std::error::Error for MapValidationError {}

impl CompiledJointMap {
    /// Compile an IR [`Reparameterization`] against the model's constants and
    /// target metadata.
    pub fn compile(
        rp: &Reparameterization,
        constants: &HashMap<&str, f64>,
        target_kinds: Vec<ParamKind>,
        target_boxes: Vec<(f64, f64)>,
    ) -> Result<Self, String> {
        let k = rp.targets.len();
        if k == 0 || rp.coordinates.len() != k || target_kinds.len() != k || target_boxes.len() != k
        {
            return Err(format!(
                "reparameterization `{}` has mismatched target/coordinate arity",
                rp.name
            ));
        }
        let any_target_boxed = target_kinds
            .iter()
            .zip(target_boxes.iter())
            .any(|(&kind, &(lo, hi))| is_narrower_box(kind, lo, hi));
        let target_kind_transforms: Vec<Transform> = target_kinds
            .iter()
            .map(|&kind| transform_for_kind(kind))
            .collect();
        let target_box_transforms: Vec<Transform> = target_kinds
            .iter()
            .zip(target_boxes.iter())
            .map(|(&kind, &(lo, hi))| {
                let is_positive = matches!(
                    kind,
                    ParamKind::Positive | ParamKind::Rate | ParamKind::Duration
                );
                Transform::for_domain(lo, hi, is_positive).map_err(|e| {
                    format!(
                        "reparameterization `{}`: invalid target bounds [{lo}, {hi}]: {e}",
                        rp.name
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let coordinates = rp
            .coordinates
            .iter()
            .map(|c| CompiledCoordinate {
                name: c.name.clone(),
                qualified_name: format!("{}.{}", rp.name, c.name),
                kind: c.kind,
                transform: transform_for_kind(c.kind),
            })
            .collect();
        let mut to_model_shared = Vec::with_capacity(rp.to_model_shared.len());
        for (i, e) in rp.to_model_shared.iter().enumerate() {
            to_model_shared.push(CompiledMapExpr::compile(e, constants, k, i)?);
        }
        let n_to_shared = to_model_shared.len();
        let to_model = rp
            .to_model
            .iter()
            .map(|e| CompiledMapExpr::compile(e, constants, k, n_to_shared))
            .collect::<Result<Vec<_>, _>>()?;
        let mut from_model_shared = Vec::with_capacity(rp.from_model_shared.len());
        for (i, e) in rp.from_model_shared.iter().enumerate() {
            from_model_shared.push(CompiledMapExpr::compile(e, constants, k, i)?);
        }
        let n_from_shared = from_model_shared.len();
        let from_model = rp
            .from_model
            .iter()
            .map(|e| CompiledMapExpr::compile(e, constants, k, n_from_shared))
            .collect::<Result<Vec<_>, _>>()?;
        if rp.jacobian.len() != k || rp.jacobian.iter().any(|r| r.len() != k) {
            return Err(format!(
                "reparameterization `{}` Jacobian is not {k}x{k}",
                rp.name
            ));
        }
        let mut jacobian = Vec::with_capacity(k * k);
        for row in &rp.jacobian {
            for d in row {
                match d {
                    MapDerivative::Zero => jacobian.push(CompiledDerivative::Zero),
                    MapDerivative::Expr(e) => {
                        jacobian.push(CompiledDerivative::Expr(
                            CompiledMapExpr::compile(e, constants, k, n_to_shared)?,
                        ));
                    }
                }
            }
        }
        let mut second_derivatives = Vec::with_capacity(rp.second_derivatives.len());
        let mut unsupported_second_deriv = None;
        for sd in &rp.second_derivatives {
            match &sd.deriv {
                MapSecondDerivEntry::Expr(e) => {
                    second_derivatives.push(CompiledSecondDeriv {
                        row: sd.row,
                        col: sd.col,
                        wrt: sd.wrt,
                        expr: CompiledMapExpr::compile(e, constants, k, n_to_shared)?,
                    });
                }
                MapSecondDerivEntry::Unsupported(reason) => {
                    if unsupported_second_deriv.is_none() {
                        unsupported_second_deriv = Some(reason.clone());
                    }
                }
            }
        }
        Ok(Self {
            name: rp.name.clone(),
            targets: rp.targets.clone(),
            target_kinds,
            target_boxes,
            target_box_transforms,
            target_kind_transforms,
            any_target_boxed,
            coordinates,
            to_model_shared,
            to_model,
            from_model_shared,
            from_model,
            jacobian,
            second_derivatives,
            unsupported_second_deriv,
        })
    }

    pub fn arity(&self) -> usize {
        self.targets.len()
    }

    /// Evaluate `q = C(z)` into `q_out`.
    pub fn constrain(&self, z: &[f64], q_out: &mut [f64]) {
        for (i, c) in self.coordinates.iter().enumerate() {
            q_out[i] = c.transform.inverse(z[i]);
        }
    }

    /// Evaluate `theta = to_model(q)` into `theta_out`.
    pub fn eval_to_model(&self, q: &[f64], theta_out: &mut [f64]) {
        let shared = eval_shared_dag(&self.to_model_shared, q);
        for (i, e) in self.to_model.iter().enumerate() {
            theta_out[i] = e.eval(q, &shared);
        }
    }

    /// Evaluate `q = from_model(theta)` into `q_out`.
    pub fn eval_from_model(&self, theta: &[f64], q_out: &mut [f64]) {
        let shared = eval_shared_dag(&self.from_model_shared, theta);
        for (i, e) in self.from_model.iter().enumerate() {
            q_out[i] = e.eval(theta, &shared);
        }
    }

    /// Evaluate the `k x k` Jacobian `J(q)` in row-major order into `jac_out`.
    pub fn eval_jacobian(&self, q: &[f64], jac_out: &mut [f64]) {
        let shared = eval_shared_dag(&self.to_model_shared, q);
        for (idx, d) in self.jacobian.iter().enumerate() {
            jac_out[idx] = match d {
                CompiledDerivative::Zero => 0.0,
                CompiledDerivative::Expr(e) => e.eval(q, &shared),
            };
        }
    }

    /// Encode target model values `theta` into unconstrained `z = C^{-1}(from_model(theta))`.
    pub fn encode(&self, theta: &[f64]) -> Result<Vec<f64>, String> {
        let k = self.arity();
        let mut q = vec![0.0; k];
        self.eval_from_model(theta, &mut q);
        let mut z = vec![0.0; k];
        for (j, c) in self.coordinates.iter().enumerate() {
            let (lo, hi) = kind_domain(c.kind);
            if !in_open_domain(q[j], lo, hi) {
                return Err(format!(
                    "reparameterization `{}`: from_model produced {} = {} outside coordinate domain ({}, {})",
                    self.name, c.name, q[j], lo, hi
                ));
            }
            z[j] = c.transform.forward(q[j]);
            if !z[j].is_finite() {
                return Err(format!(
                    "reparameterization `{}`: unconstrained coordinate {} = {} is not finite",
                    self.name, c.name, z[j]
                ));
            }
        }
        Ok(z)
    }

    /// Check whether decoded targets `theta` all lie inside their effective
    /// fit boxes `(lo, hi)`.
    pub fn within_boxes(&self, theta: &[f64]) -> bool {
        theta
            .iter()
            .zip(self.target_boxes.iter())
            .all(|(&v, &(lo, hi))| in_open_domain(v, lo, hi))
    }

    /// Check whether decoded targets `theta` all lie inside their full-kind
    /// open domains.
    pub fn within_kind_domains(&self, theta: &[f64]) -> bool {
        theta
            .iter()
            .zip(self.target_kinds.iter())
            .all(|(&v, &kind)| {
                let (lo, hi) = kind_domain(kind);
                in_open_domain(v, lo, hi)
            })
    }

    /// Check condition 4 (§4) in unconstrained coordinates `z`, returning the
    /// largest `|z_back_j - z_j|` across coordinates `j`.
    pub fn check_round_trip_z(&self, z: &[f64], theta: &[f64]) -> Result<f64, String> {
        let k = self.arity();
        let mut q_back = vec![0.0; k];
        self.eval_from_model(theta, &mut q_back);
        let mut max_err = 0.0_f64;
        for j in 0..k {
            let c = &self.coordinates[j];
            let (lo, hi) = kind_domain(c.kind);
            if !in_open_domain(q_back[j], lo, hi) {
                return Err(format!(
                    "reparameterization `{}`: round-trip `from_model(to_model(q))` produced `{}` = {} outside coordinate domain ({lo}, {hi})",
                    self.name, c.name, q_back[j]
                ));
            }
            let z_back = c.transform.forward(q_back[j]);
            let err = (z_back - z[j]).abs();
            let q_orig = c.transform.inverse(z[j]);
            let c_deriv = c.transform.deriv(z[j]);
            let tol = round_trip_tol(z[j], q_orig, c_deriv);
            if !z_back.is_finite() || err > tol {
                return Err(format!(
                    "reparameterization `{}`: round-trip check failed for coordinate `{}` \
                     (z = {:.12e}, z_back = {:.12e}, diff = {:.3e} > tol {:.3e}, theta = {theta:?})",
                    self.name, c.name, z[j], z_back, err, tol
                ));
            }
            max_err = max_err.max(err);
        }
        Ok(max_err)
    }

    /// Compute determinant gradient `r_j = tr(J^{-1} dJ/dq_j)` from `W = J^{-T}`
    /// and `q`.
    pub fn determinant_grad(&self, q: &[f64], w_inv_t: &[f64]) -> Result<Vec<f64>, String> {
        if let Some(reason) = &self.unsupported_second_deriv {
            return Err(format!(
                "reparameterization `{}` lacks second derivatives required for gradient samplers: {reason}",
                self.name
            ));
        }
        let k = self.arity();
        let shared = eval_shared_dag(&self.to_model_shared, q);
        let mut r = vec![0.0; k];
        for sd in &self.second_derivatives {
            let val = sd.expr.eval(q, &shared);
            if !val.is_finite() {
                return Err(format!(
                    "reparameterization `{}`: non-finite second derivative at ({},{},{}) = {val}",
                    self.name, sd.row, sd.col, sd.wrt
                ));
            }
            r[sd.wrt] += w_inv_t[sd.row * k + sd.col] * val;
            if sd.col != sd.wrt {
                r[sd.col] += w_inv_t[sd.row * k + sd.wrt] * val;
            }
        }
        Ok(r)
    }

    /// Compute central finite-difference error of the unit-free matrix
    /// `S_ij = J_ij * C'_j(z_j) / T'_i(w_i)` at `z`, returning
    /// `(max_err, Option<(row, col, analytic, fd, tol)>)`.
    fn check_fd_unit_free(
        &self,
        z: &[f64],
        jac: &[f64],
        c_prime: &[f64],
        t_prime: &[f64],
    ) -> Result<(f64, Option<(usize, usize, f64, f64, f64)>), String> {
        let k = self.arity();
        let s_analytic = unit_free_jacobian(k, jac, c_prime, t_prime)?;
        let mut z_pert = vec![0.0; k];
        let mut q_pert = vec![0.0; k];
        let mut theta_plus = vec![0.0; k];
        let mut theta_minus = vec![0.0; k];
        let mut max_err = 0.0_f64;
        let mut first_mismatch = None;

        for col in 0..k {
            let h = FD_Z_STEP * (1.0 + z[col].abs());
            z_pert.copy_from_slice(z);
            z_pert[col] = z[col] + h;
            self.constrain(&z_pert, &mut q_pert);
            self.eval_to_model(&q_pert, &mut theta_plus);

            z_pert[col] = z[col] - h;
            self.constrain(&z_pert, &mut q_pert);
            self.eval_to_model(&q_pert, &mut theta_minus);

            for row in 0..k {
                let t = self.target_kind_transforms[row];
                let w_plus = t.forward(theta_plus[row]);
                let w_minus = t.forward(theta_minus[row]);
                let fd = (w_plus - w_minus) / (2.0 * h);
                let analytic = s_analytic[row * k + col];
                let diff = (fd - analytic).abs();
                let tol = FD_JAC_TOL * (1.0 + analytic.abs());
                if diff.is_finite() {
                    max_err = max_err.max(diff);
                }
                if (!fd.is_finite() || diff > tol) && first_mismatch.is_none() {
                    first_mismatch = Some((row, col, analytic, fd, tol));
                }
            }
        }
        Ok((max_err, first_mismatch))
    }

    /// Evaluate a full diagnostic point report at `model_targets` (for
    /// `camdl eval --reparameterization`).
    pub fn eval_point_report(&self, model_targets: &[f64]) -> Result<MapPointReport, String> {
        let k = self.arity();
        if model_targets.len() != k {
            return Err(format!(
                "expected {k} target values for `{}`, got {}",
                self.name,
                model_targets.len()
            ));
        }
        let mut q = vec![0.0; k];
        self.eval_from_model(model_targets, &mut q);
        let mut z = vec![0.0; k];
        let mut log_det_constraints = vec![0.0; k];
        let mut c_prime = vec![0.0; k];
        for (j, c) in self.coordinates.iter().enumerate() {
            let (lo, hi) = kind_domain(c.kind);
            if !in_open_domain(q[j], lo, hi) {
                return Err(format!(
                    "coordinate `{}` evaluated to {} outside its domain ({}, {})",
                    c.name, q[j], lo, hi
                ));
            }
            z[j] = c.transform.forward(q[j]);
            log_det_constraints[j] = c.transform.log_jacobian(z[j]);
            c_prime[j] = c.transform.deriv(z[j]);
        }
        let mut model_round_trip = vec![0.0; k];
        self.eval_to_model(&q, &mut model_round_trip);
        let mut q_round_trip = vec![0.0; k];
        self.eval_from_model(&model_round_trip, &mut q_round_trip);
        let model_round_trip_err = model_targets
            .iter()
            .zip(model_round_trip.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let q_round_trip_err = q
            .iter()
            .zip(q_round_trip.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);

        let mut t_prime = vec![0.0; k];
        for i in 0..k {
            let w_i = self.target_kind_transforms[i].forward(model_round_trip[i]);
            t_prime[i] = self.target_kind_transforms[i].deriv(w_i);
        }

        let mut jacobian = vec![0.0; k * k];
        self.eval_jacobian(&q, &mut jacobian);
        let lu = lu_factor(k, &jacobian)?;
        let rcond = unit_free_rcond(k, &jacobian, &c_prime, &t_prime)?;
        let (fd_max_err, _) = self.check_fd_unit_free(&z, &jacobian, &c_prime, &t_prime)?;
        let sum_c: f64 = log_det_constraints.iter().sum();

        Ok(MapPointReport {
            map_name: self.name.clone(),
            targets: self.targets.clone(),
            coordinates: self.coordinates.iter().map(|c| c.name.clone()).collect(),
            model_input: model_targets.to_vec(),
            q,
            z,
            model_round_trip,
            q_round_trip,
            model_round_trip_err,
            q_round_trip_err,
            det_sign: lu.det_sign,
            log_abs_det_joint: lu.log_abs_det,
            log_det_constraints,
            log_abs_det_combined: lu.log_abs_det + sum_c,
            unit_free_rcond: rcond,
            fd_max_err,
            jacobian,
        })
    }

    /// Runtime validation of the full-kind assertion, inverse consistency,
    /// nonsingularity, sign consistency, unit-free conditioning on `S`, and
    /// entry-by-entry unconstrained central finite differences (§4).
    ///
    /// `extra_model_points` may supply chain starts or reference points in
    /// target parameter space to include in the check.
    pub fn validate_runtime(
        &self,
        extra_model_points: &[Vec<f64>],
    ) -> Result<MapValidationStats, MapValidationError> {
        let k = self.arity();
        let err = |message: String| MapValidationError {
            map_name: self.name.clone(),
            message,
        };

        let design = validation_design_points(k);
        let mut q = vec![0.0; k];
        let mut theta = vec![0.0; k];
        let mut jac = vec![0.0; k * k];
        let mut c_prime = vec![0.0; k];
        let mut t_prime = vec![0.0; k];
        let mut expected_sign: Option<i8> = None;
        let mut points_checked: usize = 0;
        let mut max_round_trip_err: f64 = 0.0;

        // Shared check for conditions 1–6 at one coordinate-side unconstrained point `z`.
        let mut check_coord_point = |label: &str, z: &[f64]| -> Result<f64, MapValidationError> {
            self.constrain(z, &mut q);
            for j in 0..k {
                c_prime[j] = self.coordinates[j].transform.deriv(z[j]);
            }
            self.eval_to_model(&q, &mut theta);

            // Conditions 1 & 2: finite and strictly inside each target's kind domain.
            for i in 0..k {
                let (lo, hi) = kind_domain(self.target_kinds[i]);
                if !in_open_domain(theta[i], lo, hi) {
                    return Err(err(format!(
                        "{label}: to_model produced `{}` = {} outside its kind domain ({lo}, {hi}) \
                         (z = {z:?}, q = {q:?})",
                        self.targets[i], theta[i]
                    )));
                }
            }

            // Conditions 3 & 4: from_model inside coordinate kind domains and
            // unconstrained round-trip check.
            let rt_err = self
                .check_round_trip_z(z, &theta)
                .map_err(|e| err(format!("{label}: {e}")))?;

            // Target full-kind transform derivatives T'_i(w_i) for unit-free matrix S.
            for i in 0..k {
                let w_i = self.target_kind_transforms[i].forward(theta[i]);
                if !w_i.is_finite() {
                    return Err(err(format!(
                        "{label}: non-finite target unconstrained value for `{}` = {}",
                        self.targets[i], theta[i]
                    )));
                }
                t_prime[i] = self.target_kind_transforms[i].deriv(w_i);
            }

            // Condition 6: nonsingular J, consistent determinant sign, and
            // reciprocal condition number of S above RCOND_FLOOR.
            self.eval_jacobian(&q, &mut jac);
            let lu = lu_factor(k, &jac).map_err(|e| {
                err(format!("{label} (z = {z:?}, q = {q:?}, theta = {theta:?}): {e}"))
            })?;
            match expected_sign {
                None => expected_sign = Some(lu.det_sign),
                Some(s) if s != lu.det_sign => {
                    return Err(err(format!(
                        "Jacobian determinant changed sign across the domain \
                         ({s} vs {} at {label}, q = {q:?}, theta = {theta:?}); \
                         a smooth bijection on a connected interior cannot reverse orientation",
                        lu.det_sign
                    )));
                }
                Some(_) => {}
            }
            let rcond = unit_free_rcond(k, &jac, &c_prime, &t_prime)
                .map_err(|e| err(format!("{label}: {e}")))?;
            if !rcond.is_finite() || rcond < RCOND_FLOOR {
                return Err(err(format!(
                    "ill-conditioned unit-free Jacobian S at {label} \
                     (rcond = {rcond:.3e} < {RCOND_FLOOR:.1e}, q = {q:?}, theta = {theta:?})"
                )));
            }

            // Condition 5: central finite differences of w(z) against S_ij.
            let (_, mismatch) = self
                .check_fd_unit_free(z, &jac, &c_prime, &t_prime)
                .map_err(|e| err(format!("{label}: {e}")))?;
            if let Some((row, col, analytic, fd, tol)) = mismatch {
                return Err(err(format!(
                    "Jacobian mismatch at {label} for output `{}` w.r.t. coordinate `{}`: \
                     analytic S = {:.10e}, central finite difference = {:.10e} \
                     (diff = {:.3e} > tol {:.1e}, q = {q:?}, theta = {theta:?})",
                    self.targets[row],
                    self.coordinates[col].name,
                    analytic,
                    fd,
                    (fd - analytic).abs(),
                    tol
                )));
            }
            Ok(rt_err)
        };

        // 1. Coordinate-side design points (§4).
        for (idx, z) in design.iter().enumerate() {
            let rt_err = check_coord_point(&format!("coordinate-side point {idx}"), z)?;
            points_checked += 1;
            max_round_trip_err = max_round_trip_err.max(rt_err);
        }

        // 2. Model-side design points under existing scalar target transforms
        //    (so every point lies strictly inside each target's box), plus
        //    chain starts (`extra_model_points`).
        let mut model_probes: Vec<(String, Vec<f64>)> = Vec::new();
        for (idx, w_box) in design.iter().enumerate() {
            let mut mpt = Vec::with_capacity(k);
            for i in 0..k {
                mpt.push(self.target_box_transforms[i].inverse(w_box[i]));
            }
            model_probes.push((format!("model-side point {idx}"), mpt));
        }
        for (idx, mpt) in extra_model_points.iter().enumerate() {
            if mpt.len() != k {
                return Err(err(format!(
                    "start point {idx}: expected {k} target values for `{}`, got {}",
                    self.name,
                    mpt.len()
                )));
            }
            model_probes.push((format!("start point {idx}"), mpt.clone()));
        }

        let mut q_rev = vec![0.0; k];
        let mut theta_back = vec![0.0; k];
        for (label, mpt) in &model_probes {
            // Condition 3: from_model returns finite point strictly inside each coordinate's kind.
            self.eval_from_model(mpt, &mut q_rev);
            let mut z_enc = vec![0.0; k];
            for j in 0..k {
                let c = &self.coordinates[j];
                let (lo, hi) = kind_domain(c.kind);
                if !in_open_domain(q_rev[j], lo, hi) {
                    return Err(err(format!(
                        "{label}: from_model({mpt:?}) produced `{}` = {} \
                         outside its coordinate domain ({lo}, {hi})",
                        c.name, q_rev[j]
                    )));
                }
                z_enc[j] = c.transform.forward(q_rev[j]);
                if !z_enc[j].is_finite() {
                    return Err(err(format!(
                        "{label}: non-finite unconstrained coordinate `{}` = {} at theta = {mpt:?}",
                        c.name, z_enc[j]
                    )));
                }
            }
            // Conditions 1, 2, 4 (reverse round-trip in unconstrained target values w).
            self.eval_to_model(&q_rev, &mut theta_back);
            for i in 0..k {
                let (lo, hi) = kind_domain(self.target_kinds[i]);
                if !in_open_domain(theta_back[i], lo, hi) {
                    return Err(err(format!(
                        "{label}: to_model(from_model({mpt:?})) produced `{}` = {} \
                         outside its target kind domain ({lo}, {hi})",
                        self.targets[i], theta_back[i]
                    )));
                }
                let w = self.target_kind_transforms[i].forward(mpt[i]);
                let w_back = self.target_kind_transforms[i].forward(theta_back[i]);
                let diff = (w_back - w).abs();
                let t_deriv = self.target_kind_transforms[i].deriv(w);
                let tol = round_trip_tol(w, mpt[i], t_deriv);
                if !w.is_finite() || !w_back.is_finite() || diff > tol {
                    return Err(err(format!(
                        "{label}: reverse round-trip failed for target `{}`: \
                         model = {:.10e}, recovered = {:.10e} \
                         (w = {:.10e}, w_back = {:.10e}, diff = {:.3e} > tol {:.3e})",
                        self.targets[i], mpt[i], theta_back[i], w, w_back, diff, tol
                    )));
                }
                max_round_trip_err = max_round_trip_err.max(diff);
            }
            // Conditions 5 & 6 at the encoded model-side point as well.
            let rt_err = check_coord_point(label, &z_enc)?;
            points_checked += 1;
            max_round_trip_err = max_round_trip_err.max(rt_err);
        }

        Ok(MapValidationStats {
            map_name: self.name.clone(),
            points_checked,
            max_round_trip_err,
        })
    }
}
