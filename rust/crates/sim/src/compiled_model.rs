use std::collections::HashMap;
use std::sync::Arc;
use ir::{Model, model::CompartmentKind};
use ir::expr::{BinOp, Expr, UnOp};
use crate::error::{CollapseKind, SimError};
use crate::resolved_expr::{ResolvedExpr, ResolveCtx, resolve_expr};
use crate::state::{IntState, RealState};

/// A forcing, compiled for evaluation.
///
/// Scalar coefficients are `ResolvedExpr`, evaluated against the params slice
/// at every call, as rates and observation likelihoods are. A coefficient that
/// references a parameter (`amplitude = alpha`) therefore follows that
/// parameter during a fit; there is no `f64` slot for it to be fixed into.
/// `Sinusoidal`, `Periodic`, `Fourier`, `PeriodicSpline` and `BSpline` carry
/// live coefficients.
///
/// Structural data is precomputed `f64`: interpolation knot arrays, the
/// cubic-spline basis (a construction-time Thomas solve), a spline's period,
/// window and breakpoints, and piecewise breakpoints and values. A structure
/// derived from them at construction cannot follow a parameter, so an entry
/// that references one is refused at construction (`eval_structural`).
#[derive(Debug, Clone)]
pub enum CompiledTimeFuncKind {
    Sinusoidal {
        amplitude: ResolvedExpr,
        period: ResolvedExpr,
        phase: ResolvedExpr,
        baseline: ResolvedExpr,
    },
    Piecewise   { breakpoints: Vec<f64>, values: Vec<f64> },
    Interpolated { times: Vec<f64>, values: Vec<f64> },
    /// Piecewise constant: value holds until the next grid point.
    /// Matches pomp's `covariate_table(order = "constant")`.
    Constant { times: Vec<f64>, values: Vec<f64> },
    CubicSpline(CubicSpline),
    Periodic    { period: ResolvedExpr, values: Vec<ResolvedExpr> },
    /// A finite Fourier series. `period` is a live coefficient, evaluated at
    /// every call; `harmonics` is `[(a_1, b_1), (a_2, b_2), …]`, live
    /// coefficient pairs.
    Fourier { period: ResolvedExpr, harmonics: Vec<(ResolvedExpr, ResolvedExpr)> },
    /// A periodic B-spline with uniform knots. The period is structural; the
    /// coefficients are live, as Fourier's harmonics are.
    PeriodicSpline(CompiledPeriodicSpline),
    /// A clamped B-spline over a window, held at its end values outside it.
    /// Knots are structural; the coefficients are live.
    BSpline(CompiledBSpline),
}

/// `link = log` maps the basis sum g to exp(g); identity leaves it.
#[inline]
fn apply_link(link: ir::time_func::SplineLink, g: f64) -> f64 {
    match link {
        ir::time_func::SplineLink::Identity => g,
        ir::time_func::SplineLink::Log => g.exp(),
    }
}

/// A compiled `bspline` forcing: checked knots and degree, one live
/// coefficient per basis function, and the link. A call evaluates only the
/// `degree + 1` coefficients nonzero at the clamped time.
#[derive(Debug, Clone)]
pub struct CompiledBSpline {
    knots: crate::bspline::Knots,
    degree: usize,
    coefs: CompiledSplineCoefs,
    link: ir::time_func::SplineLink,
}

/// A `bspline`'s coefficients, compiled.
#[derive(Debug, Clone)]
pub enum CompiledSplineCoefs {
    /// One live expression per basis function.
    Explicit(Vec<ResolvedExpr>),
    /// The whitened penalized curve: the coefficients are
    /// w = level·1 + slope·(ξ − t_m·1) + (scale/κ)·M·modes, so
    /// g(t) = level + slope·(t_c − t_m) + (scale/κ) Σᵢ modesᵢ Wᵢ(t_c), with
    /// Wᵢ = Σⱼ M_ji Bⱼ (partition of unity and linear precision give the first
    /// two terms without the basis). `whitening` is built from the resolved
    /// knots; κ = √(K − 2)·per^{3/2}.
    Smooth {
        level: ResolvedExpr,
        slope: ResolvedExpr,
        scale: ResolvedExpr,
        modes: Vec<ResolvedExpr>,
        whitening: std::sync::Arc<crate::spline_penalty::Whitening>,
        kappa: f64,
    },
}

impl CompiledBSpline {
    /// Refuses a degree above [`crate::bspline::MAX_DEGREE`], an explicit
    /// coefficient count other than `n_intervals + degree`, and a smooth form
    /// whose whitening is not for these knots and degree or whose mode count
    /// is not K − 2.
    pub fn new(
        knots: crate::bspline::Knots,
        degree: usize,
        coefs: CompiledSplineCoefs,
        link: ir::time_func::SplineLink,
    ) -> Result<Self, String> {
        if degree > crate::bspline::MAX_DEGREE {
            return Err(format!("degree ({degree}) must be at most {}", crate::bspline::MAX_DEGREE));
        }
        let n_basis = knots.n_intervals() + degree;
        match &coefs {
            CompiledSplineCoefs::Explicit(cs) if cs.len() != n_basis => {
                return Err(format!(
                    "coefs length ({}) must equal the number of basis functions ({n_basis}: \
                     {} intervals + degree {degree})",
                    cs.len(),
                    knots.n_intervals()
                ));
            }
            CompiledSplineCoefs::Smooth { modes, whitening, .. } => {
                if whitening.n_basis() != n_basis {
                    return Err(format!("the whitening has {} basis functions, the knots {n_basis}", whitening.n_basis()));
                }
                if modes.len() != n_basis - 2 {
                    return Err(format!("smooth needs {} modes (n_basis − 2), got {}", n_basis - 2, modes.len()));
                }
            }
            CompiledSplineCoefs::Explicit(_) => {}
        }
        Ok(CompiledBSpline { knots, degree, coefs, link })
    }

    /// Every live expression the forcing reads (coefficients, or the smooth
    /// form's level, slope, scale and modes).
    pub fn exprs(&self) -> Vec<&ResolvedExpr> {
        match &self.coefs {
            CompiledSplineCoefs::Explicit(cs) => cs.iter().collect(),
            CompiledSplineCoefs::Smooth { level, slope, scale, modes, .. } => {
                [level, slope, scale].into_iter().chain(modes).collect()
            }
        }
    }

    /// The window end b, clamped into: t_c = clamp(t, a, b).
    #[inline]
    fn clamp(&self, t: f64) -> f64 {
        let (a, b) = self.knots.window();
        t.clamp(a, b)
    }

    /// f(t) = h(g(clamp(t, a, b))), h the link, evaluating each live
    /// expression it reads through `value`.
    #[inline]
    pub fn eval(&self, t: f64, mut value: impl FnMut(&ResolvedExpr) -> f64) -> f64 {
        let s = crate::bspline::span(&self.knots, self.degree, t);
        let g = match &self.coefs {
            CompiledSplineCoefs::Explicit(cs) => {
                let mut g = 0.0;
                for (r, &v) in s.values.iter().enumerate().take(self.degree + 1) {
                    g += v * value(&cs[s.first + r]);
                }
                g
            }
            CompiledSplineCoefs::Smooth { level, slope, scale, modes, whitening, kappa } => {
                let tc = self.clamp(t);
                let mut curv = 0.0;
                for (i, z) in modes.iter().enumerate() {
                    let zi = value(z);
                    let mut wi = 0.0;
                    for (r, &v) in s.values.iter().enumerate().take(self.degree + 1) {
                        wi += v * whitening.m.at(s.first + r, i);
                    }
                    curv += zi * wi;
                }
                value(level) + value(slope) * (tc - whitening.t_mid) + value(scale) / kappa * curv
            }
        };
        apply_link(self.link, g)
    }

    /// A `forcing_basis` in `space` at t, before the link: Bₖ(t_c);
    /// Wₖ(t_c)/κ; or t_c − t_m. NaN for an index outside the space or a space
    /// this forcing lacks (validation refuses both first).
    #[inline]
    pub fn basis(&self, t: f64, k: usize, space: ir::expr::BasisSpace) -> f64 {
        use ir::expr::BasisSpace;
        match (space, &self.coefs) {
            (BasisSpace::Spline, _) => crate::bspline::basis(&self.knots, self.degree, t, k),
            (BasisSpace::Whitened, CompiledSplineCoefs::Smooth { whitening, kappa, .. }) if k < whitening.n_modes() => {
                let s = crate::bspline::span(&self.knots, self.degree, t);
                let mut w = 0.0;
                for (r, &v) in s.values.iter().enumerate().take(self.degree + 1) {
                    w += v * whitening.m.at(s.first + r, k);
                }
                w / kappa
            }
            (BasisSpace::Linear, CompiledSplineCoefs::Smooth { whitening, .. }) if k == 0 => {
                self.clamp(t) - whitening.t_mid
            }
            (BasisSpace::Whitened | BasisSpace::Linear, _) => f64::NAN,
        }
    }

    /// The number of B-spline basis functions, K.
    pub fn n_basis(&self) -> usize {
        self.knots.n_intervals() + self.degree
    }

    /// The window [a, b] the curve is defined on; it holds its end values
    /// outside it.
    pub fn window(&self) -> (f64, f64) {
        self.knots.window()
    }

    /// The smooth form's whitening, when it has one.
    pub fn whitening(&self) -> Option<&crate::spline_penalty::Whitening> {
        match &self.coefs {
            CompiledSplineCoefs::Smooth { whitening, .. } => Some(whitening),
            CompiledSplineCoefs::Explicit(_) => None,
        }
    }
}

/// A compiled `periodic_spline` forcing: the structural basis (period,
/// n_basis, degree), checked once, and one live coefficient expression per
/// basis function, evaluated per call against the params slice. A call
/// evaluates only the `degree + 1` coefficients nonzero at `t`.
#[derive(Debug, Clone)]
pub struct CompiledPeriodicSpline {
    basis: crate::periodic_bspline::PeriodicBasis,
    coefs: Vec<ResolvedExpr>,
    link: ir::time_func::SplineLink,
}

impl CompiledPeriodicSpline {
    /// Refuses a coefficient count other than `basis.n_basis()`.
    pub fn new(
        basis: crate::periodic_bspline::PeriodicBasis,
        coefs: Vec<ResolvedExpr>,
        link: ir::time_func::SplineLink,
    ) -> Result<Self, String> {
        if coefs.len() != basis.n_basis() {
            return Err(format!(
                "coefs length ({}) must equal n_basis ({})",
                coefs.len(),
                basis.n_basis()
            ));
        }
        Ok(CompiledPeriodicSpline { basis, coefs, link })
    }

    /// The live coefficient expressions, in basis order.
    pub fn coefs(&self) -> &[ResolvedExpr] {
        &self.coefs
    }

    /// f(t), evaluating each coefficient it reads through `value`.
    #[inline]
    pub fn eval(&self, t: f64, mut value: impl FnMut(&ResolvedExpr) -> f64) -> f64 {
        apply_link(self.link, self.basis.eval(t, |k| value(&self.coefs[k])))
    }

    /// Bₖ(t), basis function `k` of the sum, before the link.
    #[inline]
    pub fn basis(&self, t: f64, k: usize) -> f64 {
        self.basis.basis(t, k)
    }

    pub fn n_basis(&self) -> usize {
        self.coefs.len()
    }
}

/// Natural cubic spline with precomputed coefficients.
/// S_i(x) = a_i + b_i(x - x_i) + c_i(x - x_i)² + d_i(x - x_i)³
#[derive(Debug, Clone)]
pub struct CubicSpline {
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub d: Vec<f64>,
}

impl CubicSpline {
    /// Build a natural cubic spline (second derivative = 0 at endpoints).
    /// Thomas algorithm on the tridiagonal system, O(n).
    pub fn new(xs: &[f64], ys: &[f64]) -> Self {
        let n = xs.len();
        assert!(n >= 2 && n == ys.len());
        // Validate strictly increasing x-values
        for i in 0..n - 1 {
            assert!(xs[i] < xs[i + 1],
                "CubicSpline: x-values must be strictly increasing, but xs[{}]={} >= xs[{}]={}",
                i, xs[i], i + 1, xs[i + 1]);
        }
        if n == 2 {
            let slope = (ys[1] - ys[0]) / (xs[1] - xs[0]);
            return CubicSpline {
                xs: xs.to_vec(), ys: ys.to_vec(),
                b: vec![slope, slope], c: vec![0.0, 0.0], d: vec![0.0, 0.0],
            };
        }
        let nm1 = n - 1;
        let h: Vec<f64> = (0..nm1).map(|i| xs[i + 1] - xs[i]).collect();

        // Build tridiagonal system for c coefficients
        // Equations: h[i-1]*c[i-1] + 2*(h[i-1]+h[i])*c[i] + h[i]*c[i+1]
        //            = 3*((y[i+1]-y[i])/h[i] - (y[i]-y[i-1])/h[i-1])
        let mut alpha = vec![0.0; n];
        for i in 1..nm1 {
            alpha[i] = 3.0 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1]);
        }

        // Thomas algorithm: forward sweep
        let mut l = vec![1.0; n];
        let mut mu = vec![0.0; n];
        let mut z = vec![0.0; n];
        for i in 1..nm1 {
            l[i] = 2.0 * (xs[i + 1] - xs[i - 1]) - h[i - 1] * mu[i - 1];
            mu[i] = h[i] / l[i];
            z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
        }

        // Back substitution
        let mut c = vec![0.0; n]; // natural: c[0] = c[n-1] = 0
        for j in (0..nm1).rev() {
            c[j] = z[j] - mu[j] * c[j + 1];
        }

        // Compute b, d from c
        let mut b = vec![0.0; n];
        let mut d = vec![0.0; n];
        for i in 0..nm1 {
            b[i] = (ys[i + 1] - ys[i]) / h[i] - h[i] * (c[i + 1] + 2.0 * c[i]) / 3.0;
            d[i] = (c[i + 1] - c[i]) / (3.0 * h[i]);
        }

        CubicSpline { xs: xs.to_vec(), ys: ys.to_vec(), b, c, d }
    }

    /// Evaluate the spline at time t. Clamps to boundary values.
    pub fn eval(&self, t: f64) -> f64 {
        let n = self.xs.len();
        if t <= self.xs[0] { return self.ys[0]; }
        if t >= self.xs[n - 1] { return self.ys[n - 1]; }
        // Binary search for segment
        let mut lo = 0;
        let mut hi = n - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.xs[mid] > t { hi = mid; } else { lo = mid; }
        }
        let dx = t - self.xs[lo];
        self.ys[lo] + self.b[lo] * dx + self.c[lo] * dx * dx + self.d[lo] * dx * dx * dx
    }
}

#[derive(Debug, Clone)]
pub struct CompiledTimeFunc {
    pub kind: CompiledTimeFuncKind,
    /// A shift of the forcing's argument: with `Some(lag)` the forcing is
    /// evaluated at `t − lag`, for every `CompiledTimeFuncKind` alike. `lag`
    /// is a live coefficient (a constant, a `Param`, or arithmetic over them,
    /// as `resolve_coeff` admits) in model time units. `None` is no shift.
    pub lag: Option<ResolvedExpr>,
    /// The range the forcing is defined on, for the kinds that have one (a
    /// data table's first to last time, a `bspline` window); `None` for the
    /// periodic kinds and `piecewise`, which are defined for all time. Every
    /// evaluation notes its time against it ([`Self::note_evaluated_at`]).
    pub range: Option<std::sync::Arc<crate::forcing_range::DefinedRange>>,
    /// A data-table forcing held at its value at one argument for every later
    /// argument ([`CompiledModel::hold_forcing_after`]); `None` for every
    /// forcing a run has not been told to hold.
    pub held: Option<HeldAfter>,
}

/// A forcing held from an argument on: for every argument after `from` its
/// value is `value`, the forcing's value at `from`, and its table is not read.
/// At and before `from` the forcing is evaluated as it is defined.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeldAfter {
    /// The last argument (the forcing's time, `t − lag` for a lagged forcing)
    /// at which the table is read, in model time.
    pub from: f64,
    /// The forcing's value at `from`.
    pub value: f64,
}

impl CompiledTimeFunc {
    /// Record an evaluation at `t` (already shifted by the lag) when it falls
    /// outside the forcing's range. Reads one slot per side and writes it at
    /// most once ([`crate::forcing_range`]); the value evaluated is unchanged.
    #[inline]
    pub fn note_evaluated_at(&self, t: f64) {
        if let Some(r) = &self.range {
            r.note(t);
        }
    }

    /// The forcing's value at the argument `t` (already shifted by the lag).
    /// A held forcing returns its held value after the hold's `from` without
    /// reading its table, so no evaluation there is outside the table's range;
    /// every other evaluation is noted against the range and evaluated as the
    /// forcing is defined.
    #[inline]
    pub fn value_at(&self, t: f64, ctx: &crate::propensity::EvalCtx<'_>) -> f64 {
        if let Some(h) = &self.held {
            if t > h.from {
                return h.value;
            }
        }
        self.note_evaluated_at(t);
        crate::propensity::eval_forcing(&self.kind, t, ctx)
    }

    /// Like [`Self::value_at`], accelerating table-backed forcings
    /// (`Interpolated` / `Constant`) with a per-caller monotonic bracket `hint`.
    #[inline]
    pub fn value_at_hinted(
        &self,
        t: f64,
        ctx: &crate::propensity::EvalCtx<'_>,
        hint: &mut usize,
    ) -> f64 {
        if let Some(h) = &self.held {
            if t > h.from {
                return h.value;
            }
        }
        self.note_evaluated_at(t);
        crate::propensity::eval_forcing_hinted(&self.kind, t, ctx, hint)
    }

    /// The defined range of `kind`, for the kinds that hold an end value
    /// outside one.
    fn defined_range(
        name: &str,
        kind: &CompiledTimeFuncKind,
        lagged: bool,
    ) -> Option<std::sync::Arc<crate::forcing_range::DefinedRange>> {
        use crate::forcing_range::{DefinedRange, RangeKind};
        let (range_kind, lo, hi) = match kind {
            CompiledTimeFuncKind::Interpolated { times, .. } | CompiledTimeFuncKind::Constant { times, .. } => {
                (RangeKind::DataTable, *times.first()?, *times.last()?)
            }
            CompiledTimeFuncKind::CubicSpline(s) => (RangeKind::DataTable, *s.xs.first()?, *s.xs.last()?),
            CompiledTimeFuncKind::BSpline(b) => {
                let (a, z) = b.window();
                (RangeKind::Window, a, z)
            }
            CompiledTimeFuncKind::Sinusoidal { .. }
            | CompiledTimeFuncKind::Piecewise { .. }
            | CompiledTimeFuncKind::Periodic { .. }
            | CompiledTimeFuncKind::Fourier { .. }
            | CompiledTimeFuncKind::PeriodicSpline(_) => return None,
        };
        Some(std::sync::Arc::new(DefinedRange::new(name, range_kind, lo, hi, lagged)))
    }
}

/// Recursively collect integer compartment local indices referenced in an expression.
fn collect_int_comp_deps(
    expr: &Expr,
    comp_index: &HashMap<String, usize>,
    global_to_int: &[Option<usize>],
    bindings: &HashMap<&str, &Expr>,
    deps: &mut std::collections::HashSet<usize>,
) {
    match expr {
        Expr::Pop(p) => {
            if let Some(&global) = comp_index.get(p.pop.as_str()) {
                if let Some(local) = global_to_int[global] {
                    deps.insert(local);
                }
            }
        }
        Expr::PopSum(ps) => {
            for name in &ps.pop_sum {
                if let Some(&global) = comp_index.get(name.as_str()) {
                    if let Some(local) = global_to_int[global] {
                        deps.insert(local);
                    }
                }
            }
        }
        Expr::BinOp(w) => {
            collect_int_comp_deps(&w.bin_op.left, comp_index, global_to_int, bindings, deps);
            collect_int_comp_deps(&w.bin_op.right, comp_index, global_to_int, bindings, deps);
        }
        Expr::UnOp(w) => {
            collect_int_comp_deps(&w.un_op.arg, comp_index, global_to_int, bindings, deps);
        }
        Expr::Cond(w) => {
            collect_int_comp_deps(&w.cond.pred, comp_index, global_to_int, bindings, deps);
            collect_int_comp_deps(&w.cond.then, comp_index, global_to_int, bindings, deps);
            collect_int_comp_deps(&w.cond.else_, comp_index, global_to_int, bindings, deps);
        }
        Expr::TableLookup(w) => {
            for idx_expr in &w.table_lookup.indices {
                collect_int_comp_deps(idx_expr, comp_index, global_to_int, bindings, deps);
            }
        }
        Expr::Reduce(w) => {
            for t in &w.reduce {
                collect_int_comp_deps(t, comp_index, global_to_int, bindings, deps);
            }
        }
        // A binding's compartment dependencies are those of its body. Without
        // them Gillespie's sparse update would not recompute this transition
        // when a compartment the binding reads changes, and would run on a
        // stale propensity. Bindings are acyclic, so this terminates.
        Expr::BindingRef(w) => {
            if let Some(body) = bindings.get(w.binding_ref.as_str()) {
                collect_int_comp_deps(body, comp_index, global_to_int, bindings, deps);
            }
        }
        // A per-eval body reads only parameters and tables.
        Expr::PerEvalRef(_) => {}
        // `unchecked_dim(inner)` is the identity at run time, so its
        // dependencies are those of `inner`; the catch-all below would drop a
        // compartment read only through it.
        Expr::UncheckedDim(w) => {
            collect_int_comp_deps(&w.unchecked_dim.inner, comp_index, global_to_int, bindings, deps);
        }
        // Const, Param, Time, TimeFunc: no compartment dependencies
        _ => {}
    }
}

/// [`expr_is_time_dependent_memo`] with a fresh memo, for the unit tests below.
#[cfg(test)]
fn expr_is_time_dependent(expr: &Expr, bindings: &HashMap<&str, &Expr>) -> bool {
    expr_is_time_dependent_memo(expr, bindings, &mut HashMap::new())
}

/// True if the expression's value depends on simulation time `t`, through a
/// named time function (`TimeFunc`, e.g. a seasonal forcing) or a bare time
/// reference (`Time`, e.g. `t` in `lambda / (1 + exp(-(t-tau)/w))`), directly
/// or through a binding.
///
/// This builds `time_dep_transitions`, one half of the `TIME_VARYING_RATES`
/// requirement that makes the Gillespie backend refuse the model. A case
/// missed here would let Gillespie run a rate that changes during its waits
/// and hold it at a stale value.
///
/// `memo` caches, per binding, whether its body is time-dependent, so a rate
/// that reuses a shared aggregate (e.g. a mean-field `sum` over H strata) does
/// not re-descend the O(H) binding body once per transition. Share one `memo`
/// across a whole transition scan; without it a globally coupled model costs
/// O(H²) at build.
fn expr_is_time_dependent_memo(
    expr: &Expr,
    bindings: &HashMap<&str, &Expr>,
    memo: &mut HashMap<String, bool>,
) -> bool {
    match expr {
        Expr::Time(_) | Expr::TimeFunc(_) => true,
        Expr::BinOp(w) => {
            expr_is_time_dependent_memo(&w.bin_op.left, bindings, memo)
                || expr_is_time_dependent_memo(&w.bin_op.right, bindings, memo)
        }
        Expr::UnOp(w) => expr_is_time_dependent_memo(&w.un_op.arg, bindings, memo),
        Expr::Cond(w) => {
            expr_is_time_dependent_memo(&w.cond.pred, bindings, memo)
                || expr_is_time_dependent_memo(&w.cond.then, bindings, memo)
                || expr_is_time_dependent_memo(&w.cond.else_, bindings, memo)
        }
        Expr::TableLookup(w) => w.table_lookup.indices.iter()
            .any(|e| expr_is_time_dependent_memo(e, bindings, memo)),
        // A sum that transitively reads a time function is time-dependent, or
        // Gillespie would hold it at its value at t = 0.
        Expr::Reduce(w) => w.reduce.iter().any(|e| expr_is_time_dependent_memo(e, bindings, memo)),
        // A binding is time-dependent iff its body is. A state-only
        // aggregate (`N`, `I_lga`) is not, so a rate reads the same here
        // whether the aggregate is inlined or hoisted into a binding. Bindings
        // are acyclic, so this terminates.
        Expr::BindingRef(w) => {
            let name = w.binding_ref.as_str();
            if let Some(&v) = memo.get(name) {
                return v;
            }
            let v = match bindings.get(name) {
                Some(body) => expr_is_time_dependent_memo(body, bindings, memo),
                None => false,
            };
            memo.insert(name.to_string(), v);
            v
        }
        // A per-eval body reads only parameters and tables, never `t`, `dt` or
        // a forcing (`per_eval_staging_violation`, checked in
        // `CompiledModel::new`).
        Expr::PerEvalRef(_) => false,
        // `unchecked_dim(inner)` is the identity at run time, so it is
        // time-dependent iff `inner` is; a forcing wrapped to satisfy the
        // dimension checker (`unchecked_dim(seasonal(t), …)`) would otherwise
        // fall to the catch-all and be held at its value at t = 0.
        Expr::UncheckedDim(w) => expr_is_time_dependent_memo(&w.unchecked_dim.inner, bindings, memo),
        _ => false,
    }
}

/// True if `expr` reads a real compartment, one of `real`, directly or through
/// a binding. A real compartment follows its `ode {}` equation continuously, so
/// a rate that reads one changes between transition events. `memo` caches the
/// answer per binding, as in [`expr_is_time_dependent_memo`]. Matched
/// exhaustively, so a new `Expr` variant must decide here whether it can read a
/// compartment.
fn expr_reads_real_compartment_memo(
    expr: &Expr,
    real: &std::collections::HashSet<&str>,
    bindings: &HashMap<&str, &Expr>,
    memo: &mut HashMap<String, bool>,
) -> bool {
    let reads = |e: &Expr, memo: &mut HashMap<String, bool>| {
        expr_reads_real_compartment_memo(e, real, bindings, memo)
    };
    match expr {
        Expr::Pop(p) => real.contains(p.pop.as_str()),
        Expr::PopSum(ps) => ps.pop_sum.iter().any(|n| real.contains(n.as_str())),
        Expr::BinOp(w) => reads(&w.bin_op.left, memo) || reads(&w.bin_op.right, memo),
        Expr::UnOp(w) => reads(&w.un_op.arg, memo),
        Expr::Cond(w) => {
            reads(&w.cond.pred, memo) || reads(&w.cond.then, memo) || reads(&w.cond.else_, memo)
        }
        Expr::TableLookup(w) => w.table_lookup.indices.iter().any(|e| reads(e, memo)),
        Expr::Reduce(w) => w.reduce.iter().any(|e| reads(e, memo)),
        Expr::UncheckedDim(w) => reads(&w.unchecked_dim.inner, memo),
        Expr::BindingRef(w) => {
            let name = w.binding_ref.as_str();
            if let Some(&v) = memo.get(name) {
                return v;
            }
            let v = bindings.get(name).is_some_and(|body| reads(body, memo));
            memo.insert(name.to_string(), v);
            v
        }
        // A per-eval body reads only parameters and tables; the rest are leaves
        // that name no compartment.
        Expr::Const(_)
        | Expr::Param(_)
        | Expr::ConstRef(_)
        | Expr::Time(_)
        | Expr::Dt(_)
        | Expr::TimeFunc(_)
        | Expr::Projected(_)
        | Expr::UnitLiteral(_)
        | Expr::PerEvalRef(_)
        | Expr::ObsColumnRef(_)
        | Expr::ObsFlowRef(_)
        | Expr::ObsAnchor(_)
        | Expr::ForcingBasis(_) => false,
    }
}

/// Refuses a model that still carries an unresolved observation anchor: an
/// anchored simulation start or horizon, an anchored scenario horizon, or an
/// anchored forcing breakpoint.
///
/// Each message names the anchored construct and the flag that supplies the
/// observation times, because "resolve it" does not tell the user which
/// construct is anchored or where the data come from.
fn refuse_unresolved_anchors(model: &Model) -> Result<(), SimError> {
    const HOW: &str = "An observation anchor resolves from the run's bound observation \
                       streams, so the command must have data: pass `--fit <fit.toml | fit \
                       run dir>` on `simulate`, `--data`/`--fit` on `pfilter` or `profile`, \
                       or run it through a command that binds data by construction \
                       (`fit run`, `camdl predict`).";

    if let Some(a) = &model.simulation.t_start_anchor {
        return Err(SimError::Validation(format!(
            "the model's simulation start is anchored (`simulate {{ from = {a} }}`) and has \
             not been resolved. {HOW}"
        )));
    }
    if let Some(a) = &model.simulation.t_end_anchor {
        return Err(SimError::Validation(format!(
            "the model's simulation horizon is anchored (`simulate {{ to = {a} }}`) and has \
             not been resolved. {HOW}"
        )));
    }
    if let Some(p) = model.presets.iter().find(|p| p.t_end_anchor.is_some()) {
        let a = p.t_end_anchor.as_ref().expect("find matched on is_some");
        return Err(SimError::Validation(format!(
            "scenario '{}' declares an anchored horizon (`simulate {{ to = {a} }}`) that has \
             not been resolved. {HOW}",
            p.name
        )));
    }
    // Forcing knots. Only `breakpoints` can carry an anchor (the DSL accepts
    // one only under that key), but the walk covers every forcing expression,
    // so an anchor emitted anywhere else is refused too.
    for tf in &model.time_functions {
        for e in forcing_exprs(&tf.kind) {
            if let Some(a) = first_obs_anchor(e) {
                return Err(SimError::Validation(format!(
                    "forcing '{}' has an anchored breakpoint (`{a}`) that has not been \
                     resolved. {HOW}",
                    tf.name
                )));
            }
        }
    }
    Ok(())
}

/// Every expression a forcing kind carries (knots, values, coefficients).
/// Exhaustive over `TimeFuncKind` (no `_` arm) so a new forcing kind has to
/// declare whether its expressions are walked by the anchor guard.
fn forcing_exprs(k: &ir::time_func::TimeFuncKind) -> Vec<&Expr> {
    use ir::time_func::TimeFuncKind as K;
    match k {
        K::Sinusoidal(s) => vec![&s.amplitude, &s.period, &s.phase, &s.baseline],
        K::Piecewise(p) => p.breakpoints.iter().chain(&p.values).collect(),
        K::Interpolated(i) => match &i.source {
            ir::time_func::InterpSource::Knots { times, values } => times.iter().chain(values).collect(),
            // Bound to knots before the model is built; it carries no expression.
            ir::time_func::InterpSource::External(_) => Vec::new(),
        },
        K::Periodic(p) => std::iter::once(&p.period).chain(&p.values).collect(),
        K::Fourier(f) => std::iter::once(&f.period)
            .chain(f.harmonics.iter().flat_map(|(a, b)| [a, b]))
            .collect(),
        K::PeriodicSpline(s) => std::iter::once(&s.period).chain(&s.coefs).collect(),
        K::BSpline(b) => {
            let knots: Vec<&Expr> = match &b.knots {
                ir::time_func::BSplineKnots::Uniform { lower, upper, .. } => vec![lower, upper],
                ir::time_func::BSplineKnots::Explicit { breakpoints } => breakpoints.iter().collect(),
            };
            knots.into_iter().chain(b.coefs.exprs()).collect()
        }
    }
}

/// The first observation anchor anywhere in an expression tree, if any.
fn first_obs_anchor(e: &Expr) -> Option<&ir::anchor::AnchoredTime> {
    match e {
        Expr::ObsAnchor(w) => Some(&w.obs_anchor),
        Expr::BinOp(w) => {
            first_obs_anchor(&w.bin_op.left).or_else(|| first_obs_anchor(&w.bin_op.right))
        }
        Expr::UnOp(w) => first_obs_anchor(&w.un_op.arg),
        Expr::Cond(w) => first_obs_anchor(&w.cond.pred)
            .or_else(|| first_obs_anchor(&w.cond.then))
            .or_else(|| first_obs_anchor(&w.cond.else_)),
        Expr::TableLookup(w) => w.table_lookup.indices.iter().find_map(first_obs_anchor),
        Expr::Reduce(w) => w.reduce.iter().find_map(first_obs_anchor),
        Expr::UncheckedDim(w) => first_obs_anchor(&w.unchecked_dim.inner),
        Expr::Const(_) | Expr::UnitLiteral(_) | Expr::ConstRef(_) | Expr::Param(_) | Expr::Pop(_) | Expr::PopSum(_)
        | Expr::Time(_) | Expr::Dt(_) | Expr::TimeFunc(_) | Expr::ForcingBasis(_) | Expr::Projected(_)
        | Expr::ObsColumnRef(_) | Expr::ObsFlowRef(_) | Expr::BindingRef(_) | Expr::PerEvalRef(_) => None,
    }
}

/// True if `expr` directly references a `Param`.
///
/// Bindings must be state-only (`d(binding)/dθ ≡ 0`): the OCaml autodiff
/// differentiates a `BindingRef` to 0 with respect to a parameter, and
/// `inference::gradient_capability::collect_param_refs` collects nothing from
/// one, and both are correct only under that invariant. A `Param` inside a
/// binding body would silently zero a real gradient. Matched exhaustively, so
/// a new `Expr` variant must be classified here. Does not recurse through
/// `BindingRef`: the caller checks every binding, so a `Param` reachable only
/// through another binding is found when that binding is checked.
fn expr_refs_param(expr: &Expr) -> bool {
    match expr {
        Expr::Param(_) => true,
        Expr::BinOp(w) => expr_refs_param(&w.bin_op.left) || expr_refs_param(&w.bin_op.right),
        Expr::UnOp(w) => expr_refs_param(&w.un_op.arg),
        Expr::Cond(w) => {
            expr_refs_param(&w.cond.pred)
                || expr_refs_param(&w.cond.then)
                || expr_refs_param(&w.cond.else_)
        }
        Expr::TableLookup(w) => w.table_lookup.indices.iter().any(expr_refs_param),
        Expr::Reduce(w) => w.reduce.iter().any(expr_refs_param),
        Expr::UncheckedDim(w) => expr_refs_param(&w.unchecked_dim.inner),
        // Leaves and nodes not traversed. A model constant is not a parameter.
        // `BindingRef` is not followed (see the doc above). `PerEvalRef` is
        // not followed either; this check runs only on `model.bindings`.
        Expr::Const(_)
        | Expr::UnitLiteral(_)
        | Expr::ConstRef(_)
        | Expr::Pop(_)
        | Expr::PopSum(_)
        | Expr::Time(_)
        | Expr::Dt(_)
        | Expr::TimeFunc(_) | Expr::ForcingBasis(_)
        | Expr::Projected(_)
        | Expr::ObsColumnRef(_)
        | Expr::ObsFlowRef(_)
        | Expr::BindingRef(_)
        // An observation anchor is not a parameter reference, and
        // `CompiledModel::new` refuses a model that still carries one before
        // this check runs.
        | Expr::ObsAnchor(_)
        | Expr::PerEvalRef(_) => false,
    }
}

/// Why [`eval_table_expr`] could not give an expression a value.
enum StructuralEvalError {
    /// The expression is arithmetic this evaluator computes, and it has no
    /// finite value.
    NoValue(NoValue),
    /// The expression holds a node other than a number, a model constant, a
    /// parameter, or arithmetic over those.
    Unsupported,
    /// A model constant or parameter the expression names does not exist.
    Lookup(SimError),
}

/// Why arithmetic over numbers, model constants and parameters has no finite
/// value.
enum NoValue {
    /// It holds an operation with no defined result.
    Undefined(CollapseKind),
    /// It holds an operation on finite numbers whose result is `±inf`.
    Overflow,
    /// It reads `leaf` (a number, a model constant or a parameter), whose
    /// value is NaN or `±inf`.
    NonFiniteLeaf { leaf: String, value: f64 },
}

impl NoValue {
    /// The clause that follows the expression's name in a refusal.
    fn cause(&self) -> String {
        match self {
            NoValue::Undefined(kind) => {
                let operation = match kind {
                    CollapseKind::DivByZero => "a division by zero",
                    CollapseKind::ModByZero => "a modulus by zero",
                    CollapseKind::PowNanInf => "a power whose result is not finite",
                    CollapseKind::SqrtNegative => "the square root of a negative number",
                    CollapseKind::LogNonPositive => "the logarithm of a number that is not positive",
                    CollapseKind::UnOpNan => "a function whose result is not a number",
                    // The structural evaluator raises no error of this kind;
                    // the rate guard does (`propensity::guard_propensity`).
                    CollapseKind::NonFiniteRate => "arithmetic whose result is not finite",
                };
                format!("contains {operation}")
            }
            NoValue::Overflow => "contains arithmetic with a result too large for a number".to_string(),
            NoValue::NonFiniteLeaf { leaf, value } => format!("reads {leaf}, whose value is {value}"),
        }
    }
}

/// `` `what` `expr` ``, or `what` alone for an expression `render_expr` cannot
/// spell (it spells only `+ - * /`).
fn name_value(what: &str, expr: &Expr) -> String {
    let shown = render_expr(expr);
    if shown.contains('…') { what.to_string() } else { format!("{what} `{shown}`") }
}

impl StructuralEvalError {
    /// The error `CompiledModel::new` returns for `expr`, the value `what` of
    /// the forcing named `forcing`, which is fixed when the model is built.
    fn at(self, forcing: &str, what: &str, expr: &Expr) -> SimError {
        let value = name_value(what, expr);
        match self {
            StructuralEvalError::NoValue(why) => SimError::Validation(format!(
                "forcing '{forcing}': {value} {}, so it has no value. It is fixed \
                 when the model is built: correct the arithmetic, or write the finite \
                 value you mean. --allow-degenerate-rates does not apply here; it \
                 covers rates evaluated while the model runs.",
                why.cause()
            )),
            StructuralEvalError::Unsupported => SimError::Validation(format!(
                "forcing '{forcing}': {value} is not a value that can be computed \
                 when the model is built. It may hold numbers, model constants, \
                 parameters, and arithmetic over them; it cannot reference compartment \
                 state, time, another forcing, a table, or a binding."
            )),
            StructuralEvalError::Lookup(e) => e,
        }
    }

    /// The error `CompiledModel::new` returns for `expr`, a coefficient `what`
    /// of the forcing named `forcing`. A coefficient is read each time the
    /// forcing is evaluated; this is the check made once when the model is
    /// built, at its default parameter values `params`.
    fn at_default_params(
        self,
        forcing: &str,
        what: &str,
        expr: &Expr,
        param_index: &HashMap<String, usize>,
        params: &[f64],
    ) -> SimError {
        let value = name_value(what, expr);
        let why = match self {
            StructuralEvalError::NoValue(why) => why,
            StructuralEvalError::Unsupported => return SimError::Validation(format!(
                "forcing '{forcing}': {value} is not a coefficient. It may hold \
                 numbers, model constants, parameters, and arithmetic over them; it \
                 cannot reference compartment state, time, another forcing, a table, \
                 or a binding."
            )),
            StructuralEvalError::Lookup(e) => return e,
        };
        let cause = why.cause();
        let mut names = Vec::new();
        collect_param_names(expr, &mut names);
        if names.is_empty() {
            return SimError::Validation(format!(
                "forcing '{forcing}': {value} {cause}, so it has no value. It reads \
                 no parameter: correct the arithmetic, or write the finite value you \
                 mean. --allow-degenerate-rates does not apply to this check."
            ));
        }
        let at = names.iter()
            .map(|n| match param_index.get(n.as_str()) {
                Some(&i) => format!("{n} = {}", params[i]),
                None => n.clone(),
            })
            .collect::<Vec<_>>()
            .join(", ");
        SimError::Validation(format!(
            "forcing '{forcing}': {value} was evaluated at the default parameter \
             values ({at}) and has no value there: it {cause}. The {what} is \
             checked once at those values when the model is built; give the \
             parameters values at which it is defined. \
             --allow-degenerate-rates does not apply to this check."
        ))
    }
}

/// The condition on a Fourier forcing's period: finite and above zero. Checked
/// when the model is built for a period that reads no unbound parameter, and by
/// [`CompiledModel::check_params`] on each complete parameter vector.
fn check_fourier_period(period: f64) -> Result<(), SimError> {
    if period.is_finite() && period > 0.0 {
        Ok(())
    } else {
        Err(SimError::Validation(format!("fourier forcing period must be positive, got {period}")))
    }
}

/// Evaluate an expression that has a value when the model is built: numbers,
/// model constants, parameters (read from `params`), and arithmetic over them.
///
/// `eval_expr` cannot be used here because it requires an `EvalCtx` over a
/// completed model. The `BinOp`/`UnOp` arms compute what `eval_expr` computes;
/// an operator added there must be added here too. The two differ in what an
/// operation with no defined result does. `eval_expr` raises
/// `SimError::NumericalCollapse`, which `--allow-degenerate-rates` turns into a
/// rate of `0`. Here it is [`NoValue::Undefined`] unconditionally: the value is
/// fixed for the life of the model, and a `0` in its place would silence every
/// rate that multiplies it. An operation that overflows to `±inf` is
/// [`NoValue::Overflow`]: no forcing structure is defined at an infinite value,
/// and a rate that multiplied one would itself collapse.
///
/// Every leaf is checked to be finite ([`NoValue::NonFiniteLeaf`]), so each
/// operation has finite operands and an `Ok` value is finite.
fn eval_table_expr(
    expr: &Expr,
    param_index: &HashMap<String, usize>,
    consts: &HashMap<String, f64>,
    params: &[f64],
) -> Result<f64, StructuralEvalError> {
    use NoValue::{NonFiniteLeaf, Overflow, Undefined};
    use StructuralEvalError::{Lookup, NoValue as No, Unsupported};
    // The value of a leaf, refused if it is NaN or infinite.
    let leaf = |value: f64, name: &dyn Fn() -> String| {
        if value.is_finite() { Ok(value) } else { Err(No(NonFiniteLeaf { leaf: name(), value })) }
    };
    // The result of `+ - * /` or a function of finite operands: finite, or
    // infinite when it overflowed.
    let finite = |r: f64| if r.is_infinite() { Err(No(Overflow)) } else { Ok(r) };
    match expr {
        Expr::Const(c) => leaf(c.value, &|| format!("the number {}", c.value)),
        Expr::ConstRef(c) => {
            let v = consts.get(c.const_ref.as_str()).copied()
                .ok_or_else(|| Lookup(SimError::UnknownConstant(c.const_ref.clone())))?;
            leaf(v, &|| format!("constant '{}'", c.const_ref))
        }
        Expr::Param(p) => {
            let idx = param_index.get(p.param.as_str())
                .copied()
                .ok_or_else(|| Lookup(SimError::UnknownParameter(p.param.clone())))?;
            leaf(params[idx], &|| format!("parameter '{}'", p.param))
        }
        Expr::BinOp(w) => {
            let a = eval_table_expr(&w.bin_op.left, param_index, consts, params)?;
            let b = eval_table_expr(&w.bin_op.right, param_index, consts, params)?;
            match w.bin_op.op {
                BinOp::Add => finite(a + b),
                BinOp::Sub => finite(a - b),
                BinOp::Mul => finite(a * b),
                BinOp::Div => if b == 0.0 { Err(No(Undefined(CollapseKind::DivByZero))) } else { finite(a / b) },
                BinOp::Pow => {
                    let r = a.powf(b);
                    if r.is_nan() || r.is_infinite() { Err(No(Undefined(CollapseKind::PowNanInf))) } else { Ok(r) }
                }
                BinOp::Mod => if b == 0.0 { Err(No(Undefined(CollapseKind::ModByZero))) } else { Ok(a.rem_euclid(b)) },
                BinOp::Min => Ok(a.min(b)),
                BinOp::Max => Ok(a.max(b)),
                BinOp::Eq  => Ok(if a == b { 1.0 } else { 0.0 }),
                BinOp::Neq => Ok(if a != b { 1.0 } else { 0.0 }),
                BinOp::Lt  => Ok(if a <  b { 1.0 } else { 0.0 }),
                BinOp::Gt  => Ok(if a >  b { 1.0 } else { 0.0 }),
                BinOp::Le  => Ok(if a <= b { 1.0 } else { 0.0 }),
                BinOp::Ge  => Ok(if a >= b { 1.0 } else { 0.0 }),
            }
        }
        Expr::UnOp(w) => {
            let a = eval_table_expr(&w.un_op.arg, param_index, consts, params)?;
            let r = match w.un_op.op {
                UnOp::Neg   => -a,
                UnOp::Exp   => a.exp(),
                UnOp::Log   => if a > 0.0 { a.ln() } else { return Err(No(Undefined(CollapseKind::LogNonPositive))) },
                UnOp::Sqrt  => if a >= 0.0 { a.sqrt() } else { return Err(No(Undefined(CollapseKind::SqrtNegative))) },
                UnOp::Abs   => a.abs(),
                UnOp::Floor => a.floor(),
                UnOp::Ceil  => a.ceil(),
                UnOp::Sin   => a.sin(),
                UnOp::Cos   => a.cos(),
                UnOp::Tanh  => a.tanh(),
            };
            if r.is_nan() { Err(No(Undefined(CollapseKind::UnOpNan))) } else { finite(r) }
        }
        Expr::UncheckedDim(w) => eval_table_expr(&w.unchecked_dim.inner, param_index, consts, params),
        Expr::UnitLiteral(w) => leaf(w.unit_literal.value, &|| format!("the number {}", w.unit_literal.value)),
        _ => Err(Unsupported),
    }
}

/// Name-checks every expression the initial-state functions evaluate at run
/// time, so a built model cannot fail a name lookup there.
///
/// Those functions (`initial_state_mean` / `_draw` / `_logpdf` /
/// `_logpdf_grad`, `initial_state_continuous`, `ic_grad_seed`) evaluate with
/// the name-keyed
/// `propensity::eval_expr` rather than a stored `ResolvedExpr`, because it needs
/// that evaluator's typed errors (a `sqrt` of a negative is a
/// `NumericalCollapse`, not a NaN the infallible `eval_resolved` would hand to
/// the gradient). So the resolved forms are built here only to be checked, and
/// dropped: `resolve_expr` and `eval_expr` consult the same name indices, so an
/// expression that resolves here cannot raise an unknown-name error there.
///
/// Covered: every `init {}` expression ([`InitSpec::exprs`], which includes each
/// law argument); each law argument's emitted `∂arg/∂θ` map, keys and
/// expressions both, through the shared `resolve_grad_map`, so the run-time
/// gradient can look up every key as a declared parameter; and every
/// `ic_grad` entry, compartment key included. Whether an
/// `ic_grad` compartment is a *real* one stays a run-time refusal in
/// `ic_grad_seed`: that is a gradient-path capability limit, not a malformed
/// name, and must not stop gradient-free methods from running the model.
///
/// [`InitSpec::exprs`]: ir::model::InitSpec::exprs
fn check_initial_state_names(model: &Model, ctx: &ResolveCtx<'_>) -> Result<(), SimError> {
    use ir::deriv::Differentiable;
    use ir::model::InitSpec;

    for (name, spec) in &model.initial_conditions {
        let at = |what: &str, e: SimError| {
            SimError::Validation(format!("initial condition '{name}' {what}: {e}"))
        };
        for e in spec.exprs() {
            resolve_expr(e, ctx).map_err(|e| at("expression", e))?;
        }
        let diffables = match spec {
            InitSpec::Deterministic(_) => vec![],
            InitSpec::Count(l) => l.diffables(),
            InitSpec::Real(l) => l.diffables(),
        };
        for (arg, d) in diffables {
            crate::resolved_expr::resolve_grad_map(&d.grad, ctx)
                .map_err(|e| at(&format!("∂{arg}/∂θ"), e))?;
        }
    }
    for (comp, grad) in &model.ic_grad {
        let at = |e: SimError| {
            SimError::Validation(format!("ic_grad entry for initial condition '{comp}': {e}"))
        };
        if !ctx.comp_index.contains_key(comp.as_str()) {
            return Err(at(SimError::UnknownCompartment(comp.clone())));
        }
        crate::resolved_expr::resolve_grad_map(grad, ctx).map_err(at)?;
    }
    Ok(())
}

/// Name-checks each `#[lineage]` transition's parent-pool weights, the
/// compartment key and the weight expression, at build.
///
/// The lineage event recorder (`lineage/event_log.rs`) evaluates the weights
/// with the name-keyed `propensity::eval_expr` at each lineage event, so an
/// unchecked wrong name would fail mid-simulation, and only on a run that
/// records lineage. As in [`check_initial_state_names`], the resolved form is checked
/// and dropped: `resolve_expr` and `eval_expr` read the same name indices.
fn check_lineage_weight_names(model: &Model, ctx: &ResolveCtx<'_>) -> Result<(), SimError> {
    for tr in &model.transitions {
        let Some(lineage) = &tr.lineage else { continue };
        for (comp, weight) in &lineage.parent_pool_weights {
            let at = |e: SimError| {
                SimError::Validation(format!(
                    "transition '{}' lineage parent-pool weight for '{comp}': {e}",
                    tr.name
                ))
            };
            if !ctx.comp_index.contains_key(comp.as_str()) {
                return Err(at(SimError::UnknownCompartment(comp.clone())));
            }
            resolve_expr(weight, ctx).map_err(at)?;
        }
    }
    Ok(())
}

/// Resolves a forcing coefficient, a forcing lag or an inline table value
/// into a live `ResolvedExpr`. Only constants (`Const`, `ConstRef`,
/// `UnitLiteral`), `Param`, `BinOp`, `UnOp` and `UncheckedDim` are accepted.
/// A coefficient that references compartment state, time, another forcing, a
/// table or a binding is refused: `resolve_expr` would admit those, and no
/// specification defines what they mean in a coefficient.
///
/// Needs only `param_index` and the constants, so it runs before the full
/// `ResolveCtx` exists (that context needs `table_meta`, which is derived
/// from the resolved table values).
fn resolve_coeff(
    expr: &Expr,
    param_index: &HashMap<String, usize>,
    consts: &HashMap<String, f64>,
) -> Result<ResolvedExpr, SimError> {
    match expr {
        Expr::Const(c) => Ok(ResolvedExpr::Const(c.value)),
        // A model constant is a literal by another name.
        Expr::ConstRef(c) => consts.get(c.const_ref.as_str()).copied()
            .map(ResolvedExpr::Const)
            .ok_or_else(|| SimError::UnknownConstant(c.const_ref.clone())),
        Expr::Param(p) => {
            let idx = *param_index.get(p.param.as_str())
                .ok_or_else(|| SimError::UnknownParameter(p.param.clone()))?;
            Ok(ResolvedExpr::Param(idx))
        }
        Expr::BinOp(w) => Ok(ResolvedExpr::BinOp {
            op: w.bin_op.op.clone(),
            left: Box::new(resolve_coeff(&w.bin_op.left, param_index, consts)?),
            right: Box::new(resolve_coeff(&w.bin_op.right, param_index, consts)?),
        }),
        Expr::UnOp(w) => Ok(ResolvedExpr::UnOp {
            op: w.un_op.op.clone(),
            arg: Box::new(resolve_coeff(&w.un_op.arg, param_index, consts)?),
        }),
        Expr::UncheckedDim(w) => Ok(ResolvedExpr::UncheckedDim {
            inner: Box::new(resolve_coeff(&w.unchecked_dim.inner, param_index, consts)?),
        }),
        Expr::UnitLiteral(w) => Ok(ResolvedExpr::Const(w.unit_literal.value)),
        _ => Err(SimError::Validation(
            "unsupported expression in forcing coefficient (only constants, \
             parameters, and arithmetic over them are allowed — a coefficient \
             cannot reference compartment state, time, another forcing, a table, \
             or a binding)".to_string()
        )),
    }
}

/// Collect parameter names referenced in `expr` (in encounter order, deduped) —
/// used to name the offender in a structural-rejection diagnostic.
fn collect_param_names(expr: &Expr, out: &mut Vec<String>) {
    match expr {
        Expr::Param(p) => if !out.iter().any(|n| n == &p.param) { out.push(p.param.clone()); },
        Expr::BinOp(w) => {
            collect_param_names(&w.bin_op.left, out);
            collect_param_names(&w.bin_op.right, out);
        }
        Expr::UnOp(w) => collect_param_names(&w.un_op.arg, out),
        Expr::Cond(w) => {
            collect_param_names(&w.cond.pred, out);
            collect_param_names(&w.cond.then, out);
            collect_param_names(&w.cond.else_, out);
        }
        Expr::TableLookup(w) => w.table_lookup.indices.iter().for_each(|e| collect_param_names(e, out)),
        Expr::Reduce(w) => w.reduce.iter().for_each(|e| collect_param_names(e, out)),
        Expr::UncheckedDim(w) => collect_param_names(&w.unchecked_dim.inner, out),
        Expr::Const(_) | Expr::UnitLiteral(_) | Expr::ConstRef(_) | Expr::Pop(_) | Expr::PopSum(_) | Expr::Time(_)
        | Expr::Dt(_) | Expr::TimeFunc(_) | Expr::ForcingBasis(_) | Expr::Projected(_) | Expr::ObsColumnRef(_) | Expr::ObsFlowRef(_)
        | Expr::ObsAnchor(_)
        | Expr::BindingRef(_) | Expr::PerEvalRef(_) => {}
    }
}

/// Collect the parameter names `expr` reads, following a `BindingRef` into its
/// body in `bindings` (by name; bindings are acyclic). Encounter order, deduped.
fn collect_param_names_through_bindings(expr: &Expr, bindings: &[ir::model::Binding], out: &mut Vec<String>) {
    let mut direct = Vec::new();
    collect_param_names(expr, &mut direct);
    for n in direct {
        if !out.contains(&n) {
            out.push(n);
        }
    }
    let mut refs = Vec::new();
    collect_binding_refs(expr, &mut refs);
    for r in refs {
        if let Some(b) = bindings.iter().find(|b| b.name == r) {
            collect_param_names_through_bindings(&b.expr, bindings, out);
        }
    }
}

fn collect_binding_refs(expr: &Expr, out: &mut Vec<String>) {
    match expr {
        Expr::BindingRef(w) => out.push(w.binding_ref.clone()),
        Expr::BinOp(w) => {
            collect_binding_refs(&w.bin_op.left, out);
            collect_binding_refs(&w.bin_op.right, out);
        }
        Expr::UnOp(w) => collect_binding_refs(&w.un_op.arg, out),
        Expr::Cond(w) => {
            collect_binding_refs(&w.cond.pred, out);
            collect_binding_refs(&w.cond.then, out);
            collect_binding_refs(&w.cond.else_, out);
        }
        Expr::TableLookup(w) => w.table_lookup.indices.iter().for_each(|e| collect_binding_refs(e, out)),
        Expr::Reduce(w) => w.reduce.iter().for_each(|e| collect_binding_refs(e, out)),
        Expr::UncheckedDim(w) => collect_binding_refs(&w.unchecked_dim.inner, out),
        Expr::Const(_) | Expr::UnitLiteral(_) | Expr::ConstRef(_) | Expr::Param(_) | Expr::Pop(_) | Expr::PopSum(_)
        | Expr::Time(_) | Expr::Dt(_) | Expr::TimeFunc(_) | Expr::ForcingBasis(_) | Expr::Projected(_)
        | Expr::ObsColumnRef(_) | Expr::ObsFlowRef(_) | Expr::ObsAnchor(_) | Expr::PerEvalRef(_) => {}
    }
}

/// One deterministic `init {}` entry and the parameters it reads, from
/// [`CompiledModel::deterministic_init_reads`]: for `init { S = s0 * N0 }`,
/// compartment `S`, expression `s0 * N0`, parameters `[s0, N0]`.
#[derive(Debug, Clone, PartialEq)]
pub struct InitEntryRead {
    pub compartment: String,
    /// The entry's expression as source (`render_expr`); a node it does not
    /// spell out prints as `…`.
    pub expr: String,
    /// The parameters the expression reads, directly or through a binding, in
    /// encounter order, without repeats.
    pub params: Vec<String>,
    /// The parameter the entry is, when the expression is that parameter alone
    /// (`I = I0`).
    pub bare_param: Option<String>,
}

/// A short source-like rendering of `expr` for a diagnostic (`N0 - I`); a node
/// it does not spell out prints as `…`. Parenthesised by precedence, so a
/// rendering a user copies into a model parses back to the same tree:
/// `(a + b) * c`, `a - (b - c)`.
fn render_expr(expr: &Expr) -> String {
    /// The operator and its binding strength, for the four operators spelled.
    fn infix(e: &Expr) -> Option<(&'static str, u8)> {
        let Expr::BinOp(w) = e else { return None };
        match w.bin_op.op {
            BinOp::Add => Some(("+", 1)),
            BinOp::Sub => Some(("-", 1)),
            BinOp::Mul => Some(("*", 2)),
            BinOp::Div => Some(("/", 2)),
            _ => None,
        }
    }
    let operand = |e: &Expr, parens: bool| {
        let s = render_expr(e);
        if parens { format!("({s})") } else { s }
    };
    match expr {
        Expr::Const(c) => format!("{}", c.value),
        Expr::UnitLiteral(w) => format!("{}", w.unit_literal.value),
        Expr::Param(p) => p.param.clone(),
        Expr::Pop(p) => p.pop.clone(),
        Expr::BindingRef(w) => w.binding_ref.clone(),
        Expr::UncheckedDim(w) => render_expr(&w.unchecked_dim.inner),
        Expr::UnOp(w) if w.un_op.op == UnOp::Neg => {
            format!("-{}", operand(&w.un_op.arg, infix(&w.un_op.arg).is_some()))
        }
        Expr::BinOp(w) => {
            let Some((op, prec)) = infix(expr) else { return "…".to_string() };
            let (l, r) = (&w.bin_op.left, &w.bin_op.right);
            // `-` and `/` do not associate to the right: `a - (b - c)`.
            let right_assoc_breaks = matches!(w.bin_op.op, BinOp::Sub | BinOp::Div);
            let lp = infix(l).is_some_and(|(_, p)| p < prec);
            let rp = infix(r).is_some_and(|(_, p)| p < prec || (p == prec && right_assoc_breaks));
            format!("{} {op} {}", operand(l, lp), operand(r, rp))
        }
        _ => "…".to_string(),
    }
}

/// Evaluate a *structural* forcing array element (interpolation knot or value,
/// piecewise breakpoint/value, a spline's period, window end or breakpoint) to
/// `f64`.
///
/// Unlike scalar coefficients, these feed a structure derived at construction
/// (a sorted knot table, a Thomas-solved spline basis, a periodic spline's
/// knot spacing), so they cannot follow a parameter. An entry that references
/// one is refused; evaluating it at the default parameter values would fix it
/// there for the whole fit without saying so.
fn eval_structural(
    forcing: &str,
    what: &str,
    expr: &Expr,
    param_index: &HashMap<String, usize>,
    consts: &HashMap<String, f64>,
    params: &[f64],
) -> Result<f64, SimError> {
    let mut names = Vec::new();
    collect_param_names(expr, &mut names);
    if !names.is_empty() {
        let plist = names.iter().map(|n| format!("'{n}'")).collect::<Vec<_>>().join(", ");
        return Err(SimError::Validation(format!(
            "forcing '{forcing}': {what} references parameter {plist}, but it is \
             structural data — {what}s are fixed at construction and cannot be \
             estimated. Use a forcing with live coefficients (sinusoidal, periodic, \
             fourier, or a periodic_spline or bspline coefficient) for an estimated \
             parameter, or make this value constant."
        )));
    }
    eval_table_expr(expr, param_index, consts, params).map_err(|e| e.at(forcing, what, expr))
}

/// How the evaluators treat a numerically collapsed expression, and which
/// evaluation path they take, set by the command that compiles the model and
/// carried with it, so every evaluation of this model — forward simulation,
/// the particle filters, the samplers, the observation likelihood — reads the
/// same setting from the model it evaluates. Two models in one process may
/// carry different settings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EvalSettings {
    /// `--allow-degenerate-rates` / a fit config's `[config]
    /// allow_degenerate_rates`: a collapsed expression (a division or modulus
    /// by zero, a power, square root, logarithm or other operation that is not
    /// finite, a non-finite rate or overdispersion) evaluates to `0.0` instead
    /// of failing the run with [`crate::SimError::NumericalCollapse`]. Each
    /// operation coerced this way adds one to its [`crate::eval_stats`]
    /// counter, on every evaluation path. Without the setting the flat
    /// evaluator and `eval_resolved`, which return NaN for such an operation,
    /// count it too; `eval_expr` returns the error and counts nothing.
    pub allow_degenerate_rates: bool,
    /// `CAMDL_EVAL_UNRESOLVED`: every propensity is evaluated through the
    /// string-keyed `eval_expr` instead of the flat evaluator. A bench and
    /// differential-testing switch: the two
    /// evaluators are required to agree (`tests/resolved_expr.rs`,
    /// `tests/flat_eval_byte_identity.rs`), so a run under it and the same run
    /// without it are an oracle for each other on real models at full scale.
    /// Read once per propensity vector, so the default path pays one branch.
    pub eval_unresolved: bool,
    /// `CAMDL_NO_BINDING_CACHE`: model bindings are recomputed on every
    /// reference instead of memoized once per state, in both the flat
    /// evaluator's cache and the tree walk's ([`crate::resolved_expr::CacheScope`]).
    /// The cache is value-preserving (`tests/gate_binding_cache_ab.rs`); this
    /// is its A/B escape hatch.
    pub no_binding_cache: bool,
}

/// Compact flat stoichiometry representation derived from `transition_stoich`
/// for the ODE derivative loop. Every arm updates `d_int` bit-for-bit
/// identically to `for &(local, delta) in stoich { d_int[local] += delta as f64 * rate; }`.
#[derive(Clone, Copy, Debug)]
pub enum FastStoich {
    /// `src --> dst` (`src != dst`, deltas `-1` and `+1`).
    Move { src: u32, dst: u32 },
    /// `src -->` (single `-1` delta).
    Drain(u32),
    /// `--> dst` (single `+1` delta).
    Birth(u32),
    /// General stoichiometry slice into `CompiledModel::flat_stoich_entries`.
    General { start: u32, len: u32 },
}

fn build_fast_stoich(
    transition_stoich: &[Vec<(usize, i64)>],
) -> (Vec<FastStoich>, Vec<(u32, f64)>) {
    let mut fast = Vec::with_capacity(transition_stoich.len());
    let mut entries = Vec::new();
    for stoich in transition_stoich {
        match stoich.as_slice() {
            [(src, -1), (dst, 1)] if src != dst => {
                fast.push(FastStoich::Move { src: *src as u32, dst: *dst as u32 });
            }
            [(dst, 1), (src, -1)] if src != dst => {
                fast.push(FastStoich::Move { src: *src as u32, dst: *dst as u32 });
            }
            [(src, -1)] => {
                fast.push(FastStoich::Drain(*src as u32));
            }
            [(dst, 1)] => {
                fast.push(FastStoich::Birth(*dst as u32));
            }
            other => {
                let start = entries.len() as u32;
                for &(local, delta) in other {
                    entries.push((local as u32, delta as f64));
                }
                fast.push(FastStoich::General { start, len: other.len() as u32 });
            }
        }
    }
    (fast, entries)
}

pub struct CompiledModel {
    pub model: Arc<Model>,

    /// How the evaluators treat a collapsed expression ([`EvalSettings`]).
    /// Strict (`Default`) from [`CompiledModel::new`]; a command sets it with
    /// [`CompiledModel::with_eval_settings`] before the model is shared.
    pub eval: EvalSettings,

    /// compartment name → index in the *combined* compartment list
    pub comp_index: HashMap<String, usize>,

    /// parameter name → index in the params slice passed to simulate
    pub param_index: HashMap<String, usize>,
    /// Model-level binding name → slot (index into `resolved.bindings`).
    pub binding_index: HashMap<String, usize>,
    /// Per-eval binding name → slot (index into `resolved.per_eval_bindings`).
    /// A per-eval binding is a parameter- and table-only subexpression the
    /// compiler's loop-invariant code motion (LICM) hoisted out of the rates,
    /// so it is evaluated once per parameter vector. Empty when nothing was
    /// hoisted.
    pub per_eval_index: HashMap<String, usize>,
    /// Model constant name → value (`Model.constants`). A `ConstRef` resolves
    /// to `ResolvedExpr::Const` of this value.
    pub const_values: HashMap<String, f64>,

    /// time_function name → index in model.time_functions
    pub time_func_index: HashMap<String, usize>,

    /// table name → index in model.tables
    pub table_index: HashMap<String, usize>,

    /// Indices (in the combined compartment list) of integer compartments,
    /// in model order.
    pub int_comp_indices: Vec<usize>,

    /// Indices (in the combined compartment list) of real compartments,
    /// in model order.
    pub real_comp_indices: Vec<usize>,

    /// For each integer compartment (by its local int-index), its global comp index.
    pub int_local_to_global: Vec<usize>,

    /// For each real compartment (by its local real-index), its global comp index.
    pub real_local_to_global: Vec<usize>,

    /// For a global compartment index: Some(local_int_idx) or None.
    pub global_to_int: Vec<Option<usize>>,

    /// For a global compartment index: Some(local_real_idx) or None.
    pub global_to_real: Vec<Option<usize>>,

    /// Default parameter values extracted from model.parameters, in param_index order.
    /// Slots listed in `unbound_params` hold `f64::NAN` as a diagnostic marker;
    /// callers must use [`Self::bound_params`] or pass an explicit parameter vector.
    pub default_params: Vec<f64>,

    /// Per-parameter unbound flag (parallel to `model.parameters`). `true` for
    /// slots passed to [`Self::with_unbound`] (estimated or swept parameters);
    /// all `false` for models built with [`Self::new`].
    pub unbound_params: Vec<bool>,

    /// For each transition, pre-computed stoichiometry as (int_local_idx, delta).
    /// Real compartments cannot appear in stoichiometry (validator enforces this).
    pub transition_stoich: Vec<Vec<(usize, i64)>>,

    /// Flat, cache-friendly secondary view of `transition_stoich` for the ODE
    /// derivative scatter loop: avoids per-transition heap indirection and
    /// `i64 -> f64` casts on every stage.
    pub fast_stoich: Vec<FastStoich>,

    /// Backing storage for [`FastStoich::General`] entries `(int_local_idx, delta_f64)`.
    pub flat_stoich_entries: Vec<(u32, f64)>,

    /// For each transition, the units it consumes per firing from each
    /// integer compartment it draws down: `(int_local_idx, units)` with
    /// `units ≥ 1`, one entry per compartment whose **net** stoichiometry is
    /// negative (duplicate IR entries for one compartment are summed first).
    /// `S + S --> D` consumes `(S, 2)`; `S --> I` consumes `(S, 1)`; a
    /// source-less inflow consumes nothing. Gillespie reads it for the
    /// feasibility rule (a transition may fire only when every consumed
    /// compartment holds at least `units`); chain-binomial refuses any
    /// `units > 1` up front ([`Self::validate_unit_source_consumption`]).
    pub transition_consumption: Vec<Vec<(usize, i64)>>,

    /// Inverse of [`Self::transition_consumption`]: for each integer
    /// compartment (local index), the transitions that consume it. Gillespie's
    /// sparse update re-evaluates these after the compartment changes, because a
    /// transition's feasibility can change even when its rate does not read the
    /// compartment (a constant-rate exit `S --> R @ k`).
    pub comp_to_consumers: Vec<Vec<usize>>,

    /// For each ODE equation, the local real-compartment index.
    pub ode_real_indices: Vec<usize>,

    /// Per-table value expressions, resolved to live `ResolvedExpr` so a
    /// table value that references a parameter follows the params slice.
    /// Indexed in the same order as model.tables / table_index; each inner vec
    /// is the table's values, looked up by integer index and evaluated at
    /// lookup time.
    pub table_values_cache: Vec<Vec<ResolvedExpr>>,

    /// Each time function, compiled ([`CompiledTimeFunc`]). Indexed in the
    /// same order as model.time_functions / time_func_index.
    pub time_func_cache: Vec<CompiledTimeFunc>,

    /// Gillespie's propensity-invalidation graph: for each integer compartment
    /// (local index), the transitions whose rate references it. Built lazily via
    /// [`CompiledModel::comp_to_transitions`] because it is O(transitions × deps),
    /// which is quadratic for globally-coupled mean-field models, and only
    /// Gillespie's sparse update reads it; chain-binomial / ODE / PGAS / PMMH
    /// recompute every propensity each step and never touch it.
    comp_to_transitions_cache: std::sync::OnceLock<Vec<Vec<usize>>>,

    /// Per-compartment stratum assignment, the authority on "which patch /
    /// age class / stage is this compartment in" (see
    /// [`crate::lineage::DemeMap`]). Built lazily via
    /// [`CompiledModel::deme_map`] and kept, because building it reconstructs
    /// every expanded compartment name, which is far more expensive than a
    /// query; the lineage event recorder is its only reader.
    deme_map_cache: std::sync::OnceLock<crate::lineage::DemeMap>,

    /// Indices of transitions whose rate reads `t` or a forcing, directly or
    /// through a binding. A non-empty list raises `TIME_VARYING_RATES`.
    pub time_dep_transitions: Vec<usize>,

    /// For chain-binomial multinomial draws: transitions grouped by source
    /// compartment. Key = local int index of source compartment, value = list
    /// of transition indices that draw from it. Transitions with no source
    /// (inflows) are not included — they use Poisson draws directly.
    pub source_groups: Vec<(usize, Vec<usize>)>,

    /// Balance constraint: one compartment is overwritten at each substep
    /// to satisfy a population conservation expression.
    pub balance: Option<ResolvedBalance>,

    /// Fire times of each intervention or event with a constant schedule, in
    /// the model's `time_unit`, indexed by intervention position: every time
    /// at which it fires, independent of `dt`. Empty for a parametric
    /// `at [...]` schedule ([`Self::resolve_fire_times`] evaluates those per
    /// run) and for a reactive fire source.
    ///
    /// Each run derives its firing instants from these through the effect
    /// plan ([`crate::effect_plan::EffectPlan::build`]) at its own clock,
    /// `t_start` and `dt`. Fire steps computed here from
    /// `model.simulation.dt` would be wrong for any run whose integrator `dt`
    /// differs, such as `camdl pfilter --dt 0.5` on a model declared at
    /// `dt = 1.0`.
    pub fire_times: Vec<Vec<f64>>,

    /// Evaluation order for `model.initial_conditions`, as indices into that
    /// map: every entry appears after the entries it reads.
    ///
    /// An initial condition may name another compartment (`S = N0 - I`), and
    /// it is evaluated against the state built so far, so evaluating it out
    /// of order changes its value. Sorted once at build; a reference cycle is
    /// refused by `CompiledModel::new`. Declaration order breaks ties, so two
    /// independent entries keep the order the model file wrote them in.
    pub init_order: Vec<usize>,

    /// Whether any `init {}` entry is drawn from a law rather than computed.
    ///
    /// The sampler, the density and the gradient all branch on this one
    /// field, so they cannot disagree about whether this model has an
    /// initial-state term. When it is `false`, `initial_state_draw` returns
    /// `initial_state_mean` (consuming nothing from the RNG), the density is
    /// `0.0` and the gradient is zeros.
    pub has_init_law: bool,

    /// Per **local integer** compartment: whether its initial value depends on
    /// a random initial law — it is drawn (`I ~ poisson(...)`), or its
    /// deterministic entry reads, directly or through other entries, a
    /// compartment that is (`S = N0 - I`). `false` for a compartment whose
    /// initial value is a function of the parameters alone, or that has no
    /// `init {}` entry.
    ///
    /// Decides how a negative starting count is labelled
    /// ([`Self::negative_initial_state_cause`]): a θ-only negative is the same
    /// in every particle and rejects θ, a drawn one differs between particles
    /// and is a modelling error.
    pub init_depends_on_law: Vec<bool>,

    /// Compiled environmental noise processes in deterministic IR order.
    pub noise_processes: Vec<CompiledNoiseProcess>,

    /// Total output driver slots across all `noise_processes` (the prefix
    /// length of `StepScratch::gamma_used`).
    pub n_noise_drivers: usize,

    /// True iff any entry of `noise_processes` is `JointGamma`. O(1) gate for
    /// PGAS/NUTS refusal and parameter-staging fast-path.
    pub has_joint_gamma: bool,

    /// Pre-resolved shared noise driver index per transition (`Some(d)` iff
    /// `DrawMethod::SharedOverdispersed` naming output driver slot `d`).
    pub transition_noise_driver: Vec<Option<DriverId>>,

    /// Whether any transition uses independent `DrawMethod::Overdispersed`.
    /// Gates the per-source-group propensity walk in PGAS gamma-density
    /// evaluation so pure shared-noise models skip it in O(1).
    pub has_unshared_overdispersion: bool,

    /// Whether any transition uses `DrawMethod::Deterministic`. Gates
    /// per-transition fractional carry allocation and validation so
    /// stochastic-only models pay zero overhead.
    pub has_deterministic_transitions: bool,

    /// Pre-resolved expression trees for all hot-path evaluations.
    pub resolved: ResolvedModel,
}

/// Dense index of one environmental noise driver slot in
/// `StepScratch::gamma_used[0..n_noise_drivers]`.
pub type DriverId = usize;

/// One independent latent gamma component of a compiled `JointGamma` process.
#[derive(Debug, Clone)]
pub struct CompiledGammaComponent {
    pub name: String,
    pub fraction: ResolvedExpr,
    /// Global driver slots receiving this component's draw, strictly increasing.
    pub consumers: Vec<DriverId>,
    /// False if `consumers` is empty or no consumer is referenced by any
    /// transition. Inactive components still participate in row-sum validation
    /// in [`crate::resolved_expr::StagedJointGamma::evaluate`], but consume no
    /// RNG during stepping.
    pub active: bool,
}

/// One compiled joint correlated gamma white-noise process.
#[derive(Debug, Clone)]
pub struct CompiledJointGamma {
    pub name: String,
    /// First global [`DriverId`] in this process's contiguous output block.
    pub base_driver: DriverId,
    /// Contiguous global driver slots `base_driver .. base_driver + output_names.len()`.
    pub outputs: Vec<DriverId>,
    /// Subset of `outputs` referenced by at least one transition.
    pub active_outputs: Vec<DriverId>,
    pub output_names: Vec<String>,
    pub sigma_sq: ResolvedExpr,
    pub components: Vec<CompiledGammaComponent>,
}

/// One compiled environmental noise process in deterministic IR order.
#[derive(Debug, Clone)]
pub enum CompiledNoiseProcess {
    IndependentGamma {
        driver: DriverId,
        name: String,
        sigma_sq: ResolvedExpr,
        sigma_sq_grad: crate::resolved_expr::ResolvedGradMap,
    },
    JointGamma(CompiledJointGamma),
}

/// Pre-resolved balance constraint.
#[derive(Debug, Clone)]
pub struct ResolvedBalance {
    /// Local integer compartment index of the target (e.g., R).
    pub local_int_idx: usize,
    /// Pre-resolved expression (e.g., pop(t) - S - E - I).
    pub expr: ResolvedExpr,
}

/// All pre-resolved expression trees for hot-path evaluation.
/// Populated once during `CompiledModel::new()`, used by all simulation
/// backends and inference algorithms.
pub struct ResolvedModel {
    /// Per-transition resolved rate expression.
    pub rates: Vec<ResolvedExpr>,
    /// Resolved model-level binding bodies, indexed by slot (matches
    /// `CompiledModel.binding_index`). Evaluated on demand by `BindingRef`.
    pub bindings: Vec<ResolvedExpr>,
    /// Resolved per-eval binding bodies, indexed by slot (matches
    /// `CompiledModel.per_eval_index`). Evaluated once per parameter vector by
    /// `resolved_expr::stage_per_eval`, or on demand by `PerEvalRef` on a path
    /// that has not staged them. Empty when the compiler hoisted nothing.
    pub per_eval_bindings: Vec<ResolvedExpr>,
    /// Per-transition resolved overdispersion σ² (None for Poisson/Deterministic).
    pub overdispersion: Vec<Option<ResolvedExpr>>,
    /// Per-transition resolved σ² gradient map (`Some` iff `Overdispersed`, in
    /// lockstep with `overdispersion`): model-param-indexed `∂σ²/∂θ` entries
    /// consumed by the PGAS gamma-density gradient via `eval_emitted_grad`. An
    /// empty map means every σ² derivative is zero.
    pub overdispersion_grad: Vec<Option<crate::resolved_expr::ResolvedGradMap>>,
    /// Per-transition resolved rate gradient map, model-param-indexed. Each
    /// entry is a `Grad` expression or a carried `Unsupported` refusal;
    /// consumed by the PGAS transition-density gradient via
    /// `eval_deriv_entry` and by the ODE forward sensitivities. Built with
    /// `resolve_grad_map`, which refuses a key that names no parameter: a
    /// dropped component would read as a zero gradient to NUTS.
    pub rate_grads_indexed: Vec<crate::resolved_expr::ResolvedGradMap>,
    /// Per-transition resolved ∂rate/∂compartment map, indexed by compartment
    /// (`ResolvedCompGradMap`): the `J_x` term of the ODE forward
    /// sensitivities (`ode.rs`). Empty for every transition when the compiler
    /// was told not to emit state gradients. Built with `resolve_comp_grad_map`, which refuses a
    /// key that names no compartment: a dropped component would read as zero
    /// to the sensitivity.
    pub rate_state_grads_indexed: Vec<crate::resolved_expr::ResolvedCompGradMap>,
    /// Per-ODE-equation resolved derivative expression.
    pub ode_derivatives: Vec<ResolvedExpr>,
    /// Per-intervention, per-action resolved expression (count/fraction/value).
    pub intervention_exprs: Vec<Vec<ResolvedExpr>>,
    /// Per-intervention, per-action resolved `∂amount/∂θ` (the action's
    /// `*_grad`), model-param-indexed: the source term of the event-jump
    /// sensitivity `S⁺ = ∂Φ/∂x·S⁻ + ∂Φ/∂θ` the ODE gradient path applies when
    /// the effect fires (`effects.rs`). `None` for an `AbsoluteTransfer` and
    /// for a `GroupedTransfer` of a count, which carry no gradient (the
    /// gradient gate refuses them). Built with `resolve_grad_map`, which
    /// refuses a key that names no parameter, as for a rate. In lockstep with
    /// `intervention_exprs`.
    pub intervention_amount_grads: Vec<Vec<Option<crate::resolved_expr::ResolvedGradMap>>>,
    /// Per-intervention resolved `at [...]` time expressions.
    /// `Some(exprs)` iff the schedule is `InterventionSchedule::AtTimesExpr`,
    /// `None` otherwise. Evaluated once per run in
    /// [`CompiledModel::resolve_fire_times`] against the run's `params`.
    pub intervention_at_time_exprs: Vec<Option<Vec<ResolvedExpr>>>,
    /// Resolved expressions for declared derived compartments, in model
    /// declaration order. Evaluated only at recorded output rows (never in
    /// simulator stepping loops or particle filters).
    pub derived_compartments: Vec<ResolvedExpr>,
    /// Flat-bytecode VM for the propensity hot path, built once at
    /// construction from `rates` and `bindings`. `eval_propensities` runs every
    /// rate through it unless `EvalSettings::eval_unresolved` is set; its
    /// values are bit-identical to `eval_resolved` on the same expression
    /// (`tests/flat_eval_byte_identity.rs`).
    pub flat_vm: crate::flat_eval::FlatVm,
}

/// True if the expression references the runtime substep `dt` (`Expr::Dt`)
/// anywhere, including through a model-level binding. Used by
/// `required_capabilities` to derive the `RUNTIME_DT` requirement from the
/// rates. `bindings` maps a binding name to its body so a `BindingRef` is
/// followed into `model.bindings`: the compiler hoists a parameter-free
/// `let dtf = dt` there, and treating `BindingRef` as a leaf would let a
/// `dt`-scaled rate run on Gillespie with a fixed nominal `dt`. Bindings are
/// acyclic, so the recursion terminates. `memo` is shared across a transition
/// scan, as in [`expr_is_time_dependent_memo`], so a reused binding is
/// descended at most once.
fn expr_contains_dt_memo(e: &Expr, bindings: &HashMap<&str, &Expr>, memo: &mut HashMap<String, bool>) -> bool {
    match e {
        Expr::Dt(_) => true,
        Expr::Const(_)
        | Expr::UnitLiteral(_)
        | Expr::ConstRef(_)
        | Expr::Param(_)
        | Expr::Pop(_)
        | Expr::PopSum(_)
        | Expr::Time(_)
        | Expr::Projected(_)
        | Expr::ObsColumnRef(_)
        | Expr::ObsFlowRef(_)
        // An observation anchor is a time, not a step, and `CompiledModel::new`
        // refuses a model that still carries one.
        | Expr::ObsAnchor(_)
        // `per_eval_staging_violation`, checked in `CompiledModel::new`,
        // refuses `Dt` in a per-eval body.
        | Expr::PerEvalRef(_) => false,
        // A binding references `dt` iff its body does.
        Expr::BindingRef(w) => {
            let name = w.binding_ref.as_str();
            if let Some(&v) = memo.get(name) {
                return v;
            }
            let v = bindings
                .get(name)
                .is_some_and(|body| expr_contains_dt_memo(body, bindings, memo));
            memo.insert(name.to_string(), v);
            v
        }
        Expr::BinOp(w) => {
            expr_contains_dt_memo(&w.bin_op.left, bindings, memo)
                || expr_contains_dt_memo(&w.bin_op.right, bindings, memo)
        }
        Expr::UnOp(w) => expr_contains_dt_memo(&w.un_op.arg, bindings, memo),
        Expr::Cond(w) => {
            expr_contains_dt_memo(&w.cond.pred, bindings, memo)
                || expr_contains_dt_memo(&w.cond.then, bindings, memo)
                || expr_contains_dt_memo(&w.cond.else_, bindings, memo)
        }
        // A time_func is a named reference to a model-level forcing; its body
        // is not inline here and cannot itself read the substep `dt`.
        Expr::TimeFunc(_) | Expr::ForcingBasis(_) => false,
        Expr::TableLookup(w) => w.table_lookup.indices.iter().any(|e| expr_contains_dt_memo(e, bindings, memo)),
        Expr::UncheckedDim(w) => expr_contains_dt_memo(&w.unchecked_dim.inner, bindings, memo),
        Expr::Reduce(w) => w.reduce.iter().any(|e| expr_contains_dt_memo(e, bindings, memo)),
    }
}

impl CompiledModel {
    /// The cause for a local integer compartment that is already negative when
    /// a step begins: [`NegativeCountCause::InitialStateDrawn`] when its initial
    /// value depends on a random initial law, else
    /// [`NegativeCountCause::InitialState`]. A structural property of the
    /// model's `init {}` block, not a comparison across particles.
    ///
    /// [`NegativeCountCause::InitialStateDrawn`]: crate::error::NegativeCountCause::InitialStateDrawn
    /// [`NegativeCountCause::InitialState`]: crate::error::NegativeCountCause::InitialState
    pub fn negative_initial_state_cause(&self, local: usize) -> crate::error::NegativeCountCause {
        if self.init_depends_on_law.get(local).copied().unwrap_or(false) {
            crate::error::NegativeCountCause::InitialStateDrawn
        } else {
            crate::error::NegativeCountCause::InitialState
        }
    }

    /// Compartment name for a local **integer** state index, for
    /// diagnostics. O(n) reverse walk of `comp_index` → `global_to_int`;
    /// only used on error paths (negative-count detection), never in the
    /// hot loop. Falls back to a synthetic label if the slot has no name
    /// (cannot happen for a well-formed model).
    pub fn int_compartment_name(&self, local: usize) -> String {
        self.comp_index
            .iter()
            .find(|(_, &g)| self.global_to_int.get(g).copied().flatten() == Some(local))
            .map(|(n, _)| n.clone())
            .unwrap_or_else(|| format!("(local-int-{local})"))
    }

    /// Compartment name for a local **real** state index, for diagnostics; the
    /// real-compartment counterpart of [`Self::int_compartment_name`], used
    /// only on error paths.
    pub fn real_compartment_name(&self, local: usize) -> String {
        let global = self.real_local_to_global.get(local).copied();
        self.comp_index
            .iter()
            .find(|(_, &g)| Some(g) == global)
            .map(|(n, _)| n.clone())
            .unwrap_or_else(|| format!("(local-real-{local})"))
    }

    /// Refuses a source compartment that mixes a `deterministic(...)` exit with
    /// any other outgoing transition, for the chain-binomial paths.
    ///
    /// A `deterministic(rate)` transition that is the only exit from its
    /// source is supported (`chain_binomial::step_one` fires `round(rate*dt)`
    /// capped by the source count). When a source has a deterministic exit and
    /// at least one other, the chain-binomial competing-risk draw would
    /// compute the deterministic and stochastic flows independently, each
    /// capped only by the source count, so together they can exceed the source
    /// population and drive the compartment negative. The correct treatment
    /// (draw the deterministic reserve first, then split the stochastic
    /// remainder over what is left) is not implemented, so the model is
    /// refused with a located error.
    ///
    /// The ODE backend runs every transition as a deterministic flow whatever
    /// its `draw_method`, so the mix is well-defined there, and ODE paths do
    /// not call this. Gillespie ignores `draw_method` (every transition is an
    /// ordinary CTMC event), so it has no over-draw hazard and does not call
    /// this either.
    ///
    /// Called at the stochastic dispatch chokepoints: the forward chain-binomial
    /// entry (`run_chain_binomial_with_observer`) and the inference dispatch gate
    /// (`fit::methods::check_model_capabilities` for the chain-binomial producer,
    /// plus the standalone `pfilter` command).
    pub fn validate_deterministic_source_exits(&self) -> Result<(), SimError> {
        use ir::transition::DrawMethod;
        for &(src_local, ref group) in &self.source_groups {
            // Sole-exit (group of one) or no deterministic member ⇒ supported.
            if group.len() < 2 {
                continue;
            }
            let determ: Vec<usize> = group
                .iter()
                .copied()
                .filter(|&tr| matches!(self.model.transitions[tr].draw_method, DrawMethod::Deterministic))
                .collect();
            if determ.is_empty() {
                continue;
            }
            let src = self.int_compartment_name(src_local);
            let determ_names: Vec<&str> =
                determ.iter().map(|&tr| self.model.transitions[tr].name.as_str()).collect();
            let other_names: Vec<&str> = group
                .iter()
                .copied()
                .filter(|tr| !determ.contains(tr))
                .map(|tr| self.model.transitions[tr].name.as_str())
                .collect();
            let other_desc = if other_names.is_empty() {
                "(none — every exit is deterministic; two deterministic exits from \
                 one source still compete for the same pool)"
                    .to_string()
            } else {
                other_names.join(", ")
            };
            return Err(SimError::Validation(format!(
                "compartment '{src}' has {n} competing exit transitions, {k} of them \
                 deterministic ({determ_list}); a `deterministic(...)` exit is only \
                 supported when it is the SOLE exit from its source (gh#122). Mixed \
                 with another exit, the deterministic and stochastic flows are drawn \
                 independently and can together exceed the '{src}' population (driving \
                 it negative). Other exit(s) from '{src}': {other_desc}. Fix: use \
                 `@ rate` (a Poisson competing-risk draw) for every exit from '{src}', \
                 or run this model on the `ode` backend (which treats all transitions \
                 as deterministic flows), or restructure so '{src}' has a single \
                 deterministic exit.",
                n = group.len(),
                k = determ.len(),
                determ_list = determ_names.join(", "),
            )));
        }
        Ok(())
    }

    /// Refuses a transition that draws from two or more source compartments
    /// (e.g. `A + B --> C`) on the chain-binomial paths.
    ///
    /// Chain-binomial groups a transition under a single source compartment
    /// (`source_groups` keys on the first negative-stoichiometry entry) and
    /// bounds the drawn flow by that one source's count. A multi-source
    /// transition's flow is therefore capped by only the first source, then
    /// applied to every source, so a secondary source with fewer members than
    /// the drawn flow is driven negative. While the secondary source stays
    /// abundant the flow is mis-bounded without any error; when it is not,
    /// the run fails with a negative-count error that does not name the
    /// cause. The correct treatment (a joint draw
    /// bounded by the minimum over all sources) is not implemented, so the
    /// model is refused with a located error.
    ///
    /// Gillespie applies each firing as one CTMC event that decrements every
    /// source together, and the ODE backend runs every transition as a
    /// continuous flow, so neither has this hazard and neither calls this.
    ///
    /// Scans `self.transition_stoich`, not `self.source_groups`, which has
    /// already collapsed each transition onto its first source and would hide
    /// the secondary sources this check looks for. Called at the same
    /// stochastic dispatch chokepoints as
    /// [`Self::validate_deterministic_source_exits`]: the forward chain-binomial
    /// entry, the inference dispatch gate (`check_model_capabilities` for the
    /// chain-binomial producer), and the standalone `pfilter` command.
    pub fn validate_single_source_transitions(&self) -> Result<(), SimError> {
        for (tr_idx, stoich) in self.transition_stoich.iter().enumerate() {
            // Count distinct source compartments, not stoichiometry entries.
            // camdlc collapses stoichiometry per compartment, but a
            // hand-authored IR (`camdl simulate model.ir.json`) may carry one
            // source as several negative entries (`[["S",-1],["S",-1],…]`), and
            // the same reaction must get the same verdict in either form.
            let mut sources: Vec<usize> = stoich
                .iter()
                .filter(|&&(_, d)| d < 0)
                .map(|&(local, _)| local)
                .collect();
            sources.sort_unstable();
            sources.dedup();
            if sources.len() < 2 {
                continue;
            }
            let name = &self.model.transitions[tr_idx].name;
            let src_names: Vec<String> =
                sources.iter().map(|&local| self.int_compartment_name(local)).collect();
            return Err(SimError::Validation(format!(
                "transition '{name}' draws from {n} source compartments ({src_list}); \
                 multi-source stochastic transitions are not supported on \
                 chain_binomial — the drawn flow is bounded by only the first \
                 source ('{first}'), so the secondary source(s) can be driven \
                 negative (gh#121). Use the `gillespie` or `ode` backend (both \
                 apply the multi-source firing correctly), or restructure into \
                 single-source transitions.",
                n = src_names.len(),
                src_list = src_names.join(" + "),
                first = src_names[0],
            )));
        }
        Ok(())
    }

    /// Refuse a transition that consumes more than one unit of a source
    /// compartment per firing (`S + S --> D`, net stoichiometry `S: -2`) on the
    /// chain-binomial paths.
    ///
    /// Chain-binomial is an Euler-multinomial over *individuals* (pomp's
    /// `reulermultinom`): it turns each exit's intensity into a per-capita
    /// hazard, draws how many of the source's `n` members leave, and splits
    /// them across the competing exits. That kernel has no meaning for a
    /// firing that removes two members at once — applying `stoich × count`
    /// removes twice what was drawn, and capping the count would only hide that
    /// the draw is of the wrong thing. Gillespie fires such a transition
    /// correctly (one CTMC event, feasibility-guarded) and the ODE runs it as a
    /// continuous flow, so neither calls this.
    ///
    /// Reads the net consumption ([`Self::transition_consumption`]), so a
    /// hand-authored IR that repeats the source gets the same verdict as the
    /// collapsed form. Called beside [`Self::validate_single_source_transitions`]
    /// at the same three chain-binomial entry points: the forward run, the
    /// inference dispatch check (`check_model_capabilities` for the
    /// chain-binomial producer) and the standalone `pfilter` command.
    pub fn validate_unit_source_consumption(&self) -> Result<(), SimError> {
        for (tr_idx, consumed) in self.transition_consumption.iter().enumerate() {
            if let Some(&(local, units)) = consumed.iter().find(|&&(_, u)| u > 1) {
                return Err(SimError::Validation(format!(
                    "transition '{name}' consumes {units} units of {comp} per firing; the \
                     chain-binomial backend models individuals leaving a compartment one at \
                     a time and supports at most 1 unit per firing from a source\n  \
                     help: use --backend gillespie for this model (`fit` and `pfilter` have \
                     no Gillespie backend: fit it with backend = \"ode\", or restructure \
                     the transition)",
                    name = self.model.transitions[tr_idx].name,
                    comp = self.int_compartment_name(local),
                )));
            }
        }
        Ok(())
    }

    /// Gillespie's feasibility rule: may transition `tr_idx` fire in state
    /// `counts`? True when every compartment it consumes holds at least the
    /// units one firing removes (`x_i ≥ ν⁻_i`). A firing therefore never takes a
    /// compartment below zero. The user's rate expression is not consulted or
    /// rewritten: a feasible transition fires at exactly its declared rate.
    #[inline]
    pub fn transition_feasible(&self, tr_idx: usize, counts: &[i64]) -> bool {
        self.transition_consumption[tr_idx]
            .iter()
            .all(|&(local, units)| counts[local] >= units)
    }

    /// Each intervention's fire times at the parameter vector `params`. For
    /// constant schedules (`AtTimes`, `Recurring`) these are
    /// `self.fire_times`; a parametric `AtTimesExpr` schedule is evaluated
    /// against `params`.
    pub fn resolve_fire_times(&self, params: &[f64]) -> Vec<Vec<f64>> {
        use crate::intervention::intervention_fire_times;
        self.model.interventions.iter()
            .enumerate()
            .map(|(iv_idx, iv)| {
                match iv.fire.schedule() {
                    Some(sched @ ir::intervention::InterventionSchedule::AtTimesExpr(_)) => {
                        let resolved = self.resolved.intervention_at_time_exprs[iv_idx]
                            .as_deref();
                        intervention_fire_times(sched, resolved, self, params)
                    }
                    // Constant/recurring schedules use the baked times; reactive
                    // fire sources have no static schedule (empty baked slot).
                    _ => self.fire_times[iv_idx].clone(),
                }
            })
            .collect()
    }

    /// Checks a run's time axis at simulation start: the integrator step `dt`
    /// must be finite and positive, every resolved fire time must be finite,
    /// and no recurring schedule may put two fires on one step of a grid
    /// clock. Backends call this once at their entry point, before building
    /// the effect plan and the substep loop.
    ///
    /// The fit path does not call this: it has no single dispatch point
    /// holding both a `dt` and a resolved parameter vector, and the
    /// parametric-schedule check needs parameters the fit pre-flight has not
    /// resolved. The check that needs none,
    /// [`Self::validate_recurring_dt_collisions`], is called from the fit
    /// pre-flight instead.
    ///
    /// The per-conversion checks in `crate::time` are `debug_assert!`s,
    /// compiled out of release builds, so without this a bad (or
    /// parameter-proposed) `dt` or schedule would hang the substep loop
    /// (`dt <= 0` never advances time) or fire an intervention at a garbage
    /// step (`NaN as i64`). Returns a named [`SimError::Validation`] instead.
    pub fn validate_schedule(
        &self,
        dt: f64,
        params: &[f64],
        t_start: f64,
        clock: crate::effect_plan::FireClock,
    ) -> Result<(), SimError> {
        crate::time::validate_dt(dt)?;

        // The output step and recurrence periods are checked positive in
        // `CompiledModel::new`, which enumerates recurring fire times. What
        // depends on the run is checked here: the integrator `dt` and the
        // finiteness of fire times resolved against `params`.
        for times in self.resolve_fire_times(params).iter() {
            crate::time::validate_fire_times(times)?;
        }
        self.validate_recurring_dt_collisions(t_start, clock)
    }

    /// A `Recurring` schedule fires exactly once per period
    /// (`docs/camdl-language-spec.md` §13.2, §13.7). On a [`FireClock::Grid`] that breaks
    /// when `dt` is coarser than the period: consecutive targets (one period
    /// apart) fall on the same step of the run's grid
    /// ([`crate::effect_plan::fire_step`]), and the plan fires one intervention
    /// at most once per step, so a fire would be dropped. `dt` is known only
    /// at run time (unlike the period, checked at construction), so the
    /// collision is refused here. Under
    /// [`FireClock::Exact`] two fires closer than `dt` are distinct instants and
    /// nothing is dropped, so the check does not apply.
    ///
    /// The key is the nominal grid key, `⌊(t − t_start)/dt + ½ + GRID_TOL⌋`,
    /// without the window or the shortened-last-step rule: with a period of at
    /// least `dt` no two fires share a shortened last step, and with a shorter
    /// period the nominal keys already collide.
    ///
    /// Takes no parameters. A `Recurring` schedule's fire times are computed
    /// at construction (the `_ =>` arm of [`Self::resolve_fire_times`]
    /// returns `self.fire_times` unchanged), so this check reads them
    /// directly. That lets the fit pre-flight call it: the pre-flight runs
    /// before estimated parameters are resolved and compiles the model with
    /// placeholder values, so a check that took `params` would resolve
    /// parametric `AtTimesExpr` schedules against placeholders and could
    /// refuse a valid model on fire times the run never uses.
    ///
    /// Only `Recurring` schedules are checked: an explicit `at [...]` list
    /// (`AtTimes`/`AtTimesExpr`) makes no once-per-period promise, and on a
    /// grid clock two listed fires within one step fire once, as the language
    /// spec §13.2 states.
    ///
    /// [`FireClock::Grid`]: crate::effect_plan::FireClock::Grid
    /// [`FireClock::Exact`]: crate::effect_plan::FireClock::Exact
    pub fn validate_recurring_dt_collisions(
        &self,
        t_start: f64,
        clock: crate::effect_plan::FireClock,
    ) -> Result<(), SimError> {
        let crate::effect_plan::FireClock::Grid { dt } = clock else {
            return Ok(());
        };
        for (iv_idx, iv) in self.model.interventions.iter().enumerate() {
            if !matches!(
                iv.fire.schedule(),
                Some(ir::intervention::InterventionSchedule::Recurring(_))
            ) {
                continue;
            }
            let mut step_of: std::collections::BTreeMap<i64, f64> =
                std::collections::BTreeMap::new();
            for &t in &self.fire_times[iv_idx] {
                let step = ((t - t_start) / dt + 0.5 + crate::schedule::GRID_TOL).floor() as i64;
                match step_of.get(&step) {
                    // An earlier, distinct fire time already claimed this
                    // step, so the two would merge into one fire. An exact
                    // duplicate `t` is the same fire declared twice, not a
                    // dropped fire, so it is allowed.
                    Some(&prev) if prev != t => {
                        return Err(SimError::Validation(format!(
                            "intervention '{}': fire times {prev} and {t} both fall on \
                             step {step} of the dt={dt} grid from t_start={t_start}, so one \
                             fire per period would be silently dropped (§13.7 guarantees \
                             exactly one fire per period). Use a dt no coarser than the \
                             period, or widen the period.",
                            iv.name,
                        )));
                    }
                    _ => {
                        step_of.insert(step, t);
                    }
                }
            }
        }
        Ok(())
    }

    /// Refuses two in-window constant occurrences of one listed schedule
    /// (`AtTimes`, or constant `ResolvedExpr::Const` entries of `AtTimesExpr`)
    /// that would be applied together:
    ///
    /// - On [`FireClock::Grid`]: two in-window instants mapped to the same step
    ///   by `effect_plan::grid_key(t, t_start, dt, t_end)`, including exact
    ///   duplicates (`t1 == t2`).
    /// - On [`FireClock::Exact`]: two in-window instants within `EFFECT_EPS` of
    ///   each other, including exact duplicates.
    ///
    /// Called inside [`crate::effect_plan::EffectPlan::build`] (covering every
    /// forward backend and inference path) and in fit pre-flight
    /// (`gate_run_method_against_model`).
    ///
    /// [`FireClock::Grid`]: crate::effect_plan::FireClock::Grid
    /// [`FireClock::Exact`]: crate::effect_plan::FireClock::Exact
    pub fn validate_listed_schedule_collisions(
        &self,
        t_start: f64,
        t_end: f64,
        clock: crate::effect_plan::FireClock,
    ) -> Result<(), SimError> {
        use crate::effect_plan::{grid_key, n_substeps, step_end, FireClock};
        use crate::schedule::EFFECT_EPS;
        if let FireClock::Grid { dt } = clock {
            crate::time::validate_dt(dt)?;
        }
        for (iv_idx, iv) in self.model.interventions.iter().enumerate() {
            let const_times: Vec<f64> = match iv.fire.schedule() {
                Some(ir::intervention::InterventionSchedule::AtTimes(ts)) => ts.clone(),
                Some(ir::intervention::InterventionSchedule::AtTimesExpr(_)) => {
                    self.resolved.intervention_at_time_exprs[iv_idx]
                        .as_deref()
                        .map(|exprs| {
                            exprs
                                .iter()
                                .filter_map(|e| match e {
                                    ResolvedExpr::Const(t) => Some(*t),
                                    _ => None,
                                })
                                .collect()
                        })
                        .unwrap_or_default()
                }
                Some(ir::intervention::InterventionSchedule::Recurring(_))
                | Some(ir::intervention::InterventionSchedule::AtUnbound(_))
                | None => continue,
            };
            if const_times.is_empty() {
                continue;
            }
            crate::time::validate_fire_times(&const_times)?;
            let what = if iv.kind.is_event() { "event" } else { "intervention" };
            match clock {
                FireClock::Grid { dt } => {
                    let n = n_substeps(t_start, t_end, dt);
                    let mut by_step: std::collections::BTreeMap<u64, f64> =
                        std::collections::BTreeMap::new();
                    for t in const_times {
                        let Some((k, _)) = grid_key(t, t_start, dt, t_end) else { continue };
                        if let Some(&prev) = by_step.get(&k) {
                            let fires_at = step_end(k, n, t_start, dt, t_end);
                            return Err(SimError::Validation(format!(
                                "{what} '{}': listed fire times {prev} and {t} both map to \
                                 step {k} (t = {fires_at}) on the dt={dt} grid over \
                                 [{t_start}, {t_end}]. Two occurrences of one schedule on \
                                 the same step are refused so neither is silently dropped. \
                                 Use a finer `dt`, remove the duplicate instant, or declare \
                                 separate {what}s if both should fire at that step.",
                                iv.name,
                            )));
                        }
                        by_step.insert(k, t);
                    }
                }
                FireClock::Exact => {
                    let mut in_window: Vec<f64> = const_times
                        .into_iter()
                        .filter(|&t| t >= t_start - EFFECT_EPS && t <= t_end + EFFECT_EPS)
                        .collect();
                    in_window.sort_by(|a, b| a.total_cmp(b));
                    for w in in_window.windows(2) {
                        if w[1] - w[0] <= EFFECT_EPS {
                            return Err(SimError::Validation(format!(
                                "{what} '{}': listed fire times {} and {} fall at the same \
                                 instant (within tolerance {EFFECT_EPS}) over \
                                 [{t_start}, {t_end}]. Two occurrences of one schedule at \
                                 the same instant are refused so neither is silently \
                                 dropped. Remove the duplicate instant, or declare separate \
                                 {what}s if both should fire.",
                                iv.name, w[0], w[1],
                            )));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The first parameter index `expr` reads for which `wanted` holds —
    /// directly (`Param`), through a hoisted binding body (`BindingRef`,
    /// `PerEvalRef`), or through a forcing's live coefficients (`TimeFunc`) — or
    /// `None`. The parameter-reference sibling of
    /// [`crate::resolved_expr::references_state`]: it answers "does this
    /// expression move with an estimated parameter?", which the PGAS and IF2
    /// refusals ask of effect actions and schedules. The match is exhaustive,
    /// so a new variant must be classified here.
    pub fn first_param_read(
        &self,
        expr: &ResolvedExpr,
        wanted: &dyn Fn(usize) -> bool,
    ) -> Option<usize> {
        let read = |e: &ResolvedExpr| self.first_param_read(e, wanted);
        match expr {
            ResolvedExpr::Param(i) => wanted(*i).then_some(*i),
            ResolvedExpr::BinOp { left, right, .. } => read(left).or_else(|| read(right)),
            ResolvedExpr::UnOp { arg, .. } => read(arg),
            ResolvedExpr::Cond { pred, then_, else_ } =>
                read(pred).or_else(|| read(then_)).or_else(|| read(else_)),
            ResolvedExpr::TableLookup { index, .. } => read(index),
            ResolvedExpr::UncheckedDim { inner } => read(inner),
            ResolvedExpr::Reduce(terms) => terms.iter().find_map(read),
            // Bodies are topologically ordered (a body references only earlier
            // slots), so the recursion terminates.
            ResolvedExpr::BindingRef(slot) => self.resolved.bindings.get(*slot).and_then(read),
            ResolvedExpr::PerEvalRef(slot) => {
                self.resolved.per_eval_bindings.get(*slot).and_then(read)
            }
            // A basis function is ∂f/∂cₖ: a function of t alone, the
            // coefficient's parameter having been differentiated away.
            ResolvedExpr::ForcingBasis { .. } => None,
            ResolvedExpr::TimeFunc(i) => {
                let tf = self.time_func_cache.get(*i)?;
                let lag = tf.lag.as_ref().and_then(read);
                lag.or_else(|| match &tf.kind {
                    CompiledTimeFuncKind::Sinusoidal { amplitude, period, phase, baseline } => {
                        [amplitude, period, phase, baseline].into_iter().find_map(read)
                    }
                    CompiledTimeFuncKind::Periodic { period, values } => {
                        read(period).or_else(|| values.iter().find_map(read))
                    }
                    CompiledTimeFuncKind::Fourier { period, harmonics } => read(period)
                        .or_else(|| harmonics.iter().find_map(|(a, b)| read(a).or_else(|| read(b)))),
                    CompiledTimeFuncKind::PeriodicSpline(ps) => ps.coefs().iter().find_map(read),
                    CompiledTimeFuncKind::BSpline(b) => b.exprs().into_iter().find_map(read),
                    CompiledTimeFuncKind::Piecewise { .. }
                    | CompiledTimeFuncKind::Interpolated { .. }
                    | CompiledTimeFuncKind::Constant { .. }
                    | CompiledTimeFuncKind::CubicSpline(_) => None,
                })
            }
            ResolvedExpr::Const(_)
            | ResolvedExpr::IntPop(_)
            | ResolvedExpr::RealPop(_)
            | ResolvedExpr::IntPopSum(_)
            | ResolvedExpr::MixedPopSum { .. }
            | ResolvedExpr::Time
            | ResolvedExpr::Dt
            | ResolvedExpr::Projected
            | ResolvedExpr::ObsColumnRef(_)
            | ResolvedExpr::ObsFlowRef(_) => None,
        }
    }

    /// Every deterministic `init {}` entry, in declaration order, with the
    /// parameters its expression reads directly or through a binding. A law
    /// entry (`I ~ poisson(..)`) is not listed, since its parameters reach the
    /// initial-state density. Used by
    /// `inference::pgas_unscored::refuse_unscored_parameters`, which refuses an
    /// estimated parameter that no term of the PGAS complete-data likelihood
    /// scores.
    pub fn deterministic_init_reads(&self) -> Vec<InitEntryRead> {
        self.model
            .initial_conditions
            .iter()
            .filter_map(|(name, spec)| {
                let ir::model::InitSpec::Deterministic(expr) = spec else { return None };
                let mut params = Vec::new();
                collect_param_names_through_bindings(expr, &self.model.bindings, &mut params);
                Some(InitEntryRead {
                    compartment: name.clone(),
                    expr: render_expr(expr),
                    params,
                    bare_param: match expr {
                        Expr::Param(e) => Some(e.param.clone()),
                        _ => None,
                    },
                })
            })
            .collect()
    }

    /// Gillespie's propensity-invalidation graph: compartment (local int index) →
    /// transitions whose rate depends on it, built on first call and kept
    /// (`comp_to_transitions_cache`, whose doc says why it is lazy).
    pub fn comp_to_transitions(&self) -> &[Vec<usize>] {
        self.comp_to_transitions_cache.get_or_init(|| {
            let binding_bodies: HashMap<&str, &Expr> = self
                .model
                .bindings
                .iter()
                .map(|b| (b.name.as_str(), &b.expr))
                .collect();
            let mut ctt: Vec<Vec<usize>> = vec![vec![]; self.int_local_to_global.len()];
            for (tr_idx, tr) in self.model.transitions.iter().enumerate() {
                let mut deps = std::collections::HashSet::new();
                collect_int_comp_deps(
                    &tr.rate,
                    &self.comp_index,
                    &self.global_to_int,
                    &binding_bodies,
                    &mut deps,
                );
                for local_idx in deps {
                    ctt[local_idx].push(tr_idx);
                }
            }
            ctt
        })
    }

    /// The model's per-compartment stratum assignment, built once and reused.
    ///
    /// Derived from the declared `model_structure.dimensions` /
    /// `compartment_dims`, not from the compartment name, because a dimension
    /// value may itself contain `_` (`patch = [north_kivu, south_kivu]`).
    pub fn deme_map(&self) -> &crate::lineage::DemeMap {
        self.deme_map_cache
            .get_or_init(|| crate::lineage::DemeMap::build(&self.model, &self.comp_index))
    }

    /// Build a runtime model with every parameter bound.
    pub fn new(model: Model) -> Result<Self, SimError> {
        Self::with_unbound(model, &[])
    }

    /// Build a runtime model with the listed parameter indices left unbound
    /// (estimated or swept parameters whose values are supplied later per
    /// chain or per grid point).
    ///
    /// Unbound slots hold `f64::NAN` in `default_params` as a diagnostic
    /// marker, and [`Self::bound_params`] refuses any model that carries an
    /// unbound slot. Build-time parameter-value checks (such as a Fourier
    /// forcing's positive period) run immediately when they read only fixed
    /// parameters, and defer to [`Self::check_params`] when they read an
    /// unbound parameter.
    pub fn with_unbound(model: Model, unbound: &[usize]) -> Result<Self, SimError> {
        let mut unbound_params = vec![false; model.parameters.len()];
        for &idx in unbound {
            if idx >= model.parameters.len() {
                return Err(SimError::Validation(format!(
                    "unbound parameter index {idx} out of range (model has {} parameter(s))",
                    model.parameters.len()
                )));
            }
            unbound_params[idx] = true;
        }
        // An unresolved observation anchor is refused here, where every path
        // that runs a model passes, rather than at each entry point.
        //
        // The anchor field is the unresolved marker, and an anchored horizon's
        // `t_end` is NaN. A placeholder number would be worse: two
        // placeholders compare equal, which would defeat
        // `refuse_scenario_horizon`, the `--to` conflict rule,
        // `check_baked_recurring_ends` and the `--obs` preflight without a
        // message. The run-time resolver substitutes and clears every anchor
        // before this point; a model that still carries one took a path that
        // never resolved it, and running it would give a plausible wrong
        // horizon or forcing.
        refuse_unresolved_anchors(&model)?;
        // A `forcing_basis` in a gradient must name a spline forcing and one of
        // its basis functions; the resolution context cannot see forcing
        // kinds, so it is checked here.
        ir::validate::validate_forcing_basis(&model).map_err(|errs| {
            SimError::Validation(errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("; "))
        })?;

        // The output schedule's `t += step` and each recurring intervention's
        // `t += period` never advance with a non-positive step or period. The
        // recurring fire-time loop below (the `Recurring` arm of the
        // `fire_times` enumeration) runs here, at construction, so a
        // non-positive period would push to a `Vec` without bound and exhaust
        // memory before any backend check ran. Once a `CompiledModel` exists,
        // its schedule can be enumerated. `dt` and the finiteness of resolved
        // fire times depend on the run and are checked in `validate_schedule`.
        if let ir::model::OutputSchedule::Regular(reg) = &model.output.times {
            crate::time::validate_output_step(reg.step)?;
        }
        for iv in &model.interventions {
            if let Some(ir::intervention::InterventionSchedule::Recurring(rs)) = iv.fire.schedule() {
                crate::time::validate_recurrence_period(rs.period)?;
            }
        }

        let n_comps = model.compartments.len();

        let mut comp_index = HashMap::with_capacity(n_comps);
        let mut int_local_to_global = Vec::new();
        let mut real_local_to_global = Vec::new();
        let mut global_to_int = vec![None; n_comps];
        let mut global_to_real = vec![None; n_comps];
        let mut int_comp_indices = Vec::new();
        let mut real_comp_indices = Vec::new();

        for (global, comp) in model.compartments.iter().enumerate() {
            comp_index.insert(comp.name.clone(), global);
            match comp.kind {
                CompartmentKind::Integer => {
                    let local = int_local_to_global.len();
                    int_local_to_global.push(global);
                    global_to_int[global] = Some(local);
                    int_comp_indices.push(global);
                }
                CompartmentKind::Real => {
                    let local = real_local_to_global.len();
                    real_local_to_global.push(global);
                    global_to_real[global] = Some(local);
                    real_comp_indices.push(global);
                }
            }
        }

        // Model constant name → value; a `ConstRef` resolves to its value.
        let const_values: HashMap<String, f64> = model.constants.iter()
            .map(|c| (c.name.clone(), c.value)).collect();

        let mut param_index = HashMap::with_capacity(model.parameters.len());
        let mut default_params = Vec::with_capacity(model.parameters.len());
        for (i, p) in model.parameters.iter().enumerate() {
            param_index.insert(p.name.clone(), i);
            if unbound_params[i] {
                default_params.push(f64::NAN);
            } else {
                let v = p.value.resolved_value().ok_or_else(|| SimError::Validation(
                    format!("parameter '{}' has no value; supply it via --params or --param", p.name)
                ))?;
                default_params.push(v);
            }
        }

        let mut time_func_index = HashMap::with_capacity(model.time_functions.len());
        for (i, tf) in model.time_functions.iter().enumerate() {
            time_func_index.insert(tf.name.clone(), i);
        }

        let mut table_index = HashMap::with_capacity(model.tables.len());
        for (i, t) in model.tables.iter().enumerate() {
            table_index.insert(t.name.clone(), i);
        }

        // Pre-compute stoichiometry for integer compartments only.
        // Real compartments cannot appear in stoichiometry (IR validator enforces this).
        let mut transition_stoich = Vec::with_capacity(model.transitions.len());
        for t in &model.transitions {
            let mut stoich = Vec::new();
            for entry in &t.stoichiometry {
                let comp_name = &entry.0;
                let delta = entry.1;
                let global = comp_index.get(comp_name.as_str())
                    .copied()
                    .ok_or_else(|| SimError::UnknownCompartment(comp_name.clone()))?;
                if let Some(local) = global_to_int[global] {
                    stoich.push((local, delta));
                } else if global_to_real[global].is_some() {
                    // Real compartments cannot appear in stoichiometry
                    return Err(SimError::Validation(format!(
                        "real compartment '{}' cannot appear in stoichiometry", comp_name
                    )));
                }
            }
            transition_stoich.push(stoich);
        }

        // Net per-compartment consumption of each transition (see the field
        // doc): sum the stoichiometry per compartment so a hand-authored IR
        // that repeats a compartment gets the same verdict as the collapsed
        // form camdlc emits.
        let transition_consumption: Vec<Vec<(usize, i64)>> = transition_stoich
            .iter()
            .map(|stoich| {
                let mut net: Vec<(usize, i64)> = Vec::new();
                for &(local, delta) in stoich {
                    match net.iter_mut().find(|(l, _)| *l == local) {
                        Some((_, d)) => *d += delta,
                        None => net.push((local, delta)),
                    }
                }
                net.into_iter().filter(|&(_, d)| d < 0).map(|(l, d)| (l, -d)).collect()
            })
            .collect();
        let mut comp_to_consumers: Vec<Vec<usize>> = vec![Vec::new(); int_local_to_global.len()];
        for (tr_idx, consumed) in transition_consumption.iter().enumerate() {
            for &(local, _) in consumed {
                comp_to_consumers[local].push(tr_idx);
            }
        }

        // time_dep_transitions: the transitions whose rate depends on time `t`,
        // through a forcing or a bare `Time` reference.
        let mut time_dep_transitions: Vec<usize> = Vec::new();
        // Binding name → body, so the classifiers can follow a `BindingRef`.
        let binding_bodies: HashMap<&str, &Expr> = model.bindings.iter()
            .map(|b| (b.name.as_str(), &b.expr)).collect();
        // Bindings must be state-only (`expr_refs_param` says why). The
        // compiler extracts only parameter-free bindings; this refuses a
        // hand-written IR that puts a `Param` in a binding body, whose
        // gradient would otherwise be zero without a message.
        for b in &model.bindings {
            if expr_refs_param(&b.expr) {
                return Err(SimError::Validation(format!(
                    "binding '{}' references a parameter: bindings must be state-only \
                     (d(binding)/dp must be 0, else the gradient is silently wrong). \
                     Inline this expression at its use sites instead of hoisting it.",
                    b.name
                )));
            }
        }
        let mut td_memo: HashMap<String, bool> = HashMap::new();
        for (tr_idx, tr) in model.transitions.iter().enumerate() {
            if expr_is_time_dependent_memo(&tr.rate, &binding_bodies, &mut td_memo) {
                time_dep_transitions.push(tr_idx);
            }
        }

        // Group transitions by source compartment for multinomial draws.
        //
        // The order of `source_groups` is the order of RNG draws in the
        // chain-binomial, PGAS and PMMH paths. `HashMap::into_iter()` order is
        // unspecified, so the groups are sorted by source after collecting:
        // the same seed and model must give the same trajectory.
        let source_groups: Vec<(usize, Vec<usize>)> = {
            let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
            for (tr_idx, stoich) in transition_stoich.iter().enumerate() {
                if let Some(&(src_local, _)) = stoich.iter().find(|&&(_, d)| d < 0) {
                    groups.entry(src_local).or_default().push(tr_idx);
                }
            }
            let mut out: Vec<(usize, Vec<usize>)> = groups.into_iter().collect();
            out.sort_by_key(|(src, _)| *src);
            out
        };

        // Pre-compute ODE equation → real local index
        let mut ode_real_indices = Vec::with_capacity(model.ode_equations.len());
        for eq in &model.ode_equations {
            let global = comp_index.get(eq.compartment.as_str())
                .copied()
                .ok_or_else(|| SimError::UnknownCompartment(eq.compartment.clone()))?;
            let local = global_to_real[global]
                .ok_or_else(|| SimError::Validation(
                    format!("ODE equation references non-real compartment '{}'", eq.compartment)
                ))?;
            ode_real_indices.push(local);
        }

        // Resolve table value expressions to live `ResolvedExpr`, evaluated at
        // lookup time against the params slice. The CLI replaces every
        // external table (`TableValues::External`) with `Scalars` or `Lists`
        // from `--table` / `[data.tables]` before calling `CompiledModel::new`,
        // so one that reaches here was never bound and is refused.
        let mut table_values_cache: Vec<Vec<ResolvedExpr>> = Vec::with_capacity(model.tables.len());
        for table in &model.tables {
            match &table.values {
                ir::table::TableValues::Scalars(values) => {
                    let vals: Result<Vec<ResolvedExpr>, SimError> = values.iter()
                        .map(|expr| resolve_coeff(expr, &param_index, &const_values))
                        .collect();
                    table_values_cache.push(vals?);
                }
                ir::table::TableValues::Lists { .. } => {
                    // List tables are never indexed via `TableLookup` (IR
                    // validation refuses `TableLookup` on lists); push an empty
                    // slot to keep `table_index` aligned with `model.tables`.
                    table_values_cache.push(Vec::new());
                }
                ir::table::TableValues::External(e) => {
                    // An empty value list here would be indexed during
                    // propensity evaluation and panic.
                    return Err(SimError::Validation(format!(
                        "table '{}' reads external(\"{}\") but was not bound \
                         before CompiledModel::new; supply a file with \
                         --table {}=FILE or [data.tables] {} = \"FILE\" in the fit config",
                        table.name, e.external, e.external, e.external
                    )));
                }
            }
        }

        // Build each time function (see `CompiledTimeFuncKind` for which parts
        // are live and which structural). A build-time check of a live
        // coefficient evaluates it at `default_params`, for an early
        // diagnostic; the run-time evaluation guards the value it sees.
        let mut time_func_cache: Vec<CompiledTimeFunc> = Vec::with_capacity(model.time_functions.len());
        for tf in &model.time_functions {
            use ir::time_func::TimeFuncKind;
            let kind = match &tf.kind {
                TimeFuncKind::Sinusoidal(s) => CompiledTimeFuncKind::Sinusoidal {
                    amplitude: resolve_coeff(&s.amplitude, &param_index, &const_values)?,
                    period:    resolve_coeff(&s.period,    &param_index, &const_values)?,
                    phase:     resolve_coeff(&s.phase,     &param_index, &const_values)?,
                    baseline:  resolve_coeff(&s.baseline,  &param_index, &const_values)?,
                },
                TimeFuncKind::Piecewise(p) => {
                    let bps: Result<Vec<f64>, SimError> = p.breakpoints.iter()
                        .map(|e| eval_structural(&tf.name, "piecewise breakpoint", e, &param_index, &const_values, &default_params))
                        .collect();
                    let vals: Result<Vec<f64>, SimError> = p.values.iter()
                        .map(|e| eval_structural(&tf.name, "piecewise value", e, &param_index, &const_values, &default_params))
                        .collect();
                    CompiledTimeFuncKind::Piecewise { breakpoints: bps?, values: vals? }
                }
                TimeFuncKind::Interpolated(i) => {
                    let (knot_times, knot_values) = match &i.source {
                        ir::time_func::InterpSource::Knots { times, values } => (times, values),
                        // The counterpart of an unbound external table above:
                        // the CLI binds every external forcing before building
                        // the model, so one reaching here is a missing binding,
                        // refused rather than run with no knots.
                        ir::time_func::InterpSource::External(e) => {
                            return Err(SimError::Validation(format!(
                                "forcing '{}' reads external(\"{}\") but no file was bound \
                                 to it before the model was built; supply one with \
                                 --table {}=FILE or [data.tables] {} = \"FILE\" in the fit config",
                                tf.name, e.external, e.external, e.external)));
                        }
                    };
                    let times: Result<Vec<f64>, SimError> = knot_times.iter()
                        .map(|e| eval_structural(&tf.name, "interpolation knot time", e, &param_index, &const_values, &default_params))
                        .collect();
                    let vals: Result<Vec<f64>, SimError> = knot_values.iter()
                        .map(|e| eval_structural(&tf.name, "interpolation knot value", e, &param_index, &const_values, &default_params))
                        .collect();
                    let ts = times?;
                    let vs = vals?;
                    // The knot arrays must be aligned and non-empty: a length
                    // mismatch mis-pairs times with values, and with no knots
                    // every lookup returns 0, zeroing any rate that multiplies
                    // through the forcing. Every IR producer passes through
                    // here, so the check covers all of them.
                    if ts.len() != vs.len() {
                        return Err(SimError::Validation(format!(
                            "interpolated forcing '{}': {} knot times but {} values \
                             (the time and value columns must have equal length)",
                            tf.name, ts.len(), vs.len())));
                    }
                    if ts.is_empty() {
                        return Err(SimError::Validation(format!(
                            "interpolated forcing '{}': no knots (need at least one \
                             time/value pair to interpolate)",
                            tf.name)));
                    }
                    // Interpolation requires strictly increasing knot times:
                    // `interpolated_value` and `constant_value` binary-search
                    // the times, so an out-of-order axis returns wrong values
                    // without an error. The OCaml producers emit knots in file
                    // or dimension order without sorting, so a non-monotone
                    // axis is refused here.
                    for w in ts.windows(2) {
                        // NaN arm explicit: a NaN knot must be rejected, not
                        // read as ordered (every NaN comparison is false).
                        if w[0].is_nan() || w[1].is_nan() || w[0] >= w[1] {
                            return Err(SimError::Validation(format!(
                                "interpolated forcing '{}': knot times must be strictly \
                                 increasing, but {} is followed by {} — sort the \
                                 forcing's time axis (its data rows or its time dimension's \
                                 levels) into increasing time order",
                                tf.name, w[0], w[1])));
                        }
                    }
                    match i.method {
                        ir::time_func::InterpMethod::Spline =>
                            CompiledTimeFuncKind::CubicSpline(CubicSpline::new(&ts, &vs)),
                        ir::time_func::InterpMethod::Linear =>
                            CompiledTimeFuncKind::Interpolated { times: ts, values: vs },
                        ir::time_func::InterpMethod::Constant =>
                            CompiledTimeFuncKind::Constant { times: ts, values: vs },
                    }
                }
                TimeFuncKind::Periodic(p) => {
                    let period = resolve_coeff(&p.period, &param_index, &const_values)?;
                    let vals: Result<Vec<ResolvedExpr>, SimError> = p.values.iter()
                        .map(|e| resolve_coeff(e, &param_index, &const_values))
                        .collect();
                    CompiledTimeFuncKind::Periodic { period, values: vals? }
                }
                TimeFuncKind::Fourier(f) => {
                    // Check `period <= 0` at build time when `period` reads no
                    // unbound parameter (constants and fixed parameters only).
                    // When it reads an unbound parameter, `check_params` runs
                    // the check on each complete parameter vector instead.
                    let mut pnames = Vec::new();
                    collect_param_names(&f.period, &mut pnames);
                    let reads_unbound = pnames.iter().any(|n| {
                        param_index.get(n.as_str()).is_some_and(|&idx| unbound_params[idx])
                    });
                    if !reads_unbound {
                        let period_at_default = eval_table_expr(&f.period, &param_index, &const_values, &default_params)
                            .map_err(|e| e.at_default_params(&tf.name, "fourier period", &f.period, &param_index, &default_params))?;
                        check_fourier_period(period_at_default)?;
                    }
                    let harmonics: Result<Vec<(ResolvedExpr, ResolvedExpr)>, SimError> = f.harmonics.iter()
                        .map(|(a, b)| Ok((
                            resolve_coeff(a, &param_index, &const_values)?,
                            resolve_coeff(b, &param_index, &const_values)?,
                        )))
                        .collect();
                    CompiledTimeFuncKind::Fourier {
                        period: resolve_coeff(&f.period, &param_index, &const_values)?,
                        harmonics: harmonics?,
                    }
                }
                TimeFuncKind::PeriodicSpline(ps) => {
                    let period = eval_structural(&tf.name, "periodic_spline period", &ps.period, &param_index, &const_values, &default_params)?;
                    let basis = crate::periodic_bspline::PeriodicBasis::new(
                        period, ps.n_basis as usize, ps.degree as usize,
                    )
                    .map_err(|e| SimError::Validation(format!(
                        "periodic_spline forcing '{}': {e}", tf.name)))?;
                    let coefs: Result<Vec<ResolvedExpr>, SimError> = ps.coefs.iter()
                        .map(|e| resolve_coeff(e, &param_index, &const_values))
                        .collect();
                    CompiledTimeFuncKind::PeriodicSpline(
                        CompiledPeriodicSpline::new(basis, coefs?, ps.link).map_err(|e| SimError::Validation(
                            format!("periodic_spline forcing '{}': {e}", tf.name)))?,
                    )
                }
                TimeFuncKind::BSpline(b) => {
                    use ir::time_func::{BSplineKnots, SplineCoefs};
                    let bad = |e: String| SimError::Validation(format!("bspline forcing '{}': {e}", tf.name));
                    let knot = |what: &str, e: &Expr| {
                        eval_structural(&tf.name, what, e, &param_index, &const_values, &default_params)
                    };
                    let knots = match &b.knots {
                        BSplineKnots::Uniform { lower, upper, n_intervals } => {
                            let a = knot("bspline window start", lower)?;
                            let z = knot("bspline window end", upper)?;
                            crate::bspline::Knots::uniform(a, z, *n_intervals as usize).map_err(bad)?
                        }
                        BSplineKnots::Explicit { breakpoints } => {
                            let xs: Result<Vec<f64>, SimError> = breakpoints.iter()
                                .map(|e| knot("bspline breakpoint", e))
                                .collect();
                            crate::bspline::Knots::explicit(xs?).map_err(bad)?
                        }
                    };
                    let coefs = match &b.coefs {
                        SplineCoefs::Explicit { coefs } => CompiledSplineCoefs::Explicit(
                            coefs.iter().map(|e| resolve_coeff(e, &param_index, &const_values)).collect::<Result<_, _>>()?,
                        ),
                        SplineCoefs::Smooth { level, slope, scale, modes, per } => {
                            // The reference duration is structural, like the knots.
                            let t_ref = eval_structural(&tf.name, "smooth reference duration `per`", per, &param_index, &const_values, &default_params)?;
                            if !(t_ref.is_finite() && t_ref > 0.0) {
                                return Err(bad(format!("smooth `per` must be a positive duration, got {t_ref}")));
                            }
                            let whitening = crate::spline_penalty::Whitening::new(&knots, b.degree as usize).map_err(bad)?;
                            let kappa = crate::spline_penalty::kappa(whitening.n_basis(), t_ref);
                            CompiledSplineCoefs::Smooth {
                                level: resolve_coeff(level, &param_index, &const_values)?,
                                slope: resolve_coeff(slope, &param_index, &const_values)?,
                                scale: resolve_coeff(scale, &param_index, &const_values)?,
                                modes: modes.iter().map(|e| resolve_coeff(e, &param_index, &const_values)).collect::<Result<_, _>>()?,
                                whitening: std::sync::Arc::new(whitening),
                                kappa,
                            }
                        }
                    };
                    CompiledTimeFuncKind::BSpline(
                        CompiledBSpline::new(knots, b.degree as usize, coefs, b.link).map_err(bad)?,
                    )
                }
            };
            // The lag is a live coefficient, resolved as the other coefficients
            // are, so a lag that is a parameter is evaluated at every call.
            let lag = match &tf.lag {
                None => None,
                Some(e) => Some(resolve_coeff(e, &param_index, &const_values)?),
            };
            let range = CompiledTimeFunc::defined_range(&tf.name, &kind, lag.is_some());
            time_func_cache.push(CompiledTimeFunc { kind, lag, range, held: None });
        }

        // Fire times of every intervention or event with a constant schedule
        // (see the `fire_times` field). A parametric `AtTimesExpr` schedule
        // needs `params`, so its slot is left empty and `resolve_fire_times`
        // evaluates `resolved.intervention_at_time_exprs` per run.
        let fire_times: Vec<Vec<f64>> = model.interventions.iter()
            .map(|iv| match iv.fire.schedule() {
                // A reactive fire source has no static schedule; its fire
                // times are found during the run by the reactive agenda
                // (forward chain-binomial; every other backend refuses a
                // reactive model at dispatch).
                None => Ok(Vec::new()),
                Some(ir::intervention::InterventionSchedule::AtTimes(ts)) => Ok(ts.clone()),
                Some(ir::intervention::InterventionSchedule::AtTimesExpr(_)) => Ok(Vec::new()),
                Some(ir::intervention::InterventionSchedule::AtUnbound(_)) => {
                    let what = if iv.kind.is_event() { "event" } else { "intervention" };
                    Err(SimError::Validation(format!(
                        "{what} '{}' has an unbound schedule (`AtUnbound`) that was not \
                         expanded before CompiledModel::new; bind its external table \
                         inputs first",
                        iv.name,
                    )))
                }
                Some(ir::intervention::InterventionSchedule::Recurring(rs)) => {
                    let mut times = Vec::new();
                    if let Some(at_day) = rs.at_day {
                        let k0 = ((rs.start - at_day) / rs.period).ceil().max(0.0) as u64;
                        let mut t = at_day + k0 as f64 * rs.period;
                        while t <= rs.end + rs.period * 1e-9 {
                            times.push(t);
                            t += rs.period;
                        }
                    } else {
                        let mut t = rs.start;
                        while t <= rs.end + rs.period * 1e-9 {
                            times.push(t);
                            t += rs.period;
                        }
                    }
                    Ok(times)
                }
            })
            .collect::<Result<_, SimError>>()?;

        // ── Pre-resolve all expression trees ─────────────────────────────
        // Build ResolveCtx from the index maps we just constructed.
        let table_meta: Vec<(ir::table::OobPolicy, usize)> = model.tables.iter()
            .zip(&table_values_cache)
            .map(|(t, cached)| (t.out_of_bounds.clone(), cached.len()))
            .collect();

        // Binding name -> slot (index into resolved.bindings).
        let binding_index: HashMap<String, usize> = model.bindings.iter()
            .enumerate().map(|(i, b)| (b.name.clone(), i)).collect();

        // Per-eval binding name -> slot, refusing a duplicate name (which
        // would resolve a reference to the wrong body). The compiler's LICM
        // pass generates unique names, so a duplicate is a compiler bug or a
        // hand-edited IR.
        let mut per_eval_index: HashMap<String, usize> =
            HashMap::with_capacity(model.per_eval_bindings.len());
        for (i, b) in model.per_eval_bindings.iter().enumerate() {
            if per_eval_index.insert(b.name.clone(), i).is_some() {
                return Err(SimError::Validation(format!(
                    "duplicate per-eval binding name '{}' (gh#272 LICM invariant)", b.name)));
            }
        }

        let resolve_ctx = ResolveCtx {
            comp_index: &comp_index,
            param_index: &param_index,
            time_func_index: &time_func_index,
            table_index: &table_index,
            global_to_int: &global_to_int,
            global_to_real: &global_to_real,
            table_meta: &table_meta,
            binding_index: &binding_index,
            per_eval_index: &per_eval_index,
            const_values: &const_values,
        obs_flow_index: None };

        // Resolve balance constraint
        let balance = if let Some(ref bs) = model.balance {
            let global = *comp_index.get(bs.target.as_str())
                .ok_or_else(|| SimError::UnknownCompartment(bs.target.clone()))?;
            let local = global_to_int[global]
                .ok_or_else(|| SimError::Validation(
                    format!("balance target '{}' must be an integer compartment", bs.target)
                ))?;
            let resolved_expr = resolve_expr(&bs.expr, &resolve_ctx)?;
            Some(ResolvedBalance { local_int_idx: local, expr: resolved_expr })
        } else {
            None
        };

        // Resolve transition rates + overdispersion + rate_grad
        let rates: Vec<ResolvedExpr> = model.transitions.iter()
            .map(|tr| resolve_expr(&tr.rate, &resolve_ctx))
            .collect::<Result<_, _>>()?;

        // Resolve binding bodies (slot order matches binding_index).
        let resolved_bindings: Vec<ResolvedExpr> = model.bindings.iter()
            .map(|b| resolve_expr(&b.expr, &resolve_ctx))
            .collect::<Result<_, _>>()?;

        // Resolve per-eval binding bodies (slot order matches per_eval_index).
        let resolved_per_eval_bindings: Vec<ResolvedExpr> = model.per_eval_bindings.iter()
            .map(|b| resolve_expr(&b.expr, &resolve_ctx))
            .collect::<Result<_, _>>()?;

        // `stage_per_eval` evaluates each per-eval body once per parameter
        // vector against an empty state, lends body `i` only the values of
        // bodies before it, and the result is read at every substep. So each
        // body must be loop-invariant (a body reading compartment state would
        // index the empty state and panic, and a time-varying one would be
        // read at a stale value) and must reference only earlier bodies (a
        // forward or self reference reads an unfilled slot). The OCaml LICM
        // pass emits only such bodies (`licm.ml` `is_invariant`); this refuses
        // a hand-edited IR that does not, with a located error.
        for (i, (b, rb)) in model.per_eval_bindings.iter()
            .zip(&resolved_per_eval_bindings).enumerate()
        {
            if let Some(kind) = crate::resolved_expr::per_eval_staging_violation(rb, i) {
                return Err(SimError::Validation(format!(
                    "per-eval binding '{}': body references {}, which breaks the \
                     loop-invariance the LICM staging relies on. A per-eval \
                     binding must be a function of parameters, tables, constants, \
                     and earlier per-eval bindings only. (These bindings are \
                     compiler-generated; a hand-edited IR is the usual cause of \
                     this error.)",
                    b.name, kind
                )));
            }
        }

        let overdispersion: Vec<Option<ResolvedExpr>> = model.transitions.iter()
            .map(|tr| match &tr.draw_method {
                ir::transition::DrawMethod::Overdispersed { sigma_sq, .. } =>
                    resolve_expr(sigma_sq, &resolve_ctx).map(Some),
                _ => Ok(None),
            })
            .collect::<Result<_, _>>()?;

        // Resolve each transition's compiler-emitted `∂σ²/∂θ` map, indexed by
        // model parameter, for the PGAS gamma-density gradient. In lockstep
        // with `overdispersion`: `Some` iff `Overdispersed`.
        let overdispersion_grad: Vec<Option<crate::resolved_expr::ResolvedGradMap>> =
            model.transitions.iter()
                .map(|tr| match &tr.draw_method {
                    ir::transition::DrawMethod::Overdispersed { sigma_sq_grad, .. } =>
                        crate::resolved_expr::resolve_grad_map(sigma_sq_grad, &resolve_ctx)
                            .map(Some),
                    _ => Ok(None),
                })
                .collect::<Result<_, _>>()?;

        // Enforce the "overdispersion σ² is state-independent" invariant
        // that the PGAS gamma-density eval (`pgas.rs:528`) assumes. If σ²
        // references compartment state, that site would silently evaluate
        // against a zero scratch.
        // Reject at compile time rather than produce a wrong likelihood.
        // Incident: 2026-04-22-observation-sampler-scratch-state.md.
        for (tr, od) in model.transitions.iter().zip(&overdispersion) {
            if let Some(od_expr) = od {
                if crate::resolved_expr::references_state(od_expr, &resolved_bindings) {
                    return Err(SimError::Validation(format!(
                        "transition '{}': overdispersion σ² expression \
                         references compartment state (Pop / PopSum), which \
                         is not supported. σ² must be a function of \
                         parameters, time, and constants only. If you need \
                         state-dependent overdispersion, open an issue — it \
                         requires reworking three independent eval sites \
                         that currently assume σ² is state-independent.",
                        tr.name
                    )));
                }
            }
        }

        // Validate and compile environmental noise processes (`noise {}`).
        // Checked here in addition to `ir::validate` so direct library callers
        // that construct `CompiledModel::new` without running `ir::validate`
        // cannot bypass duplicate-name, unknown-driver, external-table Stage 2,
        // or state/time/forcing dependency guards.
        let mut noise_driver_index: HashMap<String, DriverId> = HashMap::new();
        let mut compiled_noise_processes: Vec<CompiledNoiseProcess> =
            Vec::with_capacity(model.noise_processes.len());
        let mut next_driver_id: DriverId = 0;
        let mut has_joint_gamma = false;

        for np in &model.noise_processes {
            match np {
                ir::transition::NoiseProcess::IndependentGamma {
                    name,
                    sigma_sq,
                    sigma_sq_grad,
                } => {
                    let d_id = next_driver_id;
                    next_driver_id += 1;
                    if noise_driver_index.insert(name.clone(), d_id).is_some() {
                        return Err(SimError::Validation(format!(
                            "duplicate noise driver name '{name}'"
                        )));
                    }
                    let resolved_sq = resolve_expr(sigma_sq, &resolve_ctx)?;
                    if crate::resolved_expr::references_state(&resolved_sq, &resolved_bindings) {
                        return Err(SimError::Validation(format!(
                            "noise driver '{name}': intensity σ² expression references \
                             compartment state (Pop / PopSum), which is not supported. \
                             σ² must be a function of parameters, time, and constants only."
                        )));
                    }
                    let resolved_grad =
                        crate::resolved_expr::resolve_grad_map(sigma_sq_grad, &resolve_ctx)
                            .map_err(|e| {
                                SimError::Validation(format!(
                                    "noise driver '{name}' sigma_sq_grad: {e}"
                                ))
                            })?;
                    compiled_noise_processes.push(CompiledNoiseProcess::IndependentGamma {
                        driver: d_id,
                        name: name.clone(),
                        sigma_sq: resolved_sq,
                        sigma_sq_grad: resolved_grad,
                    });
                }
                ir::transition::NoiseProcess::JointGamma {
                    name,
                    output_axes,
                    outputs,
                    component_axis,
                    source_table: _,
                    sigma_sq,
                    allocation,
                } => {
                    has_joint_gamma = true;
                    if outputs.is_empty() {
                        return Err(SimError::Validation(format!(
                            "joint noise process '{name}' has no outputs"
                        )));
                    }
                    let base_driver = next_driver_id;
                    let mut out_ids = Vec::with_capacity(outputs.len());
                    for out_name in outputs {
                        let d_id = next_driver_id;
                        next_driver_id += 1;
                        if noise_driver_index.insert(out_name.clone(), d_id).is_some() {
                            return Err(SimError::Validation(format!(
                                "duplicate noise driver name '{out_name}'"
                            )));
                        }
                        out_ids.push(d_id);
                    }

                    let resolved_sq = resolve_expr(sigma_sq, &resolve_ctx)?;
                    if let Some(what) = crate::resolved_expr::first_disallowed_joint_noise_dep(
                        &resolved_sq,
                        &resolved_bindings,
                        &resolved_per_eval_bindings,
                    ) {
                        return Err(SimError::Validation(format!(
                            "joint noise process '{name}': intensity σ² depends on {what} \
                             (only constants and parameters are allowed)"
                        )));
                    }

                    let components: Vec<CompiledGammaComponent> = match allocation {
                        ir::transition::VarianceAllocation::Components { components } => {
                            let mut compiled = Vec::with_capacity(components.len());
                            for c in components {
                                let resolved_frac = resolve_expr(&c.fraction, &resolve_ctx)?;
                                if let Some(what) =
                                    crate::resolved_expr::first_disallowed_joint_noise_dep(
                                        &resolved_frac,
                                        &resolved_bindings,
                                        &resolved_per_eval_bindings,
                                    )
                                {
                                    return Err(SimError::Validation(format!(
                                        "joint noise process '{name}', component '{}': fraction \
                                         depends on {what} (only constants and parameters are allowed)",
                                        c.name
                                    )));
                                }
                                let mut prev: Option<usize> = None;
                                let mut consumers = Vec::with_capacity(c.consumers.len());
                                for &local_idx in &c.consumers {
                                    if local_idx >= outputs.len() {
                                        return Err(SimError::Validation(format!(
                                            "joint noise process '{name}', component '{}': \
                                             consumer index {local_idx} out of range (n_outputs = {})",
                                            c.name,
                                            outputs.len()
                                        )));
                                    }
                                    if let Some(p) = prev {
                                        if local_idx <= p {
                                            return Err(SimError::Validation(format!(
                                                "joint noise process '{name}', component '{}': \
                                                 consumers must be strictly increasing (got {local_idx} after {p})",
                                                c.name
                                            )));
                                        }
                                    }
                                    prev = Some(local_idx);
                                    consumers.push(base_driver + local_idx);
                                }
                                compiled.push(CompiledGammaComponent {
                                    name: c.name.clone(),
                                    fraction: resolved_frac,
                                    consumers,
                                    active: false, // populated after transition scan below
                                });
                            }
                            compiled
                        }
                        ir::transition::VarianceAllocation::ExternalTable { table } => {
                            // Stage 2 validation: external allocation table must be bound to
                            // constant finite scalars in [0, 1], with exact f64 equality of
                            // non-zero entries per shock column and row sums within
                            // FRACTION_ROW_SUM_TOL. Any failure is a fatal SimError::Validation.
                            let tbl = model.tables.iter().find(|t| &t.name == table).ok_or_else(|| {
                                SimError::Validation(format!(
                                    "joint noise process '{name}': external allocation references \
                                     unknown table '{table}'"
                                ))
                            })?;
                            if tbl.kind != ir::parameter::ParamKind::Probability {
                                return Err(SimError::Validation(format!(
                                    "joint noise process '{name}': external allocation table \
                                     '{table}' has kind '{}' (expected 'probability')",
                                    tbl.kind
                                )));
                            }
                            let k = output_axes.len();
                            if tbl.axes.len() != k + 1 {
                                return Err(SimError::Validation(format!(
                                    "joint noise process '{name}': external allocation table \
                                     '{table}' has rank {} (expected {})",
                                    tbl.axes.len(),
                                    k + 1
                                )));
                            }
                            for (idx, (na, ta)) in output_axes.iter().zip(tbl.axes.iter()).enumerate() {
                                if ta.dim != na.dim || ta.levels != na.levels {
                                    return Err(SimError::Validation(format!(
                                        "joint noise process '{name}': external allocation table \
                                         '{table}' axis {idx} has dimension '{}' (expected '{}' with matching levels)",
                                        ta.dim, na.dim
                                    )));
                                }
                            }
                            let comp_axis_tbl = &tbl.axes[k];
                            if let Some(cax) = component_axis {
                                if comp_axis_tbl.dim != cax.dim || comp_axis_tbl.levels != cax.levels {
                                    return Err(SimError::Validation(format!(
                                        "joint noise process '{name}': external allocation table \
                                         '{table}' trailing axis '{}' does not match component_axis '{}'",
                                        comp_axis_tbl.dim, cax.dim
                                    )));
                                }
                            }
                            let scalars = match &tbl.values {
                                ir::table::TableValues::Scalars(vs) => vs,
                                ir::table::TableValues::External(ext) => {
                                    return Err(SimError::Validation(format!(
                                        "joint noise process '{name}': external allocation table \
                                         '{table}' (external '{}') has not been bound — pass \
                                         --table {}=<FILE> (or [data.tables] in a fit config)",
                                        ext.external, ext.external
                                    )));
                                }
                                ir::table::TableValues::Lists { .. } => {
                                    return Err(SimError::Validation(format!(
                                        "joint noise process '{name}': external allocation table \
                                         '{table}' holds lists, not scalar probabilities"
                                    )));
                                }
                            };
                            let n_out = outputs.len();
                            let n_comp = comp_axis_tbl.levels.len();
                            let expected_cells = n_out.checked_mul(n_comp).ok_or_else(|| {
                                SimError::Validation(format!(
                                    "joint noise process '{name}': allocation table '{table}' size overflow"
                                ))
                            })?;
                            if scalars.len() != expected_cells {
                                return Err(SimError::Validation(format!(
                                    "joint noise process '{name}': bound allocation table '{table}' \
                                     has {} cells (expected {n_out} × {n_comp} = {expected_cells})",
                                    scalars.len()
                                )));
                            }

                            // Extract and range-check all constant cells.
                            let mut grid = vec![0.0_f64; expected_cells];
                            for i in 0..n_out {
                                let mut row_sum = 0.0_f64;
                                for s in 0..n_comp {
                                    let cell_expr = &scalars[i * n_comp + s];
                                    let val = match cell_expr {
                                        Expr::Const(w) => w.value,
                                        Expr::UnitLiteral(w) => w.unit_literal.value,
                                        _ => {
                                            return Err(SimError::Validation(format!(
                                                "joint noise process '{name}': bound external \
                                                 allocation table '{table}' cell ({}, {}) is not \
                                                 a constant number",
                                                outputs[i], comp_axis_tbl.levels[s]
                                            )));
                                        }
                                    };
                                    if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                                        return Err(SimError::Validation(format!(
                                            "joint noise process '{name}': bound external \
                                             allocation table '{table}' cell ({}, {}) has invalid \
                                             variance fraction {val} (must be finite in [0, 1])",
                                            outputs[i], comp_axis_tbl.levels[s]
                                        )));
                                    }
                                    grid[i * n_comp + s] = val;
                                    row_sum += val;
                                }
                                if !row_sum.is_finite()
                                    || (row_sum - 1.0).abs()
                                        > crate::resolved_expr::FRACTION_ROW_SUM_TOL
                                {
                                    return Err(SimError::Validation(format!(
                                        "joint noise process '{name}': bound external allocation \
                                         table '{table}' row '{}' sums to {row_sum} \
                                         (expected 1 ± {:.0e}; camdl never silently normalizes)",
                                        outputs[i],
                                        crate::resolved_expr::FRACTION_ROW_SUM_TOL
                                    )));
                                }
                            }

                            // Exact f64 equality of all non-zero entries in each shock column.
                            let mut compiled = Vec::with_capacity(n_comp);
                            for s in 0..n_comp {
                                let mut col_val: Option<(usize, f64)> = None;
                                let mut consumers = Vec::new();
                                for i in 0..n_out {
                                    let v = grid[i * n_comp + s];
                                    if v != 0.0 {
                                        match col_val {
                                            None => col_val = Some((i, v)),
                                            Some((first_i, first_v)) if v != first_v => {
                                                return Err(SimError::Validation(format!(
                                                    "joint noise process '{name}': bound external \
                                                     allocation table '{table}' shock column '{}' \
                                                     has unequal non-zero fractions: row '{}' has \
                                                     {first_v:?}, row '{}' has {v:?} \
                                                     (every non-zero entry in a shock column must \
                                                     be identically equal)",
                                                    comp_axis_tbl.levels[s],
                                                    outputs[first_i],
                                                    outputs[i]
                                                )));
                                            }
                                            Some(_) => {}
                                        }
                                        consumers.push(base_driver + i);
                                    }
                                }
                                let w_s = col_val.map_or(0.0, |(_, v)| v);
                                compiled.push(CompiledGammaComponent {
                                    name: comp_axis_tbl.levels[s].clone(),
                                    fraction: ResolvedExpr::Const(w_s),
                                    consumers,
                                    active: false, // populated after transition scan below
                                });
                            }
                            compiled
                        }
                    };

                    compiled_noise_processes.push(CompiledNoiseProcess::JointGamma(
                        CompiledJointGamma {
                            name: name.clone(),
                            base_driver,
                            outputs: out_ids,
                            active_outputs: Vec::new(), // populated after transition scan below
                            output_names: outputs.clone(),
                            sigma_sq: resolved_sq,
                            components,
                        },
                    ));
                }
            }
        }
        let n_noise_drivers = next_driver_id;

        let mut used_noise_drivers = vec![false; n_noise_drivers];
        let mut transition_noise_driver: Vec<Option<DriverId>> =
            Vec::with_capacity(model.transitions.len());
        for tr in &model.transitions {
            match &tr.draw_method {
                ir::transition::DrawMethod::SharedOverdispersed { driver } => {
                    let &d_idx = noise_driver_index.get(driver).ok_or_else(|| {
                        SimError::Validation(format!(
                            "transition '{}' references unknown noise driver '{}'",
                            tr.name, driver
                        ))
                    })?;
                    used_noise_drivers[d_idx] = true;
                    transition_noise_driver.push(Some(d_idx));
                }
                _ => transition_noise_driver.push(None),
            }
        }
        for np in &mut compiled_noise_processes {
            if let CompiledNoiseProcess::JointGamma(jg) = np {
                jg.active_outputs = jg
                    .outputs
                    .iter()
                    .copied()
                    .filter(|&d| used_noise_drivers[d])
                    .collect();
                for comp in &mut jg.components {
                    comp.active = comp.consumers.iter().any(|&d| used_noise_drivers[d]);
                }
            }
        }
        let has_unshared_overdispersion = overdispersion.iter().any(Option::is_some);
        let has_deterministic_transitions = model
            .transitions
            .iter()
            .any(|t| matches!(t.draw_method, ir::transition::DrawMethod::Deterministic));

        // Resolve each transition's rate gradient map, indexed by model
        // parameter, with `resolve_grad_map`, as the observation and σ²
        // gradients are. It resolves each `Grad` expression, maps the
        // parameter name to a model index, carries an `Unsupported` refusal
        // forward for the fit-time gate, and refuses a key that names no
        // parameter: a dropped component would read as a zero gradient to NUTS,
        // which would then sample a different model.
        let rate_grads_indexed: Vec<crate::resolved_expr::ResolvedGradMap> =
            model.transitions.iter()
                .map(|tr| crate::resolved_expr::resolve_grad_map(&tr.rate_grad, &resolve_ctx)
                    // The shared resolver does not know the transition, so its
                    // name is added here (`unknown_rate_grad_key_is_rejected`).
                    .map_err(|e| SimError::Validation(
                        format!("transition '{}' rate_grad: {}", tr.name, e))))
                .collect::<Result<_, _>>()?;

        // Resolve each transition's ∂rate/∂compartment map, indexed by
        // compartment, with `resolve_comp_grad_map`; the `CompGradMap` newtype
        // makes this the compartment resolver, not the parameter one. A key
        // that names no compartment is refused.
        let rate_state_grads_indexed: Vec<crate::resolved_expr::ResolvedCompGradMap> =
            model.transitions.iter()
                .map(|tr| crate::resolved_expr::resolve_comp_grad_map(&tr.rate_state_grad, &resolve_ctx)
                    .map_err(|e| SimError::Validation(
                        format!("transition '{}' rate_state_grad: {}", tr.name, e))))
                .collect::<Result<_, _>>()?;

        // Resolve ODE derivatives
        let ode_derivatives: Vec<ResolvedExpr> = model.ode_equations.iter()
            .map(|eq| resolve_expr(&eq.derivative, &resolve_ctx))
            .collect::<Result<_, _>>()?;

        // Resolve intervention action expressions
        let intervention_exprs: Vec<Vec<ResolvedExpr>> = model.interventions.iter()
            .map(|iv| {
                iv.actions.iter().map(|action| {
                    let expr = match action {
                        ir::intervention::Action::Add(a) => &a.count,
                        ir::intervention::Action::Set(s) => &s.value,
                        ir::intervention::Action::FractionTransfer(ft) => &ft.fraction,
                        ir::intervention::Action::AbsoluteTransfer(at) => &at.count,
                        ir::intervention::Action::GroupedTransfer(gt) => gt.amount_expr(),
                    };
                    resolve_expr(expr, &resolve_ctx)
                }).collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<_, _>>()?;

        // Resolve each action's compiler-emitted ∂amount/∂θ, the source term of
        // the event-jump sensitivity, with the shared gradient-map resolver (a
        // key that names no parameter is a malformed IR and is refused).
        let intervention_amount_grads: Vec<Vec<Option<crate::resolved_expr::ResolvedGradMap>>> =
            model.interventions.iter()
                .map(|iv| {
                    iv.actions.iter().map(|action| {
                        let grad = match action {
                            ir::intervention::Action::Add(a) => &a.count_grad,
                            ir::intervention::Action::Set(s) => &s.value_grad,
                            ir::intervention::Action::FractionTransfer(ft) => &ft.fraction_grad,
                            ir::intervention::Action::AbsoluteTransfer(_) => return Ok(None),
                            ir::intervention::Action::GroupedTransfer(gt) => match &gt.amount {
                                ir::intervention::GroupedAmount::Fraction { fraction_grad, .. } => {
                                    fraction_grad
                                }
                                ir::intervention::GroupedAmount::Count { .. } => return Ok(None),
                            },
                        };
                        crate::resolved_expr::resolve_grad_map(grad, &resolve_ctx)
                            .map(Some)
                            .map_err(|e| SimError::Validation(format!(
                                "intervention '{}' action amount gradient: {}", iv.name, e)))
                    }).collect::<Result<Vec<_>, _>>()
                })
                .collect::<Result<_, _>>()?;

        // Resolve the parametric `at [...]` time expressions of each
        // intervention or event with an `AtTimesExpr` schedule, refusing one
        // that references compartment state: `intervention_fire_times`
        // evaluates them against an all-zero state. `t` and `dt` are not
        // refused; that evaluation sets both to 0, and the expander does not
        // emit them in this position.
        let intervention_at_time_exprs: Vec<Option<Vec<ResolvedExpr>>> = model.interventions.iter()
            .enumerate()
            .map(|(idx, iv)| match iv.fire.schedule() {
                Some(ir::intervention::InterventionSchedule::AtTimesExpr(exprs)) => {
                    let resolved: Vec<ResolvedExpr> = exprs.iter()
                        .map(|e| resolve_expr(e, &resolve_ctx))
                        .collect::<Result<_, _>>()?;
                    for r in &resolved {
                        if crate::resolved_expr::references_state(r, &resolved_bindings) {
                            return Err(SimError::Validation(format!(
                                "intervention '{}': `at [...]` schedule \
                                 expression references compartment state \
                                 (Pop / PopSum), which is not supported. \
                                 Schedule times must be a function of \
                                 parameters and constants only.",
                                model.interventions[idx].name
                            )));
                        }
                    }
                    Ok(Some(resolved))
                }
                _ => Ok(None),
            })
            .collect::<Result<_, SimError>>()?;

        // Resolve derived compartment expressions once for output-row
        // evaluation (never added to `flat_vm`, so output-only derived
        // compartments carry zero hot-loop evaluation cost).
        let derived_compartments: Vec<ResolvedExpr> = model.derived_compartments.iter()
            .map(|dc| resolve_expr(&dc.expr, &resolve_ctx))
            .collect::<Result<_, _>>()?;

        // Build the flat-bytecode VM once from `rates` and the bindings. A
        // `PerEvalRef` compiles to `Op::PerEval`, which reads the staged
        // per-eval values.
        let flat_vm = crate::flat_eval::build(&rates, &resolved_bindings);

        // An initial condition may read another compartment's initial value,
        // so the entries are evaluated in dependency order against the
        // partially built state. Sorted once here (declaration order breaks
        // ties between independent entries) rather than per initial-state
        // call, because the bootstrap PF and IF2 build one initial state per
        // particle.
        // A cycle is rejected by `ir::validate` at load; a model built in
        // memory bypasses that, so refuse it here too rather than pick an
        // arbitrary order and report a number.
        let init_order = ir::init_order::topo(&model.initial_conditions, &model.bindings)
            .map_err(|cycle| {
                SimError::Validation(format!(
                    "initial conditions reference each other in a cycle: {}. An \
                     initial condition may read another compartment's initial \
                     value, but the references must form a chain, not a loop",
                    cycle
                        .iter()
                        .chain(cycle.first())
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(" -> ")
                ))
            })?;

        check_initial_state_names(&model, &resolve_ctx)?;
        check_lineage_weight_names(&model, &resolve_ctx)?;

        let has_init_law = model.initial_conditions.iter().any(|(_, s)| s.is_law());

        // Dependency order guarantees every entry an init entry reads is
        // classified before it.
        let mut drawn_by_name: HashMap<&str, bool> = HashMap::new();
        for &i in &init_order {
            let (name, spec) = model.initial_conditions.0.get_index(i)
                .expect("init_order indexes initial_conditions");
            let drawn = spec.is_law()
                || spec.exprs().into_iter().any(|e| {
                    ir::init_order::deps(e, &model.bindings)
                        .iter()
                        .any(|d| drawn_by_name.get(d.as_str()).copied().unwrap_or(false))
                });
            drawn_by_name.insert(name.as_str(), drawn);
        }
        let init_depends_on_law: Vec<bool> = int_local_to_global.iter()
            .map(|&g| {
                drawn_by_name.get(model.compartments[g].name.as_str()).copied().unwrap_or(false)
            })
            .collect();

        let resolved = ResolvedModel {
            rates,
            bindings: resolved_bindings,
            per_eval_bindings: resolved_per_eval_bindings,
            overdispersion,
            overdispersion_grad,
            rate_grads_indexed,
            rate_state_grads_indexed,
            ode_derivatives,
            intervention_exprs,
            intervention_amount_grads,
            intervention_at_time_exprs,
            derived_compartments,
            flat_vm,
        };

        let (fast_stoich, flat_stoich_entries) = build_fast_stoich(&transition_stoich);

        Ok(CompiledModel {
            model: Arc::new(model),
            eval: EvalSettings::default(),
            comp_index,
            param_index,
            binding_index,
            per_eval_index,
            const_values,
            time_func_index,
            table_index,
            int_comp_indices,
            real_comp_indices,
            int_local_to_global,
            real_local_to_global,
            global_to_int,
            global_to_real,
            default_params,
            unbound_params,
            transition_stoich,
            fast_stoich,
            flat_stoich_entries,
            transition_consumption,
            comp_to_consumers,
            ode_real_indices,
            table_values_cache,
            time_func_cache,
            source_groups,
            comp_to_transitions_cache: std::sync::OnceLock::new(),
            deme_map_cache: std::sync::OnceLock::new(),
            time_dep_transitions,
            balance,
            fire_times,
            init_order,
            has_init_law,
            init_depends_on_law,
            noise_processes: compiled_noise_processes,
            n_noise_drivers,
            has_joint_gamma,
            transition_noise_driver,
            has_unshared_overdispersion,
            has_deterministic_transitions,
            resolved,
        })
    }

    /// The model's complete parameter vector when every parameter is
    /// bound, or an error naming the unbound slots when the model was built
    /// with [`Self::with_unbound`].
    pub fn bound_params(&self) -> Result<&[f64], SimError> {
        let missing: Vec<&str> = self
            .model
            .parameters
            .iter()
            .zip(&self.unbound_params)
            .filter_map(|(p, &u)| u.then_some(p.name.as_str()))
            .collect();
        if !missing.is_empty() {
            return Err(SimError::Validation(format!(
                "model has unbound parameter(s): {}; pass a complete parameter vector instead",
                missing.join(", ")
            )));
        }
        Ok(&self.default_params)
    }

    /// The validity conditions that depend on parameter values, checked for one
    /// complete parameter vector (such as a Fourier forcing's positive period).
    pub fn check_params(&self, params: &[f64]) -> Result<(), SimError> {
        if params.len() != self.model.parameters.len() {
            return Err(SimError::Validation(format!(
                "parameter vector length {} does not match model parameter count {}",
                params.len(),
                self.model.parameters.len()
            )));
        }
        for (p, &v) in self.model.parameters.iter().zip(params) {
            if !v.is_finite() {
                return Err(SimError::Validation(format!(
                    "parameter '{}' has non-finite value {}",
                    p.name, v
                )));
            }
        }
        for tf in &self.model.time_functions {
            if let ir::time_func::TimeFuncKind::Fourier(f) = &tf.kind {
                let period = eval_table_expr(&f.period, &self.param_index, &self.const_values, params)
                    .map_err(|e| e.at_default_params(&tf.name, "fourier period", &f.period, &self.param_index, params))?;
                check_fourier_period(period)?;
            }
        }
        Ok(())
    }

    /// Initial per-transition fractional carry buffer for `chain_binomial::step_one`
    /// and PGAS density/gradient evaluation. Empty when the model has no
    /// `@ deterministic(...)` transitions.
    pub fn initial_determ_carry(&self) -> Vec<f64> {
        if self.has_deterministic_transitions {
            vec![crate::chain_binomial::DETERM_CARRY_INIT; self.model.transitions.len()]
        } else {
            Vec::new()
        }
    }

    /// Evaluate all declared derived compartments at one recorded output point
    /// without rounding or clamping. Returns an empty `Vec` when the model
    /// declares no derived compartments.
    pub fn eval_derived_row(
        &self,
        int_s: &crate::state::IntState,
        real_s: &crate::state::RealState,
        int_float_override: Option<&[f64]>,
        params: &[f64],
        t: f64,
        dt: f64,
    ) -> Vec<f64> {
        if self.resolved.derived_compartments.is_empty() {
            return Vec::new();
        }
        let ctx = crate::propensity::EvalCtx {
            model: self,
            int_s,
            real_s,
            params,
            t,
            dt,
            projected: None,
            aux: None,
            int_float_override,
            per_eval: None,
        obs_flows: None, in_observation: false };
        self.resolved
            .derived_compartments
            .iter()
            .map(|expr| crate::resolved_expr::eval_resolved(expr, &ctx))
            .collect()
    }

    /// Build sampled negativity / non-finite diagnostics across all recorded
    /// output rows of `traj` (assumes `traj.derived_values` is already filled).
    pub fn build_derived_diagnostics(
        &self,
        traj: &crate::state::Trajectory,
    ) -> Vec<crate::state::DerivedCompartmentDiagnostic> {
        let n_dc = self.model.derived_compartments.len();
        if n_dc == 0 || traj.derived_values.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (dc_idx, dc) in self.model.derived_compartments.iter().enumerate() {
            let mut first: Option<(f64, f64)> = None;
            let mut min_finite: Option<f64> = None;
            let mut negative_count = 0usize;
            let mut nonfinite_count = 0usize;
            for (snap, row) in traj.snapshots.iter().zip(&traj.derived_values) {
                let v = row[dc_idx];
                if !v.is_finite() {
                    nonfinite_count += 1;
                    first.get_or_insert((snap.t, v));
                } else if v < 0.0 {
                    negative_count += 1;
                    first.get_or_insert((snap.t, v));
                    min_finite = Some(match min_finite {
                        Some(m) => m.min(v),
                        None => v,
                    });
                }
            }
            if let Some((first_time, first_value)) = first {
                out.push(crate::state::DerivedCompartmentDiagnostic {
                    name: dc.name.clone(),
                    first_time,
                    first_value,
                    min_finite_value: min_finite,
                    negative_count,
                    nonfinite_count,
                });
            }
        }
        out
    }

    /// Populate `traj.derived_values` and `traj.derived_diagnostics` across
    /// every recorded snapshot in `traj` (for discrete-state backends whose
    /// `Snapshot` already carries exact state). No-op when the model declares
    /// no derived compartments.
    pub fn populate_derived_for_trajectory(
        &self,
        traj: &mut crate::state::Trajectory,
        params: &[f64],
        dt: f64,
    ) {
        if self.resolved.derived_compartments.is_empty() {
            return;
        }
        traj.derived_values = traj
            .snapshots
            .iter()
            .map(|snap| self.eval_derived_row(&snap.int_state, &snap.real_state, None, params, snap.t, dt))
            .collect();
        traj.derived_diagnostics = self.build_derived_diagnostics(traj);
    }

    /// Names of all declared `JointGamma` correlated noise processes in this model.
    pub fn joint_gamma_names(&self) -> Vec<&str> {
        self.noise_processes
            .iter()
            .filter_map(|np| match np {
                CompiledNoiseProcess::JointGamma(jg) => Some(jg.name.as_str()),
                CompiledNoiseProcess::IndependentGamma { .. } => None,
            })
            .collect()
    }

    /// This model, evaluated under `eval` ([`EvalSettings`]).
    pub fn with_eval_settings(mut self, eval: EvalSettings) -> Self {
        self.eval = eval;
        self
    }

    /// Hold the data-table forcing `name` at its value at the argument `from`
    /// for every later argument ([`HeldAfter`]), and return that value. The
    /// forcing is unchanged at and before `from`, bit for bit, because it is
    /// still evaluated there as it is defined.
    ///
    /// Only a table read linearly or as a step (`interpolated` with `method =
    /// linear` or `constant`) can be held. A cubic spline is refused: its
    /// value before `from` depends on its knots after `from`, so no hold
    /// leaves the forcing before `from` as it is while removing what comes
    /// after. Every other kind is refused: it has no table.
    pub fn hold_forcing_after(&mut self, name: &str, from: f64) -> Result<f64, SimError> {
        let idx = *self.time_func_index.get(name)
            .ok_or_else(|| SimError::UnknownTimeFunction(name.to_string()))?;
        let tf = &mut self.time_func_cache[idx];
        let value = match &tf.kind {
            CompiledTimeFuncKind::Interpolated { times, values } =>
                crate::propensity::interpolated_value(times, values, from),
            CompiledTimeFuncKind::Constant { times, values } =>
                crate::propensity::constant_value(times, values, from),
            CompiledTimeFuncKind::CubicSpline(_) => return Err(SimError::Validation(format!(
                "forcing '{name}' is a cubic spline through its table, whose value at every time \
                 depends on every knot, so it cannot be held after t = {from} without changing it \
                 before"))),
            _ => return Err(SimError::Validation(format!(
                "forcing '{name}' is not read from a data table, so there is no table to hold"))),
        };
        tf.held = Some(HeldAfter { from, value });
        Ok(value)
    }

    /// Features this model requires from a backend.
    pub fn required_capabilities(&self) -> crate::Capabilities {
        let mut caps = crate::Capabilities::empty();
        if !self.model.noise_processes.is_empty()
            || self.model.transitions.iter().any(|t| matches!(
                t.draw_method,
                ir::transition::DrawMethod::Overdispersed { .. }
                    | ir::transition::DrawMethod::SharedOverdispersed { .. }
            ))
        {
            caps |= crate::Capabilities::OVERDISPERSION;
        }
        if !self.real_comp_indices.is_empty() {
            caps |= crate::Capabilities::REAL_COMPARTMENTS;
        }
        if self.balance.is_some() {
            // Only chain-binomial applies `balance {}`; declaring the
            // requirement makes the other backends fail dispatch instead of
            // running without it.
            caps |= crate::Capabilities::BALANCE;
        }
        // A rate (or its gradient, evaluated in PGAS) that references the
        // runtime substep `dt` (`Expr::Dt`) is meaningful only on a backend
        // that has a substep length. Gillespie fixes it at the nominal
        // `simulation.dt` (or `1.0`), so it would produce a different
        // trajectory without an error. If any rate or gradient contains
        // `Expr::Dt`, directly or through a binding, the model requires
        // RUNTIME_DT and Gillespie fails dispatch.
        let binding_bodies: HashMap<&str, &Expr> = self.model.bindings.iter()
            .map(|b| (b.name.as_str(), &b.expr)).collect();
        let mut dt_memo: HashMap<String, bool> = HashMap::new();
        let mut uses_dt = false;
        'dt_scan: for t in &self.model.transitions {
            if expr_contains_dt_memo(&t.rate, &binding_bodies, &mut dt_memo) {
                uses_dt = true;
                break;
            }
            for de in t.rate_grad.values() {
                if let ir::deriv::DerivEntry::Grad(e) = de {
                    if expr_contains_dt_memo(e, &binding_bodies, &mut dt_memo) {
                        uses_dt = true;
                        break 'dt_scan;
                    }
                }
            }
        }
        if uses_dt {
            caps |= crate::Capabilities::RUNTIME_DT;
        }
        // A rate that reads `t` or a forcing (`time_dep_transitions`) or a real
        // compartment changes between transition events.
        let real: std::collections::HashSet<&str> = self.real_comp_indices.iter()
            .map(|&g| self.model.compartments[g].name.as_str()).collect();
        let mut real_memo: HashMap<String, bool> = HashMap::new();
        let reads_real = !real.is_empty()
            && self.model.transitions.iter().any(|t| {
                expr_reads_real_compartment_memo(&t.rate, &real, &binding_bodies, &mut real_memo)
            });
        if !self.time_dep_transitions.is_empty() || reads_real {
            caps |= crate::Capabilities::TIME_VARYING_RATES;
        }
        // Only forward chain-binomial simulation runs a reactive fire source;
        // the other backends and the inference paths do not grant the
        // capability, so dispatch refuses the model there instead of running
        // it without the policy.
        if self.model.interventions.iter().any(|iv| iv.fire.is_reactive()) {
            caps |= crate::Capabilities::REACTIVE_INTERVENTIONS;
        }
        caps
    }

    /// The initial state with every `init {}` entry at its **mean** — the
    /// deterministic answer to "where does this model start?".
    ///
    /// One of four functions that answer the initial-state questions:
    /// [`Self::initial_state_mean`], [`Self::initial_state_draw`],
    /// [`Self::initial_state_logpdf`] and [`Self::initial_state_logpdf_grad`].
    /// An initial-state law is a sampler, a density and a gradient at once.
    /// Each of the other three matches every law exhaustively, so a law added
    /// to one and forgotten in another fails to compile instead of appearing
    /// as a silently zero coordinate in the NUTS gradient.
    ///
    /// This is the start of a discrete backend whose `init {}` declares no
    /// law: [`Self::initial_state_draw`] returns it unchanged in that case.
    /// The ODE backend does not call it — it starts from the un-rounded
    /// [`Self::initial_state_continuous`].
    ///
    /// A drawn entry (`I ~ poisson(rate = I0)`) contributes its law's **mean**
    /// here — `rate` for Poisson, `n·p` for Binomial, `mean` for NegBinomial
    /// and Normal ([`InitSpec::mean_expr`]), the same expression the
    /// `∂init/∂θ` forward-sensitivity seed differentiates.
    ///
    /// Entries are evaluated in dependency order ([`Self::init_order`]) against
    /// the state built so far, so `init { I = I0   S = N0 - I }` reads the `I`
    /// this call just seeded. Evaluated against an all-zero state instead,
    /// `S = N0 - I` would evaluate to `N0`.
    ///
    /// An integer compartment's value is rounded as it is placed, and a later
    /// entry reading it therefore reads the rounded count, the state a
    /// discrete backend starts from.
    pub fn initial_state_mean(
        &self,
        params: &[f64],
    ) -> Result<(IntState, RealState), SimError> {
        use crate::propensity::{eval_expr, EvalCtx};

        let n_int = self.int_local_to_global.len();
        let n_real = self.real_local_to_global.len();
        // The state under construction: read by any entry that names a
        // compartment, and returned at the end.
        let mut int_s = IntState::new(n_int);
        let mut real_s = RealState::new(n_real);

        for &i in &self.init_order {
            let (name, spec) = self.model.initial_conditions.0.get_index(i)
                .expect("init_order indexes initial_conditions");
            let expr = &spec.mean_expr();
            let global = self.comp_index.get(name.as_str())
                .copied()
                .ok_or_else(|| SimError::UnknownCompartment(name.clone()))?;
            // t is the run's start, `simulate { from }` (language spec §15.1:
            // `init {}` is evaluated at `t_start`), so an entry reading `t` or
            // a forcing sees its value at the first instant of the run. Every
            // initial-state evaluation in this impl uses the same `t`.
            // dt is 0.0: initial conditions are evaluated once, before any
            // step, so there is no integrator step for them to read.
            let v = {
                let ctx = EvalCtx { model: self, int_s: &int_s, real_s: &real_s, params, t: self.model.simulation.t_start, dt: 0.0, projected: None, aux: None, int_float_override: None, per_eval: None, obs_flows: None, in_observation: false };
                eval_expr(expr, &ctx)?
            };
            if let Some(local) = self.global_to_int[global] {
                int_s.counts[local] = v.round() as i64;
            } else if let Some(local) = self.global_to_real[global] {
                real_s.values[local] = v;
            }
        }

        Ok((int_s, real_s))
    }

    /// One **draw** of the initial state, `x₀ ~ p(· | θ)`.
    ///
    /// The sampler among the initial-state functions (see
    /// [`Self::initial_state_mean`] for the other three). Every stochastic
    /// forward path draws its initial state here: the chain-binomial and
    /// Gillespie forward runs, the bootstrap particle filter, IF2's
    /// per-particle initialisation and PGAS's reference-trajectory walk, so
    /// every law is drawn the same way on all of them.
    ///
    /// Entries are evaluated in dependency order against the state built so
    /// far, exactly as in [`Self::initial_state_mean`], so a deterministic
    /// entry reads the value a law just drew: `I ~ poisson(rate = I0)` followed
    /// by `S = N0 - I` keeps `S + I == N0` on every draw, without a
    /// `balance {}` block.
    ///
    /// **Consumes nothing from `rng` for a model whose `init {}` is entirely
    /// deterministic**, so such a run's later draws are the same as if its
    /// initial state had come from [`Self::initial_state_mean`]. A model that
    /// declares a law consumes one draw per law entry, in dependency order.
    pub fn initial_state_draw(
        &self,
        params: &[f64],
        rng: &mut crate::rng::StatefulRng,
    ) -> Result<(IntState, RealState), SimError> {
        use ir::model::{InitCountLaw, InitRealLaw, InitSpec};
        use crate::propensity::{eval_expr, EvalCtx};

        // A block with no law has nothing to draw, so it takes the same path
        // as the mean and consumes no RNG.
        if !self.has_init_law {
            return self.initial_state_mean(params);
        }

        let n_int = self.int_local_to_global.len();
        let n_real = self.real_local_to_global.len();
        let mut int_s = IntState::new(n_int);
        let mut real_s = RealState::new(n_real);

        for &i in &self.init_order {
            let (name, spec) = self.model.initial_conditions.0.get_index(i)
                .expect("init_order indexes initial_conditions");
            let global = self.comp_index.get(name.as_str())
                .copied()
                .ok_or_else(|| SimError::UnknownCompartment(name.clone()))?;
            // Every argument is evaluated against the state built so far —
            // the same partial state a deterministic RHS sees.
            let arg = |e: &ir::expr::Expr| -> Result<f64, SimError> {
                let ctx = EvalCtx { model: self, int_s: &int_s, real_s: &real_s, params, t: self.model.simulation.t_start, dt: 0.0, projected: None, aux: None, int_float_override: None, per_eval: None, obs_flows: None, in_observation: false };
                eval_expr(e, &ctx)
            };
            let v: f64 = match spec {
                InitSpec::Deterministic(e) => arg(e)?,
                InitSpec::Count(InitCountLaw::Poisson(l)) => {
                    rng.poisson(arg(&l.rate.expr)?) as f64
                }
                InitSpec::Count(InitCountLaw::Binomial(l)) => {
                    let n = arg(&l.n)?;
                    let p = arg(&l.p.expr)?;
                    rng.binomial(n.round().max(0.0) as u64, p) as f64
                }
                // NB2 with mean `mu` and dispersion `k`: `Var = mu + mu²/k`,
                // generated the way it is everywhere else in this codebase
                // (`StatefulRng::neg_binomial_dispersion`): a unit-mean
                // `Gamma(k, 1/k)` multiplier mixed into a Poisson.
                InitSpec::Count(InitCountLaw::NegBinomial(l)) => {
                    rng.neg_binomial_dispersion(
                        arg(&l.mean.expr)?, arg(&l.dispersion.expr)?) as f64
                }
                InitSpec::Real(InitRealLaw::Normal(l)) => {
                    let mean = arg(&l.mean.expr)?;
                    let sd = arg(&l.sd.expr)?;
                    mean + sd.max(0.0) * rng.normal()
                }
            };
            if let Some(local) = self.global_to_int[global] {
                int_s.counts[local] = v.round() as i64;
            } else if let Some(local) = self.global_to_real[global] {
                real_s.values[local] = v;
            }
        }

        // A count that depends on a law and came out negative is a modelling
        // error (`InitialStateDrawn`). Refused here, before any rate reads it,
        // so it cannot surface first as a θ-dependent rate error that the
        // inference layer would treat as a rejected θ. Dropping only the
        // particles whose draw went negative would condition the initial state
        // on being non-negative, a different distribution from the one the
        // model declares. The balance target is exempt, as in the per-step
        // scan. A θ-only negative is not refused here: it is the same in every
        // particle and rejects θ downstream.
        let bal_idx = self.balance.as_ref().map(|b| b.local_int_idx);
        if let Some((local, &value)) = int_s.counts.iter().enumerate().find(|&(i, &c)| {
            c < 0 && Some(i) != bal_idx && self.init_depends_on_law[i]
        }) {
            return Err(SimError::NegativeCount {
                compartment: self.int_compartment_name(local),
                attempted_value: value,
                t: self.model.simulation.t_start,
                cause: crate::error::NegativeCountCause::InitialStateDrawn,
            });
        }

        Ok((int_s, real_s))
    }

    /// `log p(x₀ | θ)`, the initial-state term of the complete-data
    /// likelihood: the density among the initial-state functions (see
    /// [`Self::initial_state_mean`]).
    ///
    /// `x0_int` / `x0_real` are the integer and real halves of the state
    /// [`Self::initial_state_draw`] produces, taken as slices so a caller
    /// holding `IntState.counts` (or PGAS's `PGASTrajectory::initial_counts`,
    /// a bare `Vec<i64>`) passes them without allocating.
    ///
    /// **Only drawn entries contribute.** A deterministic `init {}` entry is a
    /// function of `θ` and of the entries before it, not a random variable, so
    /// it adds no `θ`-dependent term: a model whose `init {}` declares no law
    /// returns `0.0`.
    ///
    /// Each law's arguments are evaluated against `x0` itself, not against a
    /// rebuilt state. Dependency order guarantees a law's arguments name only
    /// entries seeded *before* it, so reading them from the finished `x0` and
    /// reading them from the partial prefix give the same numbers — and reading
    /// the finished state is what makes this a pure function of `(x0, θ)`,
    /// which is what the PGAS `θ | X` update needs.
    ///
    /// Fallible because evaluating a law's arguments goes through
    /// `eval_expr`, whose error surface (a table lookup
    /// off its domain, a division by zero, a non-finite parameter) is real and
    /// θ-dependent. Swallowing it into a `0.0` would silently drop the
    /// initial-state term from the target for exactly the θ where it is
    /// pathological; the caller already classifies `SimError` for every other
    /// density it evaluates.
    pub fn initial_state_logpdf(
        &self,
        x0_int: &[i64],
        x0_real: &[f64],
        params: &[f64],
    ) -> Result<f64, SimError> {
        use ir::model::{InitCountLaw, InitRealLaw, InitSpec};
        use crate::inference::obs_loglik::{binom_logpmf, negbin_logpmf, normal_logpdf,
                                           poisson_logpmf};

        if !self.has_init_law {
            return Ok(0.0);
        }
        let (int_s, real_s) = self.state_view(x0_int, x0_real);
        let mut ll = 0.0;
        for (name, spec) in &self.model.initial_conditions {
            let Some(x) = self.init_law_value(name, &int_s, &real_s, spec)? else { continue };
            let arg = |e: &ir::expr::Expr| -> Result<f64, SimError> {
                let ctx = crate::propensity::EvalCtx { model: self, int_s: &int_s, real_s: &real_s, params, t: self.model.simulation.t_start, dt: 0.0, projected: None, aux: None, int_float_override: None, per_eval: None, obs_flows: None, in_observation: false };
                crate::propensity::eval_expr(e, &ctx)
            };
            ll += match spec {
                InitSpec::Deterministic(_) => 0.0,
                InitSpec::Count(InitCountLaw::Poisson(l)) => {
                    poisson_logpmf(x, arg(&l.rate.expr)?)
                }
                InitSpec::Count(InitCountLaw::Binomial(l)) => {
                    let n = arg(&l.n)?.round().max(0.0) as u64;
                    let k = x.round().max(0.0) as u64;
                    binom_logpmf(k, n, arg(&l.p.expr)?)
                }
                InitSpec::Count(InitCountLaw::NegBinomial(l)) => {
                    negbin_logpmf(x, arg(&l.mean.expr)?, arg(&l.dispersion.expr)?)
                }
                InitSpec::Real(InitRealLaw::Normal(l)) => {
                    normal_logpdf(x, arg(&l.mean.expr)?, arg(&l.sd.expr)?)
                }
            };
        }
        Ok(ll)
    }

    /// Borrow `(x0_int, x0_real)` as the state pair `eval_expr` reads.
    fn state_view(&self, x0_int: &[i64], x0_real: &[f64]) -> (IntState, RealState) {
        (IntState::from_vec(x0_int.to_vec()), RealState::from_vec(x0_real.to_vec()))
    }

    /// The realized value of a drawn entry, read out of the given state;
    /// `None` for a deterministic entry (nothing to score or differentiate).
    fn init_law_value(
        &self,
        name: &str,
        int_s: &IntState,
        real_s: &RealState,
        spec: &ir::model::InitSpec,
    ) -> Result<Option<f64>, SimError> {
        if !spec.is_law() {
            return Ok(None);
        }
        let global = self.comp_index.get(name)
            .copied()
            .ok_or_else(|| SimError::UnknownCompartment(name.to_string()))?;
        Ok(if let Some(local) = self.global_to_int[global] {
            Some(int_s.counts[local] as f64)
        } else {
            self.global_to_real[global].map(|local| real_s.values[local])
        })
    }

    /// `∂/∂θ log p(x₀ | θ)`, the gradient among the initial-state functions
    /// (see [`Self::initial_state_mean`]).
    ///
    /// Indexed by **model** parameter index, so the returned vector has
    /// `params.len()` entries. A caller working in an estimated-parameter
    /// basis maps it through its own `estimated_to_model`; keeping the full
    /// basis here means the function takes no estimated-set argument.
    ///
    /// **All zeros for a model whose `init {}` declares no law**, and zero
    /// there because there is no law, not because the gradient was left out:
    /// [`Self::initial_state_logpdf`] is `0.0` for the same models, so the
    /// density and its gradient agree.
    ///
    /// For a law entry the chain rule is `Σ_arg ∂logpdf/∂arg · ∂arg/∂θ`, where
    /// `∂arg/∂θ` is the compiler-emitted [`Diffable::grad`] (OCaml
    /// `Autodiff.differentiate_initial_conditions`) evaluated at `x0`, and
    /// `∂logpdf/∂arg` is the same analytic helper the observation scorer uses.
    /// `x0` is held fixed, which makes this the derivative of
    /// [`Self::initial_state_logpdf`] and finite-difference-checkable against
    /// it. Binomial's `n` is θ-independent (`#[differentiate(skip)]`) and
    /// contributes no term.
    ///
    /// [`Diffable::grad`]: ir::deriv::Diffable::grad
    pub fn initial_state_logpdf_grad(
        &self,
        x0_int: &[i64],
        x0_real: &[f64],
        params: &[f64],
    ) -> Result<Vec<f64>, SimError> {
        use ir::model::{InitCountLaw, InitRealLaw, InitSpec};
        use crate::inference::obs_loglik::{negbin_logpmf_grad, normal_logpdf_grad,
                                           poisson_logpmf_grad};

        let mut grad = vec![0.0; params.len()];
        if !self.has_init_law {
            return Ok(grad);
        }
        let (int_s, real_s) = self.state_view(x0_int, x0_real);
        for (name, spec) in &self.model.initial_conditions {
            let Some(x) = self.init_law_value(name, &int_s, &real_s, spec)? else { continue };
            let ctx = crate::propensity::EvalCtx { model: self, int_s: &int_s, real_s: &real_s, params, t: self.model.simulation.t_start, dt: 0.0, projected: None, aux: None, int_float_override: None, per_eval: None, obs_flows: None, in_observation: false };
            let arg = |e: &ir::expr::Expr| crate::propensity::eval_expr(e, &ctx);
            // `∂arg/∂θ_j` for every model parameter, from the emitted map.
            let chain = |d: &ir::deriv::Diffable, dlogp_darg: f64,
                             grad: &mut Vec<f64>| -> Result<(), SimError> {
                if dlogp_darg == 0.0 || !dlogp_darg.is_finite() {
                    return Ok(());
                }
                for (pname, entry) in &d.grad {
                    // Every key is a declared parameter: `check_initial_state_names`
                    // refused any other at build. Skipping one would drop a
                    // gradient component silently.
                    let j = self.param_index.get(pname.as_str()).copied().expect(
                        "initial-state gradient key validated by CompiledModel::new (gh#938)",
                    );
                    match entry {
                        ir::deriv::DerivEntry::Grad(e) => {
                            grad[j] += dlogp_darg * crate::propensity::eval_expr(e, &ctx)?;
                        }
                        // Unreachable on a gated path: the fit-time gradient
                        // preflight refuses an estimated parameter whose
                        // ∂arg/∂θ the compiler could not emit, exactly as it
                        // does for an observation argument.
                        ir::deriv::DerivEntry::Unsupported { code, .. } => {
                            debug_assert!(false,
                                "ungated Unsupported initial-state gradient ({code:?}) reached \
                                 eval — the fit-time preflight invariant was violated");
                        }
                    }
                }
                Ok(())
            };
            match spec {
                InitSpec::Deterministic(_) => {}
                InitSpec::Count(InitCountLaw::Poisson(l)) => {
                    let rate = arg(&l.rate.expr)?;
                    chain(&l.rate, poisson_logpmf_grad(x, rate), &mut grad)?;
                }
                InitSpec::Count(InitCountLaw::Binomial(l)) => {
                    let n = arg(&l.n)?.round().max(0.0);
                    let p = arg(&l.p.expr)?;
                    // d/dp log Binom(k; n, p) = k/p - (n-k)/(1-p). Zero outside
                    // the open unit interval, matching the value function's
                    // -inf floor (the gradient of a constant floor is zero).
                    let dp = if p > 0.0 && p < 1.0 && x <= n {
                        x / p - (n - x) / (1.0 - p)
                    } else {
                        0.0
                    };
                    chain(&l.p, dp, &mut grad)?;
                }
                InitSpec::Count(InitCountLaw::NegBinomial(l)) => {
                    let mu = arg(&l.mean.expr)?;
                    let k = arg(&l.dispersion.expr)?;
                    let (d_mu, d_k) = negbin_logpmf_grad(x, mu, k);
                    chain(&l.mean, d_mu, &mut grad)?;
                    chain(&l.dispersion, d_k, &mut grad)?;
                }
                InitSpec::Real(InitRealLaw::Normal(l)) => {
                    let mu = arg(&l.mean.expr)?;
                    let sd = arg(&l.sd.expr)?;
                    let (d_mu, d_sd) = normal_logpdf_grad(x, mu, sd);
                    chain(&l.mean, d_mu, &mut grad)?;
                    chain(&l.sd, d_sd, &mut grad)?;
                }
            }
        }
        Ok(grad)
    }

    /// Continuous initial compartment values for the ODE backend — the value
    /// path (`ode::run_ode`) and the forward-sensitivity path
    /// (`ode::integrate_obs_sensitivity`): the un-rounded initial
    /// state, returned as `(int_as_f64, real)`.
    ///
    /// [`Self::initial_state_mean`] rounds integer compartments to `i64`,
    /// correct for the discrete backends. The deterministic ODE must instead
    /// start from the *continuous* initial value: rounding an initial condition
    /// to an integer makes the likelihood piecewise-constant in the IC
    /// parameter, which contradicts the `∂init/∂θ` seed (`ic_grad`) — a finite
    /// difference of the rounded value is ~0 or a boundary spike, never the
    /// analytic seed. For a block of integer-valued entries this returns
    /// exactly `initial_state_mean`'s values; the two differ only where an
    /// entry evaluates to a non-integer.
    ///
    /// This is the un-rounded counterpart of `initial_state_mean`, not a fifth
    /// initial-state question: there is no continuous "draw", because the ODE
    /// path is deterministic.
    ///
    /// The dependency order is the same as `initial_state_mean`'s, but a
    /// compartment reference reads the unrounded value built here, via
    /// `int_float_override`, so this path is continuous end to end and matches
    /// the `ic_grad` seed, which differentiates each entry with the referenced
    /// entries' expressions substituted in.
    pub fn initial_state_continuous(
        &self,
        params: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>), SimError> {
        use crate::propensity::{eval_expr, EvalCtx};

        let n_int = self.int_local_to_global.len();
        let n_real = self.real_local_to_global.len();
        let mut int_values = vec![0.0f64; n_int];
        let mut real_s = RealState::new(n_real);
        // `Pop` on an integer compartment reads `int_float_override` when set,
        // so the partially built continuous values are what a later entry sees.
        // `int_s` is then never consulted, but the context still requires one.
        let unused_int = IntState::new(n_int);

        for &i in &self.init_order {
            let (name, spec) = self.model.initial_conditions.0.get_index(i)
                .expect("init_order indexes initial_conditions");
            let expr = &spec.mean_expr();
            let v = {
                let ctx = EvalCtx { model: self, int_s: &unused_int, real_s: &real_s, params, t: self.model.simulation.t_start, dt: 0.0, projected: None, aux: None, int_float_override: Some(&int_values), per_eval: None, obs_flows: None, in_observation: false };
                eval_expr(expr, &ctx)?
            };
            let global = self.comp_index.get(name.as_str())
                .copied()
                .ok_or_else(|| SimError::UnknownCompartment(name.clone()))?;
            if let Some(local) = self.global_to_int[global] {
                int_values[local] = v;
            } else if let Some(local) = self.global_to_real[global] {
                real_s.values[local] = v;
            }
        }
        Ok((int_values, real_s.values))
    }

    /// The forward-sensitivity seed `S(t_start) = ∂(initial state)/∂θ`
    /// (`ic_grad`), laid out as the `n_int × d` row-major block the ODE
    /// gradient path expects (`state_sens_0`), where
    /// `d = estimated_to_model.len()` and the column order matches
    /// `estimated_to_model`.
    ///
    /// Reads the compiler-emitted [`ir::Model::ic_grad`] (`compartment → param →
    /// ∂init/∂param`). Zero everywhere when `ic_grad` is empty (every initial
    /// condition is constant, or the build emitted no gradients). An entry
    /// contributes `seed[comp_local·d + pos] = ∂(initial comp)/∂param` for each
    /// estimated `param`; a **fixed** parameter in an initial-condition
    /// expression contributes no column (it has no sensitivity to seed). The
    /// compartment key is checked against the integer-compartment index: a
    /// real compartment (whose forward sensitivity is not implemented) or an
    /// unknown name is an error, not a silently dropped seed.
    pub fn ic_grad_seed(
        &self,
        params: &[f64],
        estimated_to_model: &[usize],
    ) -> Result<Vec<f64>, SimError> {
        use crate::propensity::{eval_expr, EvalCtx};
        use ir::deriv::DerivEntry;

        let d = estimated_to_model.len();
        let n_int = self.int_local_to_global.len();
        let mut seed = vec![0.0f64; n_int * d];
        if self.model.ic_grad.is_empty() {
            return Ok(seed); // Constant initial conditions or no emission: ∂init/∂θ ≡ 0.
        }

        // Estimated-parameter name → seed column (position in `estimated_to_model`).
        let est_pos: std::collections::HashMap<&str, usize> = estimated_to_model
            .iter()
            .enumerate()
            .map(|(pos, &midx)| (self.model.parameters[midx].name.as_str(), pos))
            .collect();

        let zero_int = IntState::new(n_int);
        let zero_real = RealState::new(self.real_local_to_global.len());
        let ctx = EvalCtx { model: self, int_s: &zero_int, real_s: &zero_real, params, t: self.model.simulation.t_start, dt: 0.0, projected: None, aux: None, int_float_override: None, per_eval: None, obs_flows: None, in_observation: false };

        for (comp_name, param_map) in &self.model.ic_grad {
            let global = self.comp_index.get(comp_name.as_str())
                .copied()
                .ok_or_else(|| SimError::UnknownCompartment(comp_name.clone()))?;
            let comp_local = self.global_to_int[global].ok_or_else(|| {
                SimError::Validation(format!(
                    "ODE gradient (nl-lbfgs): parameterized initial condition on real \
                     compartment `{comp_name}` — real-compartment forward sensitivity is \
                     not yet supported (gh#275 §1c). Use `nl-sbplx` on `ode`, which needs no gradient."
                ))
            })?;
            for (param_name, entry) in param_map {
                // A fixed parameter in an IC expression has no seed column.
                let Some(&pos) = est_pos.get(param_name.as_str()) else { continue };
                let v = match entry {
                    DerivEntry::Grad(expr) => eval_expr(expr, &ctx)?,
                    DerivEntry::Unsupported { code, .. } => {
                        return Err(SimError::Validation(format!(
                            "ODE gradient (nl-lbfgs): ∂(initial {comp_name})/∂{param_name} is \
                             not differentiable — it {}. Use `nl-sbplx` on `ode`, which needs no gradient.",
                            code.reason_message()
                        )));
                    }
                };
                seed[comp_local * d + pos] = v;
            }
        }
        Ok(seed)
    }
}

#[cfg(test)]
mod tests {
    use super::expr_is_time_dependent;
    use super::CompiledModel;
    use ir::expr::{BinOp, Expr, UnOp, UncheckedDimExpr, UncheckedDimWrap};
    use std::collections::HashMap;
    use std::path::PathBuf;

    /// The rendering parses back to the tree it came from: a child of lower
    /// precedence, and a right operand of `-` or `/` at equal precedence, is
    /// parenthesised; nothing else is.
    #[test]
    fn render_expr_parenthesises_by_precedence() {
        use super::render_expr;
        let p = Expr::param;
        let b = Expr::bin_op;
        assert_eq!(render_expr(&b(BinOp::Mul, b(BinOp::Add, p("a"), p("b")), p("c"))), "(a + b) * c");
        assert_eq!(render_expr(&b(BinOp::Sub, p("a"), b(BinOp::Sub, p("b"), p("c")))), "a - (b - c)");
        assert_eq!(render_expr(&b(BinOp::Div, p("a"), b(BinOp::Mul, p("b"), p("c")))), "a / (b * c)");
        assert_eq!(render_expr(&b(BinOp::Sub, b(BinOp::Sub, p("a"), p("b")), p("c"))), "a - b - c");
        assert_eq!(render_expr(&b(BinOp::Sub, p("a"), b(BinOp::Mul, p("b"), p("c")))), "a - b * c");
        assert_eq!(render_expr(&Expr::un_op(UnOp::Neg, b(BinOp::Add, p("a"), p("b")))), "-(a + b)");
    }

    /// Wrap `inner` in the dimensional-escape node (`unchecked_dim`). The node is
    /// a transparent identity at runtime; every AST analysis must see through it.
    fn escape(inner: Expr) -> Expr {
        Expr::UncheckedDim(UncheckedDimWrap {
            unchecked_dim: UncheckedDimExpr {
                inner: Box::new(inner),
                dim: (0, 0),
                reason: "test".into(),
            },
        })
    }

    /// Load a golden IR fixture and resolve every parameter to a concrete value
    /// (preset first, then a `1.0` placeholder) so `CompiledModel::new` reaches
    /// the rate_grad resolution under test rather than bailing on a missing
    /// parameter value. Mirrors the loader in
    /// `tests/binding_param_free_guard.rs`.
    fn load_with_params(name: &str) -> ir::Model {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let path = PathBuf::from(&manifest)
            .join("../../../ocaml/golden")
            .join(format!("{name}.ir.json"));
        let contents = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {name}: {e}"));
        let mut model: ir::Model =
            ir::from_str(&contents).unwrap_or_else(|e| panic!("parse {name}: {e}"));
        let preset = model.presets.first().cloned();
        for p in &mut model.parameters {
            if p.value.resolved_value().is_none() {
                let v = preset
                    .as_ref()
                    .and_then(|pr| pr.params.get(&p.name).copied())
                    .unwrap_or(1.0);
                p.value = p.value.with_value(v);
            }
        }
        model
    }

    // ── gh#616: unresolved observation anchors are refused at construction ────

    /// The four forms, each refused by `CompiledModel::new`, each naming the
    /// construct and the flag that supplies the data. Without this guard an
    /// anchored horizon runs with `t_end = NaN` (an empty grid at exit 0) and an
    /// anchored forcing knot runs with whatever the structural evaluator makes
    /// of the node — both plausible-looking wrong answers.
    #[test]
    fn an_unresolved_anchor_is_refused_at_construction() {
        use ir::anchor::{AnchoredTime, ObsAnchor};
        let anchored = AnchoredTime { anchor: ObsAnchor::Last, offset: 28.0 };

        // 1. The model's own horizon.
        let mut m = load_with_params("sir_basic");
        m.simulation.t_end = f64::NAN;
        m.simulation.t_end_anchor = Some(anchored);
        let err = match CompiledModel::new(m) { Err(e) => e, Ok(_) => panic!("an anchored horizon must be refused") };
        let msg = err.to_string();
        assert!(msg.contains("last_obs + 28") && msg.contains("--fit"),
            "the refusal must name the anchor and where data comes from: {msg}");

        // 1b. The model's own start (`simulate { from = first_obs - 7 }`).
        let mut m = load_with_params("sir_basic");
        m.simulation.t_start = f64::NAN;
        m.simulation.t_start_anchor = Some(AnchoredTime { anchor: ObsAnchor::First, offset: -7.0 });
        let err = match CompiledModel::new(m) { Err(e) => e, Ok(_) => panic!("an anchored start must be refused") };
        let msg = err.to_string();
        assert!(msg.contains("from = first_obs - 7") && msg.contains("--fit"),
            "the refusal must name the anchored start and where data comes from: {msg}");

        // 2. A preset's horizon.
        let mut m = load_with_params("sir_basic");
        assert!(!m.presets.is_empty(), "fixture precondition: sir_basic has scenarios");
        m.presets[0].t_end = Some(f64::NAN);
        m.presets[0].t_end_anchor = Some(anchored);
        let name = m.presets[0].name.clone();
        let err = match CompiledModel::new(m) { Err(e) => e, Ok(_) => panic!("an anchored preset horizon must be refused") };
        let msg = err.to_string();
        assert!(msg.contains(&name) && msg.contains("last_obs + 28"),
            "the refusal must name the scenario and the anchor: {msg}");

        // 3. A forcing breakpoint.
        let mut m = load_with_params("sir_basic");
        m.time_functions.push(ir::time_func::TimeFunction {
            name: "ramp".into(),
            kind: ir::time_func::TimeFuncKind::Piecewise(ir::time_func::Piecewise {
                breakpoints: vec![Expr::obs_anchor(anchored)],
                values: vec![Expr::const_(1.0), Expr::const_(0.5)],
            }),
            dim: (0, 0),
            lag: None,
            data_source: None,
        });
        let err = match CompiledModel::new(m) { Err(e) => e, Ok(_) => panic!("an anchored breakpoint must be refused") };
        let msg = err.to_string();
        assert!(msg.contains("ramp") && msg.contains("last_obs + 28"),
            "the refusal must name the forcing and the anchor: {msg}");
    }

    /// Negative control: the unmodified fixture compiles, so the guard above is
    /// not simply rejecting everything.
    #[test]
    fn an_unanchored_model_still_compiles() {
        let m = load_with_params("sir_basic");
        assert!(m.simulation.t_end_anchor.is_none());
        assert!(CompiledModel::new(m).is_ok(), "an unanchored model must compile");
    }

    /// Negative control: the unmodified fixture (whose `infection` transition
    /// carries a real, well-keyed `rate_grad`) compiles. Proves the fixture
    /// actually exercises the rate_grad path and that the checked resolution
    /// does not false-positive on a valid key.
    #[test]
    fn well_keyed_rate_grad_compiles() {
        let model = load_with_params("sir_basic");
        let tr = model
            .transitions
            .iter()
            .find(|t| t.name == "infection")
            .expect("sir_basic has an `infection` transition");
        assert!(
            tr.rate_grad.contains_key("beta"),
            "fixture must carry a `beta` rate_grad key, else this test is vacuous"
        );
        assert!(
            CompiledModel::new(model).is_ok(),
            "a model with only well-keyed rate_grad entries must compile"
        );
    }

    /// gh#308: a malformed `Interpolated` forcing, with `times` and `values` of
    /// unequal length, is rejected at the IR→compiled boundary, not stored and
    /// silently mis-evaluated. Every IR producer (file-backed forcing, inline
    /// forcing, hand-written IR) passes through `CompiledModel::new`, so the
    /// length invariant is enforced there for all of them.
    #[test]
    fn interpolated_mismatched_knot_lengths_rejected() {
        use ir::expr::ConstExpr;
        use ir::time_func::{InterpMethod, Interpolated, TimeFuncKind, TimeFunction};
        let konst = |v: f64| Expr::Const(ConstExpr { value: v });
        let mut model = load_with_params("sir_basic");
        model.time_functions.push(TimeFunction {
            name: "bad_forcing".to_string(),
            kind: TimeFuncKind::Interpolated(Interpolated::knots(
                vec![konst(0.0), konst(1.0)],
                vec![konst(10.0)], // one short
                InterpMethod::Linear,
            )),
            dim: (1, 0),
            lag: None,
            data_source: None,
        });
        let msg = match CompiledModel::new(model) {
            Ok(_) => panic!("mismatched interpolation knots must be rejected"),
            Err(e) => format!("{e}"),
        };
        assert!(
            msg.contains("bad_forcing") && msg.contains("knot"),
            "error must name the forcing and the knot mismatch, got: {msg}"
        );
    }

    /// gh#345: a non-monotone time axis silently mis-interpolates
    /// (`interpolated_value` and `constant_value` binary-search the knot
    /// times). The OCaml producers emit knots in file/dimension order
    /// without sorting, so reject a non-strictly-increasing axis at construction.
    #[test]
    fn interpolated_nonmonotone_times_rejected() {
        use ir::expr::ConstExpr;
        use ir::time_func::{InterpMethod, Interpolated, TimeFuncKind, TimeFunction};
        let konst = |v: f64| Expr::Const(ConstExpr { value: v });
        let mut model = load_with_params("sir_basic");
        model.time_functions.push(TimeFunction {
            name: "unsorted_forcing".to_string(),
            kind: TimeFuncKind::Interpolated(Interpolated::knots(
                vec![konst(20.0), konst(0.0), konst(10.0)], // out of order
                vec![konst(1.0), konst(2.0), konst(3.0)],
                InterpMethod::Linear,
            )),
            dim: (1, 0),
            lag: None,
            data_source: None,
        });
        let msg = match CompiledModel::new(model) {
            Ok(_) => panic!("non-monotone interpolation knots must be rejected"),
            Err(e) => format!("{e}"),
        };
        assert!(
            msg.contains("unsorted_forcing") && msg.contains("increasing"),
            "error must name the forcing and the ordering requirement, got: {msg}"
        );
    }

    /// The monotonicity guard's NaN arm. `w[0] >= w[1]` alone is false for NaN,
    /// so a NaN knot time would read as correctly ordered and reach
    /// `interpolated_value`, which binary-searches against it — a silently
    /// wrong forcing value rather than a rejected model.
    #[test]
    fn interpolated_nan_knot_time_rejected() {
        use ir::expr::ConstExpr;
        use ir::time_func::{InterpMethod, Interpolated, TimeFuncKind, TimeFunction};
        let konst = |v: f64| Expr::Const(ConstExpr { value: v });
        let mut model = load_with_params("sir_basic");
        model.time_functions.push(TimeFunction {
            name: "nan_forcing".to_string(),
            kind: TimeFuncKind::Interpolated(Interpolated::knots(
                vec![konst(0.0), konst(f64::NAN), konst(20.0)],
                vec![konst(1.0), konst(2.0), konst(3.0)],
                InterpMethod::Linear,
            )),
            dim: (1, 0),
            lag: None,
            data_source: None,
        });
        let msg = match CompiledModel::new(model) {
            Ok(_) => panic!("a NaN interpolation knot time must be rejected"),
            Err(e) => format!("{e}"),
        };
        assert!(
            msg.contains("nan_forcing"),
            "error must name the forcing, got: {msg}"
        );
    }

    /// gh#308: an `Interpolated` forcing with zero knots interpolates to 0 at
    /// every time (`interpolated_value` returns 0 on an empty array), silently
    /// zeroing any rate that multiplies through it. Reject it at construction
    /// instead.
    #[test]
    fn interpolated_empty_knots_rejected() {
        use ir::time_func::{InterpMethod, Interpolated, TimeFuncKind, TimeFunction};
        let mut model = load_with_params("sir_basic");
        model.time_functions.push(TimeFunction {
            name: "empty_forcing".to_string(),
            kind: TimeFuncKind::Interpolated(Interpolated::knots(
                vec![],
                vec![],
                InterpMethod::Linear,
            )),
            dim: (1, 0),
            lag: None,
            data_source: None,
        });
        let msg = match CompiledModel::new(model) {
            Ok(_) => panic!("empty interpolation knots must be rejected"),
            Err(e) => format!("{e}"),
        };
        assert!(
            msg.contains("empty_forcing"),
            "error must name the forcing with no knots, got: {msg}"
        );
    }

    /// An external forcing that reaches the model builder unbound is refused,
    /// naming the forcing and the external name and saying how to bind it —
    /// never built with no knots, which would read 0 everywhere.
    #[test]
    fn unbound_external_forcing_rejected() {
        use ir::time_func::{ExternalSeries, InterpMethod, InterpSource, Interpolated, TimeFuncKind, TimeFunction};
        let mut model = load_with_params("sir_basic");
        model.time_functions.push(TimeFunction {
            name: "school".to_string(),
            kind: TimeFuncKind::Interpolated(Interpolated {
                source: InterpSource::External(ExternalSeries {
                    external: "calendar".into(),
                    time_col: "date".into(),
                    value_col: "in_term".into(),
                    key: None,
                    value_scale: 1.0,
                }),
                method: InterpMethod::Constant,
            }),
            dim: (0, 0),
            lag: None,
            data_source: None,
        });
        let msg = match CompiledModel::new(model) {
            Ok(_) => panic!("an unbound external forcing must be rejected"),
            Err(e) => format!("{e}"),
        };
        for want in ["forcing 'school'", "external(\"calendar\")", "--table calendar=FILE", "[data.tables]"] {
            assert!(msg.contains(want), "error must contain {want:?}, got: {msg}");
        }
    }

    #[test]
    fn unbound_table_and_schedule_rejected_and_lists_compile() {
        use ir::intervention::{FireSource, Intervention, InterventionKind, InterventionSchedule, ScheduleEntry};
        use ir::model::{Compartment, CompartmentKind, InitialConditions, OutputConfig, OutputSchedule, SimulationConfig};
        use ir::parameter::ParamKind;
        use ir::table::{CellCount, ExternalTable, OobPolicy, Table, TableValues};

        let minimal = || ir::Model {
            name: "tbl_check".into(),
            version: "0.1".into(),
            time_unit: "days".into(),
            description: None,
            origin: None,
            origin_rata_die: None,
            compartments: vec![Compartment { name: "S".into(), kind: CompartmentKind::Integer }],
            transitions: vec![],
            noise_processes: vec![],
            ode_equations: vec![],
            time_functions: vec![],
            tables: vec![],
            interventions: vec![],
            observations: vec![],
            parameters: vec![],
            constants: vec![],
            bindings: vec![],
            per_eval_bindings: vec![],
            initial_conditions: InitialConditions::constants([("S".into(), 10.0)]),
            derived_compartments: vec![],
            reparameterizations: vec![],
            ic_grad: Default::default(),
            output: OutputConfig {
                times: OutputSchedule::AtTimes(vec![0.0, 5.0]),
                trajectory: true,
                observations: false,
            },
            simulation: SimulationConfig {
                t_start: 0.0,
                t_end: 5.0,
                dt: Some(1.0),
                rng_seed: Some(1),
                integrator: Default::default(),
                t_end_anchor: None,
                t_start_anchor: None,
            },
            presets: vec![],
            model_structure: None,
            balance: None,
            identity_tracked_compartments: vec![],
            quantities: vec![],
            contrasts: vec![],
            lets: vec![],
        };

        // Bound list table compiles cleanly with an empty cache slot.
        let mut m_list = minimal();
        m_list.tables.push(Table {
            name: "summer".into(),
            axes: vec![],
            kind: ParamKind::Instant,
            values: TableValues::Lists { offsets: vec![0, 2], values: vec![Expr::const_(1.0), Expr::const_(2.0)] },
            out_of_bounds: OobPolicy::Error,
        });
        let compiled = CompiledModel::new(m_list).expect("bound list table must compile");
        assert_eq!(compiled.table_values_cache.len(), 1);
        assert!(compiled.table_values_cache[0].is_empty());

        // Unbound external table is refused.
        let mut m_ext = minimal();
        m_ext.tables.push(Table {
            name: "summer".into(),
            axes: vec![],
            kind: ParamKind::Instant,
            values: TableValues::External(ExternalTable {
                external: "calendar".into(),
                cell: CellCount::Many,
                default: None,
                scale: 1.0,
                ignore: vec![],
                declared_dimensions: vec![],
            }),
            out_of_bounds: OobPolicy::Error,
        });
        let msg = match CompiledModel::new(m_ext) {
            Ok(_) => panic!("unbound external table must be refused"),
            Err(e) => e.to_string(),
        };
        assert!(msg.contains("summer") && msg.contains("calendar"), "{msg}");

        // Unbound AtUnbound schedule is refused.
        let mut m_sched = minimal();
        m_sched.interventions.push(Intervention {
            name: "intake".into(),
            base_name: None,
            fire: FireSource::Scheduled(InterventionSchedule::AtUnbound(vec![
                ScheduleEntry::List { table: "summer".into(), cell: 0 },
            ])),
            actions: vec![],
            kind: InterventionKind::Event,
            schedule_sources: vec!["calendar".into()],
        });
        let msg = match CompiledModel::new(m_sched) {
            Ok(_) => panic!("AtUnbound schedule must be refused"),
            Err(e) => e.to_string(),
        };
        assert!(msg.contains("intake") && msg.contains("AtUnbound"), "{msg}");
    }

    /// gh#204: a model carrying a reactive (state/observation-triggered) fire
    /// source compiles, and `required_capabilities()` raises
    /// `REACTIVE_INTERVENTIONS`, so the dispatch gate
    /// (`!caps.contains(required)`) routes by backend: forward chain-binomial
    /// grants the capability and runs the agenda, while Gillespie and ODE lack
    /// it, so the gate rejects them rather than silently dropping the policy.
    #[test]
    fn reactive_fire_source_capability_is_granted_only_by_chain_binomial() {
        use crate::Capabilities;
        use crate::{ChainBinomialSim, GillespieSim, OdeSim, Simulate};
        use ir::intervention::{
            Action, CmpOp, FireSource, FractionTransfer, Intervention,
            InterventionKind, ObsReducer, ReactiveTrigger, TriggerExpr, TriggerQuantity,
            TriggerThreshold,
        };

        // Negative control: the stock fixture (no reactive policy) does not
        // raise the flag — proving the assertion below isn't vacuous.
        let baseline = CompiledModel::new(load_with_params("sir_basic")).unwrap();
        assert!(
            !baseline
                .required_capabilities()
                .contains(Capabilities::REACTIVE_INTERVENTIONS),
            "a model with no reactive policy must not require REACTIVE_INTERVENTIONS"
        );

        // Add a reactive policy: `kind = Scenario, fire = Reactive(..)` — the
        // two-axis shape (reactive campaigns are policy interventions, not
        // events; they differ only in how fire times are produced).
        let mut model = load_with_params("sir_basic");
        model.interventions.push(Intervention {
            name: "sia_after_detection".into(),
            base_name: None,
            fire: FireSource::Reactive(ReactiveTrigger {
                when_: TriggerExpr::Cmp {
                    lhs: TriggerQuantity::Observed {
                        stream: "reported_cases".into(),
                        window: None,
                        reducer: ObsReducer::Latest,
                    },
                    op: CmpOp::Ge,
                    rhs: TriggerThreshold::Const(2.0),
                },
                after: 21.0,
                once: true,
                cooldown: None,
            }),
            actions: vec![Action::FractionTransfer(FractionTransfer {
                src: "S".into(),
                dst: Some("R".into()),
                fraction: Expr::const_(0.7),
                fraction_grad: Default::default(),
            })],
            kind: InterventionKind::Scenario,
            schedule_sources: vec![],
        });

        let compiled = CompiledModel::new(model)
            .expect("a reactive model still compiles — it is rejected at dispatch, not compile");
        let required = compiled.required_capabilities();
        assert!(
            required.contains(Capabilities::REACTIVE_INTERVENTIONS),
            "a reactive fire source must raise REACTIVE_INTERVENTIONS"
        );

        // Forward chain-binomial grants it, so the gate passes there.
        assert!(
            ChainBinomialSim
                .capabilities()
                .contains(Capabilities::REACTIVE_INTERVENTIONS),
            "forward chain-binomial runs the reactive agenda (PR2)"
        );
        assert!(
            ChainBinomialSim.capabilities().contains(required),
            "the dispatch gate (!caps.contains(required)) must accept a reactive model on chain-binomial"
        );

        // Gillespie and ODE do not declare it, so the gate rejects them.
        for caps in [GillespieSim.capabilities(), OdeSim.capabilities()] {
            assert!(
                !caps.contains(Capabilities::REACTIVE_INTERVENTIONS),
                "gillespie/ode do not run reactive policies yet"
            );
            assert!(
                !caps.contains(required),
                "the dispatch gate (!caps.contains(required)) must reject a reactive model on gillespie/ode"
            );
        }
    }

    /// A rate that reads `t`, a forcing or a real compartment changes between
    /// transition events, which Gillespie's waiting-time draw cannot represent,
    /// so such a model requires `TIME_VARYING_RATES`, which chain-binomial and
    /// ODE grant and Gillespie does not. A real compartment that no rate reads
    /// raises nothing.
    #[test]
    fn time_varying_rates_are_refused_only_by_gillespie() {
        use crate::Capabilities;
        use crate::{ChainBinomialSim, GillespieSim, OdeSim, Simulate};

        let requires = |model: ir::Model| {
            CompiledModel::new(model)
                .unwrap()
                .required_capabilities()
                .contains(Capabilities::TIME_VARYING_RATES)
        };

        // Controls: rates read only integer compartments and parameters.
        // `sir_reservoir` has a real compartment `W` that no rate reads.
        assert!(!requires(load_with_params("sir_basic")), "sir_basic has no time-varying rate");
        assert!(
            !requires(load_with_params("sir_reservoir")),
            "a real compartment that no rate reads must not make a rate time-varying"
        );

        // A forcing.
        assert!(
            requires(load_with_params("seir_vaccine_seasonal")),
            "a seasonal forcing in a rate must raise TIME_VARYING_RATES"
        );
        // Real compartments read through the `Total` binding in the infection rate.
        assert!(
            requires(load_with_params("sir_reservoir_mixed")),
            "a rate reading real compartments through a binding must raise TIME_VARYING_RATES"
        );
        // A bare `t` factor.
        let mut model = load_with_params("sir_basic");
        let tr = model.transitions.iter_mut().find(|t| t.name == "infection").unwrap();
        tr.rate = Expr::bin_op(BinOp::Mul, tr.rate.clone(), Expr::time());
        assert!(requires(model), "a rate with a `t` factor must raise TIME_VARYING_RATES");

        assert!(ChainBinomialSim.capabilities().contains(Capabilities::TIME_VARYING_RATES));
        assert!(OdeSim.capabilities().contains(Capabilities::TIME_VARYING_RATES));
        assert!(!GillespieSim.capabilities().contains(Capabilities::TIME_VARYING_RATES));
    }

    /// gh#128: a `rate_grad` entry keyed on a parameter that does not exist in
    /// the model must be rejected at compile time, naming the bad key and the
    /// transition, not silently dropped. A dropped key means
    /// gradient-based inference (NUTS) optimizes a different model than the
    /// simulator's likelihood, with no error surfaced.
    #[test]
    fn unknown_rate_grad_key_is_rejected() {
        let mut model = load_with_params("sir_basic");
        let tr = model
            .transitions
            .iter_mut()
            .find(|t| t.name == "infection")
            .expect("sir_basic has an `infection` transition");
        // Take the real (resolvable) derivative expression for `beta` and
        // re-key it under a parameter name that is not declared. The expression
        // itself resolves fine, so a failure can only come from the key check —
        // this keeps the test non-vacuous (it isn't catching a resolve error).
        let grad_expr = tr
            .rate_grad
            .get("beta")
            .expect("infection has a beta gradient")
            .clone();
        tr.rate_grad
            .insert("not_a_real_param".to_string(), grad_expr);
        assert!(
            !model.parameters.iter().any(|p| p.name == "not_a_real_param"),
            "guard: the bogus key must not accidentally be a real parameter"
        );

        let err = match CompiledModel::new(model) {
            Ok(_) => panic!(
                "a rate_grad keyed on an unknown parameter must be rejected, not silently dropped"
            ),
            Err(e) => e,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("not_a_real_param"),
            "error must name the unknown rate_grad key; got: {msg}"
        );
        assert!(
            msg.contains("infection"),
            "error must name the offending transition; got: {msg}"
        );
    }

    /// gh#275: a `rate_state_grad` keyed by a valid compartment resolves to that
    /// compartment's index, through the compartment resolver the `CompGradMap`
    /// newtype selects (not the parameter resolver), and is stored in
    /// `rate_state_grads_indexed`, the `J_x` term the sensitivity assembly
    /// consumes. Reuses `beta`'s (resolvable) grad expression re-keyed under a
    /// compartment, so the test exercises the key resolution, not the
    /// expression.
    #[test]
    fn rate_state_grad_resolves_to_compartment_index() {
        let mut model = load_with_params("sir_basic");
        let comp_idx: std::collections::HashMap<String, usize> = model
            .compartments
            .iter()
            .enumerate()
            .map(|(i, c)| (c.name.clone(), i))
            .collect();
        let s_idx = comp_idx["S"];
        let inf_pos = model
            .transitions
            .iter()
            .position(|t| t.name == "infection")
            .expect("sir_basic has an `infection` transition");
        let grad_expr = model.transitions[inf_pos]
            .rate_grad
            .get("beta")
            .expect("infection has a beta gradient")
            .clone();
        // sir_basic carries a compiler-emitted rate_state_grad ({S,I,R} over
        // N=PopSum); clear it so this test isolates the key resolution (a
        // single compartment key → its compartment index) rather than the
        // emitted map's size.
        model.transitions[inf_pos].rate_state_grad.0.clear();
        model.transitions[inf_pos]
            .rate_state_grad
            .0
            .insert("S".to_string(), grad_expr);

        let cm = CompiledModel::new(model)
            .expect("a rate_state_grad keyed by a valid compartment must compile");
        let rsg = &cm.resolved.rate_state_grads_indexed[inf_pos].0;
        assert_eq!(rsg.len(), 1, "one ∂rate/∂S entry expected");
        assert_eq!(
            rsg[0].0, s_idx,
            "rate_state_grad key 'S' must resolve to S's COMPARTMENT index"
        );
    }

    /// gh#275: a `rate_state_grad` keyed on an unknown compartment must be
    /// rejected at compile time (naming the compartment and the transition), not
    /// silently dropped — a dropped ∂rate/∂compartment reads as zero to the ODE
    /// forward sensitivity, integrating a different `J_x` than the dynamics.
    #[test]
    fn unknown_rate_state_grad_compartment_is_rejected() {
        let mut model = load_with_params("sir_basic");
        let inf = model
            .transitions
            .iter_mut()
            .find(|t| t.name == "infection")
            .expect("sir_basic has an `infection` transition");
        let grad_expr = inf
            .rate_grad
            .get("beta")
            .expect("infection has a beta gradient")
            .clone();
        inf.rate_state_grad
            .0
            .insert("not_a_compartment".to_string(), grad_expr);

        let err = match CompiledModel::new(model) {
            Ok(_) => panic!(
                "a rate_state_grad keyed on an unknown compartment must be rejected, not dropped"
            ),
            Err(e) => e,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("not_a_compartment"),
            "error must name the unknown compartment; got: {msg}"
        );
        assert!(
            msg.contains("infection"),
            "error must name the offending transition; got: {msg}"
        );
    }

    /// Regression: a bare `Time` reference must classify as time-dependent.
    /// Were only `TimeFunc` (named forcings) to match, a rate like
    /// `lambda / (1 + exp(-(t - tau)/w))` would be excluded from
    /// `time_dep_transitions` and Gillespie would hold its propensity at its
    /// value at `t=0`.
    #[test]
    fn bare_time_is_time_dependent() {
        let nb: HashMap<&str, &Expr> = HashMap::new();
        // t
        assert!(expr_is_time_dependent(&Expr::time(), &nb));
        // -(t - tau) / w  — the logistic-pulse exponent: Time nested under
        // BinOp/UnOp must still be detected.
        let exponent = Expr::bin_op(
            BinOp::Div,
            Expr::un_op(UnOp::Neg, Expr::bin_op(BinOp::Sub, Expr::time(), Expr::param("tau"))),
            Expr::param("w"),
        );
        assert!(expr_is_time_dependent(&exponent, &nb));
        // lambda / (1 + exp(exponent))
        let pulse = Expr::bin_op(
            BinOp::Div,
            Expr::param("lambda"),
            Expr::bin_op(BinOp::Add, Expr::const_(1.0), Expr::un_op(UnOp::Exp, exponent)),
        );
        assert!(expr_is_time_dependent(&pulse, &nb));
    }

    /// gh#336: `unchecked_dim(...)` is a transparent dimensional-escape
    /// wrapper, time-dependent iff its inner expression is. Without an
    /// `UncheckedDim` arm the wrapper falls to the `_ => false` catch-all: a
    /// forcing wrapped in `unchecked_dim` (a common way to satisfy the
    /// dimension checker) is classified as time-independent, and Gillespie
    /// holds the propensity at its value at `t=0`.
    #[test]
    fn unchecked_dim_is_transparent_for_time_dependence() {
        let nb: HashMap<&str, &Expr> = HashMap::new();
        // unchecked_dim(t) — bare Time wrapped in the escape node.
        assert!(expr_is_time_dependent(&escape(Expr::time()), &nb));
        // unchecked_dim(seasonal(t)) modeled as unchecked_dim(exp(t)): a
        // time-varying inner must propagate through the wrapper.
        assert!(expr_is_time_dependent(
            &escape(Expr::un_op(UnOp::Exp, Expr::time())),
            &nb
        ));
        // beta * S * unchecked_dim(exp(t)) — the wrapper nested inside a rate.
        let rate = Expr::bin_op(
            BinOp::Mul,
            Expr::param("beta"),
            Expr::bin_op(
                BinOp::Mul,
                Expr::pop("S"),
                escape(Expr::un_op(UnOp::Exp, Expr::time())),
            ),
        );
        assert!(expr_is_time_dependent(&rate, &nb));
        // Negative: unchecked_dim over a time-free inner stays time-independent.
        assert!(!expr_is_time_dependent(
            &escape(Expr::bin_op(BinOp::Mul, Expr::param("beta"), Expr::pop("S"))),
            &nb
        ));
    }

    /// A rate with no time reference (only params/consts) is not time-dependent.
    #[test]
    fn time_free_rate_is_not_time_dependent() {
        let nb: HashMap<&str, &Expr> = HashMap::new();
        // beta * S * I / N  has no time term (Pop/Param/Const only)
        let rate = Expr::bin_op(
            BinOp::Mul,
            Expr::param("beta"),
            Expr::bin_op(BinOp::Mul, Expr::pop("S"), Expr::pop("I")),
        );
        assert!(!expr_is_time_dependent(&rate, &nb));
        // `dt` is the step size, a constant — not time-varying.
        assert!(!expr_is_time_dependent(&Expr::dt(), &nb));
    }

    /// A model with one `interpolated` forcing `f` through the rows
    /// (0, 1), (10, 3), (20, 2), (30, 5), read by `method`, with a lag of
    /// `lag` days when given.
    fn with_table_forcing(method: ir::time_func::InterpMethod, lag: Option<f64>) -> CompiledModel {
        use ir::expr::ConstExpr;
        use ir::time_func::{Interpolated, TimeFuncKind, TimeFunction};
        let konst = |v: f64| Expr::Const(ConstExpr { value: v });
        let mut model = load_with_params("sir_basic");
        model.time_functions.push(TimeFunction {
            name: "f".to_string(),
            kind: TimeFuncKind::Interpolated(Interpolated::knots(
                [0.0, 10.0, 20.0, 30.0].map(konst).to_vec(),
                [1.0, 3.0, 2.0, 5.0].map(konst).to_vec(),
                method,
            )),
            dim: (0, 0),
            lag: lag.map(konst),
            data_source: None,
        });
        CompiledModel::new(model).unwrap()
    }

    /// The value a run reads of forcing `f` at time `t`.
    fn forcing_at(model: &CompiledModel, t: f64) -> f64 {
        let idx = model.time_func_index["f"];
        let (int_s, real_s) = model.initial_state_mean(&model.default_params).unwrap();
        let ctx = crate::propensity::EvalCtx {
            model, int_s: &int_s, real_s: &real_s, params: &model.default_params,
            t, dt: 1.0, projected: None, aux: None, int_float_override: None, per_eval: None,
        obs_flows: None, in_observation: false };
        crate::resolved_expr::eval_resolved(&crate::resolved_expr::ResolvedExpr::TimeFunc(idx), &ctx)
    }

    /// A held table forcing reads, at and before the argument it is held
    /// from, the same value bit for bit as the forcing not held, including
    /// inside the row interval the hold cuts; after it, its value there. A
    /// lagged forcing is held on its argument, `t − lag`.
    #[test]
    fn a_held_forcing_is_unchanged_before_its_hold_and_constant_after() {
        use ir::time_func::InterpMethod;
        for method in [InterpMethod::Linear, InterpMethod::Constant] {
            for lag in [None, Some(5.0)] {
                let plain = with_table_forcing(method.clone(), lag);
                let mut held = with_table_forcing(method.clone(), lag);
                let from = 13.7;
                let value = held.hold_forcing_after("f", from).unwrap();
                let shift = lag.unwrap_or(0.0);
                assert_eq!(value.to_bits(), forcing_at(&plain, from + shift).to_bits(),
                    "{method:?}, lag {lag:?}: the held value is the forcing's at the hold");
                for k in 0..=400 {
                    let t = k as f64 * 0.1;
                    let (a, b) = (forcing_at(&plain, t), forcing_at(&held, t));
                    if t - shift <= from {
                        assert_eq!(a.to_bits(), b.to_bits(), "{method:?}, lag {lag:?}: t = {t} differs before the hold");
                    } else {
                        assert_eq!(b.to_bits(), value.to_bits(), "{method:?}, lag {lag:?}: t = {t} is not held");
                    }
                }
                assert_ne!(forcing_at(&plain, 25.0 + shift), value, "the table changes after the hold, so the check above is not vacuous");
            }
        }
    }

    /// A held forcing evaluated past the end of its table reads no row there,
    /// so nothing is recorded as outside its range; the same forcing not held
    /// records it.
    #[test]
    fn a_held_forcing_past_its_table_records_nothing_outside_its_range() {
        let plain = with_table_forcing(ir::time_func::InterpMethod::Linear, None);
        let mut held = with_table_forcing(ir::time_func::InterpMethod::Linear, None);
        held.hold_forcing_after("f", 13.7).unwrap();
        forcing_at(&plain, 40.0);
        forcing_at(&held, 40.0);
        let recorded = |m: &CompiledModel| m.time_func_cache[m.time_func_index["f"]].range.as_ref().unwrap().held();
        assert_eq!(recorded(&plain).len(), 1, "the plain forcing records its evaluation past its table");
        assert!(recorded(&held).is_empty(), "the held forcing reads no row past its table");
    }

    /// A cubic spline through a table cannot be held: its value before the
    /// hold depends on its rows after it.
    #[test]
    fn a_spline_table_cannot_be_held() {
        let mut m = with_table_forcing(ir::time_func::InterpMethod::Spline, None);
        let err = m.hold_forcing_after("f", 13.7).unwrap_err().to_string();
        assert!(err.contains("cubic spline") && err.contains("'f'"), "{err}");
        assert!(m.time_func_cache[m.time_func_index["f"]].held.is_none());
    }
}
