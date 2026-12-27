//! A `let` lowered on its own (`Model.lets`, what `camdl eval` evaluates)
//! has the value the simulator gives the same `let` inside a transition rate.
//!
//! The two are different lowerings of one `let`: inlined or hoisted at the
//! use site and then constant-folded, and inlined standalone without folding.
//! Each transition below is `beta × L × S[a]`, so at `S[a] = 1` and every
//! other compartment 0 its rate, evaluated by `eval_resolved` (the
//! simulator's evaluator), divided by `beta`, is `L`. Each let covers one
//! way a use site lowers a let: inlined (`seas` reads a parameter), hoisted
//! into a shared binding (`doy` reads only `t`), a parameter-reading let that
//! reads a hoisted one (`wave`), and one cell of an indexed let (`kl`).

use std::path::{Path, PathBuf};
use std::process::Command;

use sim::compiled_model::CompiledModel;
use sim::propensity::{eval_expr, EvalCtx};
use sim::resolved_expr::eval_resolved;
use sim::state::{IntState, RealState};

fn binary() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let bin = Path::new(&manifest).join("../../target/release/camdl");
    assert!(bin.exists(), "release camdl binary missing: {} - run `make build-rust` or `make test`", bin.display());
    bin
}

const MODEL: &str = r#"
compartments { S, I, R }
dimensions { age = [young, old] }
stratify(by = age)
parameters {
  beta : rate
  amp  : probability
}
forcing {
  seasonal : sinusoidal 'ratio {
    baseline  = 1.0
    amplitude = 0.2
    period    = 365 'days
    phase     = 0 'days
  }
}
tables {
  k_age[age] : positive = [1.0, 2.5]
}
let seas = 1.0 + amp * seasonal(t)
let doy = mod(t, 365.0 'days) / (1.0 'days)
let wave = amp * doy
let kl[a in age] = amp * k_age[a] + seas
transitions {
  inlined[a in age] : S[a] --> I[a] @ beta * seas * S[a]
  hoisted[a in age] : S[a] --> R[a] @ beta * doy * S[a]
  nested[a in age]  : I[a] --> R[a] @ beta * wave * S[a]
  cell[a in age]    : R[a] --> S[a] @ beta * kl[a] * S[a]
}
init {
  S[young] = 990
  I[young] = 10
}
simulate {
  from = 0 'days
  to   = 10 'days
  dt   = 1 'days
}
"#;

/// Relative agreement between the folded and unfolded forms of one
/// expression: they differ only by floating-point reassociation.
const REASSOCIATION_RTOL: f64 = 1e-12;

#[test]
fn a_let_lowered_on_its_own_equals_its_value_in_the_simulators_rates() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("m.camdl"), MODEL).unwrap();
    let out = Command::new(binary())
        .env_remove("CLICOLOR_FORCE")
        .args(["dev", "compile", "m.camdl", "--set", "beta=0.3", "--set", "amp=0.4"])
        .current_dir(tmp.path())
        .output()
        .expect("spawn camdl");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let model = ir::from_str(&String::from_utf8(out.stdout).unwrap()).expect("IR parses");
    let compiled = CompiledModel::new(model.clone()).expect("model compiles");
    let params = compiled.default_params.clone();
    let beta = params[compiled.param_index["beta"]];

    // (transition, the let its rate reads, at which S cell)
    let cases = [
        ("inlined_young", "seas", "S_young"),
        ("hoisted_old", "doy", "S_old"),
        ("nested_young", "wave", "S_young"),
        ("cell_old", "kl_old", "S_old"),
    ];
    // The rates read `doy` through a binding, so the hoisted case is a real
    // contrast with the standalone lowering.
    assert!(model.bindings.iter().any(|b| b.name == "doy"), "doy must be hoisted at its use");

    let real_s = RealState::new(compiled.real_local_to_global.len());
    for (transition, let_name, s_cell) in cases {
        let ti = model.transitions.iter().position(|t| t.name == transition)
            .unwrap_or_else(|| panic!("no transition {transition}"));
        let lowered = match &model.lets.iter().find(|l| l.name == let_name)
            .unwrap_or_else(|| panic!("no let entry {let_name}")).lowering
        {
            ir::model::LetLowering::Lowered { expr } => expr.clone(),
            other => panic!("{let_name} is not lowered: {other:?}"),
        };
        let mut int_s = IntState::new(compiled.int_local_to_global.len());
        let local = compiled.global_to_int[compiled.comp_index[s_cell]].expect("an integer compartment");
        int_s.counts[local] = 1;
        for t in [0.0, 10.0, 100.0, 200.0, 400.0] {
            let ctx = EvalCtx {
                model: &compiled, int_s: &int_s, real_s: &real_s, params: &params, t, dt: 0.0,
                projected: None, aux: None, int_float_override: None, per_eval: None,
            obs_flows: None, in_observation: false };
            let from_rate = eval_resolved(&compiled.resolved.rates[ti], &ctx) / beta;
            let standalone = eval_expr(&lowered, &ctx).expect("the lowered let evaluates");
            let scale = from_rate.abs().max(standalone.abs()).max(f64::MIN_POSITIVE);
            assert!(
                (from_rate - standalone).abs() / scale <= REASSOCIATION_RTOL,
                "{let_name} at t = {t}: rate gives {from_rate}, standalone gives {standalone}"
            );
        }
    }
}
