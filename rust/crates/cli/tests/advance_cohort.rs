//! `advance(D)` from model text to trajectory on the three backends:
//! - §6.2 2-step fixture: exact `(100,80,50) -> (0,100,130) -> (0,0,230)` and
//!   equivalence against explicit transfers across ODE, Gillespie, and
//!   chain-binomial.
//! - Births on promotion day (`add(S[young], 5) at [1]` -> `(0, 105, 130)`).
//! - §6.4 enabled vs disabled destination intervention (`entry_vacc`).
//! - §8.4 explicit adult boundary (child-only `advance(cohort)` + explicit exits
//!   for both `M[k02]` and `R[k02]` to `RA` -> `(11, 57, 27)`).
//! - Same-family Erlang stage preservation + unaffected vector family across
//!   all 3 backends vs explicit `GroupedTransfer`.
//! - Discrete-grid collision refusal on chain-binomial (`at [1]` vs `at [1.2]`
//!   at `dt = 1`) while ODE applies them at distinct times.
//! - Start-time (`at [0]`) promotion and `order_by` model-hash identity.
//!
//! Drains that conflict with an advancement are in `advance_drain_conflicts.rs`.

use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    Path::new(&manifest).join("../../..").canonicalize().unwrap()
}

fn camdlc_bin() -> PathBuf {
    let p = repo_root().join("ocaml/_build/default/bin/camdlc.exe");
    assert!(p.exists(), "branch-built camdlc.exe missing at {}", p.display());
    p
}

fn camdl_bin() -> PathBuf {
    let p = repo_root().join("rust/target/release/camdl");
    assert!(p.exists(), "branch-built camdl missing at {}", p.display());
    p
}

fn tempdir(tag: &str) -> PathBuf {
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!("camdl_adv_{}_{}_{}", tag, std::process::id(), ns));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn compile_ir(dir: &Path, name: &str, src: &str) -> PathBuf {
    let camdl_path = dir.join(format!("{name}.camdl"));
    let ir_path = dir.join(format!("{name}.ir.json"));
    std::fs::write(&camdl_path, src).unwrap();
    let out = Command::new(camdlc_bin())
        .args([camdl_path.to_str().unwrap(), "-o", ir_path.to_str().unwrap()])
        .output()
        .expect("run camdlc");
    assert!(
        out.status.success(),
        "camdlc failed for {name}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    ir_path
}

fn run_sim_raw(ir_path: &Path, backend: &str, dt: &str, extra_args: &[&str], traj: &Path) -> std::process::Output {
    let store_dir = traj.parent().unwrap().join("store");
    let mut cmd = Command::new(camdl_bin());
    cmd.env_remove("CLICOLOR_FORCE")
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .args([
            "simulate",
            ir_path.to_str().unwrap(),
            "--store",
            store_dir.to_str().unwrap(),
            "--backend",
            backend,
            "--dt",
            dt,
            "--seed",
            "42",
            "-o",
            traj.to_str().unwrap(),
        ])
        .args(extra_args);
    cmd.output().expect("run camdl simulate")
}

fn run_sim_ok(ir_path: &Path, backend: &str, dt: &str, extra_args: &[&str], traj: &Path) {
    let out = run_sim_raw(ir_path, backend, dt, extra_args, traj);
    assert!(
        out.status.success(),
        "simulate ({backend}) failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn col_at(traj_path: &Path, col_name: &str, target_t: f64) -> f64 {
    let text = std::fs::read_to_string(traj_path).unwrap();
    let mut header: Vec<&str> = vec![];
    for line in text.lines() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if header.is_empty() {
            header = cols;
            continue;
        }
        let t_idx = header.iter().position(|h| *h == "time").expect("time column");
        let t: f64 = cols[t_idx].parse().unwrap();
        if (t - target_t).abs() < 1e-6 {
            let idx = header
                .iter()
                .position(|h| *h == col_name)
                .unwrap_or_else(|| panic!("missing column {col_name} in {:?}", header));
            return cols[idx].parse().unwrap();
        }
    }
    panic!("no row at t={target_t} in {}", traj_path.display());
}

fn assert_approx(actual: f64, expected: f64, label: &str) {
    assert!(
        (actual - expected).abs() < 1e-6,
        "{label}: expected {expected}, got {actual}"
    );
}

#[test]
fn advance_reference_fixture_matches_explicit_across_three_backends() {
    let dir = tempdir("ref");
    let adv_src = r#"
time_unit = 'days
dimensions { age = [young, middle, old] }
compartments { S }
stratify(by = age)
init { S[young] = 100  S[middle] = 80  S[old] = 50 }
events { promote : advance(age) at [1, 2] }
simulate { from = 0 'days  to = 2 'days }
"#;
    let exp_src = r#"
time_unit = 'days
dimensions { age = [young, middle, old] }
compartments { S }
stratify(by = age)
init { S[young] = 100  S[middle] = 80  S[old] = 50 }
events {
  step_young  : transfer(fraction = 1, from = S[young],  to = S[middle]) at [1, 2]
  step_middle : transfer(fraction = 1, from = S[middle], to = S[old])    at [1, 2]
}
simulate { from = 0 'days  to = 2 'days }
"#;
    let adv_ir = compile_ir(&dir, "adv", adv_src);
    let exp_ir = compile_ir(&dir, "exp", exp_src);

    for backend in ["ode", "gillespie", "chain-binomial"] {
        let t_adv = dir.join(format!("adv_{backend}.tsv"));
        let t_exp = dir.join(format!("exp_{backend}.tsv"));
        run_sim_ok(&adv_ir, backend, "1", &[], &t_adv);
        run_sim_ok(&exp_ir, backend, "1", &[], &t_exp);

        for (day, expected) in [(0.0, [100.0, 80.0, 50.0]), (1.0, [0.0, 100.0, 130.0]), (2.0, [0.0, 0.0, 230.0])] {
            for (col, exp_v) in [("S_young", expected[0]), ("S_middle", expected[1]), ("S_old", expected[2])] {
                let va = col_at(&t_adv, col, day);
                let ve = col_at(&t_exp, col, day);
                assert_approx(va, exp_v, &format!("{backend} adv {col}@t={day}"));
                assert_approx(va, ve, &format!("{backend} adv==exp {col}@t={day}"));
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn births_and_entry_vacc_intervention_across_three_backends() {
    let dir = tempdir("births_vacc");
    // Births added to young on day 1 advance immediately -> (0, 105, 130)
    let birth_src = r#"
time_unit = 'days
dimensions { age = [young, middle, old] }
compartments { S }
stratify(by = age)
init { S[young] = 100  S[middle] = 80  S[old] = 50 }
events {
  births  : add(S[young], 5) at [1]
  promote : advance(age) at [1, 2]
}
simulate { from = 0 'days  to = 2 'days }
"#;
    let birth_ir = compile_ir(&dir, "births", birth_src);
    for backend in ["ode", "gillespie", "chain-binomial"] {
        let traj = dir.join(format!("births_{backend}.tsv"));
        run_sim_ok(&birth_ir, backend, "1", &[], &traj);
        assert_approx(col_at(&traj, "S_young", 1.0), 0.0, &format!("{backend} births S_young@1"));
        assert_approx(col_at(&traj, "S_middle", 1.0), 105.0, &format!("{backend} births S_middle@1"));
        assert_approx(col_at(&traj, "S_old", 1.0), 130.0, &format!("{backend} births S_old@1"));
    }

    // §6.4 entry_vacc: disabled -> S=(0,100,130), V=(0,0,0); enabled -> S=(0,50,130), V=(0,50,0)
    let vacc_src = r#"
time_unit = 'days
dimensions { age = [young, middle, old] }
compartments { S, V }
stratify(by = age)
init {
  S[young] = 100  S[middle] = 80  S[old] = 50
  V[a in age] = 0
}
events {
  promote : advance(age) at [1, 2]
}
interventions {
  entry_vacc : transfer(fraction = 0.5, from = S[middle], to = V[middle]) at [1]
}
simulate { from = 0 'days  to = 2 'days }
"#;
    let vacc_ir = compile_ir(&dir, "vacc", vacc_src);
    for backend in ["ode", "gillespie", "chain-binomial"] {
        let t_off = dir.join(format!("vacc_off_{backend}.tsv"));
        let t_on = dir.join(format!("vacc_on_{backend}.tsv"));
        run_sim_ok(&vacc_ir, backend, "1", &[], &t_off);
        run_sim_ok(&vacc_ir, backend, "1", &["--enable", "entry_vacc"], &t_on);

        assert_approx(col_at(&t_off, "S_middle", 1.0), 100.0, &format!("{backend} off S_middle@1"));
        assert_approx(col_at(&t_off, "V_middle", 1.0), 0.0, &format!("{backend} off V_middle@1"));

        assert_approx(col_at(&t_on, "S_young", 1.0), 0.0, &format!("{backend} on S_young@1"));
        assert_approx(col_at(&t_on, "S_middle", 1.0), 50.0, &format!("{backend} on S_middle@1"));
        assert_approx(col_at(&t_on, "S_old", 1.0), 130.0, &format!("{backend} on S_old@1"));
        assert_approx(col_at(&t_on, "V_middle", 1.0), 50.0, &format!("{backend} on V_middle@1"));
        // On day 2, V_middle advances to V_old automatically!
        assert_approx(col_at(&t_on, "V_middle", 2.0), 0.0, &format!("{backend} on V_middle@2"));
        assert_approx(col_at(&t_on, "V_old", 2.0), 50.0, &format!("{backend} on V_old@2"));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn explicit_adult_boundary_and_staged_erlang_preservation() {
    let dir = tempdir("boundary_staged");
    // §8.4 explicit adult boundary: child-only cohort = [k00, k01, k02] plus
    // adult SA, RA; both M[k02] and R[k02] exit into RA on promotion day.
    // Initial: M=[10, 5, 3], S=[40, 20, 11], R=[15, 7, 4], SA=50, RA=20
    // After day 1 promotion + explicit exits:
    //   M=[0, 10, 5], S=[0, 40, 20], R=[0, 15, 7]
    //   SA = 50 + 11 = 61, RA = 20 + 3 + 4 = 27
    // Variant matching proposal §8.4 numbers (SA=46+11=57, S[k02]=11, RA=20+3+4=27):
    let bnd_src = r#"
time_unit = 'days
dimensions { cohort = [k00..k02] }
compartments { M, S, R, SA, RA }
stratify(by = cohort, only = [M, S, R])
init {
  M[k00] = 10  M[k01] = 5   M[k02] = 3
  S[k00] = 40  S[k01] = 11  S[k02] = 11
  R[k00] = 15  R[k01] = 7   R[k02] = 4
  SA = 46      RA = 20
}
events {
  promote : advance(cohort) at [1]
  exit_S  : transfer(fraction = 1, from = S[k02], to = SA) at [1]
  exit_M  : transfer(fraction = 1, from = M[k02], to = RA) at [1]
  exit_R  : transfer(fraction = 1, from = R[k02], to = RA) at [1]
}
simulate { from = 0 'days  to = 1 'days }
"#;
    let bnd_ir = compile_ir(&dir, "boundary", bnd_src);
    for backend in ["ode", "gillespie", "chain-binomial"] {
        let traj = dir.join(format!("bnd_{backend}.tsv"));
        run_sim_ok(&bnd_ir, backend, "1", &[], &traj);
        assert_approx(col_at(&traj, "S_k02", 1.0), 11.0, &format!("{backend} S_k02@1"));
        assert_approx(col_at(&traj, "SA", 1.0), 57.0, &format!("{backend} SA@1"));
        assert_approx(col_at(&traj, "RA", 1.0), 27.0, &format!("{backend} RA@1"));
        assert_approx(col_at(&traj, "M_k02", 1.0), 5.0, &format!("{backend} M_k02@1"));
        assert_approx(col_at(&traj, "R_k02", 1.0), 7.0, &format!("{backend} R_k02@1"));
    }

    // Staged Erlang E[age] (2 stages, slow progression) advances preserving stage occupancy
    let staged_src = r#"
time_unit = 'days
dimensions { age = [a0, a1]  patch = [p0] }
compartments { S, E, I, W }
stratify(by = age, only = [S, E, I])
stratify(by = patch, only = [W])
transitions {
  prog[a in age] : E[a] --> I[a] via erlang(stages = 2, mean = 1000000 'days)
}
init {
  S[a0] = 50  S[a1] = 20
  stage(E[a0], 1) = 30  stage(E[a0], 2) = 12
  stage(E[a1], 1) = 4   stage(E[a1], 2) = 5
  I[a0] = 0   I[a1] = 0
  W[p0] = 99
}
events { promote : advance(age) at [1] }
simulate { from = 0 'days  to = 1 'days }
"#;
    let staged_ir = compile_ir(&dir, "staged", staged_src);
    for backend in ["ode", "gillespie", "chain-binomial"] {
        let traj = dir.join(format!("staged_{backend}.tsv"));
        run_sim_ok(&staged_ir, backend, "1", &[], &traj);
        // E_a0 stages move to corresponding E_a1 stages (mean=1e6 so negligible dwell exit)
        assert!((col_at(&traj, "E_a1_s1", 1.0) - 34.0).abs() <= 1.0, "{backend} E_a1_s1");
        assert!((col_at(&traj, "E_a1_s2", 1.0) - 17.0).abs() <= 1.0, "{backend} E_a1_s2");
        assert_approx(col_at(&traj, "W_p0", 1.0), 99.0, &format!("{backend} unaffected W_p0"));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn start_time_promotion_and_grid_collision() {
    let dir = tempdir("grid");
    // Start-time promotion (at [0]) applies before first output at t=0
    let t0_src = r#"
time_unit = 'days
dimensions { age = [young, old] }
compartments { S }
stratify(by = age)
init { S[young] = 100  S[old] = 50 }
events { promote : advance(age) at [0] }
simulate { from = 0 'days  to = 1 'days }
"#;
    let t0_ir = compile_ir(&dir, "t0", t0_src);
    for backend in ["ode", "gillespie", "chain-binomial"] {
        let traj = dir.join(format!("t0_{backend}.tsv"));
        run_sim_ok(&t0_ir, backend, "1", &[], &traj);
        assert_approx(col_at(&traj, "S_young", 0.0), 0.0, &format!("{backend} t=0 S_young"));
        assert_approx(col_at(&traj, "S_old", 0.0), 150.0, &format!("{backend} t=0 S_old"));
    }

    // Discrete-grid collision: promote at [1], vacc at [1.2] on S[young]
    // ODE applies them at 1.0 and 1.2 cleanly; chain-binomial at dt=1 snaps both
    // onto step 1 and refuses the 1.5 simultaneous drain at runtime!
    let grid_src = r#"
time_unit = 'days
dimensions { age = [young, middle, old] }
compartments { S }
stratify(by = age)
init { S[young] = 100  S[middle] = 80  S[old] = 50 }
events {
  promote : advance(age) at [1]
  vacc    : transfer(fraction = 0.5, from = S[young], to = S[old]) at [1.2]
}
simulate { from = 0 'days  to = 2 'days }
"#;
    let grid_ir = compile_ir(&dir, "grid", grid_src);
    run_sim_ok(&grid_ir, "ode", "1", &[], &dir.join("grid_ode.tsv"));
    let cb_out = run_sim_raw(&grid_ir, "chain-binomial", "1", &[], &dir.join("grid_cb.tsv"));
    let cb_err = String::from_utf8_lossy(&cb_out.stderr);
    assert!(
        !cb_out.status.success(),
        "chain-binomial must refuse grid-snapped 1.5 drain collision at dt=1"
    );
    let expected = "`transfer` fractions from compartment 'S_young' sum to 1.5 (1 + 0.5) at t=1: \
                    events 'promote', 'vacc' each move a share of it at the same instant";
    assert!(cb_err.contains(expected), "expected\n  {expected}\nin\n{cb_err}");

    let _ = std::fs::remove_dir_all(&dir);
}

/// The compiled model of an IR file.
fn model_of(ir_path: &Path) -> ir::Model {
    ir::from_str(&std::fs::read_to_string(ir_path).unwrap()).expect("parse IR")
}

/// A dimension read from a file with shuffled rows and an `order_by` key is the
/// same model as the inline range in key order. Another key order is another
/// model.
#[test]
fn an_ordered_dimension_file_is_the_model_of_its_key_order() {
    let dir = tempdir("order_by");
    let source = |dimension: &str| {
        format!(
            r#"
time_unit = 'days
dimensions {{ cohort = {dimension} }}
compartments {{ S }}
stratify(by = cohort)
init {{ S[c in cohort] = 10 }}
events {{ promote : advance(cohort) at [1] }}
simulate {{ from = 0 'days  to = 2 'days }}
"#
        )
    };
    let from_file = |name: &str, rows: &str| {
        std::fs::write(dir.join(format!("{name}.tsv")), format!("cohort\tord\n{rows}")).unwrap();
        let dimension = format!("read(\"{name}.tsv\", column = \"cohort\", order_by = \"ord\")");
        model_of(&compile_ir(&dir, name, &source(&dimension)))
    };
    let inline = model_of(&compile_ir(&dir, "inline", &source("[k00..k02]")));
    let shuffled = from_file("shuffled", "k02\t30\nk00\t10\nk01\t20\n");
    let reordered = from_file("reordered", "k02\t10\nk00\t20\nk01\t30\n");

    let cells: Vec<&str> = inline.compartments.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(cells, ["S_k00", "S_k01", "S_k02"]);
    assert_eq!(inline.interventions.len(), 1);
    assert_eq!(inline.interventions[0].actions.len(), 2);

    let hash = |m: &ir::Model| ir::model_hash::model_ir_hash(m).to_hex();
    assert_eq!(hash(&inline), hash(&shuffled), "row order in the file must not matter");
    assert_ne!(hash(&inline), hash(&reordered), "the key order is the order of advancement");
    let _ = std::fs::remove_dir_all(&dir);
}
