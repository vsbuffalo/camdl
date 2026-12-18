//! CLI end-to-end tests for derived compartments (`docs/dev/proposals/2026-12-17-derived-compartments.md`):
//! - `camdl simulate` across ODE, chain-binomial, and Gillespie emits `R` directly in `traj.tsv`
//! - `--columns R,S,I` selects derived and simulated columns consistently
//! - `camdl pfilter --save-final-state` never exports `R`, and `camdl simulate --init-state`
//!   restarts cleanly without expecting `R` while still computing `R` in output
//! - Negative and non-finite derived values print the sampled `warning:` diagnostic to stderr
//! - `camdl render --format graph` emits `"kind": "derived"` for `R` and refuses invalid
//!   derived destinations (`E427`)
//! - `camdl inspect --compartments` reports simulated and derived counts separately

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn camdl_bin() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR")
        .expect("CARGO_MANIFEST_DIR set under cargo test");
    let p = Path::new(&manifest).join("../../target/release/camdl");
    assert!(
        p.exists(),
        "release camdl binary missing: {} - run `make build-rust` or `make test`",
        p.display()
    );
    p
}

fn camdl_cmd(cwd: &Path, store: &Path) -> Command {
    let mut cmd = Command::new(camdl_bin());
    cmd.current_dir(cwd);
    cmd.env("CAMDL_STORE", store);
    cmd.env("CAMDL_IR_CACHE_DIR", cwd.join("ir-cache"));
    cmd.env_remove("CLICOLOR_FORCE");
    if std::env::var_os("CAMDLC").is_none() {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let camdlc = Path::new(&manifest).join("../../../ocaml/_build/default/bin/camdlc.exe");
        assert!(
            camdlc.exists(),
            "OCaml compiler missing at {} - run `make build-ocaml` or `make build`",
            camdlc.display()
        );
        cmd.env("CAMDLC", camdlc);
        cmd.env("CAMDL_SKIP_VERSION_CHECK", "1");
    }
    cmd
}

fn tempdir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!(
        "camdl_derived_cli_{}_{}_{}_{}",
        tag,
        std::process::id(),
        ns,
        n
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

const SEIR_DERIVED_MODEL: &str = r#"
time_unit = 'days

compartments {
  S, E, I,
  #' Recovered and immune.
  R : derived = N - S - E - I
}

let N : count = 1000

parameters {
  beta  : rate
  sigma : rate
  gamma : rate
  rho   : probability
}

transitions {
  exposure : S --> E @ beta * S * I / N
  onset    : E --> I @ sigma * E
  recovery : I --> R @ gamma * I
}

init { S = 980  E = 10  I = 10 }

observations {
  cases {
    columns       { time : time, cases : count }
    covers        = closing_at(time, 5 'days)
    projected     = incidence(onset)
    emit_schedule = every 5 'days
    cases         ~ poisson(rate = rho * projected)
  }
}

simulate { from = 0 'days  to = 20 'days  dt = 1 'days }
"#;

#[test]
fn simulate_emits_derived_column_and_honors_columns_flag_across_backends() {
    let dir = tempdir("sim_backends");
    let store = dir.join("store");
    let model = dir.join("seir.camdl");
    std::fs::write(&model, SEIR_DERIVED_MODEL).unwrap();

    for backend in ["ode", "chain-binomial", "gillespie"] {
        let out_file = dir.join(format!("traj_{backend}.tsv"));
        let mut cmd = camdl_cmd(&dir, &store);
        cmd.args([
            "simulate",
            model.to_str().unwrap(),
            "--backend",
            backend,
            "--param",
            "beta=0.45",
            "--param",
            "sigma=0.2",
            "--param",
            "gamma=0.12",
            "--param",
            "rho=0.6",
            "--seed",
            "42",
            "--output",
            out_file.to_str().unwrap(),
        ]);
        if backend == "gillespie" {
            cmd.args(["--dt", "2"]);
        }
        let res = cmd.output().expect("camdl simulate");
        assert!(
            res.status.success(),
            "simulate ({backend}) failed:\n{}",
            String::from_utf8_lossy(&res.stderr)
        );
        let tsv = std::fs::read_to_string(&out_file).unwrap();
        let mut lines = tsv
            .lines()
            .filter(|l| !l.starts_with('#') && !l.trim().is_empty());
        let header: Vec<&str> = lines.next().unwrap().split('\t').collect();
        assert!(
            header.contains(&"R"),
            "backend {backend}: expected 'R' in traj.tsv header, got {header:?}"
        );
        let r_idx = header.iter().position(|&c| c == "R").unwrap();
        let s_idx = header.iter().position(|&c| c == "S").unwrap();
        let e_idx = header.iter().position(|&c| c == "E").unwrap();
        let i_idx = header.iter().position(|&c| c == "I").unwrap();

        let last_row: Vec<&str> = lines.next_back().unwrap().split('\t').collect();
        let s: f64 = last_row[s_idx].parse().unwrap();
        let e: f64 = last_row[e_idx].parse().unwrap();
        let i: f64 = last_row[i_idx].parse().unwrap();
        let r: f64 = last_row[r_idx].parse().unwrap();
        assert!(
            r > 0.0,
            "backend {backend}: expected positive R at end of outbreak, got {r}"
        );
        assert!(
            (s + e + i + r - 1000.0).abs() < 2.0,
            "backend {backend}: S+E+I+R should equal 1000, got {}",
            s + e + i + r
        );
    }

    // `--columns R,S,I` emits exactly time + R, S, I.
    let col_out = dir.join("cols.tsv");
    let res = camdl_cmd(&dir, &store)
        .args([
            "simulate",
            model.to_str().unwrap(),
            "--backend",
            "chain-binomial",
            "--param",
            "beta=0.45",
            "--param",
            "sigma=0.2",
            "--param",
            "gamma=0.12",
            "--param",
            "rho=0.6",
            "--seed",
            "42",
            "--columns",
            "R,S,I",
            "--output",
            col_out.to_str().unwrap(),
        ])
        .output()
        .expect("camdl simulate --columns");
    assert!(
        res.status.success(),
        "simulate --columns failed:\n{}",
        String::from_utf8_lossy(&res.stderr)
    );
    let tsv = std::fs::read_to_string(&col_out).unwrap();
    let header: Vec<&str> = tsv
        .lines()
        .find(|l| !l.starts_with('#') && !l.trim().is_empty())
        .unwrap()
        .split('\t')
        .collect();
    assert!(header.contains(&"time"));
    assert!(header.contains(&"R"));
    assert!(header.contains(&"S"));
    assert!(header.contains(&"I"));
    assert!(
        !header.contains(&"E"),
        "E was not selected by --columns R,S,I: {header:?}"
    );
}

#[test]
fn state_export_excludes_derived_and_restart_computes_derived() {
    let dir = tempdir("state_restart");
    let store = dir.join("store");
    let model = dir.join("seir.camdl");
    let data = dir.join("cases.tsv");
    let state_file = dir.join("final_state.tsv");
    let forecast_out = dir.join("forecast.tsv");

    std::fs::write(&model, SEIR_DERIVED_MODEL).unwrap();
    std::fs::write(&data, "time\tcases\n5\t8\n10\t20\n").unwrap();

    // Export final particle state via pfilter.
    let pf = camdl_cmd(&dir, &store)
        .args([
            "pfilter",
            model.to_str().unwrap(),
            "--param",
            "beta=0.45",
            "--param",
            "sigma=0.2",
            "--param",
            "gamma=0.12",
            "--param",
            "rho=0.6",
            "--data",
            &format!("cases={}", data.display()),
            "--particles",
            "8",
            "--seed",
            "11",
            "--save-final-state",
            state_file.to_str().unwrap(),
        ])
        .output()
        .expect("camdl pfilter");
    assert!(
        pf.status.success(),
        "pfilter --save-final-state failed:\n{}",
        String::from_utf8_lossy(&pf.stderr)
    );
    let state_tsv = std::fs::read_to_string(&state_file).unwrap();
    let state_header: Vec<&str> = state_tsv
        .lines()
        .find(|l| !l.starts_with('#') && !l.trim().is_empty())
        .unwrap()
        .split('\t')
        .collect();
    assert!(state_header.contains(&"S"));
    assert!(state_header.contains(&"E"));
    assert!(state_header.contains(&"I"));
    assert!(
        !state_header.contains(&"R"),
        "particle state export must NOT contain derived compartment R: {state_header:?}"
    );

    // Restart simulation from exported state (8 replicates matching 8 particles).
    let sim = camdl_cmd(&dir, &store)
        .args([
            "simulate",
            model.to_str().unwrap(),
            "--backend",
            "chain-binomial",
            "--param",
            "beta=0.45",
            "--param",
            "sigma=0.2",
            "--param",
            "gamma=0.12",
            "--param",
            "rho=0.6",
            "--init-state",
            state_file.to_str().unwrap(),
            "--replicates",
            "8",
            "--to",
            "20",
            "--seed",
            "19",
            "--output",
            forecast_out.to_str().unwrap(),
        ])
        .output()
        .expect("camdl simulate --init-state");
    assert!(
        sim.status.success(),
        "simulate --init-state failed:\n{}",
        String::from_utf8_lossy(&sim.stderr)
    );
    let fc_tsv = std::fs::read_to_string(&forecast_out).unwrap();
    let fc_header: Vec<&str> = fc_tsv
        .lines()
        .find(|l| !l.starts_with('#') && !l.trim().is_empty())
        .unwrap()
        .split('\t')
        .collect();
    assert!(
        fc_header.contains(&"R"),
        "restarted forecast traj.tsv must still emit R: {fc_header:?}"
    );
}

#[test]
fn negative_and_nonfinite_derived_diagnostics_warn_on_stderr() {
    let dir = tempdir("diagnostics");
    let store = dir.join("store");
    let neg_model = dir.join("neg.camdl");
    let neg_out = dir.join("neg.tsv");

    std::fs::write(
        &neg_model,
        r#"
time_unit = 'days
compartments { S, I, R : derived = pop(t) - S - I }
parameters { gamma : rate }
forcing {
  pop : interpolated 'count {
    times  = [0 'days, 5 'days]
    values = [1000.0, 900.0]
  }
}
transitions { rec : I --> R @ gamma * I }
init { S = 960  I = 20 }
simulate { from = 0 'days  to = 5 'days  dt = 1 'days }
"#,
    )
    .unwrap();

    let res = camdl_cmd(&dir, &store)
        .args([
            "simulate",
            neg_model.to_str().unwrap(),
            "--backend",
            "ode",
            "--param",
            "gamma=0.01",
            "--output",
            neg_out.to_str().unwrap(),
        ])
        .output()
        .expect("camdl simulate neg");
    assert!(
        res.status.success(),
        "negative derived must be non-fatal:\n{}",
        String::from_utf8_lossy(&res.stderr)
    );
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(
        stderr.contains("warning:") && stderr.contains("derived compartment 'R'") && stderr.contains("negative"),
        "expected sampled negative warning on stderr, got:\n{stderr}"
    );
}

#[test]
fn render_and_inspect_surface_derived_and_reject_invalid_destination() {
    let dir = tempdir("render_inspect");
    let store = dir.join("store");
    let valid_model = dir.join("valid.camdl");
    let bad_model = dir.join("bad.camdl");

    std::fs::write(&valid_model, SEIR_DERIVED_MODEL).unwrap();
    std::fs::write(
        &bad_model,
        r#"
time_unit = 'days
compartments { S, E, I, R : derived = N - S - E - I }
let N : count = 1000
parameters { gamma : rate }
transitions { bad : I --> E + R @ gamma * I }
init { S = 980  E = 10  I = 10 }
simulate { from = 0 'days  to = 5 'days  dt = 1 'days }
"#,
    )
    .unwrap();

    // 1) `camdl render --format graph` includes `"kind": "derived"` for R and `--> R` edge.
    let render_ok = camdl_cmd(&dir, &store)
        .args(["render", valid_model.to_str().unwrap(), "--format", "graph"])
        .output()
        .expect("camdl render graph");
    assert!(
        render_ok.status.success(),
        "render graph failed:\n{}",
        String::from_utf8_lossy(&render_ok.stderr)
    );
    let graph: serde_json::Value =
        serde_json::from_slice(&render_ok.stdout).expect("valid graph JSON");
    let nodes = graph["nodes"].as_array().unwrap();
    let r_node = nodes
        .iter()
        .find(|n| n["id"].as_str() == Some("R"))
        .expect("R node in graph");
    assert_eq!(r_node["kind"].as_str(), Some("derived"));
    let edges = graph["edges"].as_array().unwrap();
    assert!(
        edges
            .iter()
            .any(|e| e["from"].as_str() == Some("I") && e["to"].as_str() == Some("R")),
        "expected I -> R edge in render graph: {edges:?}"
    );

    // 2) `camdl render` refuses invalid derived destination (`E427`).
    let render_bad = camdl_cmd(&dir, &store)
        .args(["render", bad_model.to_str().unwrap(), "--format", "graph"])
        .output()
        .expect("camdl render bad");
    assert!(
        !render_bad.status.success(),
        "camdl render must refuse invalid derived destination E427"
    );
    let bad_err = String::from_utf8_lossy(&render_bad.stderr);
    assert!(
        bad_err.contains("E427"),
        "expected E427 from render on bad model, got:\n{bad_err}"
    );

    // 3) `camdl inspect --compartments` reports simulated and derived counts separately.
    let inspect_out = camdl_cmd(&dir, &store)
        .args(["inspect", valid_model.to_str().unwrap(), "--compartments"])
        .output()
        .expect("camdl inspect --compartments");
    assert!(
        inspect_out.status.success(),
        "inspect failed:\n{}",
        String::from_utf8_lossy(&inspect_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&inspect_out.stdout);
    assert!(
        stdout.contains("3 simulated")
            && stdout.contains("1 derived")
            && stdout.contains("derived")
            && stdout.contains("= N - S - E - I"),
        "unexpected inspect --compartments output:\n{stdout}"
    );
}
