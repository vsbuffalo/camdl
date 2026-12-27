//! `camdl predict` on the run store, checked by running the release binary:
//! every declared input against its class (`store::check_input_classes`),
//! and the bytes each prediction computes against pins.
//!
//! The binary is `rust/target/release/camdl` and the compiler
//! `ocaml/_build/default/bin/camdlc.exe`, both built by `make build` from the
//! source this test was built from. A store holding two PMMH runs of one
//! problem, `@fit` (seed 1) and `@other` (seed 2), is made once; every run
//! starts from a copy of it, in a fresh copy of the fixture files, so the
//! relative paths `crate::input_fixtures` returns name them.

// The harness's `run` returns the store's own error, as `InputHarness::run`
// requires.
#![allow(clippy::result_large_err)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

use store::{Artifact, Class, ClassFailure, FieldInfo, InputHarness, Inputs, Key, Observed, ObservedResult};

use crate::args::PredictInvocation;
use crate::test_support::Pins;
use crate::input_fixtures::{predict_base, predict_fixed_base, predict_from};

const FORECAST: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/forecast");

/// The fixture model: the forecast tests' survey model, with an
/// intervention `vax` that moves half of S to R on day 30, a scenario
/// enabling it, and one quantity.
fn model() -> String {
    let survey = std::fs::read_to_string(Path::new(FORECAST).join("survey_sir.camdl")).unwrap();
    format!(
        "{survey}\ninterventions {{\n  vax : transfer(fraction = 0.5, from = S, to = R) at [30]\n}}\n\n\
         scenarios {{\n  vax {{ enable = [vax] }}\n}}\n\nquantities {{\n  peak_I = max(I)\n}}\n"
    )
}

/// A PMMH fit of the three streams, the rows after day 24 held out.
const FIT: &str = r#"[model]
camdl = "model.camdl"

[data]
holdout_after = 24.0

[data.observations]
daily_cases = "daily_cases.tsv"
weekly_cases = "weekly_cases.tsv"
survey = "survey.tsv"

[estimate]
beta = { bounds = [0.2, 1.0], start = 0.5 }

[fixed]
gamma = 0.25
rho   = 0.5
k     = 10.0
N0    = 1000
I0    = 5

[method]
algorithm = "pmmh"
backend = "chain_binomial"
chains = 2
particles = 50
iterations = 30
burn_in = 10
thin = 1
"#;

/// The fixture model with an infection rate whose parameter-only factor,
/// `beta * exp(-0.01 * k)`, loop-invariant code motion hoists, so a compile
/// with it and one without it are different IR.
fn hoisted_model() -> String {
    let m = model();
    let hoisted = m.replace("beta * S * I / N", "beta * exp(-0.01 * k) * S * I / N");
    assert_ne!(m, hoisted, "the fixture's infection rate moved");
    hoisted
}

/// A two-patch SIR model whose infection rate reads an external weight
/// table `w`, for the check of `--table`.
const PATCH: &str = r#"
time_unit = 'days
dimensions { patch = [p0, p1] }
compartments { S, I, R }
stratify(by = patch)
parameters { beta : rate in [0.01, 2.0]  gamma : rate in [0.01, 1.0]  rho : probability in [0.05, 0.95] }
tables {
  w[patch]                  : positive = external("w")
  W[from: patch, to: patch] : real     = [[0.0, 0.5],
                                          [0.5, 0.0]]
}
let N[l in patch] = S[l] + I[l] + R[l]
transitions {
  infection[l in patch] : S[l] --> I[l] @ beta * w[l] * S[l] * sum(q in patch, W[l, q] * I[q] / N[q])
  recovery[l in patch]  : I[l] --> R[l] @ gamma * I[l]
}
init {
  S[p0] = 990  I[p0] = 10
  S[p1] = 1000  I[p1] = 5
}
observations {
  cases {
    columns       { time : time, cases : count }
    covers        = closing_at(time, 1 'days)
    projected     = sum(l in patch, incidence(infection[l]))
    emit_schedule = every 1 'days
    cases         ~ poisson(rate = rho * projected + 0.5)
  }
}
simulate { from = 0 'days  to = 10 'days }
"#;

/// The fixture model with its infection rate scaled by `pop`, a forcing read
/// linearly from a table with rows to day 63, and by `week`, a periodic
/// forcing.
fn forced_model() -> String {
    let m = model();
    let forced = m.replace("beta * S * I / N", "beta * pop * week * S * I / N").replace(
        "transitions {",
        "forcing {\n  pop : interpolated 'ratio {\n    times  = [0 'days, 20 'days, 30 'days, 63 'days]\n    \
         values = [1.0, 1.2, 0.7, 1.0]\n    method = linear\n  }\n  week : periodic 'ratio {\n    \
         period = 7 'days\n    values = [1.0, 0.9]\n  }\n}\n\ntransitions {",
    );
    assert!(forced.contains("beta * pop * week") && forced.contains("forcing {"), "the fixture's infection rate moved");
    forced
}

/// The forced fixture model with `pop` a step table through rows at days −10,
/// 20, 40 and 63, read at `t − tau` for a parameter `tau : duration`, which
/// the point `point_lagged.toml` sets to 5 days. The first row is before day
/// 0 so that the run's start, which reads the table at −5, is inside it.
fn lagged_model() -> String {
    let m = forced_model();
    let lagged = m
        .replace("[0 'days, 20 'days, 30 'days, 63 'days]", "[-10 'days, 20 'days, 40 'days, 63 'days]")
        .replace("    method = linear\n  }", "    method = constant\n    lag    = tau\n  }")
        .replace("  I0    : count\n", "  I0    : count\n  tau   : duration\n");
    assert!(lagged.contains("lag    = tau") && lagged.contains("tau   : duration") && lagged.contains("40 'days"),
        "the forced fixture moved");
    lagged
}

/// The point the fixture model is predicted at, `@fit`'s fixed values with
/// `beta` at 0.5.
const POINT: &str = "beta = 0.5\ngamma = 0.25\nrho = 0.5\nk = 10.0\nN0 = 1000\nI0 = 5\n";

/// The files of the fixed-point predictions: two points of the fixture
/// model, the daily rows `@fit` held out, one file holding the daily
/// cases and the survey (for `--obs`), and the patch model with its data,
/// point and two weight tables.
fn fixed_point_files() -> Vec<(&'static str, String)> {
    let daily = std::fs::read_to_string(Path::new(FORECAST).join("daily_cases.tsv")).unwrap();
    // The daily rows after `@fit`'s training rows, which end at day 24.
    let held_out: String = daily
        .lines()
        .enumerate()
        .filter(|(i, l)| *i == 0 || l.split_once('\t').is_some_and(|(t, _)| t.parse::<u32>().unwrap() > 24))
        .map(|(_, l)| format!("{l}\n"))
        .collect();
    let mixed = (1..=28).fold("time\tdaily_cases\tpositives\ttested\n".to_string(), |s, t| {
        s + &format!("{t}\t{}\t{}\t40\n", 2 + t % 5, t % 7)
    });
    vec![
        ("point.toml", POINT.to_string()),
        ("point2.toml", POINT.replace("beta = 0.5", "beta = 0.55")),
        ("daily_cases_held_out.tsv", held_out),
        ("mixed.tsv", mixed),
        ("patch.camdl", PATCH.to_string()),
        ("forced.camdl", forced_model()),
        ("lagged.camdl", lagged_model()),
        ("fit_forced.toml", FIT.replace("model.camdl", "forced.camdl")),
        ("point_lagged.toml", format!("{POINT}tau = 5.0\n")),
        ("patch.toml", "beta = 0.4\ngamma = 0.2\nrho = 0.5\n".into()),
        ("patch_cases.tsv", (1..=10).fold("time\tcases\n".to_string(), |s, t| s + &format!("{t}\t{}\n", 2 + t))),
        ("w1.tsv", "patch\tw\np0\t1.0\np1\t0.5\n".into()),
        ("w2.tsv", "patch\tw\np0\t1.0\np1\t0.7\n".into()),
    ]
}

/// The binaries under test, the fixture directory, and the store holding
/// `@fit` and `@other`, `@hoisted`, a fit of [`hoisted_model`], `@ode`, an
/// MH fit on the ODE backend, and `@pgas`, a PGAS fit of `@fit`'s problem
/// holding 220 draws, more than a filter forecast takes by default,
/// made once.
struct Fixture {
    camdl: PathBuf,
    camdlc: PathBuf,
    dir: PathBuf,
    store: PathBuf,
}

fn fixture() -> &'static Fixture {
    static FX: OnceLock<Fixture> = OnceLock::new();
    FX.get_or_init(|| {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let camdl = manifest.join("../../target/release/camdl");
        let camdlc = manifest.join("../../../ocaml/_build/default/bin/camdlc.exe");
        assert!(camdl.exists(), "release camdl missing: {} — run `make build`", camdl.display());
        assert!(camdlc.exists(), "camdlc missing: {} — run `make build`", camdlc.display());
        let version = Command::new(&camdl).arg("--version").output().unwrap();
        let version = String::from_utf8_lossy(&version.stdout);
        assert!(
            version.contains(&format!("+{} ", env!("CAMDL_SOURCE_LABEL"))),
            "{} is not built from this source ({}): {version} — run `make build`",
            camdl.display(),
            env!("CAMDL_SOURCE_LABEL")
        );
        let dir = crate::test_support::unique_temp_dir("predict_command_fixture");
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["daily_cases.tsv", "weekly_cases.tsv", "survey.tsv"] {
            std::fs::copy(Path::new(FORECAST).join(f), dir.join(f)).unwrap();
        }
        std::fs::write(dir.join("model.camdl"), model()).unwrap();
        std::fs::write(dir.join("fit.toml"), FIT).unwrap();
        std::fs::write(dir.join("hoisted.camdl"), hoisted_model()).unwrap();
        std::fs::write(dir.join("fit_hoisted.toml"), FIT.replace("model.camdl", "hoisted.camdl")).unwrap();
        std::fs::write(
            dir.join("fit_ode.toml"),
            FIT.split("[method]").next().unwrap().to_string()
                + "[method]\nalgorithm = \"mh\"\nbackend = \"ode\"\nchains = 2\niterations = 40\nburn_in = 10\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("fit_pgas.toml"),
            FIT.split("[method]").next().unwrap().to_string()
                + "[method]\nalgorithm = \"pgas\"\nbackend = \"chain_binomial\"\nchains = 2\nparticles = 20\n\
                   sweeps = 120\nburn_in = 10\nthin = 1\n",
        )
        .unwrap();
        std::fs::write(dir.join("reported.camdl"), model().replace("peak_I = max(I)", "peak_R = max(R)")).unwrap();
        std::fs::write(dir.join("design.tsv"), "time\ttested\n28\t60\n35\t70\n").unwrap();
        std::fs::write(dir.join("design2.tsv"), "time\ttested\n28\t61\n35\t70\n").unwrap();
        for (name, text) in fixed_point_files() {
            std::fs::write(dir.join(name), text).unwrap();
        }
        let store = dir.join("template-store");
        let fx = Fixture { camdl, camdlc, dir, store };
        // Each run's output manifest, `fit.json` and `other.json`, is a
        // fixture file, copied into every working directory.
        for (seed, label) in [("1", "fit"), ("2", "other")] {
            let manifest = format!("{label}.json");
            let args: Vec<String> =
                ["fit", "run", "fit.toml", "--seed", seed, "--label", label, "--manifest", &manifest, "--progress", "none"]
                    .map(String::from)
                    .into();
            let out = camdl_with(&fx, &fx.dir, &fx.store, &args, &[]);
            assert!(out.status.success(), "the fixture's fit @{label}: {}", String::from_utf8_lossy(&out.stderr));
        }
        let args: Vec<String> =
            ["fit", "run", "fit_hoisted.toml", "--label", "hoisted", "--progress", "none"].map(String::from).into();
        let out = camdl_with(&fx, &fx.dir, &fx.store, &args, &[]);
        assert!(out.status.success(), "the fixture's fit @hoisted: {}", String::from_utf8_lossy(&out.stderr));
        let args: Vec<String> = ["fit", "run", "fit_ode.toml", "--label", "ode", "--progress", "none"].map(String::from).into();
        let out = camdl_with(&fx, &fx.dir, &fx.store, &args, &[]);
        assert!(out.status.success(), "the fixture's fit @ode: {}", String::from_utf8_lossy(&out.stderr));
        let args: Vec<String> = ["fit", "run", "fit_pgas.toml", "--label", "pgas", "--progress", "none"].map(String::from).into();
        let out = camdl_with(&fx, &fx.dir, &fx.store, &args, &[]);
        assert!(out.status.success(), "the fixture's fit @pgas: {}", String::from_utf8_lossy(&out.stderr));
        fx
    })
}

/// A fresh working directory holding a copy of the fixture files, and a copy
/// of the fixture's store at `root`. The copy keeps each file's times, which
/// the store checks a completed result's files against.
fn workdir(root: &Path) -> tempfile::TempDir {
    let fx = fixture();
    let d = tempfile::tempdir().unwrap();
    for e in std::fs::read_dir(&fx.dir).unwrap().flatten() {
        if e.path().is_file() {
            std::fs::copy(e.path(), d.path().join(e.file_name())).unwrap();
        }
    }
    let copied = Command::new("cp").arg("-Rp").arg(&fx.store).arg(root).output().unwrap();
    assert!(copied.status.success(), "copying the fixture's store: {}", String::from_utf8_lossy(&copied.stderr));
    d
}

/// `camdl` in `cwd`, with a cleared environment holding `PATH`, `TMPDIR`, a
/// private `HOME` and IR cache, the compiler under test, `CAMDL_STORE` and
/// `env`.
fn camdl_with(fx: &Fixture, cwd: &Path, store: &Path, args: &[String], env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(&fx.camdl);
    cmd.current_dir(cwd).env_clear();
    for k in ["PATH", "TMPDIR"] {
        if let Some(v) = std::env::var_os(k) {
            cmd.env(k, v);
        }
    }
    cmd.env("HOME", cwd.join("home"))
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .env("CAMDLC", &fx.camdlc)
        .env("CAMDL_IR_CACHE_DIR", cwd.join("ir-cache"))
        .env("CAMDL_STORE", store);
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.args(args).output().expect("spawn camdl")
}

fn camdl(cwd: &Path, store: &Path, args: &[String], env: &[(&str, &str)]) -> Output {
    camdl_with(fixture(), cwd, store, args, env)
}

/// `inv` as a command line.
fn argv(inv: &PredictInvocation) -> Vec<String> {
    let PredictInvocation { args, no_licm, no_ir_cache, verbosity: _, progress: _, no_progress: _ } = inv;
    let crate::args::PredictArgs {
        source,
        from_manifest,
        data,
        flags:
            crate::args::PredictFlags {
                forcing_extrapolation: crate::args::ForcingExtrapolationArg { allow_forcing_extrapolation },
                stream,
                scenarios,
                enable,
                disable,
                sweep,
                condition,
                horizon,
                origin,
                origins,
                parameter_update,
                design,
                design_provenance,
                covariate,
                n_draws,
                particles,
                state_source,
                replicates,
                seed,
                output,
                manifest,
                link_root,
                force,
                label,
                store,
            },
        posterior: crate::args::PosteriorFlags { by_chain, exclude_chains, chains, data_held_out, model },
        fixed_point:
            crate::args::FixedPointFlags {
                params,
                param,
                table,
                obs,
                holdout_after,
                backend,
                dt,
                integrator,
                binomial,
                allow_degenerate_rates,
                time_format,
            },
    } = args;
    let mut v: Vec<String> = vec!["predict".into()];
    v.extend(source.clone());
    let mut opt = |flag: &str, value: Option<String>| {
        if let Some(x) = value {
            v.push(flag.into());
            v.push(x);
        }
    };
    opt("--from-manifest", from_manifest.as_ref().map(|p| p.to_string_lossy().into_owned()));
    for s in stream {
        opt("--stream", Some(s.clone()));
    }
    for s in scenarios {
        opt("--scenario", Some(s.clone()));
    }
    for s in enable {
        opt("--enable", Some(s.clone()));
    }
    for s in disable {
        opt("--disable", Some(s.clone()));
    }
    for s in sweep {
        let values: Vec<String> = s.grid.expand().iter().map(f64::to_string).collect();
        opt("--sweep", Some(format!("{}={}", s.name, values.join(","))));
    }
    opt("--condition", condition.map(|c| serde_json::to_value(c).unwrap().as_str().unwrap().to_string()));
    opt("--horizon", horizon.clone());
    opt("--origin", origin.clone());
    opt("--origins", origins.clone());
    opt("--parameter-update", parameter_update.map(|p| serde_json::to_value(p).unwrap().as_str().unwrap().to_string()));
    for d in design {
        opt("--design", Some(d.clone()));
    }
    for d in design_provenance {
        opt("--design-provenance", Some(format!("{}={}", d.source, d.availability.as_str())));
    }
    for c in covariate {
        opt("--covariate", Some(format!("{}={}", c.forcing, c.statement.as_str())));
    }
    opt("--n-draws", n_draws.map(|x| x.to_string()));
    opt("--particles", particles.map(|x| x.to_string()));
    opt("--state-source", state_source.map(|x| serde_json::to_value(x).unwrap().as_str().unwrap().to_string()));
    opt("--replicates", replicates.map(|x| x.to_string()));
    opt("--seed", seed.map(|x| x.to_string()));
    opt("--exclude-chains", exclude_chains.clone());
    opt("--chains", chains.clone());
    opt("--model", model.as_ref().map(|p| p.to_string_lossy().into_owned()));
    for p in params {
        opt("--params", Some(p.to_string_lossy().into_owned()));
    }
    for p in param {
        opt("--param", Some(format!("{}={}", p.name, p.value)));
    }
    for t in table {
        opt("--table", Some(format!("{}={}", t.name, t.path.display())));
    }
    for d in data {
        opt("--data", Some(match d {
            crate::args::types::DataSpec::Single(p) => p.to_string_lossy().into_owned(),
            crate::args::types::DataSpec::Named { name, path } => format!("{name}={}", path.display()),
        }));
    }
    for d in data_held_out {
        opt("--data-held-out", Some(d.clone()));
    }
    opt("--obs", obs.clone());
    opt("-o", output.as_ref().map(|p| p.to_string_lossy().into_owned()));
    opt("--label", label.clone());
    opt("--store", store.as_ref().map(|p| p.to_string_lossy().into_owned()));
    opt("--manifest", manifest.as_ref().map(|p| p.to_string_lossy().into_owned()));
    opt("--link-root", link_root.as_ref().map(|p| p.to_string_lossy().into_owned()));
    opt("--holdout-after", holdout_after.clone());
    opt("--backend", backend.map(|b| b.as_str().to_string()));
    opt("--dt", dt.map(|x| x.to_string()));
    opt("--integrator", integrator.map(|i| serde_json::to_value(i).unwrap().as_str().unwrap().to_string()));
    opt("--binomial", binomial.map(|b| b.to_string()));
    if *time_format != crate::caltime_load::TimeFormat::Auto {
        opt("--time-format", Some(serde_json::to_value(time_format).unwrap().as_str().unwrap().to_string()));
    }
    let mut flag = |set: bool, name: &str| {
        if set {
            v.push(name.into());
        }
    };
    flag(*allow_forcing_extrapolation, "--allow-forcing-extrapolation");
    flag(*by_chain, "--by-chain");
    flag(*allow_degenerate_rates, "--allow-degenerate-rates");
    flag(*force, "--force");
    flag(*no_licm, "--no-licm");
    flag(*no_ir_cache, "--no-ir-cache");
    v.extend(["--progress".to_string(), "none".to_string()]);
    v
}

/// Every result folder under `root` with its `identity.json` and `run.json`,
/// in path order.
fn folders(root: &Path) -> Vec<(PathBuf, serde_json::Value, serde_json::Value)> {
    fn walk(dir: &Path, out: &mut Vec<(PathBuf, serde_json::Value, serde_json::Value)>) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        let mut entries: Vec<_> = entries.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for e in entries {
            let p = e.path();
            if !p.is_dir() || e.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            if p.join("identity.json").is_file() {
                let read = |f: &str| serde_json::from_slice(&std::fs::read(p.join(f)).unwrap()).unwrap();
                out.push((p.clone(), read("identity.json"), read("run.json")));
            }
            walk(&p, out);
        }
    }
    let mut out = Vec::new();
    walk(root, &mut out);
    out
}

/// Every prediction under `root`, and every data table a prediction
/// depends on: its kind, run id and result files with their digests. The
/// fit runs and their problems, which every run starts from, are left out.
fn observe(root: &Path) -> Vec<ObservedResult> {
    let mut out = Vec::new();
    for (_, id, run) in folders(root) {
        let kind = id["kind"].as_str().unwrap().to_string();
        if kind != crate::fit_store::Prediction::KIND && kind != crate::camdl_store::DataTable::KIND {
            continue;
        }
        let files = run["files"]
            .as_object()
            .unwrap()
            .iter()
            .filter(|(_, f)| f["role"] == "result")
            .map(|(n, f)| (n.clone(), Key::from_hex(f["sha256"].as_str().unwrap()).unwrap()))
            .collect();
        out.push(ObservedResult {
            content: kind == crate::camdl_store::DataTable::KIND,
            kind,
            run_id: Key::from_hex(id["run_id"].as_str().unwrap()).unwrap(),
            files,
            upstream: None,
        });
    }
    out
}

/// What a run's execution inputs did, each under `used.<field>`: from the
/// debug log of the compile layer (`camdl::util`), whether camdlc ran with
/// loop-invariant code motion off; from the IR cache directory, whether the
/// compile bypassed the cache. A compile the log reports twice with
/// different settings is recorded as both, so it matches no single value.
fn used(stderr: &str, ir_cache: &Path) -> BTreeMap<String, String> {
    let mut seen: BTreeMap<String, std::collections::BTreeSet<String>> = BTreeMap::new();
    for line in stderr.lines() {
        if let Some((_, rest)) = line.split_once("camdlc runs with loop-invariant code motion ") {
            let off = rest.split_whitespace().next() == Some("off");
            seen.entry("used.no_licm".into()).or_default().insert(off.to_string());
        }
        if let Some((_, rest)) = line.split_once("predict: --data checked under --time-format ") {
            let f = rest.split_whitespace().next().unwrap_or_default().to_lowercase();
            seen.entry("used.args.fixed_point.time_format".into()).or_default().insert(f);
        }
    }
    seen.entry("used.no_ir_cache".into())
        .or_default()
        .insert((!crate::test_support::ir_cache_filled(ir_cache)).to_string());
    seen.into_iter().map(|(k, v)| (k, v.into_iter().collect::<Vec<_>>().join(","))).collect()
}

/// The harness of `predict`'s class checks, from one base invocation.
struct Harness {
    base: PredictInvocation,
}

impl Harness {
    /// The base each field is checked from: a prediction on which the field
    /// is live. A filter's particle count is checked on the one-step band, a
    /// forecast's reach and design on a forecast.
    fn for_field(name: &str) -> Harness {
        let field = name.rsplit('.').next().unwrap();
        let base = match field {
            "particles" => predict_from(&["@fit", "--condition", "filter", "--n-draws", "4"]),
            "from_manifest" => predict_from(&["--from-manifest", "fit.json", "--condition", "none", "--n-draws", "4"]),
            "horizon" => predict_from(&["@fit", "--horizon", "2 weeks", "--stream", "daily_cases", "--n-draws", "4", "--particles", "20"]),
            "origin" => predict_from(&[
                "@fit", "--horizon", "1 weeks", "--origin", "28", "--data", "daily_cases=daily_cases.tsv", "--stream",
                "daily_cases", "--n-draws", "4", "--particles", "20",
            ]),
            "origins" => predict_from(&[
                "@fit", "--horizon", "1 weeks", "--origins", "28,30", "--data", "daily_cases=daily_cases.tsv",
                "--stream", "daily_cases", "--n-draws", "4", "--particles", "20",
            ]),
            "design" | "design_provenance" => predict_from(&[
                "@fit", "--horizon", "2 weeks", "--stream", "survey", "--design", "survey=design.tsv",
                "--design-provenance", "survey=prospective", "--n-draws", "4", "--particles", "20",
            ]),
            "covariate" => predict_from(&forced_forecast(&["--covariate", "pop=prospective"])),
            // The PGAS run's forecast from the end of its training rows, under
            // the default source and under the fit's states.
            "state_source" => predict_from(&["@pgas", "--horizon", "1 weeks", "--stream", "daily_cases", "--n-draws", "4"]),
            "replicates" => predict_from(&[
                "@pgas", "--horizon", "1 weeks", "--stream", "daily_cases", "--n-draws", "4", "--state-source", "fit",
            ]),
            _ if name.starts_with("args.fixed_point.") => match field {
                "table" => predict_from(&[
                    "patch.camdl", "--params", "patch.toml", "--table", "w=w1.tsv", "--data", "cases=patch_cases.tsv",
                    "--condition", "none", "--n-draws", "4",
                ]),
                // `--integrator` runs only on the ODE backend.
                "integrator" => predict_from(&[
                    "model.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--condition",
                    "none", "--n-draws", "4", "--backend", "ode",
                ]),
                "obs" => predict_from(&[
                    "model.camdl", "--params", "point.toml", "--data", "mixed.tsv", "--obs", "daily_cases", "--condition",
                    "none", "--n-draws", "4",
                ]),
                _ => predict_fixed_base(),
            },
            // A model file's compile is the fixed point's model.
            "no_licm" => predict_from(&[
                "hoisted.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--condition", "none",
                "--n-draws", "4",
            ]),
            _ => predict_base(),
        };
        Harness { base }
    }
}

impl InputHarness for Harness {
    type Invocation = PredictInvocation;

    fn base(&self) -> PredictInvocation {
        self.base.clone()
    }

    fn varied(&self, field: &FieldInfo) -> PredictInvocation {
        match field.class {
            Class::Identity => self.base.varied(field.name),
            Class::Export if field.name == "args.flags.output" => {
                let mut inv = self.base.clone();
                inv.args.flags.output = Some("exported".into());
                inv
            }
            Class::Export if field.name == "args.flags.manifest" => {
                let mut inv = self.base.clone();
                inv.args.flags.manifest = Some("m.json".into());
                inv
            }
            Class::Export if field.name == "args.flags.link_root" => {
                let mut inv = self.base.clone();
                inv.args.flags.link_root = Some("links".into());
                inv
            }
            class => panic!("no second value for {} ({class:?})", field.name),
        }
    }

    fn exercised(&self, field: &FieldInfo) -> (PredictInvocation, PredictInvocation) {
        match field.name.strip_prefix("args.fixed_point.") {
            Some(f) => {
                let (x, y) = <crate::args::FixedPointFlags as Inputs>::exercised(f);
                let (mut a, mut b) = (predict_fixed_base(), predict_fixed_base());
                a.args.fixed_point = x;
                b.args.fixed_point = y;
                (a, b)
            }
            None => <PredictInvocation as Inputs>::exercised(field.name),
        }
    }

    /// An execution input is used when what the run did with it ([`used`])
    /// is the value it recorded
    /// ([`crate::test_support::recorded_execution`]).
    fn shows_use(&self, field: &FieldInfo, seen: &Observed) -> bool {
        let effect = |prefix: &str| seen.effects.get(&format!("{prefix}.{}", field.name)).cloned();
        matches!((effect("recorded"), effect("used")), (Some(r), Some(u)) if r == u)
    }

    fn run(&self, invocation: &PredictInvocation, store: Option<&Path>) -> store::Result<Observed> {
        let fresh = tempfile::tempdir().unwrap();
        let root = store.map(Path::to_path_buf).unwrap_or_else(|| fresh.path().join("camdl-store"));
        let cwd = workdir(&root);
        let out = camdl(cwd.path(), &root, &argv(invocation), &[("RUST_LOG", "camdl::util=debug,camdl::fit::fixed_point=debug")]);
        if !out.status.success() {
            return Err(store::Error::Parse {
                what: format!("camdl {:?}", argv(invocation)),
                why: String::from_utf8_lossy(&out.stderr).into_owned(),
            });
        }
        let mut effects = crate::test_support::recorded_execution(&root, crate::fit_store::Prediction::KIND);
        effects.extend(used(&String::from_utf8_lossy(&out.stderr), &cwd.path().join("ir-cache")));
        // `-o DIR` copies the prediction's result files: each export names
        // the stored file it copies.
        let results = observe(&root);
        let mut exports = BTreeMap::new();
        let mut copies = BTreeMap::new();
        if let Some(dir) = &invocation.args.flags.output {
            let prediction = results
                .iter()
                .find(|r| r.kind == crate::fit_store::Prediction::KIND)
                .map(|r| r.run_id)
                .expect("a stored prediction");
            let mut stack = vec![cwd.path().join(dir)];
            while let Some(d) = stack.pop() {
                for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        stack.push(p);
                        continue;
                    }
                    let rel = p.strip_prefix(cwd.path()).unwrap().to_path_buf();
                    let file = p.strip_prefix(cwd.path().join(dir)).unwrap().to_string_lossy().into_owned();
                    exports.insert(rel.clone(), Key::digest_bytes(&std::fs::read(&p).unwrap()));
                    copies.insert(rel, store::StoredFile { run_id: prediction, file });
                }
            }
        }
        if let Some(path) = &invocation.args.flags.manifest {
            let bytes = std::fs::read(cwd.path().join(path)).unwrap_or_default();
            exports.insert(path.clone(), Key::digest_bytes(&bytes));
        }
        if let Some(links) = &invocation.args.flags.link_root {
            crate::test_support::link_exports(cwd.path(), links, &mut exports, &mut copies);
        }
        Ok(Observed { results, exports, copies, effects })
    }
}

/// The declared inputs the class check does not run, each with the reason.
const NOT_RUN: &[(&str, &str)] = &[];

/// Every declared input of `camdl predict` keeps the promise its class
/// makes.
#[test]
fn every_predict_input_keeps_its_class() {
    let fields: Vec<FieldInfo> =
        PredictInvocation::fields().iter().filter(|f| NOT_RUN.iter().all(|(n, _)| *n != f.name)).cloned().collect();
    assert_eq!(fields.len() + NOT_RUN.len(), PredictInvocation::fields().len(), "every input the check skips is declared");
    let failures: Vec<ClassFailure> = std::thread::scope(|s| {
        let chunks: Vec<Vec<FieldInfo>> = fields.chunks(fields.len().div_ceil(4)).map(<[_]>::to_vec).collect();
        let handles: Vec<_> = chunks
            .into_iter()
            .map(|chunk| {
                s.spawn(move || {
                    let mut failures = Vec::new();
                    for f in chunk {
                        let h = Harness::for_field(f.name);
                        if let Err(mut e) = store::check_input_classes(std::slice::from_ref(&f), &h) {
                            failures.append(&mut e);
                        }
                    }
                    failures
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    assert!(failures.is_empty(), "inputs that break their class:\n{failures:#?}");
}

/// Every argument clap accepts for `predict`, and every global option, is a
/// declared input; and every declared input is one clap accepts.
#[test]
fn every_predict_argument_is_declared() {
    use clap::CommandFactory;
    let cmd = crate::Cli::command();
    let sub = cmd.find_subcommand("predict").expect("the predict subcommand");
    let mut accepted: std::collections::BTreeSet<String> =
        sub.get_arguments().map(|a| a.get_id().to_string()).filter(|id| id != "help").collect();
    accepted.extend(cmd.get_arguments().map(|a| a.get_id().to_string()).filter(|id| id != "help" && id != "version"));
    let declared: std::collections::BTreeSet<String> =
        PredictInvocation::fields().iter().map(|f| f.name.rsplit('.').next().unwrap().to_string()).collect();
    assert_eq!(accepted, declared);
}

/// The forecast of the forced fixture model from a fixed point: the daily
/// cases to day 24 assimilated and two weeks of reach, with `extra`.
fn forced_forecast(extra: &[&'static str]) -> Vec<&'static str> {
    let mut line = vec![
        "forced.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--holdout-after", "24",
        "--horizon", "2 weeks", "--n-draws", "4", "--particles", "20",
    ];
    line.extend_from_slice(extra);
    line
}

/// A forecast that reads the table forcing `pop` after its origin is refused
/// with no statement, naming the forcing, the origin, the reach and the
/// table's end; a statement for the periodic forcing `week`, which needs
/// none, is refused, as is `--covariate` outside a forecast. `pop`'s rows are
/// at 0, 20, 30 and 63, and the origin, day 24, falls between two of them, so
/// its value at the origin is interpolated toward the row at 30, after the
/// origin, and `hold` is refused and not offered. Each of the other two
/// statements runs, as a prediction of its own, and `realised` labels the
/// forecast's manifest.
#[test]
fn a_forecast_reading_a_table_forcing_after_its_origin_needs_a_statement() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let run = |line: &[&str]| {
        let mut v = vec!["predict"];
        v.extend_from_slice(line);
        predict_in(cwd.path(), &root, &v)
    };
    let refused = |line: &[&str], want: &[&str]| {
        let out = run(line);
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(!out.status.success(), "{line:?} ran:\n{err}");
        for w in want {
            assert!(err.contains(w), "{line:?}: missing {w:?} in:\n{err}");
        }
        assert!(predictions(&root).is_empty(), "{line:?}: nothing is stored");
    };
    refused(&forced_forecast(&[]), &[
        "forcing `pop` is read after the forecast origin and nothing says how.",
        "origin t = 24, reach 14 days (to t = 38); its table has rows to t = 63.",
        "--covariate pop=prospective",
        "--covariate pop=realised",
        "(`hold` is not offered: its value at the origin, which hold carries forward, is interpolated toward its row at t = 30, after the origin.)",
    ]);
    refused(&forced_forecast(&["--covariate", "pop=hold"]), &[
        "--covariate pop=hold: forcing `pop` cannot be held: its value at the origin",
    ]);
    refused(&forced_forecast(&["--covariate", "pop=prospective", "--covariate", "week=hold"]), &[
        "forcing `week` needs no statement",
    ]);
    refused(
        &["forced.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--condition", "none",
          "--n-draws", "4", "--covariate", "pop=hold"],
        &["--covariate pop=hold", "not a forecast"],
    );

    let mut manifests = BTreeMap::new();
    let mut tables = BTreeMap::new();
    for statement in ["pop=prospective", "pop=realised"] {
        let before: std::collections::BTreeSet<PathBuf> = predictions(&root).into_iter().map(|(p, _)| p).collect();
        let out = run(&forced_forecast(&["--covariate", statement]));
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "--covariate {statement}:\n{err}");
        let new: Vec<PathBuf> = predictions(&root).into_iter().map(|(p, _)| p).filter(|p| !before.contains(p)).collect();
        assert_eq!(new.len(), 1, "--covariate {statement} is a prediction of its own: {new:?}");
        let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(new[0].join("forecast.json")).unwrap()).unwrap();
        manifests.insert(statement, doc);
        tables.insert(statement, std::fs::read_to_string(new[0].join("forecast/daily_cases.tsv")).unwrap());
    }
    assert_eq!(tables["pop=prospective"], tables["pop=realised"], "both read the table as it is");
    for (statement, doc) in &manifests {
        let block = &doc["covariates"];
        assert_eq!(block["forcings"][0]["forcing"], "pop", "{statement}: {block:#}");
        assert_eq!(&format!("pop={}", block["forcings"][0]["statement"].as_str().unwrap()), statement);
        assert_eq!(doc["options"]["forecast"]["covariates"]["pop"], statement.trim_start_matches("pop="));
    }
    assert_eq!(
        manifests["pop=realised"]["labels"],
        serde_json::json!([crate::fit::input_labels::REALISED_COVARIATES]),
        "a realised statement labels the forecast"
    );
    assert!(manifests["pop=prospective"].get("labels").is_none());
    // The training rows end at day 24, between the rows at 20 and 30, so the
    // fit and the filter before the origin depend on the row at 30, and the
    // forecast over two weeks on the rows at 30 and 63; every forecast
    // records each phase's rows beside its statement, and that the
    // parameters depend on one.
    for (statement, doc) in &manifests {
        let pop = &doc["covariates"]["forcings"][0];
        let rows = |phase: &str| -> Vec<f64> {
            pop["rows_after_origin"][phase]["rows"].as_array().unwrap().iter().map(|r| r["t"].as_f64().unwrap()).collect()
        };
        assert_eq!(rows("fit"), vec![30.0], "{statement}: {pop:#}");
        assert_eq!(rows("conditioning"), vec![30.0], "{statement}: {pop:#}");
        assert_eq!(rows("forward"), vec![30.0, 63.0], "{statement}: {pop:#}");
        assert!(pop["parameters"].as_str().unwrap().contains("no statement removes that"), "{statement}: {pop:#}");
        assert!(doc["covariates"].get("interpolation").is_none(), "{statement}");
    }
    // The filter before the origin is the same under either statement, so
    // each draw's last assimilation has the same effective sample size.
    assert_eq!(
        manifests["pop=realised"]["filter_diagnostics"], manifests["pop=prospective"]["filter_diagnostics"],
        "the filtering before the origin moved"
    );
}

/// The forced fixture model with `pop` read at `t − 10 days`, forecast from
/// The forced fixture model with `pop` read at `t − 10 days`, forecast from
/// day 24 over one week: the forecast reads `pop`'s table only up to day 21,
/// before the origin, where its value is interpolated toward the row at day
/// 30, after it. The forecast is refused until stated, naming where it reads
/// the table; stated, it records the row under the forward phase, and no
/// `interpolation` block. Its first row moves to day −10 so that the run's
/// start, which reads the table at −10, is inside it.
#[test]
fn a_forecast_reading_a_forcing_only_before_its_origin_is_refused_until_stated() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let lagged = forced_model()
        .replace("[0 'days, 20 'days", "[-10 'days, 20 'days")
        .replace("    method = linear\n  }", "    method = linear\n    lag    = 10 'days\n  }");
    assert!(lagged.contains("lag    = 10 'days"), "the forced fixture moved");
    std::fs::write(cwd.path().join("forced_lag.camdl"), lagged).unwrap();
    let line = |extra: &[&'static str]| {
        let mut v = vec![
            "predict", "forced_lag.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv",
            "--holdout-after", "24", "--horizon", "1 week", "--n-draws", "4", "--particles", "20",
        ];
        v.extend_from_slice(extra);
        v
    };
    let out = predict_in(cwd.path(), &root, &line(&[]));
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(!out.status.success(), "ran with no statement:\n{err}");
    for want in [
        "forcing `pop` is read before the forecast origin in a way that depends on its rows after it, and nothing says how.",
        "reads its table at t − lag only up to t = 21, before the origin, and reads there values interpolated toward its row at t = 30",
    ] {
        assert!(err.contains(want), "missing {want:?} in:\n{err}");
    }
    assert!(predictions(&root).is_empty(), "nothing is stored");
    let out = predict_in(cwd.path(), &root, &line(&["--covariate", "pop=prospective"]));
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let stored = predictions(&root);
    assert_eq!(stored.len(), 1);
    let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(stored[0].0.join("forecast.json")).unwrap()).unwrap();
    let pop = &doc["covariates"]["forcings"][0];
    assert_eq!(pop["rows_after_origin"], serde_json::json!({ "forward": { "rows": [{ "t": 30.0, "date": null }] } }), "{pop:#}");
    assert!(doc["covariates"].get("interpolation").is_none(), "{:#}", doc["covariates"]);
}

/// A fit of the forced fixture model, its rows after day 24 held out: the
/// training extent, day 24, falls between `pop`'s rows at 20 and 30, so the
/// fit says once that `pop`'s values before the cut depend on 1 row after it,
/// and records it in the run's `fit.meta.json`; `week`, periodic, is not
/// named.
#[test]
fn a_fit_records_a_linear_table_whose_training_extent_falls_between_rows() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let args: Vec<String> =
        ["fit", "run", "fit_forced.toml", "--label", "forced", "--progress", "none"].map(String::from).into();
    let out = camdl(cwd.path(), &root, &args, &[]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    let note = "note: forcing `pop` (linear table): values before the cut (t = 24, the training extent) depend on 1 row after it";
    assert_eq!(err.matches(note).count(), 1, "said once:\n{err}");
    assert!(!err.contains("forcing `week`"), "{err}");
    let mut metas = Vec::new();
    let mut stack = vec![root.clone()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.file_name().is_some_and(|n| n == "fit.meta.json") {
                let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
                if doc["forcing_interpolation"].is_array() {
                    metas.push(doc);
                }
            }
        }
    }
    assert_eq!(metas.len(), 1, "the forced fit's run records it, and no fixture fit does");
    assert_eq!(
        metas[0]["forcing_interpolation"],
        serde_json::json!([{ "forcing": "pop", "method": "linear", "cut": { "t": 24.0 }, "rows_after_cut": 1 }])
    );
}

/// A step table whose next row after the origin (day 40) is past a two-week
/// reach from day 24, read at `t − tau` with `tau` a `duration` parameter at
/// 5 days, the lag of every copy of the point. The forecast is judged at the
/// copies' lag: over two weeks it reads arguments up to day 33 and no row
/// after the origin, so it needs no statement and a statement is refused.
/// Over four weeks it reads up to day 47, which reaches the day-40 row, so it
/// is refused with no statement. A parameter lag is at least 0, so `hold` is
/// offered and runs, and the filtering before the origin is the same under
/// `hold` as under `prospective`.
#[test]
fn a_parameter_lag_reads_a_step_tables_rows_after_the_origin() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let line = |horizon: &'static str, extra: &[&'static str]| {
        let mut v = vec![
            "predict", "lagged.camdl", "--params", "point_lagged.toml", "--data", "daily_cases=daily_cases.tsv",
            "--holdout-after", "24", "--horizon", horizon, "--n-draws", "4", "--particles", "20",
        ];
        v.extend_from_slice(extra);
        v
    };
    let refused = |horizon: &'static str, extra: &[&'static str], want: &[&str], not: &[&str]| {
        let out = predict_in(cwd.path(), &root, &line(horizon, extra));
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(!out.status.success(), "{extra:?} ran:\n{err}");
        for w in want {
            assert!(err.contains(w), "{extra:?}: missing {w:?} in:\n{err}");
        }
        for n in not {
            assert!(!err.contains(n), "{extra:?}: {n:?} in:\n{err}");
        }
    };
    refused(
        "2 weeks",
        &["--covariate", "pop=prospective"],
        &["forcing `pop` needs no statement", "its first row after the origin, at t = 40"],
        &[],
    );
    refused(
        "4 weeks",
        &[],
        &[
            "forcing `pop` is read after the forecast origin",
            "Its lag is a parameter, from 5 days to 5 days over the draws",
            "--covariate pop=hold ",
        ],
        &["`hold` is not offered", "negative"],
    );
    assert!(predictions(&root).is_empty(), "nothing is stored");
    let mut manifests = BTreeMap::new();
    for statement in ["pop=prospective", "pop=hold"] {
        let before: std::collections::BTreeSet<PathBuf> = predictions(&root).into_iter().map(|(p, _)| p).collect();
        let out = predict_in(cwd.path(), &root, &line("4 weeks", &["--covariate", statement]));
        assert!(out.status.success(), "--covariate {statement}:\n{}", String::from_utf8_lossy(&out.stderr));
        let new: Vec<PathBuf> = predictions(&root).into_iter().map(|(p, _)| p).filter(|p| !before.contains(p)).collect();
        assert_eq!(new.len(), 1, "--covariate {statement} is a prediction of its own: {new:?}");
        let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(new[0].join("forecast.json")).unwrap()).unwrap();
        manifests.insert(statement, doc);
    }
    assert_eq!(
        manifests["pop=hold"]["covariates"]["forcings"][0]["lag"],
        serde_json::json!({ "kind": "parameter", "draws": { "min": 5.0, "max": 5.0 } })
    );
    assert_eq!(
        manifests["pop=hold"]["filter_diagnostics"], manifests["pop=prospective"]["filter_diagnostics"],
        "a hold under a parameter lag moved the filtering before the origin"
    );
}

/// A lag parameter whose declared range admits negative values, which would
/// read the forcing's rows after the origin while filtering before it, is
/// refused when the model compiles (E425), before any forecast runs.
#[test]
fn a_lag_parameter_that_can_be_negative_is_refused_at_compile_time() {
    let fx = fixture();
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("lagged_real.camdl");
    let src = lagged_model().replace("  tau   : duration\n", "  tau   : real dim T\n");
    assert!(src.contains("tau   : real dim T"), "the lagged fixture moved");
    std::fs::write(&model, src).unwrap();
    let out = Command::new(&fx.camdlc).arg("check").arg(&model).output().unwrap();
    let err = format!("{}{}", String::from_utf8_lossy(&out.stderr), String::from_utf8_lossy(&out.stdout));
    assert!(!out.status.success(), "a `real` lag parameter compiled:\n{err}");
    assert!(err.contains("E425") && err.contains("reads parameter 'tau', declared `real` with no lower bound"),
        "the refusal is E425 naming `tau`:\n{err}");
}

/// With no `--condition` the prediction makes every request that applies to
/// the fit's backend, resolved before its identity: on an ODE fit that is the
/// free-forward band alone, so the default and `--condition none` are one
/// prediction. On a chain-binomial fit the default is both bands, which no
/// single `--condition` asks for.
#[test]
fn the_default_mode_is_the_mode_it_resolves_to() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let predictions = || -> Vec<PathBuf> {
        folders(&root)
            .into_iter()
            .filter(|(_, id, _)| id["kind"] == crate::fit_store::Prediction::KIND)
            .map(|(p, _, _)| p)
            .collect()
    };
    for line in [&["@ode", "--n-draws", "4"][..], &["@ode", "--condition", "none", "--n-draws", "4"]] {
        let out = camdl(cwd.path(), &root, &argv(&predict_from(line)), &[]);
        assert!(out.status.success(), "{line:?}: {}", String::from_utf8_lossy(&out.stderr));
    }
    let ode = predictions();
    assert_eq!(ode.len(), 1, "the default and --condition none are one prediction on an ODE fit: {ode:?}");
    assert!(ode[0].file_name().unwrap().to_string_lossy().starts_with("free_forward-"), "{ode:?}");
    for line in [&["@fit", "--n-draws", "4"][..], &["@fit", "--condition", "none", "--n-draws", "4"]] {
        let out = camdl(cwd.path(), &root, &argv(&predict_from(line)), &[]);
        assert!(out.status.success(), "{line:?}: {}", String::from_utf8_lossy(&out.stderr));
    }
    assert_eq!(predictions().len(), 3, "on a chain-binomial fit the default is both bands, its own prediction");
}

/// A run named by its folder is predicted in the store that holds the
/// folder, whatever `CAMDL_STORE` names: the prediction is stored inside
/// the run, and the other store is left untouched.
#[test]
fn a_folder_handle_predicts_into_the_store_holding_it() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let run = folders(&root)
        .into_iter()
        .find(|(_, id, _)| id["kind"] == crate::fit_store::FitRun::KIND)
        .map(|(p, _, _)| p)
        .expect("a fit run");
    let elsewhere = fresh.path().join("elsewhere");
    let args: Vec<String> = ["predict", &run.to_string_lossy(), "--condition", "none", "--n-draws", "2", "--progress", "none"]
        .map(String::from)
        .into();
    let out = camdl(cwd.path(), &elsewhere, &args, &[]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(
        folders(&run).iter().any(|(_, id, _)| id["kind"] == crate::fit_store::Prediction::KIND),
        "the prediction is inside the run"
    );
    assert!(!elsewhere.exists(), "the store CAMDL_STORE names is not made");
}

/// A prediction from an optimizer's run (IF2) is a prediction of its winning
/// point, once, labelled `plug_in` as a params file's is; its score's
/// conditioning is verified from the run's stored training rows
/// (`hold_out_tail` at the training extent, day 24), as a sampler's is, not
/// declared or unknown. `--n-draws` above one is refused: there is one point.
#[test]
fn an_optimizer_run_is_predicted_at_its_winner_with_verified_conditioning() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let if2 = FIT.split("[method]").next().unwrap().to_string()
        + "[method]\nalgorithm = \"if2\"\nbackend = \"chain_binomial\"\nchains = 2\nparticles = 30\niterations = 3\ncooling = 0.9\n";
    std::fs::write(cwd.path().join("fit_if2.toml"), if2).unwrap();
    let run = |args: &[&str]| camdl(cwd.path(), &root, &args.iter().map(|s| s.to_string()).collect::<Vec<_>>(), &[]);
    let fitted = run(&["fit", "run", "fit_if2.toml", "--label", "scout", "--progress", "none"]);
    assert!(fitted.status.success(), "{}", String::from_utf8_lossy(&fitted.stderr));
    // The free-forward band pools copies of the winner, each under its own
    // seed, as a point given in a file does: 200 by default, `--n-draws`
    // when given. One trajectory would give a band with no width.
    let of_mode = |mode: &str| -> Vec<PathBuf> {
        predictions(&root)
            .into_iter()
            .map(|(f, _)| f)
            .filter(|f| f.file_name().is_some_and(|n| n.to_string_lossy().starts_with(mode)))
            .collect()
    };
    for (extra, copies) in [(&[][..], "200"), (&["--n-draws", "40"][..], "40")] {
        let out = run(&[&["predict", "@scout", "--condition", "none"][..], extra].concat());
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let bands: Vec<_> = of_mode("free_forward")
            .iter()
            .map(|f| tsv_rows(&std::fs::read_to_string(f.join("predictive/daily_cases.tsv")).unwrap()))
            .collect();
        let band = bands.iter().find(|b| b.first().is_some_and(|r| r["n_draws"] == copies)).unwrap_or_else(|| {
            panic!("a free-forward band of {copies} copies: {bands:?}")
        });
        assert!(band.iter().all(|r| r["treatment"] == "plug_in" && r["n_draws"] == copies), "{band:?}");
        assert!(band.iter().any(|r| r["q05"] != r["q95"]), "the band has width: {band:?}");
    }

    let out = run(&[
        "predict", "@scout", "--condition", "filter", "--particles", "20", "--data", "daily_cases=daily_cases.tsv",
        "--data", "weekly_cases=weekly_cases.tsv", "--data", "survey=survey.tsv", "--label", "point",
    ]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let band = tsv_rows(&std::fs::read_to_string(of_mode("one_step")[0].join("predictive/daily_cases.tsv")).unwrap());
    assert!(!band.is_empty() && band.iter().all(|r| r["treatment"] == "plug_in"), "{band:?}");
    let out = run(&[
        "score", "@point", "--data", "daily_cases=daily_cases.tsv", "--data", "weekly_cases=weekly_cases.tsv",
        "--data", "survey=survey.tsv",
    ]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let score = folders(&root).into_iter().find(|(_, id, _)| id["kind"] == crate::fit_store::Score::KIND).unwrap().0;
    let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(score.join("score.json")).unwrap()).unwrap();
    assert_eq!(manifest["parameters"], "winner", "{manifest:#}");
    assert_eq!(manifest["requests"]["one_step"]["provenance"], "plug_in", "{manifest:#}");
    assert_eq!(manifest["conditioning"]["hold_out_tail"]["train_end"], serde_json::json!(24.0), "{manifest:#}");

    // Without --particles the winner's filters run at the count of the IF2
    // fit's final likelihood re-score (`[method.loglik_eval] n_particles`,
    // 4000 by default), not its in-run 30.
    let before: Vec<PathBuf> = predictions(&root).into_iter().map(|(p, _)| p).collect();
    let out = run(&["predict", "@scout", "--condition", "filter", "--stream", "daily_cases"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let new: Vec<PathBuf> = predictions(&root).into_iter().map(|(p, _)| p).filter(|p| !before.contains(p)).collect();
    let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(new[0].join("predictive.json")).unwrap()).unwrap();
    assert_eq!(doc["particles"], serde_json::json!({ "n": 4000, "source": "fit_filter" }), "{doc:#}");
}

/// The note on a one-step prediction's held-out rows counts the rows it
/// predicts, as the band file holds them: the conditioning rows and the
/// target row after them, not the conditioning rows alone.
#[test]
fn the_held_out_note_counts_the_rows_the_band_holds() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let out = predict_in(cwd.path(), &root, &[
        "predict", "@fit", "--condition", "filter", "--stream", "daily_cases", "--n-draws", "2", "--particles", "20",
        "--data", "daily_cases=daily_cases.tsv",
    ]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    let (folder, _) = predictions(&root).into_iter().next().expect("a prediction");
    let band = tsv_rows(&std::fs::read_to_string(folder.join("predictive/daily_cases.tsv")).unwrap());
    let held = band.iter().filter(|r| r["role"] == "held_out").count();
    assert!(held > 0, "{band:?}");
    let note = format!("{held} of {} rows in 'daily_cases'", band.len());
    assert!(err.contains(&note), "the note says `{note}`:\n{err}");
}

/// The bytes each prediction computes, pinned: the digest of each
/// result file, with the fit run's id written `<run>`, and the lines that
/// name the build dropped (`engine_version`, and `address_key`, which hashes
/// it). The run id holds the build too, so it is checked to be the run's own
/// rather than pinned.
///
/// The pins are a regression pin per platform, keyed by `target_os` and
/// `target_arch`, because the digests depend on the platform's libm; linux
/// arm64 computes the macOS arm64 table. On a platform with no pins the test
/// fails and prints the table to add.
#[test]
fn each_prediction_computes_its_pinned_bytes() {
    use sha2::{Digest, Sha256};
    let digests = |dir: &Path, run_id: &str| -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                    continue;
                }
                let name = e.file_name().to_string_lossy().into_owned();
                if ["run.json", "identity.json"].contains(&name.as_str()) {
                    continue;
                }
                let text = std::fs::read_to_string(&p).unwrap().replace(run_id, "<run>");
                let kept: String = text
                    .split_inclusive('\n')
                    .filter(|l| !l.contains("engine_version") && !l.contains("address_key"))
                    .collect();
                let rel = p.strip_prefix(dir).unwrap().to_string_lossy().into_owned();
                out.insert(rel, format!("{:x}", Sha256::digest(kept.as_bytes()))[..16].to_string());
            }
        }
        out
    };
    let cases: &[(&str, &[&str])] = &[
        ("all", &["@fit", "--n-draws", "8"]),
        ("forecast", &[
            "@fit", "--horizon", "2 weeks", "--design", "survey=design.tsv", "--design-provenance", "survey=prospective", "--n-draws", "4", "--particles", "20",
            "--stream", "survey", "--stream", "daily_cases",
        ]),
        ("by_chain", &["@fit", "--condition", "none", "--by-chain", "--exclude-chains", "1", "--n-draws", "8"]),
        ("sweep", &["@fit", "--condition", "none", "--sweep", "gamma=0.2,0.3", "--n-draws", "4"]),
        ("scenario", &["@fit", "--condition", "none", "--scenario", "vax", "--n-draws", "8", "--seed", "3"]),
        ("one_step", &["@fit", "--condition", "filter", "--n-draws", "4", "--particles", "20"]),
    ];
    let mut got = BTreeMap::new();
    for (name, line) in cases {
        let fresh = tempfile::tempdir().unwrap();
        let root = fresh.path().join("camdl-store");
        let cwd = workdir(&root);
        let out = camdl(cwd.path(), &root, &argv(&predict_from(line)), &[]);
        assert!(out.status.success(), "{name}: {}", String::from_utf8_lossy(&out.stderr));
        let predictions: Vec<PathBuf> = folders(&root)
            .into_iter()
            .filter(|(_, id, _)| id["kind"] == crate::fit_store::Prediction::KIND)
            .map(|(p, _, _)| p)
            .collect();
        assert_eq!(predictions.len(), 1, "{name}: one prediction");
        // The prediction sits at `<run>/predict/<mode>-<id>/`.
        let run = predictions[0].parent().and_then(Path::parent).expect("inside its run");
        let run_id: serde_json::Value = serde_json::from_slice(&std::fs::read(run.join("identity.json")).unwrap()).unwrap();
        got.insert(name.to_string(), digests(&predictions[0], run_id["run_id"].as_str().unwrap()));
    }
    crate::test_support::assert_pinned(PINS, &got, "the files a prediction computes moved");
}

/// The pins of [`each_prediction_computes_its_pinned_bytes`], per
/// `(target_os, target_arch)`.
/// Linux arm64 and Linux x86-64 each compute the macOS arm64 table, digest for
/// digest, so the three share it.
const PINS: &[((&str, &str), Pins)] =
    &[(("macos", "aarch64"), ARM64), (("linux", "aarch64"), ARM64), (("linux", "x86_64"), ARM64)];

const ARM64: Pins = &[
    ("all", &[
        ("observed.json", "beff900e03e43f85"),
        ("observed/daily_cases.tsv", "ee9d3cb76b7457fc"),
        ("observed/survey.tsv", "739e02d5718619d2"),
        ("observed/weekly_cases.tsv", "884f26939b41d3c2"),
        ("predictive.json", "53a01949f0f904d3"),
        ("predictive/daily_cases.tsv", "10e7ccdf8d4af26d"),
        ("predictive/survey.tsv", "09e6cfa3316f2746"),
        ("predictive/weekly_cases.tsv", "6f2162c3cc724b7d"),
        ("quantities-model/peak_I.tsv", "2d1600ded6813ff3"),
        ("quantities.json", "daf5039b8d4a73b3"),
        ("report.json", "7c8e19b7844e6f16"),
    ]),
    ("by_chain", &[
        ("observed.json", "328bf2a1e0cb5118"),
        ("observed/daily_cases.tsv", "ee9d3cb76b7457fc"),
        ("observed/survey.tsv", "739e02d5718619d2"),
        ("observed/weekly_cases.tsv", "884f26939b41d3c2"),
        ("predictive-excl1.json", "e0cd7cbee57a728a"),
        ("predictive-excl1/daily_cases.tsv", "c899c1cb1695a660"),
        ("predictive-excl1/survey.tsv", "aa8bcb8262160f3b"),
        ("predictive-excl1/weekly_cases.tsv", "56ad2bd62b65cdfe"),
        ("quantities-excl1.json", "daf5039b8d4a73b3"),
        ("quantities-model-excl1/peak_I.tsv", "7464a3de6eb5fc65"),
        ("report-excl1.json", "7c8e19b7844e6f16"),
    ]),
    ("forecast", &[
        ("forecast-samples.tsv", "8d0498e81971d95e"),
        ("forecast.json", "280ae1a2202a4f2b"),
        ("forecast/daily_cases.tsv", "76de72faa4fc439d"),
        ("forecast/survey.tsv", "fd03dd108fc9f2b1"),
        ("report.json", "115a04ad7a5c2369"),
    ]),
    ("one_step", &[
        ("observed.json", "2316949b2de52b3e"),
        ("observed/daily_cases.tsv", "ee9d3cb76b7457fc"),
        ("observed/survey.tsv", "739e02d5718619d2"),
        ("observed/weekly_cases.tsv", "884f26939b41d3c2"),
        ("predictive.json", "8bd89f4c28df1c43"),
        ("predictive/daily_cases.tsv", "abaec7ea874644de"),
        ("predictive/survey.tsv", "f39f5dc9c63fcf6f"),
        ("predictive/weekly_cases.tsv", "74b6a561ed0f91d8"),
        ("report.json", "115a04ad7a5c2369"),
    ]),
    ("scenario", &[
        ("observed.json", "5b36248e7fb2f363"),
        ("observed/daily_cases.tsv", "ee9d3cb76b7457fc"),
        ("observed/survey.tsv", "739e02d5718619d2"),
        ("observed/weekly_cases.tsv", "884f26939b41d3c2"),
        ("predictive.json", "c539b0dab607e3ca"),
        ("predictive/daily_cases.tsv", "0d9a0fef614b777b"),
        ("predictive/survey.tsv", "a183ffea4d845741"),
        ("predictive/weekly_cases.tsv", "29e4572c83d423d6"),
        ("quantities-model/peak_I.tsv", "d18a8df9b30ace54"),
        ("quantities.json", "bf916eed6f943d43"),
        ("report.json", "7c8e19b7844e6f16"),
    ]),
    ("sweep", &[
        ("observed.json", "7e755d706d329520"),
        ("observed/daily_cases.tsv", "ee9d3cb76b7457fc"),
        ("observed/survey.tsv", "739e02d5718619d2"),
        ("observed/weekly_cases.tsv", "884f26939b41d3c2"),
        ("predictive.json", "ca2fd8f04c560ca4"),
        ("predictive/daily_cases.tsv", "03f9de0ad74c139e"),
        ("predictive/survey.tsv", "e94bcacc87caa127"),
        ("predictive/weekly_cases.tsv", "e1590a4f3f66ec49"),
        ("quantities-model/peak_I.tsv", "a8c6b559388a8ced"),
        ("quantities.json", "b22fead586ddd990"),
        ("report.json", "7c8e19b7844e6f16"),
    ]),
];

// ── Fixed-point predictions ──────────────────────────────────────────────────

/// `camdl predict` in a fresh copy of the fixture, as a line of words.
fn predict_in(cwd: &Path, root: &Path, line: &[&str]) -> Output {
    let mut args: Vec<String> = line.iter().map(|s| s.to_string()).collect();
    args.extend(["--progress".to_string(), "none".to_string()]);
    camdl(cwd, root, &args, &[])
}

/// Every stored prediction under `root`: its folder and identity record.
fn predictions(root: &Path) -> Vec<(PathBuf, serde_json::Value)> {
    folders(root)
        .into_iter()
        .filter(|(_, id, _)| id["kind"] == crate::fit_store::Prediction::KIND)
        .map(|(p, id, _)| (p, id))
        .collect()
}

/// The fixed-point base line: four copies of `point.toml`, free-forward,
/// conditioned on the daily cases.
const FIXED: &[&str] = &[
    "predict", "model.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--condition", "none",
    "--n-draws", "4",
];

/// The rows of a TSV, as maps from its header.
fn tsv_rows(text: &str) -> Vec<BTreeMap<String, String>> {
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let header: Vec<&str> = lines.next().unwrap().split('\t').collect();
    lines
        .filter(|l| !l.is_empty())
        .map(|l| header.iter().zip(l.split('\t')).map(|(h, v)| (h.to_string(), v.to_string())).collect())
        .collect()
}

/// A fixed-point prediction is stored under `prediction/`, grouped by its
/// model and named by its mode; its identity record is the `FixedPoint`
/// variant; every band row is `plug_in` under the `(none)` arm, with the
/// columns that compare chains or count effective draws empty.
#[test]
fn a_fixed_point_prediction_is_stored_under_prediction_and_labelled_plug_in() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let out = predict_in(cwd.path(), &root, &[&FIXED[..2], &["--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--n-draws", "4"]].concat());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    let found = predictions(&root);
    let fixed: Vec<&(PathBuf, serde_json::Value)> =
        found.iter().filter(|(_, id)| id["identity"]["source"].get("FixedPoint").is_some()).collect();
    assert_eq!(fixed.len(), 1, "one fixed-point prediction: {found:#?}");
    let (folder, id) = fixed[0];
    let parts: Vec<String> = folder.components().rev().take(3).map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    assert!(parts[0].starts_with("all-"), "named by the mode the default resolves to on chain_binomial: {parts:?}");
    assert!(parts[1].starts_with("model-"), "grouped by the model: {parts:?}");
    assert_eq!(parts[2], "prediction", "{parts:?}");
    let source = &id["identity"]["source"]["FixedPoint"];
    assert_eq!(source["params"]["values"]["beta"], serde_json::json!(0.5), "{source:#}");
    assert!(source["trained_through"].is_null(), "no --holdout-after: every row is conditioned on");
    let rows = tsv_rows(&std::fs::read_to_string(folder.join("predictive/daily_cases.tsv")).unwrap());
    assert!(!rows.is_empty());
    for r in &rows {
        assert_eq!(r["treatment"], "plug_in", "{r:?}");
        assert_eq!(r["scenario"], "(none)", "{r:?}");
        for c in ["fit_rhat_max", "fit_ess_min", "rhat_mean", "ess_mean", "rhat_pred", "ess_pred"] {
            assert_eq!(r[c], "", "{c} is empty for a fixed point: {r:?}");
        }
    }
    assert!(rows.iter().any(|r| r["condition"] == "filter") && rows.iter().any(|r| r["condition"] == "none"));
    let ff: Vec<&BTreeMap<String, String>> = rows.iter().filter(|r| r["condition"] == "none").collect();
    assert!(ff.iter().all(|r| r["n_draws"] == "4"), "the band pools the four copies");
    // Outside a forecast no row has a periods_ahead column, and every band is
    // of the observation.
    assert!(rows.iter().all(|r| !r.contains_key("periods_ahead")), "no periods_ahead outside a forecast");
    assert!(rows.iter().all(|r| r["quantity"] == "observation"), "every band is of the observation");
    // No --holdout-after: which rows the point was fitted to is not known, so
    // every data row is `unknown`, and every row past them is `future`.
    assert!(rows.iter().any(|r| r["role"] == "unknown"), "{rows:?}");
    assert!(rows.iter().all(|r| r["role"] == "unknown" || r["role"] == "future"), "no row is trained or held out");
    // `camdl show` says what the bands carry.
    let show = camdl(cwd.path(), &root, &["show".to_string(), folder.to_string_lossy().into_owned()], &[]);
    let text = String::from_utf8_lossy(&show.stdout);
    assert!(show.status.success(), "{}", String::from_utf8_lossy(&show.stderr));
    assert!(text.contains("no parameter uncertainty"), "{text}");
}

/// A fixed-point prediction already stored is reused on a repeat, without
/// being computed again.
#[test]
fn a_fixed_point_prediction_is_reused_on_repeat() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let first = predict_in(cwd.path(), &root, FIXED);
    assert!(first.status.success(), "{}", String::from_utf8_lossy(&first.stderr));
    let before = predictions(&root);
    let second = predict_in(cwd.path(), &root, FIXED);
    let err = String::from_utf8_lossy(&second.stderr);
    assert!(second.status.success(), "{err}");
    assert!(err.contains("reused the stored prediction"), "{err}");
    assert!(!err.contains("predict: requests="), "nothing is computed on a repeat:\n{err}");
    assert_eq!(predictions(&root), before, "no prediction is added or changed");
}

/// The run id of the one fixed-point prediction the line makes in a fresh
/// copy of the fixture, and its identity record.
fn fixed_point_id(line: &[&str], files: &[(&str, String)]) -> (String, serde_json::Value) {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    for (name, text) in files {
        std::fs::write(cwd.path().join(name), text).unwrap();
    }
    let out = predict_in(cwd.path(), &root, line);
    assert!(out.status.success(), "{line:?}: {}", String::from_utf8_lossy(&out.stderr));
    let fixed: Vec<(PathBuf, serde_json::Value)> = predictions(&root)
        .into_iter()
        .filter(|(_, id)| id["identity"]["source"].get("FixedPoint").is_some())
        .collect();
    assert_eq!(fixed.len(), 1, "{line:?}");
    (fixed[0].1["run_id"].as_str().unwrap().to_string(), fixed[0].1.clone())
}

/// The identity follows the point, the conditioned data and the numerics,
/// and the held-out rows without their values: changing the value of a row
/// after `--holdout-after` leaves the run id as it was, while appending a row
/// after the cut, which adds a target row, or changing a conditioned row
/// changes it.
#[test]
fn the_identity_follows_point_data_and_numerics_and_not_held_out_rows() {
    let base = fixed_point_id(FIXED, &[]).0;
    let with = |extra: &[&'static str]| -> Vec<&'static str> { [FIXED, extra].concat() };
    assert_ne!(fixed_point_id(&with(&["--param", "beta=0.45"]), &[]).0, base, "the point");
    assert_ne!(fixed_point_id(&with(&["--dt", "0.5"]), &[]).0, base, "the numerics: dt");
    assert_ne!(fixed_point_id(&with(&["--allow-degenerate-rates"]), &[]).0, base, "the numerics: degenerate rates");
    assert_ne!(fixed_point_id(&with(&["--binomial", "btrs"]), &[]).0, base, "the numerics: the sampler");

    // The daily rows through day 62, so that a row appended after the cut,
    // at day 63, is within the run, which ends there.
    let daily: String = std::fs::read_to_string(Path::new(FORECAST).join("daily_cases.tsv"))
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with("63\t"))
        .map(|l| format!("{l}\n"))
        .collect();
    let edit = |at: &str, to: &str| -> String {
        daily
            .lines()
            .map(|l| match l.split_once('\t') {
                Some((t, _)) if t == at => format!("{t}\t{to}\n"),
                _ => format!("{l}\n"),
            })
            .collect()
    };
    let cut = [
        "predict", "model.camdl", "--params", "point.toml", "--data", "daily_cases=edited.tsv", "--condition", "none",
        "--n-draws", "4", "--holdout-after", "20",
    ];
    let (held, held_id) = fixed_point_id(&cut, &[("edited.tsv", daily.clone())]);
    assert_ne!(held, base, "--holdout-after cuts the conditioned rows");
    assert_eq!(held_id["identity"]["source"]["FixedPoint"]["trained_through"], serde_json::json!(20.0), "{held_id:#}");
    let (moved_late, _) = fixed_point_id(&cut, &[("edited.tsv", edit("30", "999"))]);
    assert_eq!(moved_late, held, "a held-out row's value is not in the identity");
    let (appended, _) = fixed_point_id(&cut, &[("edited.tsv", daily.clone() + "63\t1\n")]);
    assert_ne!(appended, held, "an appended held-out row is a target row of the identity");
    let (appended_other, _) = fixed_point_id(&cut, &[("edited.tsv", daily.clone() + "63\t7\n")]);
    assert_eq!(appended_other, appended, "and its value is not");
    let (moved_early, _) = fixed_point_id(&cut, &[("edited.tsv", edit("10", "999"))]);
    assert_ne!(moved_early, held, "a conditioned row's value is");
}

/// The run id of the one fixed-point prediction the line makes in a fresh
/// copy of the fixture, and every file of its folder.
fn fixed_point_folder(line: &[&str], files: &[(&str, String)]) -> (String, BTreeMap<String, Vec<u8>>) {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    for (name, text) in files {
        std::fs::write(cwd.path().join(name), text).unwrap();
    }
    let out = predict_in(cwd.path(), &root, line);
    assert!(out.status.success(), "{line:?}: {}", String::from_utf8_lossy(&out.stderr));
    let fixed: Vec<(PathBuf, serde_json::Value)> = predictions(&root)
        .into_iter()
        .filter(|(_, id)| id["identity"]["source"].get("FixedPoint").is_some())
        .collect();
    assert_eq!(fixed.len(), 1, "{line:?}");
    (fixed[0].1["run_id"].as_str().unwrap().to_string(), files_under(&fixed[0].0))
}

/// A fixed point's rows after `--holdout-after` are its target rows: each
/// stream's is recorded in `target_rows/<stream>.tsv` with its position, its
/// time, what it measures and the design column its likelihood reads
/// (`tested` in `binomial(n = tested)`), and without its value. Changing a
/// value after the cut changes neither the run id nor any file but the
/// execution record `run.json`; changing a row's time, or its design column,
/// changes the run id.
#[test]
fn a_fixed_points_rows_after_the_cut_are_target_rows_without_values() {
    let survey = std::fs::read_to_string(Path::new(FORECAST).join("survey.tsv")).unwrap();
    let edit = |at: &str, to: &str| -> String {
        survey
            .lines()
            .map(|l| match l.split_once('\t') {
                Some((t, _)) if t == at => format!("{to}\n"),
                _ => format!("{l}\n"),
            })
            .collect()
    };
    let line = [
        "predict", "model.camdl", "--params", "point.toml", "--data", "survey=edited.tsv", "--condition", "none",
        "--n-draws", "2", "--holdout-after", "20",
    ];
    let (base, files) = fixed_point_folder(&line, &[("edited.tsv", survey.clone())]);
    let record = String::from_utf8(files["target_rows/survey.tsv"].clone()).unwrap();
    assert_eq!(
        record,
        "position\tlabel\tmeasures\tstart\tend\taux.tested\n2\t21\tinstant\t21\t21\t40\n3\t28\tinstant\t28\t28\t40\n\
         4\t35\tinstant\t35\t35\t50\n5\t42\tinstant\t42\t42\t50\n",
        "{record}"
    );
    let (value, value_files) = fixed_point_folder(&line, &[("edited.tsv", edit("28", "28\t39\t40"))]);
    assert_eq!(value, base, "a value after the cut is not in the identity");
    // `run.json` records the execution (its times) beside the result.
    let differ: Vec<&String> = files
        .keys()
        .chain(value_files.keys())
        .filter(|n| n.as_str() != "run.json" && files.get(*n) != value_files.get(*n))
        .collect();
    assert!(differ.is_empty(), "nor in any file of the prediction: {differ:?}");
    let (moved, _) = fixed_point_folder(&line, &[("edited.tsv", edit("28", "29\t6\t40"))]);
    assert_ne!(moved, base, "a target row's time is in the identity");
    let (design, _) = fixed_point_folder(&line, &[("edited.tsv", edit("28", "28\t6\t45"))]);
    assert_ne!(design, base, "a target row's design column is in the identity");
}

/// A held-out row is not stored: the data table a prediction with
/// `--holdout-after` depends on holds the conditioned lines only.
#[test]
fn a_held_out_row_is_not_stored() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let out = predict_in(cwd.path(), &root, &[FIXED, &["--holdout-after", "20"]].concat());
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let tables: Vec<String> = folders(&root)
        .into_iter()
        .filter(|(_, id, _)| id["kind"] == crate::camdl_store::DataTable::KIND)
        .map(|(p, _, _)| std::fs::read_to_string(p.join(<crate::camdl_store::DataTable as store::ContentArtifact>::FILE)).unwrap())
        .collect();
    assert_eq!(tables.len(), 1, "{tables:?}");
    let times: Vec<f64> = tsv_rows(&tables[0]).iter().map(|r| r["time"].parse().unwrap()).collect();
    assert_eq!(times.last(), Some(&20.0), "the stored table ends at the cutoff: {times:?}");
}

/// A fixed point given `--holdout-after` labels the rows it conditions on
/// `trained`, as declared, and its free-forward rows at the times of its rows
/// after the cut `held_out`; without it the same rows are `unknown`.
#[test]
fn a_declared_holdout_labels_the_conditioned_rows_trained() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let out = predict_in(cwd.path(), &root, &[FIXED, &["--holdout-after", "20"]].concat());
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let found = predictions(&root);
    assert_eq!(found.len(), 1, "{found:#?}");
    let rows = tsv_rows(&std::fs::read_to_string(found[0].0.join("predictive/daily_cases.tsv")).unwrap());
    let role_at = |t: f64| -> Vec<&str> {
        rows.iter().filter(|r| r["time"].parse::<f64>().unwrap() == t).map(|r| r["role"].as_str()).collect()
    };
    assert_eq!(role_at(10.0), ["trained"], "a conditioned row: {rows:?}");
    assert_eq!(role_at(30.0), ["held_out"], "a free-forward row at a row after the cut: {rows:?}");
    assert!(rows.iter().all(|r| r["role"] != "unknown"), "a declared holdout leaves no row unknown: {rows:?}");
}

/// A free-forward prediction at a fixed point replays what `simulate`
/// simulates at that point under the same seed. The point is the posterior
/// mean of `@fit`'s draws; it is repeated once per draw, and each copy runs
/// under the process seed `simulate --draws` gives the draw at its place. So
/// the band of the latent quantity `peak_I = max(I)` over the four copies
/// has, quantile for quantile and digit for digit, the band of the four
/// simulated trajectories' maxima of `I`, and the copies differ.
#[test]
fn a_fixed_point_free_forward_band_replays_what_simulate_simulates() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let run = |line: &[&str]| camdl(cwd.path(), &root, &line.iter().map(|s| s.to_string()).collect::<Vec<_>>(), &[]);
    // `@fit`'s run folder, as `camdl show` names it, and its posterior draws.
    let show = run(&["show", "@fit"]);
    let text = String::from_utf8_lossy(&show.stdout).into_owned();
    assert!(show.status.success(), "{}", String::from_utf8_lossy(&show.stderr));
    let folder = text.lines().skip_while(|l| l.trim() != "path").nth(1).expect("a path").trim().to_string();
    let folder = cwd.path().join(folder);
    let mut stack = vec![folder.clone()];
    let mut found = None;
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap().flatten() {
            if e.path().is_dir() {
                stack.push(e.path());
            } else if e.file_name() == "draws.tsv" {
                found = Some(e.path());
            }
        }
    }
    let draws = tsv_rows(&std::fs::read_to_string(found.expect("@fit's draws.tsv")).unwrap());
    let names = ["beta", "gamma", "rho", "k", "N0", "I0"];
    let mean = |n: &str| draws.iter().map(|r| r[n].parse::<f64>().unwrap()).sum::<f64>() / draws.len() as f64;
    let point: Vec<(&str, f64)> = names.iter().map(|n| (*n, mean(n))).collect();
    let toml_text: String = point.iter().map(|(n, v)| format!("{n} = {v:?}\n")).collect();
    std::fs::write(cwd.path().join("mean.toml"), &toml_text).unwrap();
    let mut rows = names.join("\t") + "\n";
    for _ in 0..4 {
        rows += &(point.iter().map(|(_, v)| format!("{v:?}")).collect::<Vec<_>>().join("\t") + "\n");
    }
    std::fs::write(cwd.path().join("draws4.tsv"), rows).unwrap();

    let out = predict_in(cwd.path(), &root, &[
        "predict", "model.camdl", "--params", "mean.toml", "--data", "daily_cases=daily_cases.tsv", "--condition", "none",
        "--n-draws", "4", "--seed", "7",
    ]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let (folder, _) = predictions(&root)
        .into_iter()
        .find(|(_, id)| id["identity"]["source"].get("FixedPoint").is_some())
        .expect("the fixed-point prediction");
    let peak = tsv_rows(&std::fs::read_to_string(folder.join("quantities-model/peak_I.tsv")).unwrap());
    assert_eq!(peak.len(), 1, "{peak:?}");
    assert_eq!(peak[0]["n_draws"], "4", "{peak:?}");
    for c in ["rhat", "ess"] {
        assert!(peak[0].get(c).is_none_or(|v| v.is_empty()), "{c} is empty for a fixed point: {peak:?}");
    }

    let sim = run(&["simulate", "model.camdl", "--draws", "draws4.tsv", "--seed", "7", "-o", "traj.tsv", "--progress", "none"]);
    assert!(sim.status.success(), "{}", String::from_utf8_lossy(&sim.stderr));
    let traj = tsv_rows(&std::fs::read_to_string(cwd.path().join("traj.tsv")).unwrap());
    let mut peaks: BTreeMap<String, f64> = BTreeMap::new();
    for r in &traj {
        let i: f64 = r.get("I").unwrap_or_else(|| panic!("traj.tsv columns: {:?}", r.keys())).parse().unwrap();
        let e = peaks.entry(r["replicate"].clone()).or_insert(f64::NEG_INFINITY);
        *e = e.max(i);
    }
    assert_eq!(peaks.len(), 4, "four simulated copies: {:?}", peaks.keys());
    let simulated: Vec<f64> = peaks.values().copied().collect();
    assert!(simulated.iter().any(|p| *p != simulated[0]), "the copies differ in their process noise: {simulated:?}");
    let qs = crate::quantile::band(&simulated).unwrap();
    for ((_, label), q) in crate::quantile::QUANTILE_LEVELS.iter().zip(&qs) {
        assert_eq!(
            peak[0][*label],
            crate::quantile::fmt_value(*q),
            "the band's {label} of peak_I against simulate's four trajectories at the point ({simulated:?})"
        );
    }
}

/// Each refusal of a fixed-point prediction, and of the flags of one source
/// given with the other, before anything is stored.
#[test]
fn the_fixed_point_refusals() {
    let cases: &[(&str, Vec<&str>, &[&str])] = &[
        ("a posterior flag with a model file", [FIXED, &["--by-chain"]].concat(), &["--by-chain", "model file"]),
        ("--exclude-chains with a model file", [FIXED, &["--exclude-chains", "1"]].concat(), &["--exclude-chains"]),
        ("a fixed-point flag with a handle", vec!["predict", "@fit", "--params", "point.toml", "--condition", "none"], &["--params", "stored fit run"]),
        ("no --data", vec!["predict", "model.camdl", "--params", "point.toml"], &["--data"]),
        ("one-step on ODE", [FIXED, &["--backend", "ode"]].concat().into_iter().map(|s| if s == "none" { "filter" } else { s }).collect(), &["ODE", "--condition none"]),
        ("one-step on Gillespie", [FIXED, &["--backend", "gillespie"]].concat().into_iter().map(|s| if s == "none" { "filter" } else { s }).collect(), &["Gillespie"]),
        ("a forecast on Gillespie", vec!["predict", "model.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--horizon", "2 weeks", "--backend", "gillespie"], &["Gillespie", "forecast"]),
        ("--particles without a filter", [FIXED, &["--particles", "20"]].concat(), &["--particles"]),
        ("--design without a forecast", [FIXED, &["--design", "survey=design.tsv"]].concat(), &["--design"]),
        ("--binomial off chain-binomial", [FIXED, &["--backend", "ode", "--binomial", "btrs"]].concat(), &["--binomial"]),
        (
            "--integrator off ode",
            [FIXED, &["--integrator", "rk45"]].concat(),
            &["--integrator selects the ODE integrator, but this prediction runs on chain_binomial, which has none.\n  \
               Fix: drop --integrator, or pass --backend ode."],
        ),
        ("a parameter with no value", vec!["predict", "model.camdl", "--data", "daily_cases=daily_cases.tsv"], &["no value"]),
        ("an undeclared --param", [FIXED, &["--param", "nosuch=1"]].concat(), &["nosuch"]),
        ("--chains with a model file", [FIXED, &["--chains", "0"]].concat(), &["--chains", "model file"]),
    ];
    for (what, line, says) in cases {
        let fresh = tempfile::tempdir().unwrap();
        let root = fresh.path().join("camdl-store");
        let cwd = workdir(&root);
        let before: Vec<String> = files_under(&root).into_keys().collect();
        let out = predict_in(cwd.path(), &root, line);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{what}: ran\n{err}");
        for s in *says {
            assert!(err.contains(s), "{what}: the refusal names `{s}`:\n{err}");
        }
        let after: Vec<String> = files_under(&root).into_keys().collect();
        assert_eq!(after, before, "{what}: a refused command writes nothing to the store");
    }
}

/// A window-column stream with no emit schedule has nothing to forecast at
/// from a fixed point, which keeps no held-out rows: it is refused with the
/// reason a fit with no held-out rows gives.
#[test]
fn a_windowed_stream_with_no_rhythm_is_refused_for_a_forecast() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let model = std::fs::read_to_string(cwd.path().join("model.camdl")).unwrap();
    let windowed = model.replace(
        "  daily_cases {\n    columns       { time : time, daily_cases : count }\n    covers        = closing_at(time, 1 'days)\n    projected     = incidence(infection)\n    emit_schedule = every 1 'days\n",
        "  daily_cases {\n    columns       { start : window_start, stop : window_stop, daily_cases : count }\n    projected     = incidence(infection)\n",
    );
    assert_ne!(windowed, model, "the fixture's daily stream moved");
    std::fs::write(cwd.path().join("windowed.camdl"), windowed).unwrap();
    let rows = (0..24).fold("start\tstop\tdaily_cases\n".to_string(), |s, t| s + &format!("{t}\t{}\t{}\n", t + 1, 2 + t % 4));
    std::fs::write(cwd.path().join("windows.tsv"), rows).unwrap();
    let out = predict_in(cwd.path(), &root, &[
        "predict", "windowed.camdl", "--params", "point.toml", "--data", "daily_cases=windows.tsv", "--horizon", "1 weeks",
        "--n-draws", "2", "--particles", "10",
    ]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "the windowed stream was forecast:\n{err}");
    assert!(err.contains("daily_cases") && err.contains("which period comes next"), "{err}");
}

// ── The store and export flags, for both sources ─────────────────────────────

/// A posterior prediction and a fixed-point one, each as a command line.
fn both_sources() -> [(&'static str, Vec<&'static str>); 2] {
    [("posterior", vec!["predict", "@fit", "--condition", "none", "--n-draws", "4"]), ("fixed point", FIXED.to_vec())]
}

/// Every file under `dir`, by its path there, with its bytes.
fn files_under(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else {
                out.insert(p.strip_prefix(dir).unwrap().to_string_lossy().into_owned(), std::fs::read(&p).unwrap());
            }
        }
    }
    out
}

/// `--store DIR` names the store over `CAMDL_STORE`: a run handle is looked
/// up there and the prediction stored inside the run, and a fixed point's
/// prediction is stored there; the store `CAMDL_STORE` names is not made.
#[test]
fn store_names_the_store_for_both_sources() {
    for (what, line) in both_sources() {
        let fresh = tempfile::tempdir().unwrap();
        let root = fresh.path().join("camdl-store");
        let cwd = workdir(&root);
        let elsewhere = fresh.path().join("elsewhere");
        let root_text = root.to_string_lossy().into_owned();
        let out = predict_in(cwd.path(), &elsewhere, &[line.as_slice(), &["--store", &root_text]].concat());
        assert!(out.status.success(), "{what}: {}", String::from_utf8_lossy(&out.stderr));
        assert_eq!(predictions(&root).len(), 1, "{what}: the prediction is in the --store store");
        assert!(!elsewhere.exists(), "{what}: the CAMDL_STORE store is not made");
    }
}

/// `--label NAME` names the invocation: `camdl show @NAME` then shows the
/// prediction it made.
#[test]
fn label_names_the_invocation_for_both_sources() {
    for (what, line) in both_sources() {
        let fresh = tempfile::tempdir().unwrap();
        let root = fresh.path().join("camdl-store");
        let cwd = workdir(&root);
        let out = predict_in(cwd.path(), &root, &[line.as_slice(), &["--label", "mine"]].concat());
        assert!(out.status.success(), "{what}: {}", String::from_utf8_lossy(&out.stderr));
        let show = camdl(cwd.path(), &root, &["show".to_string(), "@mine".to_string()], &[]);
        let text = String::from_utf8_lossy(&show.stdout);
        assert!(show.status.success(), "{what}: {}", String::from_utf8_lossy(&show.stderr));
        let (folder, _) = &predictions(&root)[0];
        let name = folder.file_name().unwrap().to_string_lossy().into_owned();
        assert!(text.contains(&name), "{what}: @mine shows the prediction {name}:\n{text}");
    }
}

/// `--force` computes a stored prediction again, moving the stored one to
/// the store's quarantine; without it a repeat is reused.
#[test]
fn force_computes_again_for_both_sources() {
    for (what, line) in both_sources() {
        let fresh = tempfile::tempdir().unwrap();
        let root = fresh.path().join("camdl-store");
        let cwd = workdir(&root);
        let first = predict_in(cwd.path(), &root, &line);
        assert!(first.status.success(), "{what}: {}", String::from_utf8_lossy(&first.stderr));
        let forced = predict_in(cwd.path(), &root, &[line.as_slice(), &["--force"]].concat());
        let err = String::from_utf8_lossy(&forced.stderr);
        assert!(forced.status.success(), "{what}: {err}");
        assert!(!err.contains("reused the stored prediction") && err.contains("predict: requests="), "{what}: computed again:\n{err}");
        let quarantined = files_under(&root.join(".quarantine"));
        assert!(quarantined.keys().any(|k| k.ends_with("predictive.json")), "{what}: the stored prediction is quarantined: {:?}", quarantined.keys());
        assert_eq!(predictions(&root).len(), 1, "{what}: one prediction stays stored");
    }
}

/// `-o DIR` exports a copy of the prediction's result files, byte for byte,
/// both when it is computed and when it is reused.
#[test]
fn output_exports_the_result_files_for_both_sources() {
    for (what, line) in both_sources() {
        let fresh = tempfile::tempdir().unwrap();
        let root = fresh.path().join("camdl-store");
        let cwd = workdir(&root);
        for dir in ["computed", "reused"] {
            let out = predict_in(cwd.path(), &root, &[line.as_slice(), &["-o", dir]].concat());
            assert!(out.status.success(), "{what} ({dir}): {}", String::from_utf8_lossy(&out.stderr));
            let (folder, _) = &predictions(&root)[0];
            let mut stored = files_under(folder);
            stored.retain(|k, _| k != "identity.json" && k != "run.json");
            let exported = files_under(&cwd.path().join(dir));
            assert!(!exported.is_empty(), "{what} ({dir}): nothing exported");
            assert_eq!(exported, stored, "{what} ({dir}): the export is the stored result files");
        }
    }
}

// ── Review fixes ─────────────────────────────────────────────────────────────

/// A stored prediction whose report records a deterministic failure fails
/// a rerun that reuses it as it failed the run that computed it: exit 1,
/// with the failure named, for both sources. The failure is a quantity that
/// is +inf on every draw (`ratio`, a peak over `never`, a count that is 0),
/// which the prediction drops and records while writing everything else.
#[test]
fn a_reused_prediction_with_failures_exits_1_for_both_sources() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let with_ratio = model().replace("  peak_I = max(I)\n", "  peak_I = max(I)\n  never = count_above(I, 1.0e9)\n  ratio = peak_I / never\n");
    assert_ne!(with_ratio, model(), "the fixture's quantities block moved");
    std::fs::write(cwd.path().join("ratio.camdl"), with_ratio).unwrap();
    // A posterior fit of the daily cases alone, as the fixed point's data
    // binds the daily cases alone.
    let daily_only = FIT
        .replace("camdl = \"model.camdl\"", "camdl = \"ratio.camdl\"")
        .replace("weekly_cases = \"weekly_cases.tsv\"\n", "")
        .replace("survey = \"survey.tsv\"\n", "");
    std::fs::write(cwd.path().join("fit_daily.toml"), daily_only).unwrap();
    let fitted = camdl(
        cwd.path(),
        &root,
        &["fit", "run", "fit_daily.toml", "--label", "daily", "--progress", "none"].map(String::from),
        &[],
    );
    assert!(fitted.status.success(), "{}", String::from_utf8_lossy(&fitted.stderr));
    let posterior: Vec<&str> = vec!["predict", "@daily", "--condition", "none", "--n-draws", "4"];
    let fixed: Vec<&str> = FIXED.iter().map(|a| if *a == "model.camdl" { "ratio.camdl" } else { a }).collect();
    for (what, line) in [("posterior", posterior), ("fixed point", fixed)] {
        let first = predict_in(cwd.path(), &root, &line);
        let err = String::from_utf8_lossy(&first.stderr);
        assert_eq!(first.status.code(), Some(1), "{what}: the computing run fails:\n{err}");
        assert!(err.contains("quantity `ratio`"), "{what}: {err}");
        let second = predict_in(cwd.path(), &root, &line);
        let err = String::from_utf8_lossy(&second.stderr);
        assert!(err.contains("reused the stored prediction"), "{what}: {err}");
        assert_eq!(second.status.code(), Some(1), "{what}: the reusing run fails too:\n{err}");
        assert!(err.contains("✗") && err.contains("quantity `ratio`"), "{what}: the failure is named:\n{err}");
    }
}

/// A posterior prediction given no `--model` compiles nothing, so
/// `--no-licm` changes nothing: with and without it, one prediction with one
/// set of bytes.
#[test]
fn no_licm_changes_no_posterior_prediction() {
    let (off, on) = crate::input_fixtures::predict_no_licm();
    let h = Harness { base: off.clone() };
    let a = h.run(&off, None).unwrap();
    let b = h.run(&on, None).unwrap();
    let ids = |o: &Observed| o.results.iter().map(|r| (r.kind.clone(), r.run_id, r.files.clone())).collect::<Vec<_>>();
    assert!(!a.results.is_empty());
    assert_eq!(ids(&a), ids(&b), "--no-licm moved a posterior prediction");
}

#[path = "score_tests.rs"]
mod score;
#[path = "compare_tests.rs"]
mod compare;
#[path = "supplied_tests.rs"]
mod supplied;
#[path = "reweight_tests.rs"]
mod reweight;
#[path = "fixed_point_rows_tests.rs"]
mod fixed_point_rows;


/// The stored forecast `forecast.json` under `root` whose options have
/// `state_source = source` and, when given, `replicates`.
fn forecast_manifest(root: &Path, source: &str, replicates: Option<u64>) -> serde_json::Value {
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.file_name().is_some_and(|n| n == "forecast.json") {
                let m: serde_json::Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
                if m["options"]["state_source"] == source
                    && replicates.is_none_or(|r| m["options"]["replicates"].as_u64() == Some(r))
                {
                    return m;
                }
            }
        }
    }
    panic!("no forecast with state_source {source} under {}", root.display())
}

/// `--state-source fit` on the PGAS fit `@pgas` runs each draw from its own
/// stored state, records the source, the draw counts and the replicates, and
/// keys them in its address; the default is the filter. Every request the fit
/// source cannot serve is refused with its reason, and nothing is substituted
/// for the source asked for: another method's fit, a later origin, scenario
/// arms, a target begun before the origin, `--replicates` under the filter,
/// `--particles` under the fit's states, and either flag outside a forecast.
/// (A PGAS fit missing a stored state is refused by `OriginEnsemble::from_fit`,
/// whose tests cover it; a stored run missing the file is refused by the store.)
#[test]
fn a_forecast_from_a_pgas_fits_states_runs_and_each_request_it_cannot_serve_is_refused() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let run = |line: &[&str]| {
        let mut v = vec!["predict"];
        v.extend_from_slice(line);
        predict_in(cwd.path(), &root, &v)
    };
    let base = ["@pgas", "--horizon", "1 weeks", "--stream", "daily_cases", "--n-draws", "4"];
    let with = |extra: &[&'static str]| -> Vec<&'static str> { base.iter().copied().chain(extra.iter().copied()).collect() };
    let refused = |line: &[&str], want: &[&str]| {
        let out = run(line);
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(!out.status.success(), "{line:?} ran:\n{err}");
        for w in want {
            assert!(err.contains(w), "{line:?}: missing {w:?} in:\n{err}");
        }
    };

    let out = run(&with(&["--state-source", "fit", "--replicates", "5"]));
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let m = forecast_manifest(&root, "fit", Some(5));
    assert_eq!(m["state_source"]["source"], "fit");
    assert_eq!(m["state_source"]["draws"]["selected"], 4);
    assert_eq!(m["state_source"]["draws"]["with_state"], m["state_source"]["draws"]["posterior"]);
    assert_eq!((m["state_source"]["replicates_per_draw"].as_u64(), m["n_particles"].as_u64()), (Some(5), Some(5)));
    assert_eq!(m["options"]["replicates"], 5);
    assert!(m["options"].get("particles").is_none() && m.get("filter_diagnostics").is_none(), "{m}");
    assert_eq!(m["options"]["origin_ensemble"], m["state_source"]["ensemble_digest"]);
    let out = run(&base);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(forecast_manifest(&root, "filter", None)["state_source"]["source"], "filter", "the default is the filter");
    // The fit source's defaults: 25 replicates of up to 4000 draws, here the
    // whole cloud, which holds more draws than the filter source's default:
    // the parameter sets and the stored states are one selection of them.
    let out = run(&["@pgas", "--horizon", "1 weeks", "--stream", "daily_cases", "--state-source", "fit"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let m = forecast_manifest(&root, "fit", Some(25));
    assert_eq!(m["options"]["n_draws"], 4000);
    assert!(m["state_source"]["draws"]["posterior"].as_u64().unwrap() > crate::fit::predict::DEFAULT_PREDICT_DRAWS as u64, "{m}");
    assert_eq!(m["state_source"]["draws"]["selected"], m["state_source"]["draws"]["posterior"]);

    refused(&["@fit", "--horizon", "1 weeks", "--stream", "daily_cases", "--n-draws", "4", "--state-source", "fit"],
        &["--state-source fit cannot be used here", "stores no latent state", "--state-source filter"]);
    refused(&["@pgas", "--horizon", "1 weeks", "--origin", "28", "--data", "daily_cases=daily_cases.tsv", "--stream",
        "daily_cases", "--n-draws", "4", "--state-source", "fit"], &["an origin after the training rows"]);
    refused(&with(&["--scenario", "vax", "--state-source", "fit"]), &["scenario or sweep arms"]);
    refused(&["@pgas", "--horizon", "1 weeks", "--stream", "weekly_cases", "--n-draws", "4", "--state-source", "fit"],
        &["'weekly_cases' beginning at t = 21 begins before the origin"]);
    refused(&with(&["--replicates", "5"]), &["--replicates sets the forward replicates"]);
    refused(&with(&["--state-source", "fit", "--particles", "20"]), &["--particles sets the filter's particles"]);
    refused(&with(&["--state-source", "fit", "--replicates", "0"]), &["--replicates must be at least 1"]);
    refused(&["@pgas", "--condition", "none", "--n-draws", "4", "--state-source", "fit"], &["--state-source sets", "not a forecast"]);
}
