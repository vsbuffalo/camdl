//! `camdl predict`'s free-forward rows past the data end by `simulate { to }`
//! and are never refused for a period boundary the run did not record.
//!
//! A row's predictive value is the difference of the recorded cumulative flow
//! at its two period boundaries, so both boundaries must be recorded trajectory
//! output times (`project_coverages`). Past the data the rows are the stream's
//! declared periods that end by `simulate { to }`. Under a closing `covers`
//! form the label is not the close: `ending_on(time, 7 'days)` says the row
//! labelled `D` covers `[D−6, D+1)`, so the week labelled with the horizon
//! itself closes one day past it and is not written. Every boundary of a row
//! that is written lies inside the run, and a boundary off the output grid is
//! recorded as an extra snapshot rather than refused.
//!
//! These tests pin the closing form, the windowed form, a real-shaped record
//! with uneven windows, and the `quantities/` sidecar, which stops at
//! `simulate { to }`.
//!
//! ## The oracle
//!
//! One-way decay `A --> B @ mu * A` with `mu * t_end ≈ 0.2`, so the flow per
//! week is very nearly constant (70 falling to 60 over the record). Every
//! forecast row is a 7-day bin of that flow, so the last row must sit with its
//! neighbours; a row that had lost a day of its window, or opened at the model
//! origin, would not. No fitted parameter enters the comparison.

mod fit_store_support;

use std::path::{Path, PathBuf};
use std::process::Command;

/// The newest `report*.json` (one written by every predict) in a prediction
/// folder.
fn newest_report(d: &Path) -> Option<std::time::SystemTime> {
    std::fs::read_dir(d).ok()?.flatten()
        .filter(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            n.starts_with("report") && n.ends_with(".json")
        })
        .filter_map(|e| e.metadata().and_then(|m| m.modified()).ok())
        .max()
}

fn binary() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join("../../target/release/camdl")
}

fn skip_if_missing_binary() -> PathBuf {
    let bin = binary();
    assert!(
        bin.exists(),
        "release camdl binary missing: {} — run `make build-rust` or `make test`",
        bin.display()
    );
    bin
}

fn run(bin: &Path, dir: &Path, args: &[&str]) -> std::process::Output {
    Command::new(bin).env_remove("CLICOLOR_FORCE")
        .args(args)
        .current_dir(dir)
        .env("CAMDL_STORE", dir.join("store"))
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .output()
        .expect("spawn camdl")
}

fn tempdir(tag: &str) -> PathBuf {
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir()
        .join(format!("camdl_fcast_close_{}_{}_{}", tag, std::process::id(), ns));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

/// `<sub>/<name>.tsv` in the prediction under the store at `root` that the
/// latest `camdl predict` wrote (the one whose `report*.json` is newest).
fn find_artifact(root: &Path, sub: &str, name: &str) -> Option<PathBuf> {
    let latest = fit_store_support::predictions(root)
        .into_iter()
        .filter_map(|d| Some((newest_report(&d)?, d)))
        .max_by_key(|(t, _)| *t)?
        .1;
    let p = latest.join(sub).join(format!("{name}.tsv"));
    p.is_file().then_some(p)
}

/// `(time, q50)` for every row of a banded TSV on the given horizon. `horizon`
/// is `None` for the `quantities/` sidecar, which carries no such column.
fn q50_by_time(tsv: &str, horizon: Option<&str>) -> Vec<(f64, f64)> {
    let mut lines = tsv.lines();
    let header: Vec<&str> = lines.next().expect("header").split('\t').collect();
    let ix = |name: &str| {
        header
            .iter()
            .position(|h| *h == name)
            .unwrap_or_else(|| panic!("column {name} in header {header:?}"))
    };
    let (c_time, c_q50) = (ix("time"), ix("q50"));
    let c_hor = horizon.map(|_| ix("mode"));
    let mut out = Vec::new();
    for l in lines {
        let c: Vec<&str> = l.split('\t').collect();
        if let (Some(i), Some(want)) = (c_hor, horizon) {
            if c[i] != want {
                continue;
            }
        }
        out.push((c[c_time].parse::<f64>().unwrap(), c[c_q50].parse::<f64>().unwrap()));
    }
    out
}

fn at(rows: &[(f64, f64)], t: f64) -> f64 {
    rows.iter()
        .find(|(rt, _)| (*rt - t).abs() < 1e-9)
        .unwrap_or_else(|| panic!("no row at t = {t}; rows: {rows:?}"))
        .1
}

// ── The models ──────────────────────────────────────────────────────────────

/// Weekly rows labelled by the last day they cover, the reported shape:
/// `ending_on(time, 7 'days)` on labels 7, 14, …, 161, an
/// observation-anchored horizon 55 days past the end of the last of them
/// (`last_obs` is the end of row 161's period, 162; the horizon is t = 217),
/// and a daily trajectory grid. The `covers` form alone declares the weeks:
/// an `emit_schedule = every 7 'days` would give `[0, 7)`, `[7, 14)`, …, which
/// cut across the rows' `[1, 8)`, `[8, 15)`, … . The weeks past the data are
/// labelled 168 to 210; the week labelled 217 would cover `[211, 218)`, which
/// ends after the horizon.
const MODEL_ENDING_ON: &str = r#"
time_unit = 'days

compartments { A, B }

parameters {
  mu : rate  in [0.0005, 0.002] ~ log_normal(mu = -6.9, sigma = 1.0)
  N0 : count
}

transitions {
  flow : A --> B  @ mu * A
}

init { A = N0  B = 0 }

simulate {
  from = 0 'days
  to   = last_obs + 55 'days
  dt   = 1 'days
}

output { trajectories { every = 1 'days } }

observations {
  cases {
    columns       { time : time, cases : count }
    covers        = ending_on(time, 7 'days)
    projected     = incidence(flow)
    cases ~ poisson(rate = projected)
  }
}
"#;

/// Weekly periods stated as `window_start`/`window_stop` columns, on the
/// weeks the `emit_schedule` gives (`every 7 'days` from `simulate { from }`
/// = 0). The stop is the stream's time axis, so the labels are 7, 14, …, 161
/// and the horizon is 217; past the data the rows are the schedule's periods,
/// each labelled by its stop.
const MODEL_WINDOWED: &str = r#"
time_unit = 'days

compartments { A, B }

parameters {
  mu : rate  in [0.0005, 0.002] ~ log_normal(mu = -6.9, sigma = 1.0)
  N0 : count
}

transitions {
  flow : A --> B  @ mu * A
}

init { A = N0  B = 0 }

simulate {
  from = 0 'days
  to   = last_obs + 8 'weeks
  dt   = 1 'days
}

output { trajectories { every = 1 'days } }

observations {
  cases {
    columns       { win_start : window_start, win_stop : window_stop,
                    cases : count }
    projected     = incidence(flow)
    emit_schedule = every 7 'days
    cases ~ poisson(rate = projected)
  }
}
"#;

/// `MODEL_ENDING_ON` plus a series quantity and a reduction over it. Both are
/// reported over the window `simulate { to }` declares, never over the day the
/// emission grid was widened by.
fn model_with_quantities() -> String {
    MODEL_ENDING_ON.replace(
        "observations {",
        "quantities {\n  cum_b   = B\n  final_b = final(B)\n}\n\nobservations {",
    )
}

/// Flow over each `[L−6, L+1)` at mu = 1e-3, N0 = 10000:
/// `N0 (e^{−mu·(L−6)} − e^{−mu·(L+1)})`.
const CASES: &str = "time\tcases\n7\t70\n14\t69\n21\t69\n28\t68\n35\t68\n42\t67\n49\t67\n\
56\t66\n63\t66\n70\t65\n77\t65\n84\t65\n91\t64\n98\t64\n105\t63\n112\t63\n119\t62\n\
126\t62\n133\t61\n140\t61\n147\t61\n154\t60\n161\t60\n";

/// The same counts, written as explicit windows on the schedule's weeks.
const CASES_WINDOWED: &str = "win_start\twin_stop\tcases\n0\t7\t70\n7\t14\t69\n14\t21\t69\n\
21\t28\t68\n28\t35\t68\n35\t42\t67\n42\t49\t67\n49\t56\t66\n56\t63\t66\n63\t70\t65\n\
70\t77\t65\n77\t84\t65\n84\t91\t64\n91\t98\t64\n98\t105\t63\n105\t112\t63\n112\t119\t62\n\
119\t126\t62\n126\t133\t61\n133\t140\t61\n140\t147\t61\n147\t154\t60\n154\t161\t60\n";

/// A chain-binomial fit — the backend the case was reported on, and the one
/// whose output times must land on the `dt` grid.
const FIT_TOML: &str = r#"store = "store"

[model]
camdl = "model.camdl"

[data.observations]
cases = "cases.tsv"

[estimate]
mu = { bounds = [0.0005, 0.002], start = 0.001 }

[fixed]
N0 = 10000

[method]
algorithm = "pmmh"
backend = "chain_binomial"
chains = 2
particles = 200
iterations = 300
burn_in = 100
thin = 1
"#;

fn setup(tag: &str, model: &str, cases: &str) -> PathBuf {
    let tmp = tempdir(tag);
    std::fs::write(tmp.join("model.camdl"), model).unwrap();
    std::fs::write(tmp.join("cases.tsv"), cases).unwrap();
    std::fs::write(tmp.join("fit.toml"), FIT_TOML).unwrap();
    tmp
}

fn fit_then_predict(bin: &Path, tmp: &Path, extra: &[&str]) -> std::process::Output {
    let out = run(bin, tmp, &["fit", "run", "fit.toml", "--seed", "1", "--label", "fit"]);
    assert!(
        out.status.success(),
        "fit run failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let mut args =
        vec!["predict", "@fit", "--seed", "1", "--n-draws", "40"];
    args.extend_from_slice(extra);
    run(bin, tmp, &args)
}

// ── The headline: a week closing past the horizon is not written ────────────

#[test]
fn a_week_closing_past_the_horizon_is_not_written_and_nothing_is_refused() {
    let bin = skip_if_missing_binary();
    let tmp = setup("ending_on", MODEL_ENDING_ON, CASES);

    let out = fit_then_predict(&bin, &tmp, &["--condition", "none"]);
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "predict must write the weeks that end by the horizon.\nstdout={}\n\
         stderr={stderr}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(
        !stderr.contains("not a recorded output time"),
        "no period boundary is refused:\n{stderr}"
    );
    assert!(
        !stderr.contains("Integrating to"),
        "no row closes past the horizon, so the run is not extended:\n{stderr}"
    );

    let cases_txt = std::fs::read_to_string(
        find_artifact(&tmp.join("store"), "predictive", "cases").expect("predictive/cases.tsv"),
    )
    .unwrap();
    let ff = q50_by_time(&cases_txt, Some("free_forward"));
    let past: Vec<f64> = ff.iter().map(|(t, _)| *t).filter(|t| *t > 161.0).collect();
    assert_eq!(
        past,
        [168.0, 175.0, 182.0, 189.0, 196.0, 203.0, 210.0],
        "the weeks past the data that end by t = 217; the week labelled 217 covers \
         [211, 218):\n{cases_txt}"
    );

    // The last week written is a whole 7-day bin like its neighbour, not a
    // partial window and not an accumulation from the origin.
    let ratio = at(&ff, 210.0) / at(&ff, 203.0);
    assert!(
        (0.75..1.3).contains(&ratio),
        "the week labelled 210 must carry the same 7 days of flow as the week \
         before it: q50(210)/q50(203) = {ratio:.3}\n{cases_txt}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

// ── The other declaration: a windowed stream on its schedule ────────────────

/// Past the data, a `window_start`/`window_stop` stream's rows are the
/// periods of its `emit_schedule`, labelled by their stops, through the
/// horizon. Each closes at its label, inside the run, so nothing extends it.
#[test]
fn a_windowed_stream_continues_on_its_schedule_to_the_horizon() {
    let bin = skip_if_missing_binary();
    let tmp = setup("windowed", MODEL_WINDOWED, CASES_WINDOWED);

    let out = fit_then_predict(&bin, &tmp, &["--condition", "none"]);
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "predict failed:\nstdout={}\nstderr={stderr}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(!stderr.contains("Integrating to"), "nothing extends the run:\n{stderr}");

    let cases_txt = std::fs::read_to_string(
        find_artifact(&tmp.join("store"), "predictive", "cases").expect("predictive/cases.tsv"),
    )
    .unwrap();
    let ff = q50_by_time(&cases_txt, Some("free_forward"));
    let past: Vec<f64> = ff.iter().map(|(t, _)| *t).filter(|t| *t > 161.0).collect();
    assert_eq!(
        past,
        [168.0, 175.0, 182.0, 189.0, 196.0, 203.0, 210.0, 217.0],
        "the schedule's weeks past the data, through the horizon (last_obs 161 + \
         8 weeks) and no further; rows: {ff:?}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

/// The same counts over windows one day later, `[1, 8)` to `[155, 162)`, which
/// cut across the schedule's weeks `[0, 7)`, `[7, 14)`, … . Which periods
/// follow the data is then not declared, so the stream has no rows past its
/// data and the run names the disagreement.
const CASES_WINDOWED_OFF_SCHEDULE: &str = "win_start\twin_stop\tcases\n1\t8\t70\n8\t15\t69\n15\t22\t69\n\
22\t29\t68\n29\t36\t68\n36\t43\t67\n43\t50\t67\n50\t57\t66\n57\t64\t66\n64\t71\t65\n\
71\t78\t65\n78\t85\t65\n85\t92\t64\n92\t99\t64\n99\t106\t63\n106\t113\t63\n113\t120\t62\n\
120\t127\t62\n127\t134\t61\n134\t141\t61\n141\t148\t61\n148\t155\t60\n155\t162\t60\n";

#[test]
fn a_windowed_stream_off_its_schedule_stops_at_its_data_and_says_so() {
    let bin = skip_if_missing_binary();
    let tmp = setup("off_schedule", MODEL_WINDOWED, CASES_WINDOWED_OFF_SCHEDULE);

    let out = fit_then_predict(&bin, &tmp, &["--condition", "none"]);
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "predict failed:\nstdout={}\nstderr={stderr}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(
        stderr.contains("stream 'cases' has no free-forward rows past its data")
            && stderr.contains("[1, 8)")
            && stderr.contains("[0, 7)"),
        "the run names the row and the schedule period that disagree:\n{stderr}"
    );

    let cases_txt = std::fs::read_to_string(
        find_artifact(&tmp.join("store"), "predictive", "cases").expect("predictive/cases.tsv"),
    )
    .unwrap();
    let ff = q50_by_time(&cases_txt, Some("free_forward"));
    let last = ff.iter().map(|(t, _)| *t).fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(last, 162.0, "no row past the data; rows: {ff:?}");

    let _ = std::fs::remove_dir_all(&tmp);
}

// ── The real-shaped fixture (gh#878) ────────────────────────────────────────
//
// The models above are two-compartment decay on a regular weekly grid. The
// committed fixture is a calendar-anchored two-province model fitted to a
// bulletin whose rows state ISO-dated windows of uneven width, one of them
// carrying no count. The forecast tail has to continue from that.

fn real_shaped(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/real_shaped").join(name)
}

const REAL_SHAPED_ORIGIN: &str = "2026-06-29";

fn day_of(date: &str) -> f64 {
    ir::caltime::date_to_internal(REAL_SHAPED_ORIGIN, date, "days")
        .unwrap_or_else(|e| panic!("cannot read '{date}' through the origin: {e:?}"))
}

/// A short posterior on the fixture's two bulletin streams: enough draws to
/// band, few enough to run in a second.
const REAL_SHAPED_FIT_TOML: &str = r#"store = "store"

[model]
camdl = "surveillance.camdl"

[data.observations]
cases = "bulletin.tsv"
in_care = "bulletin.tsv"

[estimate]
beta = { bounds = [0.25, 0.5], start = 0.35 }

[fixed]
gamma = 0.2
rho = 0.5
psi = 0.3
k = 20

[method]
algorithm = "pmmh"
backend = "chain_binomial"
chains = 2
particles = 100
iterations = 120
burn_in = 40
thin = 1
"#;

/// `camdl predict` on a short fit of the real-shaped bulletin. The record is
/// dated, irregular and holed, and it ends fourteen days before
/// `simulate { to }`.
///
/// The prevalence stream `in_care` reads the state at the instants of its
/// daily `emit_schedule`, so past the data it has a row for every day through
/// the horizon. The incidence stream `cases` states its windows in the file,
/// and some of them span several days of its daily schedule, so the periods
/// after its last row are not declared: it has no row past the data, and the
/// run names the window and the schedule period that disagree.
#[test]
fn fit_predict_on_the_real_shaped_record_continues_only_the_declared_stream() {
    let bin = skip_if_missing_binary();
    let tmp = tempdir("real_shaped");
    for f in ["surveillance.camdl", "bulletin.tsv"] {
        std::fs::copy(real_shaped(f), tmp.join(f)).unwrap();
    }
    std::fs::write(tmp.join("fit.toml"), REAL_SHAPED_FIT_TOML).unwrap();

    // The two ends of the forecast, read off the fixture rather than written
    // out here: the last period the bulletin states, and the model's horizon.
    let bulletin = std::fs::read_to_string(real_shaped("bulletin.tsv")).unwrap();
    let last_obs = day_of(bulletin.lines().last().unwrap().split('\t').nth(1).unwrap());
    let src = std::fs::read_to_string(real_shaped("surveillance.camdl")).unwrap();
    let horizon: f64 = src
        .lines()
        .find_map(|l| l.trim().strip_prefix("to   = ")?.strip_suffix(" 'days")?.parse().ok())
        .expect("the model states its horizon in days");
    assert!(horizon > last_obs, "the fixture must have days past the data");

    let out = fit_then_predict(&bin, &tmp, &["--condition", "none"]);
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "predict must run on the real-shaped record:\nstdout={}\nstderr={stderr}",
        String::from_utf8_lossy(&out.stdout),
    );

    let ff = |stream: &str| -> Vec<(f64, f64)> {
        let tsv = std::fs::read_to_string(
            find_artifact(&tmp.join("store"), "predictive", stream)
                .unwrap_or_else(|| panic!("predictive/{stream}.tsv")),
        )
        .unwrap();
        q50_by_time(&tsv, Some("free_forward"))
    };

    let in_care = ff("in_care");
    let mut t = last_obs + 1.0;
    while t <= horizon {
        assert!(
            in_care.iter().any(|(rt, _)| (rt - t).abs() < 1e-9),
            "stream 'in_care': no free_forward row at t = {t}; rows: {in_care:?}"
        );
        t += 1.0;
    }
    let last = in_care.iter().map(|(t, _)| *t).fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(last, horizon, "stream 'in_care' runs to the declared horizon and no further");

    let cases = ff("cases");
    let last = cases.iter().map(|(t, _)| *t).fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(last, last_obs, "stream 'cases' has no row past its data; rows: {cases:?}");
    assert!(
        stderr.contains("stream 'cases' has no free-forward rows past its data")
            && stderr.contains("emit_schedule gives"),
        "the run names the disagreement between the windows and the schedule:\n{stderr}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

// ── The sidecar keeps the declared horizon ──────────────────────────────────

/// `quantities {}` is reported over the window `simulate { to }` declares, so a
/// series must not gain a row past it and a reduction must not fold a day the
/// model does not declare.
#[test]
fn the_quantities_sidecar_stops_at_the_declared_horizon() {
    let bin = skip_if_missing_binary();
    let tmp = setup("quantities", &model_with_quantities(), CASES);

    let out = fit_then_predict(&bin, &tmp, &["--condition", "none"]);
    assert!(
        out.status.success(),
        "predict failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let series = std::fs::read_to_string(
        find_artifact(&tmp.join("store"), "quantities-model", "cum_b").expect("quantities/cum_b.tsv"),
    )
    .unwrap();
    let rows = q50_by_time(&series, None);
    let last = rows.iter().map(|(t, _)| *t).fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(
        last, 217.0,
        "the series quantity is emitted on the declared window [0, 217], not on \
         any later grid; rows end at {last}"
    );

    // The reduction folds the same window: `final(B)` is the series' own last
    // value, so a reduction over a longer grid would disagree with the row
    // above it.
    let scalar = std::fs::read_to_string(
        find_artifact(&tmp.join("store"), "quantities-model", "final_b")
            .expect("quantities/final_b.tsv"),
    )
    .unwrap();
    let mut lines = scalar.lines();
    let header: Vec<&str> = lines.next().expect("header").split('\t').collect();
    let c_q50 = header.iter().position(|h| *h == "q50").expect("q50 column");
    let final_b: f64 =
        lines.next().expect("one row").split('\t').nth(c_q50).unwrap().parse().unwrap();
    assert!(
        (final_b - at(&rows, 217.0)).abs() < 1e-6,
        "final(B) = {final_b} must equal the series at the declared horizon \
         ({}), not a value read one day later",
        at(&rows, 217.0)
    );

    let _ = std::fs::remove_dir_all(&tmp);
}
