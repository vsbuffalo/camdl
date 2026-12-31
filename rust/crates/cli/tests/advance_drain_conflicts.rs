//! An `advance(D)` event and the transfers it stands for meet the run's check
//! on drains that overdraw a compartment (`docs/camdl-language-spec.md`
//! §13.10) in the same cases, with the same message.
//!
//! Each conflict is written twice: once with `advance`, once with the adjacent
//! transfers written out. Both models must compile, since the compiler does
//! not check drain conflicts, and both runs must stop with one message, which
//! names the source cell, the time, the amounts and the events. Every run has
//! a store of its own, so no result is served from an earlier one.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const BACKENDS: [&str; 3] = ["ode", "gillespie", "chain-binomial"];

fn repo_root() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    Path::new(&manifest).join("../../..").canonicalize().unwrap()
}

/// A model whose only dynamics are its events: `S` stratified by `age` and
/// `risk`, and `V` a single compartment that receives the competing drain.
fn model(events: &str) -> String {
    format!(
        "time_unit = 'days\n\
         dimensions {{ age = [a0, a1, a2]  risk = [lo, hi] }}\n\
         compartments {{ S, V }}\n\
         stratify(by = age, only = [S])\n\
         stratify(by = risk, only = [S])\n\
         init {{ S[a in age, r in risk] = 100  V = 0 }}\n\
         events {{\n{events}\n}}\n\
         simulate {{ from = 0 'days  to = 30 'days }}\n"
    )
}

fn compile(dir: &Path, events: &str) -> PathBuf {
    let source = dir.join("model.camdl");
    let ir = dir.join("model.ir.json");
    std::fs::write(&source, model(events)).unwrap();
    let camdlc = repo_root().join("ocaml/_build/default/bin/camdlc.exe");
    assert!(camdlc.exists(), "compiler missing at {}", camdlc.display());
    let out = Command::new(camdlc)
        .args([source.as_os_str(), "-o".as_ref(), ir.as_os_str()])
        .output()
        .expect("run camdlc");
    assert!(
        out.status.success(),
        "camdlc refused the model with events\n{events}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    ir
}

/// Compiles the model with `events` and runs it in a new directory with a new
/// store. Returns the run's output and the text of its trajectory file, if it
/// wrote one.
fn run(events: &str, backend: &str, extra: &[&str]) -> (Output, Option<String>) {
    let dir = tempfile::tempdir().unwrap();
    let ir = compile(dir.path(), events);
    let trajectory = dir.path().join("trajectory.tsv");
    let camdl = repo_root().join("rust/target/release/camdl");
    assert!(camdl.exists(), "camdl missing at {}", camdl.display());
    let out = Command::new(camdl)
        .env_remove("CLICOLOR_FORCE")
        .env("NO_COLOR", "1")
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .arg("simulate")
        .arg(&ir)
        .arg("--store")
        .arg(dir.path().join("store"))
        .args(["--backend", backend, "--dt", "1", "--seed", "42", "-o"])
        .arg(&trajectory)
        .args(extra)
        .output()
        .expect("run camdl simulate");
    (out, std::fs::read_to_string(&trajectory).ok())
}

/// The rows of a trajectory file, each a map from column name to value.
fn trajectory_rows(text: &str) -> Vec<BTreeMap<String, String>> {
    let mut lines = text.lines().filter(|l| !l.starts_with('#') && !l.is_empty());
    let header: Vec<&str> = lines.next().expect("a header line").split('\t').collect();
    lines
        .map(|l| {
            let cells: Vec<&str> = l.split('\t').collect();
            assert_eq!(cells.len(), header.len(), "row does not match the header: {l}");
            header.iter().zip(cells).map(|(h, c)| (h.to_string(), c.to_string())).collect()
        })
        .collect()
}

/// The message of the error that stopped the run.
fn refusal(events: &str, backend: &str, extra: &[&str]) -> String {
    let (out, _) = run(events, backend, extra);
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(!out.status.success(), "{backend}: the run was not refused with events\n{events}");
    stderr
        .lines()
        .find_map(|l| l.strip_prefix("error: "))
        .unwrap_or_else(|| panic!("{backend}: no error line in:\n{stderr}"))
        .to_string()
}

/// Asserts that the model with `advance` and the model with the transfers
/// written out are refused on every backend with the same message, which holds
/// `expected`. `names` pairs each `advance` event with the written event that
/// drains the same cell.
fn assert_same_refusal(advance: &str, written: &str, names: &[(&str, &str)], expected: &str) {
    for backend in BACKENDS {
        let from_advance = refusal(advance, backend, &[]);
        assert!(
            from_advance.contains(expected),
            "{backend}: expected\n  {expected}\nin\n  {from_advance}"
        );
        let renamed = names.iter().fold(from_advance, |text, (event, written)| {
            text.replace(&format!("'{event}'"), &format!("'{written}'"))
        });
        assert_eq!(renamed, refusal(written, backend, &[]), "{backend}");
    }
}

/// The transfers `advance(age)` stands for, as one indexed event.
fn written_age_steps(name: &str, schedule: &str) -> String {
    format!(
        "{name}[(a, b) in consecutive(age), r in risk] : \
         transfer(fraction = 1, from = S[a, r], to = S[b, r]) {schedule}"
    )
}

/// `drain` beside a promotion along `age` under `schedule`.
fn assert_drain_refused(schedule: &str, drain: &str, expected: &str) {
    assert_same_refusal(
        &format!("promote : advance(age) {schedule}\n{drain}"),
        &format!("{}\n{drain}", written_age_steps("step", schedule)),
        &[("promote", "step_a0_lo")],
        expected,
    );
}

#[test]
fn a_constant_fraction_beside_a_promotion() {
    assert_drain_refused(
        "at [1, 2]",
        "vacc : transfer(fraction = 0.5, from = S[a0, lo], to = V) at [1]",
        "fractions from compartment 'S_a0_lo' sum to 1.5 (1 + 0.5) at t=1: \
         events 'promote', 'vacc'",
    );
}

#[test]
fn a_constant_expression_fraction_beside_a_promotion() {
    assert_drain_refused(
        "at [1]",
        "vacc : transfer(fraction = 1 - 0.5, from = S[a0, lo], to = V) at [1]",
        "fractions from compartment 'S_a0_lo' sum to 1.5 (1 + 0.5) at t=1: \
         events 'promote', 'vacc'",
    );
}

#[test]
fn a_count_beside_a_promotion() {
    assert_drain_refused(
        "at [1]",
        "vacc : transfer(count = 5, from = S[a0, lo], to = V) at [1]",
        "more than one `transfer` from compartment 'S_a0_lo' at t=1: \
         events 'promote', 'vacc'",
    );
}

#[test]
fn a_recurring_drain_that_fires_on_a_promotion_date() {
    let drain = "vacc : transfer(fraction = 0.5, from = S[a0, lo], to = V) \
                 { every = 5 'days  from = 5 'days  to = 20 'days }";
    // A firing inside the window, then the last one.
    for day in [10, 20] {
        assert_drain_refused(
            &format!("at [{day}]"),
            drain,
            &format!(
                "fractions from compartment 'S_a0_lo' sum to 1.5 (1 + 0.5) at t={day}: \
                 events 'promote', 'vacc'"
            ),
        );
    }
}

#[test]
fn a_recurring_promotion_on_the_date_of_a_drain() {
    assert_drain_refused(
        "{ every = 10 'days  from = 10 'days  to = 20 'days }",
        "vacc : transfer(fraction = 0.5, from = S[a0, lo], to = V) at [20]",
        "fractions from compartment 'S_a0_lo' sum to 1.5 (1 + 0.5) at t=20: \
         events 'promote', 'vacc'",
    );
}

#[test]
fn two_promotions_along_one_dimension_at_one_time() {
    assert_same_refusal(
        "promote : advance(age) at [1]\nagain : advance(age) at [1]",
        &format!("{}\n{}", written_age_steps("step", "at [1]"), written_age_steps("rep", "at [1]")),
        &[("promote", "step_a0_lo"), ("again", "rep_a0_lo")],
        "fractions from compartment 'S_a0_lo' sum to 2 (1 + 1) at t=1: \
         events 'promote', 'again'",
    );
}

#[test]
fn promotions_along_two_dimensions_that_drain_one_cell() {
    let written = format!(
        "{}\nswitch[a in age, (r, s) in consecutive(risk)] : \
         transfer(fraction = 1, from = S[a, r], to = S[a, s]) at [1]",
        written_age_steps("step", "at [1]")
    );
    assert_same_refusal(
        "promote : advance(age) at [1]\nmove_risk : advance(risk) at [1]",
        &written,
        &[("promote", "step_a0_lo"), ("move_risk", "switch_a0_lo")],
        "fractions from compartment 'S_a0_lo' sum to 2 (1 + 1) at t=1: \
         events 'promote', 'move_risk'",
    );
}

#[test]
fn one_promotion_listed_twice_at_one_time() {
    assert_same_refusal(
        "promote : advance(age) at [1, 1]",
        &written_age_steps("step", "at [1, 1]"),
        &[("promote", "step_a0_lo")],
        "event 'promote': listed fire times 1 and 1",
    );
}

/// The run's window decides: a conflict on day 20 is no error for a run that
/// ends on day 10.
#[test]
fn a_conflict_after_the_end_of_the_run_is_not_reached() {
    let drain = "vacc : transfer(fraction = 0.5, from = S[a0, lo], to = V) at [20]";
    let written = format!("{}\n{drain}", written_age_steps("step", "at [5, 20]"));
    let advance = format!("promote : advance(age) at [5, 20]\n{drain}");
    for backend in BACKENDS {
        let mut finished = Vec::new();
        for events in [&advance, &written] {
            let (out, trajectory) = run(events, backend, &["--to", "10"]);
            assert!(
                out.status.success(),
                "{backend}: a run to day 10 was refused:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
            let rows = trajectory_rows(&trajectory.expect("a finished run writes its trajectory"));
            let last = rows.last().expect("a trajectory has rows");
            assert_eq!(last["time"], "10", "{backend}: the last recorded day");
            // One promotion, on day 5, has emptied the first age group.
            assert_eq!((last["S_a0_lo"].as_str(), last["S_a1_lo"].as_str()), ("0", "100"));
            assert_eq!(last["S_a2_lo"], "200", "{backend}");
            finished.push(rows);

            let message = refusal(events, backend, &["--to", "30"]);
            assert!(
                message.contains("fractions from compartment 'S_a0_lo' sum to 1.5 (1 + 0.5) at t=20"),
                "{backend}: {message}"
            );
        }
        assert_eq!(finished[0], finished[1], "{backend}: the two models differ");
    }
}
