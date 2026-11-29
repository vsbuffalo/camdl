//! The refusals of [`OriginEnsemble::from_fit`], each on a two-chain fit of
//! three draws per chain written to a temporary method directory, and the
//! ensemble it builds when nothing is wrong.

use super::*;
use crate::fit::predict::{DrawKeys, PosteriorDraws};
use crate::fit::restart_states::RestartLayout;
use indexmap::IndexMap;
use sim::inference::restart::OpenBin;

const MODEL: &str = "m0";

fn beta(chain: usize, draw: usize) -> f64 {
    0.05 + 0.001 * (10 * chain + draw) as f64 + 1e-17 * draw as f64
}

fn state(chain: usize, draw: usize) -> RestartState {
    RestartState {
        t: 42.0,
        counts: vec![10 + chain as i64, draw as i64, 5],
        bins: vec![OpenBin { slot: "cases".into(), opened_at: 35.0, count: draw as u64 }],
    }
}

/// A fit's method directory and its cloud. `edit` changes the text of chain
/// 1's file before it is written.
struct Fit {
    dir: tempfile::TempDir,
    posterior: PosteriorDraws,
}

fn fit(edit: impl Fn(String) -> String) -> Fit {
    let dir = tempfile::tempdir().unwrap();
    let layout = RestartLayout {
        params: vec!["beta".into()],
        compartments: vec!["S".into(), "I".into(), "R".into()],
        slots: vec!["cases".into()],
    };
    let mut draws = Vec::new();
    let mut per_draw = Vec::new();
    for chain in 0..2 {
        let mut text = layout.header(MODEL, 0.0);
        for draw in 0..3 {
            text += &layout.row(chain, 100 + draw, &[beta(chain, draw)], &state(chain, draw)).unwrap();
            draws.push(IndexMap::from([("beta".to_string(), beta(chain, draw)), ("rho".to_string(), 0.9)]));
            per_draw.push(Some((chain, 100 + draw)));
        }
        let text = if chain == 1 { edit(text) } else { text };
        std::fs::create_dir_all(dir.path().join(format!("chain_{chain}"))).unwrap();
        std::fs::write(dir.path().join(format!("chain_{chain}/restart_states.tsv")), text).unwrap();
    }
    let rows = (0..per_draw.len()).collect();
    let posterior = PosteriorDraws::new(draws, "pgas".into(), None, crate::args::types::ForwardBackend::ChainBinomial,
        crate::fit::predict::ConvergenceStatus::NotAssessed)
        .unwrap()
        .with_keys(DrawKeys { method_dir: dir.path().to_path_buf(), per_draw, rows })
        .unwrap();
    Fit { dir, posterior }
}

fn expected() -> Expected<'static> {
    Expected { origin: 42.0, model_hash: MODEL, t_start: 0.0, compartments: 3 }
}

fn refusal(f: &Fit, e: &Expected<'_>) -> String {
    OriginEnsemble::from_fit(&f.posterior, &[0, 2, 4], e).expect_err("refused")
}

#[test]
fn an_intact_fit_pairs_each_selected_draw_with_its_own_state() {
    let f = fit(|t| t);
    let e = OriginEnsemble::from_fit(&f.posterior, &[0, 2, 4], &expected()).unwrap();
    assert_eq!(e.counts(), EnsembleCounts { posterior: 6, with_state: 6, selected: 3 });
    let got: Vec<((usize, usize), RestartState)> = e.draws().iter().map(|d| (d.draw.key.unwrap(), d.state.clone())).collect();
    assert_eq!(got, vec![((0, 100), state(0, 0)), ((0, 102), state(0, 2)), ((1, 101), state(1, 1))]);
    let other = OriginEnsemble::from_fit(&f.posterior, &[0, 2, 5], &expected()).unwrap();
    assert_ne!(e.digest(), other.digest(), "the digest depends on the draws selected");
    drop(f.dir);
}

#[test]
fn a_fit_missing_a_state_for_any_draw_is_refused_not_thinned() {
    // Chain 1's draw 102 is not selected, and still refuses the fit.
    let f = fit(|t| t.lines().filter(|l| !l.starts_with("1\t102\t")).map(|l| format!("{l}\n")).collect());
    let why = refusal(&f, &expected());
    assert!(why.contains("no restart state for 1 of its 6 posterior draws (chains {1})"), "{why}");
    assert!(why.contains("--state-source filter") && why.contains("camdl fit run"), "{why}");
}

#[test]
fn a_fit_without_restart_files_is_refused_with_the_way_out() {
    let f = fit(|t| t);
    std::fs::remove_file(f.dir.path().join("chain_0/restart_states.tsv")).unwrap();
    std::fs::remove_file(f.dir.path().join("chain_1/restart_states.tsv")).unwrap();
    let why = refusal(&f, &expected());
    assert!(why.contains("no restart state for 6 of its 6"), "{why}");
}

#[test]
fn a_state_with_another_draws_parameters_is_refused() {
    // Chain 1's states shifted by one row: each row carries its neighbour's beta.
    let f = fit(|t| {
        let lines: Vec<&str> = t.lines().collect();
        let mut out = format!("{}\n{}\n", lines[0], lines[1]);
        let rows = &lines[2..];
        for (i, row) in rows.iter().enumerate() {
            let mut cells: Vec<String> = row.split('\t').map(String::from).collect();
            cells[3] = rows[(i + 1) % rows.len()].split('\t').nth(3).unwrap().to_string();
            out += &(cells.join("\t") + "\n");
        }
        out
    });
    let why = refusal(&f, &expected());
    assert!(why.contains("(chain 1, draw 101)") && why.contains("used only with the parameters"), "{why}");
}

#[test]
fn a_parameter_one_ulp_off_is_refused() {
    let f = fit(|t| t.replace(&format!("{:.17e}", beta(1, 1)), &format!("{:.17e}", f64::from_bits(beta(1, 1).to_bits() + 1))));
    assert!(refusal(&f, &expected()).contains("(chain 1, draw 101)"));
}

#[test]
fn a_state_short_of_the_origin_is_refused() {
    let f = fit(|t| t.replace("1\t101\t42.0\t", "1\t101\t41.0\t"));
    let why = refusal(&f, &expected());
    assert!(why.contains("is at t = 41") && why.contains("origin is t = 42"), "{why}");
}

#[test]
fn a_file_of_another_model_or_run_start_is_refused() {
    let f = fit(|t| t.replacen("model=m0", "model=m1", 1));
    assert!(refusal(&f, &expected()).contains("holds the states of model m1"));
    let f = fit(|t| t.replacen("t_start=0.0", "t_start=1.0", 1));
    assert!(refusal(&f, &expected()).contains("starting at t = 1"));
}

#[test]
fn a_state_of_another_compartment_count_is_refused() {
    let f = fit(|t| t);
    let why = refusal(&f, &Expected { compartments: 4, ..expected() });
    assert!(why.contains("holds 3 compartment counts; the model has 4"), "{why}");
}

#[test]
fn a_draw_stored_twice_is_refused() {
    let f = fit(|t| {
        let dup = t.lines().nth(2).unwrap().to_string();
        format!("{t}{dup}\n")
    });
    assert!(refusal(&f, &expected()).contains("two restart states are stored for (chain 1, draw 100)"));
}
