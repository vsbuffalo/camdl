//! Draw reweighting in one-step predictions, checked by running the release
//! binary on a PMMH fit of `tests/fixtures/reweighting/sir20.camdl`: a closed
//! SIR epidemic in a population of 20 with binomial weekly reports at a known
//! reporting probability, trained on weeks 1 to 6 (rows ending at days 7 to
//! 42) and given weeks 7 to 12 with `--data`. At 50 particles a draw's filter
//! often finds no particle able to produce week 9's five reports (the row
//! ending at day 63), so its likelihood estimate of that row is zero.

use super::*;

const REWEIGHTING: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/reweighting");

/// The fit `@rw`: two PMMH chains of 50 draws each after burn-in.
const RW_FIT: &str = r#"[model]
camdl = "sir20.camdl"

[data]
holdout_after = 42.0

[data.observations]
cases = "cases.tsv"

[estimate]
beta = { bounds = [0.0015, 0.3], start = 0.1 }

[fixed]
gamma = 0.035
rho   = 0.9
N0    = 20
I0    = 1

[method]
algorithm = "pmmh"
backend = "chain_binomial"
chains = 2
particles = 200
iterations = 70
burn_in = 20
thin = 1
"#;

/// The fixture directory and the store holding `@rw`, made once.
fn rw_fixture() -> &'static (PathBuf, PathBuf) {
    static FX: OnceLock<(PathBuf, PathBuf)> = OnceLock::new();
    FX.get_or_init(|| {
        let dir = crate::test_support::unique_temp_dir("reweight_fixture");
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["sir20.camdl", "cases.tsv"] {
            std::fs::copy(Path::new(REWEIGHTING).join(f), dir.join(f)).unwrap();
        }
        std::fs::write(dir.join("fit.toml"), RW_FIT).unwrap();
        std::fs::write(dir.join("fixed.toml"), "gamma = 0.035\nrho = 0.9\nN0 = 20\nI0 = 1\n").unwrap();
        let store = dir.join("template-store");
        let args: Vec<String> = ["fit", "run", "fit.toml", "--label", "rw", "--progress", "none"].map(String::from).into();
        let out = camdl(&dir, &store, &args, &[]);
        assert!(out.status.success(), "the fixture's fit @rw: {}", String::from_utf8_lossy(&out.stderr));
        (dir, store)
    })
}

/// A fresh copy of the reweighting fixture's files and store.
fn rw_workdir(root: &Path) -> tempfile::TempDir {
    let (dir, store) = rw_fixture();
    let d = tempfile::tempdir().unwrap();
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        if e.path().is_file() {
            std::fs::copy(e.path(), d.path().join(e.file_name())).unwrap();
        }
    }
    let copied = Command::new("cp").arg("-Rp").arg(store).arg(root).output().unwrap();
    assert!(copied.status.success(), "{}", String::from_utf8_lossy(&copied.stderr));
    d
}

fn run(cwd: &Path, root: &Path, line: &[&str]) -> Output {
    let mut args: Vec<String> = line.iter().map(|s| s.to_string()).collect();
    if line.first() == Some(&"predict") {
        args.extend(["--progress".to_string(), "none".to_string()]);
    }
    camdl(cwd, root, &args, &[])
}

fn ok(out: &Output, what: &str) -> String {
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "{what}:\n{err}");
    err
}

/// The cases file with the count of the row ending at day `day` replaced,
/// and the rows after `through` left out.
fn cases_with(cwd: &Path, name: &str, day: u32, count: u32, through: u32) -> String {
    let text = std::fs::read_to_string(cwd.join("cases.tsv")).unwrap();
    let edited: String = text
        .lines()
        .filter(|l| l.split_once('\t').is_none_or(|(t, _)| t.parse::<u32>().map_or(true, |t| t <= through)))
        .map(|l| match l.split_once('\t') {
            Some((t, _)) if t == day.to_string() => format!("{t}\t{count}\n"),
            _ => format!("{l}\n"),
        })
        .collect();
    std::fs::write(cwd.join(name), edited).unwrap();
    format!("cases={name}")
}

/// The folder of the prediction a successful `camdl predict` wrote or
/// reused, read from what it printed.
fn folder_of(out: &Output) -> PathBuf {
    let err = ok(out, "predict");
    for line in err.lines() {
        if let Some(rest) = line.strip_prefix("predict: reused the stored prediction ") {
            return PathBuf::from(rest.trim());
        }
        let wrote = line.strip_prefix("wrote ");
        if let Some(p) = wrote.and_then(|p| p.strip_suffix("/predictive.json").or_else(|| p.strip_suffix("/forecast.json"))) {
            return PathBuf::from(p);
        }
    }
    panic!("no prediction folder in:\n{err}")
}

/// The one file named `name` under `dir`.
fn find_file(dir: &Path, name: &str) -> PathBuf {
    let mut stack = vec![dir.to_path_buf()];
    let mut found = Vec::new();
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if e.file_name() == name {
                found.push(p);
            }
        }
    }
    assert_eq!(found.len(), 1, "{name} under {}: {found:?}", dir.display());
    found.pop().unwrap()
}

/// `weights.tsv` of `folder`, as (origin, chain, draw) → (log ratio, weight)
/// in their written spelling.
fn weights(folder: &Path) -> BTreeMap<(String, String, String), (String, String)> {
    tsv_rows(&std::fs::read_to_string(folder.join("weights.tsv")).unwrap())
        .into_iter()
        .map(|r| ((r["origin"].clone(), r["chain"].clone(), r["draw"].clone()), (r["log_ratio"].clone(), r["weight"].clone())))
        .collect()
}

/// The one-step band rows of `folder`'s `predictive/cases.tsv`, by `time`.
fn bands(folder: &Path) -> BTreeMap<String, BTreeMap<String, String>> {
    tsv_rows(&std::fs::read_to_string(folder.join("predictive/cases.tsv")).unwrap())
        .into_iter()
        .filter(|r| r["condition"] == "filter")
        .map(|r| (r["time"].clone(), r))
        .collect()
}

fn manifest(folder: &Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(folder.join("predictive.json")).unwrap()).unwrap()
}

/// A draw's log importance ratio at an origin is the log-likelihood its own
/// filter gives the rows after the training rows up to the origin: the
/// difference of `camdl pfilter`'s log-likelihoods, at the draw's β, seed
/// and particle count, of the data through the origin and through the
/// training rows. The filter steps through the rows before a cut with the
/// same random numbers whether or not rows follow it.
#[test]
fn the_log_ratio_is_the_filters_likelihood_of_the_rows_after_the_training_rows() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = rw_workdir(&root);
    let line = ["predict", "@rw", "--condition", "filter", "--data", "cases=cases.tsv", "--particles", "500", "--seed", "3"];
    let folder = folder_of(&run(cwd.path(), &root, &line));
    let w = weights(&folder);
    let draws = tsv_rows(&std::fs::read_to_string(find_file(&root, "draws.tsv")).unwrap());
    let runs = std::cell::Cell::new(0);
    // Each filter in a store of its own, whose one `loglik.toml` is its
    // log-likelihood in full precision.
    let loglik = |file: &str, beta: &str, seed: u64| -> f64 {
        runs.set(runs.get() + 1);
        let pf_root = fresh.path().join(format!("pf-{}", runs.get()));
        let out = run(cwd.path(), &pf_root, &[
            "pfilter", "sir20.camdl", "--params", "fixed.toml", "--param", &format!("beta={beta}"), "--data",
            &format!("cases={file}"), "--particles", "500", "--seed", &seed.to_string(), "--progress", "none",
        ]);
        ok(&out, "pfilter");
        let text = std::fs::read_to_string(find_file(&pf_root, "loglik.toml")).unwrap();
        toml::from_str::<toml::Table>(&text).unwrap()["loglik"].as_float().unwrap()
    };
    let training = cases_with(cwd.path(), "through42.tsv", 0, 0, 42).split_once('=').unwrap().1.to_string();
    let mut checked = 0;
    for (m, d) in draws.iter().enumerate().step_by(17) {
        for origin in [49_u32, 63, 77] {
            let (lr, _) = &w[&(origin.to_string(), d["chain"].clone(), d["draw"].clone())];
            if lr == "-inf" {
                continue;
            }
            let file = format!("through{origin}.tsv");
            cases_with(cwd.path(), &file, 0, 0, origin);
            let seed = crate::fit::forecast_driver::draw_seed(3, m);
            let want = loglik(&file, &d["beta"], seed) - loglik(&training, &d["beta"], seed);
            let got: f64 = lr.parse().unwrap();
            assert!((got - want).abs() <= 1e-9 * want.abs().max(1.0), "draw {m}, origin {origin}: {got} vs pfilter {want}");
            checked += 1;
        }
    }
    assert!(checked >= 10, "{checked} ratios checked");
}

/// The five invariants of a zero likelihood, on the draws whose filters at
/// 50 particles give week 9 zero likelihood. The row of week 9 is predicted
/// exactly as when it is the last row and nothing is assimilated there: its
/// band and its score are unchanged by the collapse. Each such draw has
/// weight exactly 0 at every later origin, after smoothing; the collapsed
/// draws are counted in the manifest and not in any row's surviving mass;
/// and the same prediction under `--parameter-update fixed` fails.
#[test]
fn a_zero_likelihood_leaves_its_row_intact_and_holds_the_draw_at_zero_after_it() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = rw_workdir(&root);
    let at = |data: &str, label: &str| -> Vec<String> {
        ["predict", "@rw", "--condition", "filter", "--data", data, "--particles", "50", "--label", label].map(String::from).to_vec()
    };
    let go = |line: Vec<String>| run(cwd.path(), &root, &line.iter().map(String::as_str).collect::<Vec<_>>());
    let full_dir = folder_of(&go(at("cases=cases.tsv", "full")));
    let through = cases_with(cwd.path(), "through63.tsv", 0, 0, 63);
    let cut_dir = folder_of(&go(at(&through, "cut")));

    // Week 9's band, recorded before the row is assimilated, is the same.
    let (a, b) = (bands(&full_dir), bands(&cut_dir));
    for t in ["49", "56", "63"] {
        assert_eq!(a[t], b[t], "the band of the row ending at {t}");
    }
    // The zero-ratio draws: those whose ratio is −∞ at origin 63.
    let w = weights(&full_dir);
    let zero: Vec<&(String, String, String)> = w.iter().filter(|(k, (lr, _))| k.0 == "63" && lr == "-inf").map(|(k, _)| k).collect();
    let n_zero_at_49 = w.iter().filter(|(k, (lr, _))| k.0 == "49" && lr == "-inf").count();
    assert!(zero.len() > n_zero_at_49 + 5, "week 9 gives some draws zero likelihood: {} of 100", zero.len());
    for (origin, chain, draw) in &zero {
        for later in ["63", "70", "77"] {
            let (lr, wt) = &w[&(later.to_string(), chain.clone(), draw.clone())];
            assert_eq!((lr.as_str(), wt.as_str()), ("-inf", "0"), "draw {chain}/{draw} at {later} (zero at {origin})");
        }
        // Before week 9 the draw had weight.
        let (lr, wt) = &w[&("56".to_string(), chain.clone(), draw.clone())];
        if lr != "-inf" {
            assert!(wt.parse::<f64>().unwrap() > 0.0, "draw {chain}/{draw} at 56: {wt}");
        }
    }
    // Reported apart from survival: the manifest counts them, and no band row
    // lost mass to them.
    let origins = manifest(&full_dir)["conditioning_rows"]["filter"]["draw_weights"]["origins"].as_array().unwrap().clone();
    let at63 = origins.iter().find(|o| o["origin"] == 63.0).unwrap();
    assert_eq!(at63["n_zero_ratio"].as_u64().unwrap() as usize, zero.len());
    assert_eq!(at63["zero_ratio_fraction"].as_f64().unwrap(), zero.len() as f64 / 100.0);
    for (t, r) in &a {
        assert_eq!(r["surviving_mass"], "1", "row {t}: {r:?}");
    }
    assert_eq!(a["70"]["n_particles"], ((100 - zero.len()) * 50).to_string(), "a draw at weight zero is no part of the mixture");

    // The scores of week 9: by the assimilating path and, in the cut
    // prediction, by the evaluate-only path, the same.
    for (label, file) in [("full", "cases=cases.tsv"), ("cut", through.as_str())] {
        ok(&run(cwd.path(), &root, &["score", &format!("@{label}"), "--data", file]), "score");

    }
    let scored = |folder: &Path| -> BTreeMap<String, String> {
        let dir = std::fs::read_dir(folder.join("scores")).unwrap().flatten().next().unwrap().path();
        tsv_rows(&std::fs::read_to_string(dir.join("scored_rows.tsv")).unwrap())
            .into_iter()
            .map(|r| (r["t_stop"].clone(), r["log_score"].clone()))
            .collect()
    };
    let (sa, sb) = (scored(&full_dir), scored(&cut_dir));
    assert_eq!(sa["63"], sb["63"], "week 9's score");

    // Under fixed the collapsed draws have no state: the prediction fails.
    let mut fixed = at("cases=cases.tsv", "fixed");
    fixed.extend(["--parameter-update".to_string(), "fixed".to_string()]);
    let out = go(fixed);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && err.contains("gave a row zero likelihood") && err.contains("t = 63"), "{err}");
}

/// The rows behind the weights are the conditioning rows alone: changing a
/// target row, the last row (week 12), changes no weight and no file, and
/// changing a conditioning row (week 8) changes the weights from the next
/// origin on and leaves the weights and bands before it as they were.
#[test]
fn only_a_conditioning_row_changes_the_weights_and_only_after_it() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = rw_workdir(&root);
    let go = |data: &str| {
        folder_of(&run(cwd.path(), &root, &["predict", "@rw", "--condition", "filter", "--data", data, "--particles", "500"]))
    };
    let base = go("cases=cases.tsv");
    let target = go(&cases_with(cwd.path(), "target.tsv", 84, 7, 84));
    let conditioning = go(&cases_with(cwd.path(), "conditioning.tsv", 56, 2, 84));
    assert_eq!(base, target, "a target row's value is no part of the prediction");
    let (wb, wc) = (weights(&base), weights(&conditioning));
    for (k, v) in &wb {
        if k.0 == "49" {
            assert_eq!(wc.get(k), Some(v), "{k:?}");
        }
    }
    assert!(wb.iter().any(|(k, v)| k.0 == "56" && wc.get(k) != Some(v)), "week 8 moves the weights at origin 56");
    let (bb, bc) = (bands(&base), bands(&conditioning));
    for t in ["49", "56"] {
        assert_eq!(bb[t], bc[t], "the band of the row ending at {t} is made before week 8 is assimilated");
    }
    assert_ne!(bb["63"], bc["63"], "the row after week 8 is predicted at the moved weights");
}

/// The two policies: the run ids differ; under `fixed` every row after the
/// first held-out row records equal weights by request (`weights_reliable`
/// empty), no `weights.tsv` is written, and the prediction and its score say
/// the parameters were not updated, the score that it is not the prequential
/// score. With no row after the training rows, the two policies give the
/// same bands, and neither writes weights.
#[test]
fn the_two_policies_are_stored_apart_and_say_what_they_did() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = rw_workdir(&root);
    let line = |data: &[&'static str], policy: &'static str, label: &'static str| -> Vec<&'static str> {
        [&["predict", "@rw", "--condition", "filter", "--n-draws", "10", "--particles", "2000", "--parameter-update", policy, "--label", label][..], data].concat()
    };
    let data: &[&str] = &["--data", "cases=cases.tsv"];
    let r = folder_of(&run(cwd.path(), &root, &line(data, "reweight", "r")));
    let f = folder_of(&run(cwd.path(), &root, &line(data, "fixed", "f")));
    assert_ne!(r, f, "the two policies are two predictions");
    assert!(r.join("weights.tsv").is_file() && !f.join("weights.tsv").exists());
    let mf = manifest(&f);
    assert_eq!(mf["conditioning_rows"]["filter"]["draw_weights"]["parameter_update"], "fixed");
    assert_eq!(mf["conditioning_rows"]["filter"]["draw_weights"]["labels"][0], crate::fit::draw_weights::PARAMETERS_NOT_UPDATED);
    assert!(bands(&f).values().all(|row| row["weights_reliable"].is_empty()));
    let br = bands(&r);
    assert!(br["56"]["weights_reliable"] == "true" || br["56"]["weights_reliable"] == "false");
    assert_eq!(br["49"]["weights_reliable"], "", "the first held-out row has equal weights");
    ok(&run(cwd.path(), &root, &["score", "@f", "--data", "cases=cases.tsv"]), "score");
    let score_dir = std::fs::read_dir(f.join("scores")).unwrap().flatten().next().unwrap().path();
    let sm: serde_json::Value = serde_json::from_slice(&std::fs::read(score_dir.join("score.json")).unwrap()).unwrap();
    assert_eq!(sm["parameter_update"], "fixed");
    let labels: Vec<&str> = sm["labels"].as_array().unwrap().iter().filter_map(|l| l.as_str()).collect();
    assert!(labels.contains(&crate::fit::draw_weights::PARAMETERS_NOT_UPDATED), "{labels:?}");
    assert!(labels.contains(&crate::score_command::NOT_PREQUENTIAL), "{labels:?}");

    // No row after the training rows: the same bands under either policy.
    let r0 = folder_of(&run(cwd.path(), &root, &line(&[], "reweight", "r0")));
    let f0 = folder_of(&run(cwd.path(), &root, &line(&[], "fixed", "f0")));
    assert_ne!(r0, f0);
    assert_eq!(std::fs::read(r0.join("predictive/cases.tsv")).unwrap(), std::fs::read(f0.join("predictive/cases.tsv")).unwrap());
    assert!(!r0.join("weights.tsv").exists() && !f0.join("weights.tsv").exists());
    assert_eq!(manifest(&r0)["conditioning_rows"]["filter"]["draw_weights"]["labels"], serde_json::json!([]), "nothing was updated or fixed");
}

/// `camdl compare` reports, for each model, how many compared rows rest on
/// draw weights marked unreliable, and differences them; it refuses to
/// difference a score under `fixed` against one under `reweight`.
#[test]
fn compare_counts_unreliable_rows_and_refuses_two_policies() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = rw_workdir(&root);
    let predict = |policy: &str, seed: &str, label: &str| {
        let line = [
            "predict", "@rw", "--condition", "filter", "--data", "cases=cases.tsv", "--n-draws", "10", "--particles", "2000",
            "--parameter-update", policy, "--seed", seed, "--label", label,
        ];
        ok(&run(cwd.path(), &root, &line), "predict");
        ok(&run(cwd.path(), &root, &["score", &format!("@{label}"), "--data", "cases=cases.tsv", "--label", &format!("s{label}")]), "score");
    };
    predict("reweight", "1", "r1");
    predict("reweight", "2", "r2");
    predict("fixed", "1", "f1");
    let out = run(cwd.path(), &root, &["compare", "@sr1", "@sr2", "--format", "json"]);
    ok(&out, "compare of two reweighted scores");
    let doc: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    for row in doc["rows"].as_array().unwrap() {
        // Ten draws are too few for k̂: every held-out row after the first is
        // predicted at unreliable weights.
        assert_eq!(row["rows_with_unreliable_weights"], 5, "{row:#}");
    }
    let table = run(cwd.path(), &root, &["compare", "@sr1", "@sr2"]);
    let err = String::from_utf8_lossy(&table.stdout).into_owned() + &String::from_utf8_lossy(&table.stderr);
    assert!(err.contains("'@sr1': 5 of 6 compared rows were predicted at draw weights marked unreliable"), "{err}");
    let refused = run(cwd.path(), &root, &["compare", "@sr1", "@sf1"]);
    let err = String::from_utf8_lossy(&refused.stderr);
    assert!(!refused.status.success() && err.contains("different --parameter-update policies") && err.contains("'@sf1' fixed"), "{err}");
}

/// A draw whose filter gives a training row zero likelihood fails the
/// prediction under reweighting: at 20 particles three draws' filters give
/// week 3 zero likelihood, and the refusal names the first, the stop and the
/// training row.
#[test]
fn a_filter_lost_on_the_training_rows_fails_the_reweighted_prediction() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = rw_workdir(&root);
    let out = run(cwd.path(), &root, &["predict", "@rw", "--condition", "filter", "--data", "cases=cases.tsv", "--particles", "20"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{err}");
    assert!(err.contains("3 of 100 posterior draws gave a row zero likelihood") && err.contains("at the stop at t = 21"), "{err}");
    assert!(err.contains("The row is a training row"), "{err}");
}

/// A forecast from a later origin, day 63, is predicted at the draws'
/// weights given the rows between the training extent and the origin. Each
/// draw's log ratio is the one-step prediction's at that origin: the same
/// filter, seed and particle count through day 63. The joint samples carry
/// their draws' weights, which sum to one, and the forecast tables say
/// whether the weights are reliable. At 50 particles the draws whose filters
/// give week 9 zero likelihood have weight exactly zero, and their samples
/// weigh nothing; the same forecast under `--parameter-update fixed` fails,
/// and at 500 particles it keeps every draw at an equal weight and says the
/// parameters were not updated.
#[test]
fn a_later_origin_forecast_is_reweighted_by_the_rows_before_its_origin() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = rw_workdir(&root);
    let through = cases_with(cwd.path(), "through63.tsv", 0, 0, 63);
    let forecast = |particles: &str, policy: &str| {
        run(cwd.path(), &root, &[
            "predict", "@rw", "--horizon", "14", "--origin", "63", "--data", &through, "--particles", particles,
            "--parameter-update", policy,
        ])
    };
    let read = |folder: &Path, file: &str| tsv_rows(&std::fs::read_to_string(folder.join(file)).unwrap());
    let forecast_manifest = |folder: &Path| -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(folder.join("forecast.json")).unwrap()).unwrap()
    };
    for particles in ["500", "50"] {
        let fc = folder_of(&forecast(particles, "reweight"));
        let os = folder_of(&run(cwd.path(), &root, &[
            "predict", "@rw", "--condition", "filter", "--data", "cases=cases.tsv", "--particles", particles,
        ]));
        let wf = weights(&fc);
        let at63: BTreeMap<_, _> = weights(&os).into_iter().filter(|(k, _)| k.0 == "63").collect();
        assert_eq!(wf, at63, "{particles} particles: the forecast's ratios and weights are the one-step prediction's at day 63");
        let zero = wf.values().filter(|(lr, _)| lr == "-inf").count();
        if particles == "50" {
            assert!(zero > 5, "week 9 gives some draws zero likelihood: {zero} of 100");
        }
        // A sample has one row per target, each with the sample's weight.
        let samples: BTreeMap<String, (String, String, String)> = read(&fc, "forecast-samples.tsv")
            .into_iter()
            .map(|r| (r["sample"].clone(), (r["chain"].clone(), r["draw"].clone(), r["weight"].clone())))
            .collect();
        let mut by_draw: BTreeMap<(String, String), f64> = BTreeMap::new();
        for (chain, draw, w) in samples.into_values() {
            *by_draw.entry((chain, draw)).or_default() += w.parse::<f64>().unwrap();
        }
        let total: f64 = by_draw.values().sum();
        assert!((total - 1.0).abs() < 1e-9, "{particles}: the samples' weights sum to {total}");
        for ((_, chain, draw), (lr, w)) in &wf {
            let got = by_draw[&(chain.clone(), draw.clone())];
            let want: f64 = w.parse().unwrap();
            match lr.as_str() {
                "-inf" => assert_eq!(got.to_bits(), 0.0_f64.to_bits(), "draw {chain}/{draw}"),
                _ => assert!((got - want).abs() <= 1e-9 * want.max(1e-300), "draw {chain}/{draw}: {got} vs {want}"),
            }
        }
        let reliable: Vec<String> = read(&fc, "forecast/cases.tsv").into_iter().map(|r| r["weights_reliable"].clone()).collect();
        assert!(!reliable.is_empty() && reliable.iter().all(|c| c == "true" || c == "false"), "{reliable:?}");
        let w = &forecast_manifest(&fc)["conditioning_rows"]["draw_weights"];
        assert_eq!((&w["parameter_update"], &w["file"]), (&"reweight".into(), &"weights.tsv".into()), "{w:#}");
        assert_eq!(w["origins"][0]["n_zero_ratio"].as_u64().unwrap() as usize, zero, "{w:#}");
    }

    // A score of the reweighted forecast computes it again, weights.tsv
    // included, and carries the targets' weight reliability.
    let labelled = run(cwd.path(), &root, &[
        "predict", "@rw", "--horizon", "14", "--origin", "63", "--data", &through, "--particles", "500", "--label", "fr",
    ]);
    let fc = folder_of(&labelled);
    ok(&run(cwd.path(), &root, &["score", "@fr", "--data", "cases=cases.tsv"]), "score");
    let dir = std::fs::read_dir(fc.join("scores")).unwrap().flatten().next().unwrap().path();
    let scored = tsv_rows(&std::fs::read_to_string(dir.join("scored_targets.tsv")).unwrap());
    assert!(!scored.is_empty() && scored.iter().all(|r| r["weights_reliable"] == "true" || r["weights_reliable"] == "false"), "{scored:?}");

    let out = forecast("50", "fixed");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && err.contains("the filter collapsed") && err.contains("t = 63"), "{err}");

    // At 500 particles too a draw gives week 9 zero likelihood; from day 56
    // none does, and the forecast under fixed is made.
    let through56 = cases_with(cwd.path(), "through56.tsv", 0, 0, 56);
    let fixed = folder_of(&run(cwd.path(), &root, &[
        "predict", "@rw", "--horizon", "14", "--origin", "56", "--data", &through56, "--particles", "500",
        "--parameter-update", "fixed",
    ]));
    assert!(!fixed.join("weights.tsv").exists());
    let weights_of: Vec<String> = read(&fixed, "forecast-samples.tsv").into_iter().map(|r| r["weight"].clone()).collect();
    assert!(weights_of.windows(2).all(|p| p[0] == p[1]), "equal weights under fixed");
    assert!(read(&fixed, "forecast/cases.tsv").iter().all(|r| r["weights_reliable"].is_empty()));
    let w = &forecast_manifest(&fixed)["conditioning_rows"]["draw_weights"];
    assert_eq!(w["labels"][0], crate::fit::draw_weights::PARAMETERS_NOT_UPDATED, "{w:#}");
}

/// The reweighting measurement's harness
/// (`fit::predict::reweighting_harness`) predicts as `camdl predict` does:
/// on the draws of `@rw`, chosen as the command chooses them, with the
/// command's model, seed and particle count, the two agree on every origin's
/// raw ratios and smoothed weights, on which draws a zero likelihood holds at
/// weight zero, on the weights' diagnostics, on every one-step band and on
/// every row's log score; and under `--parameter-update fixed` on the bands
/// and scores. At 50 particles week 9 gives some draws zero likelihood.
#[test]
fn the_harness_predicts_as_camdl_predict_does() {
    use crate::fit::predict::reweighting_harness::Harness;
    use crate::fit::predicted_from::WeightsAt;
    use crate::fit::prediction_request::ParameterUpdate;
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = rw_workdir(&root);
    let (model, _) =
        crate::util::load_model(cwd.path().join("sir20.camdl").to_str().unwrap(), crate::util::CompileSettings::default()).unwrap();
    let draws = tsv_rows(&std::fs::read_to_string(find_file(&root, "draws.tsv")).unwrap());
    let fixed: Vec<(String, f64)> = [("gamma", 0.035), ("rho", 0.9), ("N0", 20.0), ("I0", 1.0)].map(|(k, v)| (k.to_string(), v)).into();
    let close = |a: f64, b: f64, tol: f64| a.to_bits() == b.to_bits() || (a - b).abs() <= tol * b.abs().max(1.0);
    for (policy, flag, particles, n_draws) in
        [(ParameterUpdate::ImportanceReweight, "reweight", 50, 100), (ParameterUpdate::Fixed, "fixed", 2000, 10)]
    {
        let label = format!("eq-{flag}");
        let (particles_s, n_draws_s) = (particles.to_string(), n_draws.to_string());
        let line = [
            "predict", "@rw", "--condition", "filter", "--data", "cases=cases.tsv", "--particles", &particles_s, "--n-draws", &n_draws_s,
            "--seed", "3", "--parameter-update", flag, "--label", &label,
        ];
        let folder = folder_of(&run(cwd.path(), &root, &line));
        ok(&run(cwd.path(), &root, &["score", &format!("@{label}"), "--data", "cases=cases.tsv"]), "score");
        let chain_col: Vec<usize> = draws.iter().map(|d| d["chain"].parse().unwrap()).collect();
        let chosen = crate::fit::predict::subsample_by_chain(&chain_col, n_draws);
        let values: Vec<f64> = chosen.iter().map(|&i| draws[i]["beta"].parse().unwrap()).collect();
        let chains: Vec<Option<usize>> = chosen.iter().map(|&i| Some(draws[i]["chain"].parse().unwrap())).collect();
        let harness = Harness::new(
            &model,
            &fixed,
            "beta",
            values[0],
            cwd.path().join("cases.tsv").to_str().unwrap(),
            42.0,
            21,
            sim::rng::BinomialAlgorithm::default(),
        )
        .unwrap();
        let p = harness.predict(&values, &chains, particles, 3, policy).unwrap().unwrap();

        // Weights and their diagnostics, by origin: the stop at t has the
        // origin t - 7.
        // Under `fixed` no weights are written, and no stop is reweighted.
        let w = if folder.join("weights.tsv").exists() { weights(&folder) } else { BTreeMap::new() };
        let origins = manifest(&folder)["conditioning_rows"]["filter"]["draw_weights"]["origins"].as_array().cloned().unwrap_or_default();
        let mut reweighted = 0;
        for (s, &t) in p.stops.iter().zip(&p.obs_times) {
            let WeightsAt::Reweighted(iw) = &s.weights else { continue };
            reweighted += 1;
            let origin = format!("{}", t - 7.0);
            for (m, &i) in chosen.iter().enumerate() {
                let (lr, wt) = &w[&(origin.clone(), draws[i]["chain"].clone(), draws[i]["draw"].clone())];
                let (lr, wt): (f64, f64) = (lr.parse().unwrap(), wt.parse().unwrap());
                assert!(close(iw.log_ratios()[m], lr, 1e-12), "origin {origin}, draw {m}: log ratio {} vs {lr}", iw.log_ratios()[m]);
                assert!(close(iw.weights()[m], wt, 1e-12), "origin {origin}, draw {m}: weight {} vs {wt}", iw.weights()[m]);
                assert_eq!(lr == f64::NEG_INFINITY, p.zero_at[m].is_some_and(|c| p.obs_times[c] < t), "draw {m} at {origin}");
            }
            let rec = origins.iter().find(|o| format!("{}", o["origin"].as_f64().unwrap()) == origin).unwrap();
            let d = iw.diagnostics();
            assert_eq!(rec["n_zero_ratio"].as_u64().unwrap() as usize, d.n_zero_ratio(), "origin {origin}");
            for (name, ours) in [("khat", d.khat()), ("kish_ess", Some(d.kish_ess())), ("r_eff", d.r_eff()), ("psis_ess", d.psis_ess())] {
                assert_eq!(rec[name].as_f64().map(f64::to_bits), ours.map(f64::to_bits), "origin {origin}: {name}");
            }
            let reliable = *d.reliability() == crate::fit::draw_weights::Reliability::Reliable;
            assert_eq!(rec["reliability"] == "reliable", reliable, "origin {origin}");
        }
        assert_eq!(reweighted, origins.len(), "{flag}: the origins reweighted");
        if policy == ParameterUpdate::ImportanceReweight {
            assert!(reweighted == 5 && p.zero_at.iter().any(Option::is_some), "the comparison holds zero likelihoods");
        }

        // Bands and scores, row by row.
        let b = bands(&folder);
        let scores: BTreeMap<String, (f64, f64)> = {
            let dir = std::fs::read_dir(folder.join("scores")).unwrap().flatten().next().unwrap().path();
            tsv_rows(&std::fs::read_to_string(dir.join("scored_rows.tsv")).unwrap())
                .into_iter()
                .map(|r| (r["t_stop"].clone(), (r["log_score"].parse().unwrap(), r["log_score_given_survival"].parse().unwrap())))
                .collect()
        };
        for (s, &t) in p.stops.iter().zip(&p.obs_times) {
            let row = &b[&format!("{t}")];
            for (q, &ours) in ["q05", "q25", "q50", "q75", "q95"].iter().zip(&s.band) {
                let theirs: f64 = row[*q].parse().unwrap();
                assert!(close(ours, theirs, 1e-4), "{flag}, t = {t}: {q} {ours} vs {theirs}");
            }
            assert_eq!(row["n_live"], s.survival.n_live.to_string(), "{flag}, t = {t}");
            let (joint, given) = scores[&format!("{t}")];
            assert!(close(s.observed.joint, joint, 1e-12) && close(s.observed.given_survival, given, 1e-12), "{flag}, t = {t}: score");
        }
    }
}
