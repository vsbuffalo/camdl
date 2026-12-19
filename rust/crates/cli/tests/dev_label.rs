//! End-to-end tests for `camdl dev label` and the 128-character label cap:
//! single relabelling (including a >64-character factorial label), `--from-file`
//! bulk relabelling with `@L~1` history, `--dry-run`, preflight atomicity on a
//! bad row, and isolating individual fits out of a multi-fit `import`.

mod fit_store_support;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn binary() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join("../../target/release/camdl")
}

fn camdlc_bin() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join("../../../ocaml/_build/default/bin/camdlc.exe")
}

fn golden_ir() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join("../../../ocaml/golden/seir_observations.ir.json")
}

fn text(out: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

struct Project {
    tmp: tempfile::TempDir,
}

impl Project {
    fn new() -> Project {
        assert!(binary().exists(), "release camdl missing: {} — run `make build-rust`", binary().display());
        assert!(camdlc_bin().exists(), "camdlc.exe missing: {} — run `make build-ocaml`", camdlc_bin().display());
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("obs.tsv"), "time\tweekly_cases\n7\t1\n14\t2\n21\t3\n28\t4\n35\t5\n").unwrap();
        let config = format!(
            r#"
[model]
camdl = "{ir}"

[data.observations]
weekly_cases = "obs.tsv"

[estimate.beta]
bounds = [0.01, 0.5]
start  = 0.123

[fixed]
sigma    = 0.25
gamma    = 0.3
rho      = 0.5
k        = 10.0
p_detect = 0.5
N0       = 1000
I0       = 1

[method]
algorithm = "nl-sbplx"
backend = "ode"
chains = 1
max_evals = 20

[config]
dt = 1.0
"#,
            ir = golden_ir().display(),
        );
        std::fs::write(tmp.path().join("fit.toml"), config).unwrap();
        Project { tmp }
    }

    fn dir(&self) -> &Path {
        self.tmp.path()
    }

    fn store(&self) -> PathBuf {
        self.dir().join("store")
    }

    fn run_in(&self, store: &Path, args: &[&str]) -> Output {
        Command::new(binary())
            .env_remove("CLICOLOR_FORCE")
            .current_dir(self.dir())
            .env("CAMDL_STORE", store)
            .env("CAMDL_SKIP_VERSION_CHECK", "1")
            .env("CAMDLC", camdlc_bin())
            .args(args)
            .output()
            .expect("spawn camdl")
    }

    fn ok_in(&self, store: &Path, args: &[&str]) -> String {
        let out = self.run_in(store, args);
        let all = text(&out);
        assert!(out.status.success(), "`camdl {}` failed:\n{all}", args.join(" "));
        all
    }

    fn run(&self, args: &[&str]) -> Output {
        self.run_in(&self.store(), args)
    }

    fn ok(&self, args: &[&str]) -> String {
        self.ok_in(&self.store(), args)
    }

    /// Reads the completed `fit_run` IDs currently stored in `store`, sorted by
    /// invocation sequence order.
    fn fit_run_ids(store: &Path) -> Vec<String> {
        let inv_dir = store.join(".invocations");
        let mut files: Vec<(u64, PathBuf)> = std::fs::read_dir(&inv_dir)
            .unwrap()
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                let seq = name.strip_suffix(".json")?.parse::<u64>().ok()?;
                Some((seq, e.path()))
            })
            .collect();
        files.sort_by_key(|(s, _)| *s);
        let mut ids = Vec::new();
        for (_, path) in files {
            let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            if let Some(results) = v.get("results").and_then(|r| r.as_array()) {
                for r in results {
                    if r.get("kind").and_then(|k| k.as_str()) == Some("fit_run") {
                        if let Some(id) = r.get("run_id").and_then(|k| k.as_str()) {
                            let s = id.to_string();
                            if !ids.contains(&s) {
                                ids.push(s);
                            }
                        }
                    }
                }
            }
        }
        ids
    }

    fn invocation_count(store: &Path) -> usize {
        std::fs::read_dir(store.join(".invocations"))
            .unwrap()
            .flatten()
            .filter(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                name.strip_suffix(".json").is_some_and(|s| s.parse::<u64>().is_ok())
            })
            .count()
    }
}

#[test]
fn dev_label_single_long_label_and_from_file_history() {
    let p = Project::new();
    // Run two distinct unlabelled fits (different seeds).
    p.ok(&["fit", "run", "fit.toml", "--seed", "1", "--progress", "none"]);
    p.ok(&["fit", "run", "fit.toml", "--seed", "2", "--progress", "none"]);
    let ids = Project::fit_run_ids(&p.store());
    assert_eq!(ids.len(), 2, "expected 2 fit runs, got {ids:?}");
    let run1 = &ids[0][..12];
    let run2 = &ids[1][..12];

    // A 69-character factorial experiment label (previously refused at >64 chars).
    let long_label = "he2010_seasonal_shape-step_spline-off-estimated-three_free-step_large";
    assert!(long_label.len() > 64 && long_label.len() <= 128);
    let out = p.ok(&["dev", "label", run1, long_label]);
    assert!(out.contains(&format!("@{long_label}")), "stdout:\n{out}");

    // The newly labelled fit must open cleanly through `fit summary` and `show`,
    // proving the FitProblem + CompiledModel + ModelSource closure carried over.
    let summary = p.ok(&["fit", "summary", &format!("@{long_label}")]);
    assert!(summary.contains("beta"), "summary missing estimated parameter:\n{summary}");
    let shown = p.ok(&["show", &format!("@{long_label}")]);
    assert!(shown.contains(run1), "show did not resolve to run1:\n{shown}");

    // Dry-run of a `--from-file` TSV must write zero invocation records.
    let tsv = p.dir().join("labels.tsv");
    std::fs::write(
        &tsv,
        format!(
            "# comment line\n\nrun_id\tlabel\n{run1}\tcell_series\n{run2}\tcell_series\n@{long_label}\talias_for_run1\n"
        ),
    )
    .unwrap();
    let inv_before_dry = Project::invocation_count(&p.store());
    let dry = p.ok(&["dev", "label", "--from-file", tsv.to_str().unwrap(), "--dry-run"]);
    assert!(dry.contains("dry-run"), "dry-run output:\n{dry}");
    assert!(dry.contains("moves from row 1 in this file"), "dry-run move note:\n{dry}");
    assert_eq!(Project::invocation_count(&p.store()), inv_before_dry, "dry-run must write nothing");

    // Applying `--from-file` creates @cell_series -> run2, @cell_series~1 -> run1,
    // and @alias_for_run1 -> run1.
    let applied = p.ok(&["dev", "label", "--from-file", tsv.to_str().unwrap()]);
    assert!(applied.contains("@cell_series~1"), "expected move notice in:\n{applied}");
    assert_eq!(Project::invocation_count(&p.store()), inv_before_dry + 3);

    let show_cur = p.ok(&["show", "@cell_series"]);
    assert!(show_cur.contains(run2), "@cell_series should name run2:\n{show_cur}");
    let show_prev = p.ok(&["show", "@cell_series~1"]);
    assert!(show_prev.contains(run1), "@cell_series~1 should name run1:\n{show_prev}");
    let summary_prev = p.ok(&["fit", "summary", "@cell_series~1"]);
    assert!(summary_prev.contains(run1), "fit summary @cell_series~1 should name run1:\n{summary_prev}");
    let show_alias = p.ok(&["show", "@alias_for_run1"]);
    assert!(show_alias.contains(run1), "@alias_for_run1 should name run1:\n{show_alias}");

    let listed = p.ok(&["list", "--kind", "fit"]);
    assert!(listed.contains("cell_series") && listed.contains("alias_for_run1"), "list should show labels:\n{listed}");

    // Store verification stays clean: sealed result folders were untouched.
    p.ok(&["verify"]);
}

#[test]
fn dev_label_from_file_preflight_is_atomic_on_error() {
    let p = Project::new();
    p.ok(&["fit", "run", "fit.toml", "--seed", "1", "--progress", "none"]);
    let ids = Project::fit_run_ids(&p.store());
    let run1 = &ids[0][..12];
    let inv_before = Project::invocation_count(&p.store());

    // Row 1 is valid; row 2 has an unknown handle. Nothing may be written.
    let bad_handle = p.dir().join("bad_handle.tsv");
    std::fs::write(&bad_handle, format!("{run1}\tgood_label\ndeadbeef0000\tsecond_label\n")).unwrap();
    let out = p.run(&["dev", "label", "--from-file", bad_handle.to_str().unwrap()]);
    assert!(!out.status.success(), "expected failure on unknown handle:\n{}", text(&out));
    assert_eq!(Project::invocation_count(&p.store()), inv_before, "row 1 must not be applied when row 2 fails");

    // Row 1 is valid; row 2 has a 129-char label (> 128 cap). Nothing may be written.
    let too_long = "a".repeat(129);
    let bad_label = p.dir().join("bad_label.tsv");
    std::fs::write(&bad_label, format!("{run1}\tgood_label\n{run1}\t{too_long}\n")).unwrap();
    let out = p.run(&["dev", "label", "--from-file", bad_label.to_str().unwrap()]);
    assert!(!out.status.success(), "expected failure on 129-char label:\n{}", text(&out));
    assert!(text(&out).contains("128"), "error should mention the 128-char cap:\n{}", text(&out));
    assert_eq!(Project::invocation_count(&p.store()), inv_before, "row 1 must not be applied when row 2 has an invalid label");
}

#[test]
fn dev_label_isolates_single_fit_from_multi_fit_import() {
    let p = Project::new();
    let remote = p.dir().join("remote");
    let local = p.dir().join("local");
    let staging = p.dir().join("pull-staging");

    // Produce two unlabelled fits in `remote`, copy whole store into `staging`,
    // and import both into `local` in a single unlabelled `camdl import` invocation.
    p.ok_in(&remote, &["fit", "run", "fit.toml", "--seed", "1", "--progress", "none"]);
    p.ok_in(&remote, &["fit", "run", "fit.toml", "--seed", "2", "--progress", "none"]);
    let ids = Project::fit_run_ids(&remote);
    assert_eq!(ids.len(), 2);

    copy_dir_all(&remote, &staging);
    p.ok_in(&local, &["import", staging.to_str().unwrap()]);

    // Label only the first fit in `local`: its invocation must carry only its own
    // closure, so `fit summary @imported_one` resolves unambiguously (not "names 2 results").
    let run1 = &ids[0][..12];
    let run2 = &ids[1][..12];
    p.ok_in(&local, &["dev", "label", run1, "imported_one"]);
    p.ok_in(&local, &["dev", "label", run2, "imported_two"]);

    let s1 = p.ok_in(&local, &["fit", "summary", "@imported_one"]);
    assert!(s1.contains("beta"), "summary @imported_one:\n{s1}");
    let s2 = p.ok_in(&local, &["fit", "summary", "@imported_two"]);
    assert!(s2.contains("beta"), "summary @imported_two:\n{s2}");
    let show1 = p.ok_in(&local, &["show", "@imported_one"]);
    assert!(show1.contains(run1) && !show1.contains(run2), "show @imported_one should isolate run1:\n{show1}");
}

fn copy_dir_all(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap().flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == ".beats" || name_str == ".index" || name_str == ".staging" || name_str == ".quarantine" || name_str == ".lock" {
            continue;
        }
        let to = dst.join(&name);
        if entry.file_type().unwrap().is_dir() {
            copy_dir_all(&entry.path(), &to);
        } else {
            std::fs::copy(entry.path(), &to).unwrap();
        }
    }
}
