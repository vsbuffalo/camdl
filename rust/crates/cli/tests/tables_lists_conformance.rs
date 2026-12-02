//! Shared OCaml (`read()`) ↔ Rust (`external()`) long-format conformance suite
//! plus deterministic generated differential tests (proposal
//! `2026-11-30-tables-lists-and-one-file-format.md`).
//!
//! Every test writes ONE data file (`.tsv` or `.csv`) and two identical models:
//!   - one reading the file at compile time with `read(...)`
//!   - one binding the file at run time with `external(...)` via `--table`
//!
//! For valid cases, both must succeed and produce byte-identical trajectories.
//! For invalid cases, both `camdlc` (`read()`) and `camdl` (`external()`) must
//! refuse the file.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Harness {
    dir: PathBuf,
    camdl: PathBuf,
    camdlc: PathBuf,
}

impl Harness {
    fn new(tag: &str) -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let camdl = std::env::var_os("CAMDL")
            .map(PathBuf::from)
            .unwrap_or_else(|| manifest.join("../../target/release/camdl"));
        let camdlc = std::env::var_os("CAMDLC")
            .map(PathBuf::from)
            .unwrap_or_else(|| manifest.join("../../../ocaml/_build/default/bin/camdlc.exe"));
        assert!(camdl.exists(), "release camdl missing: {} — run `make build`", camdl.display());
        assert!(camdlc.exists(), "camdlc missing: {} — run `make build`", camdlc.display());
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "tbl_conf-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("home")).unwrap();
        Self { dir, camdl, camdlc }
    }

    fn write(&self, name: &str, contents: &str) {
        let p = self.dir.join(name);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(p, contents).unwrap();
    }

    fn camdlc(&self, file: &str) -> Output {
        Command::new(&self.camdlc)
            .current_dir(&self.dir)
            .arg(file)
            .output()
            .expect("spawn camdlc")
    }

    fn simulate(&self, store: &str, args: &[&str]) -> Output {
        Command::new(&self.camdl)
            .current_dir(&self.dir)
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("HOME", self.dir.join("home"))
            .env("CAMDL_SKIP_VERSION_CHECK", "1")
            .env("CAMDLC", &self.camdlc)
            .env("CAMDL_IR_CACHE_DIR", self.dir.join("ir-cache"))
            .env("CAMDL_NO_IR_CACHE", "1")
            .arg("simulate")
            .args(args)
            .args(["--backend", "ode", "--stdout", "--progress", "none", "--store"])
            .arg(self.dir.join(store))
            .output()
            .expect("spawn camdl simulate")
    }

    /// Run the same model with `read(file, ...)` vs `external("tbl", ...)` on
    /// `data_file` with `data_contents`. Asserts both succeed and produce
    /// byte-identical ODE trajectories.
    fn assert_both_ok_identical(
        &self,
        label: &str,
        data_file: &str,
        data_contents: &str,
        model_for_source: impl Fn(&str) -> String,
        params: &[&str],
    ) -> String {
        self.write(data_file, data_contents);
        self.write("read_m.camdl", &model_for_source(&format!("\"{data_file}\"")));
        self.write("ext_m.camdl", &model_for_source("\"tbl\""));
        let ext_src = std::fs::read_to_string(self.dir.join("ext_m.camdl"))
            .unwrap()
            .replace("read(\"tbl\"", "external(\"tbl\"");
        self.write("ext_m.camdl", &ext_src);

        let mut r_args = vec!["read_m.camdl"];
        r_args.extend_from_slice(params);
        let r_out = self.simulate("s_read", &r_args);
        assert!(
            r_out.status.success(),
            "[{label}] read() failed:\n{}",
            String::from_utf8_lossy(&r_out.stderr)
        );

        let bind_arg = format!("tbl={data_file}");
        let mut e_args = vec!["ext_m.camdl", "--table", &bind_arg];
        e_args.extend_from_slice(params);
        let e_out = self.simulate("s_ext", &e_args);
        assert!(
            e_out.status.success(),
            "[{label}] external() failed:\n{}",
            String::from_utf8_lossy(&e_out.stderr)
        );

        let r_traj = String::from_utf8_lossy(&r_out.stdout).into_owned();
        let e_traj = String::from_utf8_lossy(&e_out.stdout).into_owned();
        assert_eq!(
            r_traj, e_traj,
            "[{label}] read() and external() trajectories diverged"
        );
        r_traj
    }

    /// Asserts BOTH `camdlc` (`read()`) AND `camdl` (`external()`) refuse the
    /// given data file.
    fn assert_both_refuse(
        &self,
        label: &str,
        data_file: &str,
        data_contents: &str,
        model_for_source: impl Fn(&str) -> String,
        params: &[&str],
    ) -> (String, String) {
        self.write(data_file, data_contents);
        self.write("read_m.camdl", &model_for_source(&format!("\"{data_file}\"")));
        let ext_src = model_for_source("\"tbl\"").replace("read(\"tbl\"", "external(\"tbl\"");
        self.write("ext_m.camdl", &ext_src);

        let r_out = self.camdlc("read_m.camdl");
        let r_err = String::from_utf8_lossy(&r_out.stderr).into_owned();
        assert!(
            !r_out.status.success(),
            "[{label}] camdlc read() should have refused, but succeeded"
        );

        let bind_arg = format!("tbl={data_file}");
        let mut e_args = vec!["ext_m.camdl", "--table", &bind_arg];
        e_args.extend_from_slice(params);
        let e_out = self.simulate("s_ext_bad", &e_args);
        let e_err = String::from_utf8_lossy(&e_out.stderr).into_owned();
        assert!(
            !e_out.status.success(),
            "[{label}] camdl external() should have refused, but succeeded"
        );

        (r_err, e_err)
    }
}

fn patch_scalar_model(decl: &str) -> String {
    format!(
        r#"time_unit = 'days
compartments {{ S, I, R }}
dimensions {{ patch = [a, b] }}
stratify(by = patch)
parameters {{ gamma : rate }}
tables {{
  {decl}
}}
transitions {{
  rec[p in patch] : I[p] --> R[p] @ gamma * (1.0 + w[p]) * I[p]
}}
init {{ S[a] = 100  S[b] = 100  I[a] = 20  I[b] = 30 }}
simulate {{ from = 0 'days  to = 5 'days  dt = 1 'days }}
"#
    )
}

#[test]
fn conformance_repeated_dim_column_orders_and_named_indexing() {
    let h = Harness::new("repdim");
    // Asymmetric 2x2 matrix: M[a, b] = 0.8, M[b, a] = 0.2, diagonal = 0.1.
    let tsv_src_dst = "src\tdst\tM\na\ta\t0.1\na\tb\t0.8\nb\ta\t0.2\nb\tb\t0.1\n";
    let tsv_dst_src = "dst\tsrc\tM\nb\ta\t0.8\na\tb\t0.2\nb\tb\t0.1\na\ta\t0.1\n";

    let model_pos = |src: &str| {
        format!(
            r#"time_unit = 'days
compartments {{ S, I }}
dimensions {{ patch = [a, b] }}
stratify(by = patch)
parameters {{ beta : rate }}
tables {{
  M[src: patch, dst: patch] : real = read({src})
}}
transitions {{
  inf[p in patch] : S[p] --> I[p] @ beta * S[p] * sum(q in patch, M[p, q] * I[q] / (100 'count))
}}
init {{ S[a] = 90  S[b] = 80  I[a] = 10  I[b] = 20 }}
simulate {{ from = 0 'days  to = 5 'days  dt = 1 'days }}
"#
        )
    };
    let model_named_rev = |src: &str| {
        model_pos(src).replace("M[p, q]", "M[dst = q, src = p]")
    };
    let model_named_fwd = |src: &str| {
        model_pos(src).replace("M[p, q]", "M[src = p, dst = q]")
    };

    let t1 = h.assert_both_ok_identical("src_dst_pos", "m1.tsv", tsv_src_dst, model_pos, &["--param", "beta=0.3"]);
    let t2 = h.assert_both_ok_identical("dst_src_pos", "m2.tsv", tsv_dst_src, model_pos, &["--param", "beta=0.3"]);
    let t3 = h.assert_both_ok_identical("named_rev", "m1.tsv", tsv_src_dst, model_named_rev, &["--param", "beta=0.3"]);
    let t4 = h.assert_both_ok_identical("named_fwd", "m2.tsv", tsv_dst_src, model_named_fwd, &["--param", "beta=0.3"]);
    assert_eq!(t1, t2, "column permutation must be invariant");
    assert_eq!(t1, t3, "named lookup [dst = q, src = p] must match [p, q]");
    assert_eq!(t1, t4, "named lookup [src = p, dst = q] must match [p, q]");
}

#[test]
fn conformance_bom_crlf_csv_defaults_and_unit_conversions() {
    let h = Harness::new("bom_units");
    // UTF-8 BOM + CRLF + comments + blank lines + extra non-dim column + missing cell with negative real default.
    let csv = "\u{FEFF}# comment\r\n\r\npatch,w,note\r\n  # indented comment\r\na,0.5,hello\r\n";
    h.assert_both_ok_identical(
        "bom_crlf_neg_default",
        "w.csv",
        csv,
        |src| patch_scalar_model(&format!("w[patch] : real = read({src}, default = -0.25)")),
        &["--param", "gamma=0.2"],
    );

    // Unit conversion: rate 'per_week -> 'days, duration 'years -> 'days.
    let rate_tsv = "patch\tr\na\t0.7\nb\t1.4\n";
    h.assert_both_ok_identical(
        "rate_per_week",
        "r.tsv",
        rate_tsv,
        |src| {
            format!(
                r#"time_unit = 'days
compartments {{ S, I, R }}
dimensions {{ patch = [a, b] }}
stratify(by = patch)
tables {{
  r[patch] : rate 'per_week = read({src})
}}
transitions {{
  rec[p in patch] : I[p] --> R[p] @ r[p] * I[p]
}}
init {{ S[a] = 100  S[b] = 100  I[a] = 20  I[b] = 30 }}
simulate {{ from = 0 'days  to = 7 'days  dt = 1 'days }}
"#
            )
        },
        &[],
    );

    let dur_tsv = "patch\tdur\na\t0.1\nb\t0.2\n";
    h.assert_both_ok_identical(
        "duration_years",
        "dur.tsv",
        dur_tsv,
        |src| {
            format!(
                r#"time_unit = 'days
compartments {{ S, I, R }}
dimensions {{ patch = [a, b] }}
stratify(by = patch)
tables {{
  dur[patch] : duration 'years = read({src})
}}
transitions {{
  rec[p in patch] : I[p] --> R[p] @ (1.0 / dur[p]) * I[p]
}}
init {{ S[a] = 100  S[b] = 100  I[a] = 20  I[b] = 30 }}
simulate {{ from = 0 'days  to = 7 'days  dt = 1 'days }}
"#
            )
        },
        &[],
    );
}

#[test]
fn conformance_iso_dates_all_time_units_pre_origin_leap_and_date_default() {
    let h = Harness::new("dates");
    // Pre-origin (2023-12-25) + leap day (2024-02-29) under origin 2024-01-01.
    let dates_tsv = "camp\n2023-12-25\n2024-01-15\n2024-02-29\n";
    // Constant-day calendar-anchored axes ('days and 'weeks); 'months/'years
    // are refused by E320 when combined with `origin = date(...)`.
    for (unit, to_val, dt_val) in [
        ("'days", "70 'days", "1 'days"),
        ("'weeks", "10 'weeks", "1 'weeks"),
    ] {
        h.assert_both_ok_identical(
            &format!("dates_{unit}"),
            &format!("dates_{}.tsv", unit.trim_start_matches('\'')),
            dates_tsv,
            |src| {
                format!(
                    r#"time_unit = {unit}
origin = date("2024-01-01")
compartments {{ S, I }}
parameters {{ gamma : rate }}
tables {{
  camp : instant[] = read({src})
}}
transitions {{ rec : I --> S @ gamma * I }}
events {{ seed : add(I, 5) at camp }}
init {{ S = 100  I = 10 }}
simulate {{ from = -10 'days  to = {to_val}  dt = {dt_val} }}
"#
                )
            },
            &["--param", "gamma=0.05"],
        );
    }

    // Indexed instant scalar table with `default = date("2024-01-20")` and missing patch `b`.
    let partial = "patch\tstart\na\t2024-01-10\n";
    h.assert_both_ok_identical(
        "instant_date_default",
        "start.tsv",
        partial,
        |src| {
            format!(
                r#"time_unit = 'days
origin = date("2024-01-01")
compartments {{ S, I }}
dimensions {{ patch = [a, b] }}
stratify(by = patch)
parameters {{ gamma : rate }}
tables {{
  start[patch] : instant = read({src}, default = date("2024-01-20"))
}}
transitions {{ rec[p in patch] : I[p] --> S[p] @ gamma * I[p] }}
events {{ seed[p in patch] : add(I[p], 5) at [start[p]] }}
init {{ S[a] = 100  S[b] = 100  I[a] = 10  I[b] = 10 }}
simulate {{ from = 0 'days  to = 30 'days  dt = 1 'days }}
"#
            )
        },
        &["--param", "gamma=0.05"],
    );

    // Non-leap day 2023-02-29 refused by both.
    h.assert_both_refuse(
        "non_leap_day",
        "bad_leap.tsv",
        "camp\n2023-02-29\n",
        |src| {
            format!(
                r#"time_unit = 'days
origin = date("2023-01-01")
compartments {{ S, I }}
parameters {{ gamma : rate }}
tables {{ camp : instant[] = read({src}) }}
transitions {{ rec : I --> S @ gamma * I }}
events {{ seed : add(I, 5) at camp }}
init {{ S = 100  I = 10 }}
simulate {{ from = 0 'days  to = 90 'days  dt = 1 'days }}
"#
            )
        },
        &["--param", "gamma=0.05"],
    );

    // ISO date on duration refused by both.
    h.assert_both_refuse(
        "iso_date_on_duration",
        "dur_date.tsv",
        "patch\tdur\na\t2024-01-10\nb\t2024-01-20\n",
        |src| {
            format!(
                r#"time_unit = 'days
origin = date("2024-01-01")
compartments {{ S, I }}
dimensions {{ patch = [a, b] }}
stratify(by = patch)
tables {{ dur[patch] : duration 'days = read({src}) }}
transitions {{ rec[p in patch] : I[p] --> S[p] @ (1.0 / dur[p]) * I[p] }}
init {{ S[a] = 100  S[b] = 100  I[a] = 10  I[b] = 10 }}
simulate {{ from = 0 'days  to = 10 'days  dt = 1 'days }}
"#
            )
        },
        &[],
    );
}

#[test]
fn conformance_non_stratifying_dim_ignore_and_empty_lists() {
    let h = Harness::new("nonstrat_ignore");
    // Non-stratifying declared dimension `year` as an unread column must be refused
    // by BOTH read() and external(), and accepted when `ignore = ["year"]`.
    let cal_tsv = "year\tsummer\ny1950\t2\ny1951\t4\n";
    let make_model = |extra: &'static str| {
        move |src: &str| {
            format!(
                r#"time_unit = 'days
compartments {{ S, I }}
dimensions {{ year = [y1950, y1951] }}
parameters {{ gamma : rate }}
tables {{
  summer : instant[] = read({src}{extra})
}}
transitions {{ rec : I --> S @ gamma * I }}
events {{ seed : add(I, 5) at summer }}
init {{ S = 100  I = 10 }}
simulate {{ from = 0 'days  to = 6 'days  dt = 1 'days }}
"#
            )
        }
    };
    h.assert_both_refuse("unread_nonstrat_dim", "cal.tsv", cal_tsv, make_model(""), &["--param", "gamma=0.1"]);
    h.assert_both_ok_identical(
        "unread_nonstrat_dim_ignored",
        "cal.tsv",
        cal_tsv,
        make_model(", ignore = [\"year\"]"),
        &["--param", "gamma=0.1"],
    );
    h.assert_both_refuse(
        "stale_ignore",
        "cal.tsv",
        cal_tsv,
        make_model(", ignore = [\"year\", \"missing_col\"]"),
        &["--param", "gamma=0.1"],
    );

    // Non-stratifying dimension `round` used as a table axis!
    let round_tsv = "round\tt0\nr1\t2\nr2\t4\n";
    h.assert_both_ok_identical(
        "nonstrat_axis",
        "rounds.tsv",
        round_tsv,
        |src| {
            format!(
                r#"time_unit = 'days
compartments {{ S, I }}
dimensions {{ round = [r1, r2] }}
parameters {{ gamma : rate }}
tables {{
  t0[round] : instant = read({src})
}}
transitions {{ rec : I --> S @ gamma * I }}
events {{ seed[r in round] : add(I, 5) at [t0[r]] }}
init {{ S = 100  I = 10 }}
simulate {{ from = 0 'days  to = 6 'days  dt = 1 'days }}
"#
            )
        },
        &["--param", "gamma=0.1"],
    );

    // Header-only empty list: unindexed list and indexed list with default = [].
    h.assert_both_ok_identical(
        "empty_unindexed_list",
        "empty.tsv",
        "summer\n",
        |src| {
            format!(
                r#"time_unit = 'days
compartments {{ S, I }}
parameters {{ gamma : rate }}
tables {{ summer : instant[] = read({src}) }}
transitions {{ rec : I --> S @ gamma * I }}
events {{ seed : add(I, 5) at summer }}
init {{ S = 100  I = 10 }}
simulate {{ from = 0 'days  to = 5 'days  dt = 1 'days }}
"#
            )
        },
        &["--param", "gamma=0.1"],
    );

    h.assert_both_ok_identical(
        "empty_indexed_list_with_default",
        "empty_idx.tsv",
        "patch\tcamp\na\t2\n",
        |src| {
            format!(
                r#"time_unit = 'days
compartments {{ S, I }}
dimensions {{ patch = [a, b] }}
stratify(by = patch)
parameters {{ gamma : rate }}
tables {{ camp[patch] : instant[] = read({src}, default = []) }}
transitions {{ rec[p in patch] : I[p] --> S[p] @ gamma * I[p] }}
events {{ seed[p in patch] : add(I[p], 5) at camp[p] }}
init {{ S[a] = 100  S[b] = 100  I[a] = 10  I[b] = 10 }}
simulate {{ from = 0 'days  to = 5 'days  dt = 1 'days }}
"#
            )
        },
        &["--param", "gamma=0.1"],
    );

    // Indexed list missing level WITHOUT default = [] refused by both.
    h.assert_both_refuse(
        "missing_indexed_list_no_default",
        "miss_idx.tsv",
        "patch\tcamp\na\t2\n",
        |src| {
            format!(
                r#"time_unit = 'days
compartments {{ S, I }}
dimensions {{ patch = [a, b] }}
stratify(by = patch)
parameters {{ gamma : rate }}
tables {{ camp[patch] : instant[] = read({src}) }}
transitions {{ rec[p in patch] : I[p] --> S[p] @ gamma * I[p] }}
events {{ seed[p in patch] : add(I[p], 5) at camp[p] }}
init {{ S[a] = 100  S[b] = 100  I[a] = 10  I[b] = 10 }}
simulate {{ from = 0 'days  to = 5 'days  dt = 1 'days }}
"#
            )
        },
        &["--param", "gamma=0.1"],
    );
}

#[test]
fn conformance_all_invalid_file_cases_refused_by_both() {
    let h = Harness::new("invalids");
    let cases: &[(&str, &str, &str, &str)] = &[
        ("unknown_level", "u.tsv", "patch\tw\na\t0.5\nc\t0.5\n", "w[patch] : probability = read({SRC})"),
        ("dup_header", "dh.tsv", "patch\tw\tmeta\tmeta\na\t0.5\tx\ty\nb\t0.5\tx\ty\n", "w[patch] : probability = read({SRC})"),
        ("blank_header", "bh.tsv", "patch\t\tw\na\tx\t0.5\nb\ty\t0.5\n", "w[patch] : probability = read({SRC})"),
        ("trailing_blank_tsv", "tb.tsv", "patch\tw\na\t\nb\t0.5\n", "w[patch] : probability = read({SRC})"),
        ("short_row", "sr.csv", "patch,w\na\nb,0.5\n", "w[patch] : probability = read({SRC})"),
        ("long_row", "lr.csv", "patch,w\na,0.5,extra\nb,0.5\n", "w[patch] : probability = read({SRC})"),
        ("missing_no_default", "mn.tsv", "patch\tw\na\t0.5\n", "w[patch] : probability = read({SRC})"),
        ("dup_key", "dk.tsv", "patch\tw\na\t0.5\na\t0.6\nb\t0.5\n", "w[patch] : probability = read({SRC})"),
        ("blank_val", "bv.csv", "patch,w\na, \nb,0.5\n", "w[patch] : probability = read({SRC})"),
        ("nan_val", "nan.tsv", "patch\tw\na\tNaN\nb\t0.5\n", "w[patch] : real = read({SRC})"),
        ("inf_val", "inf.tsv", "patch\tw\na\tinf\nb\t0.5\n", "w[patch] : real = read({SRC})"),
        ("prob_neg", "pn.tsv", "patch\tw\na\t-0.1\nb\t0.5\n", "w[patch] : probability = read({SRC})"),
        ("prob_gt1", "pg.tsv", "patch\tw\na\t1.5\nb\t0.5\n", "w[patch] : probability = read({SRC})"),
        ("pos_neg", "posn.tsv", "patch\tw\na\t-0.5\nb\t0.5\n", "w[patch] : positive = read({SRC})"),
    ];
    for &(label, fname, contents, decl_tmpl) in cases {
        h.assert_both_refuse(
            label,
            fname,
            contents,
            |src| patch_scalar_model(&decl_tmpl.replace("{SRC}", src)),
            &["--param", "gamma=0.1"],
        );
    }

    // Overflow after unit scaling (1e308 'years -> 'days).
    h.assert_both_refuse(
        "scale_overflow",
        "ovf.tsv",
        "patch\tdur\na\t1e308\nb\t1.0\n",
        |src| {
            format!(
                r#"time_unit = 'days
compartments {{ S, I }}
dimensions {{ patch = [a, b] }}
stratify(by = patch)
tables {{ dur[patch] : duration 'years = read({src}) }}
transitions {{ rec[p in patch] : I[p] --> S[p] @ (1.0 / dur[p]) * I[p] }}
init {{ S[a] = 100  S[b] = 100  I[a] = 10  I[b] = 10 }}
simulate {{ from = 0 'days  to = 5 'days  dt = 1 'days }}
"#
            )
        },
        &[],
    );
}

#[test]
fn conformance_scalar_row_order_invariant_and_list_row_order_preserved() {
    let h = Harness::new("row_order");
    let tsv1 = "patch\tw\na\t0.2\nb\t0.9\n";
    let tsv2 = "patch\tw\nb\t0.9\na\t0.2\n";
    let t1 = h.assert_both_ok_identical(
        "scalar_order_1",
        "s1.tsv",
        tsv1,
        |src| patch_scalar_model(&format!("w[patch] : probability = read({src})")),
        &["--param", "gamma=0.2"],
    );
    let t2 = h.assert_both_ok_identical(
        "scalar_order_2",
        "s2.tsv",
        tsv2,
        |src| patch_scalar_model(&format!("w[patch] : probability = read({src})")),
        &["--param", "gamma=0.2"],
    );
    assert_eq!(t1, t2, "scalar table must be invariant to row order");

    // List table preserves file order in IR (`Lists { offsets, values }`): compile read() and check IR JSON.
    h.write("l_unsorted.tsv", "camp\n4\n1\n3\n");
    h.write(
        "l_read.camdl",
        r#"time_unit = 'days
compartments { S, I }
parameters { gamma : rate }
tables { camp : instant[] = read("l_unsorted.tsv") }
transitions { rec : I --> S @ gamma * I }
events { seed : add(I, 5) at camp }
init { S = 100  I = 10 }
simulate { from = 0 'days  to = 6 'days  dt = 1 'days }
"#,
    );
    let out = h.camdlc("l_read.camdl");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let vals = v["model"]["tables"][0]["values"]["lists"]["values"].as_array().unwrap();
    let nums: Vec<f64> = vals.iter().map(|e| e["const"].as_f64().unwrap()).collect();
    assert_eq!(nums, vec![4.0, 1.0, 3.0], "list table must preserve file row order");
}

#[test]
fn generated_differential_read_vs_external() {
    let h = Harness::new("diffgen");
    let mut state: u64 = 0x5eed_cafe_1234_5678;
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let levels = ["a", "b"];
    for case_idx in 0..24 {
        let use_csv = next_u64() % 2 == 0;
        let sep = if use_csv { "," } else { "\t" };
        let ext = if use_csv { "csv" } else { "tsv" };
        let eol = if next_u64() % 2 == 0 { "\r\n" } else { "\n" };
        let bom = if next_u64() % 3 == 0 { "\u{FEFF}" } else { "" };
        let flip_cols = next_u64() % 2 == 0;
        let extra_meta = next_u64() % 2 == 0;
        let flip_rows = next_u64() % 2 == 0;
        let add_comment = next_u64() % 2 == 0;
        let fault = case_idx % 8; // 0,1,2 valid; 3..7 injected faults

        let mut hdr = if flip_cols { vec!["w", "patch"] } else { vec!["patch", "w"] };
        if extra_meta {
            hdr.push("meta");
        }
        if fault == 7 {
            if !extra_meta {
                hdr.push("meta");
            }
            hdr.push("meta"); // guaranteed duplicate header
        }

        let v_a = ((next_u64() % 90) as f64 + 5.0) / 100.0;
        let v_b = ((next_u64() % 90) as f64 + 5.0) / 100.0;
        let mut rows: Vec<(&str, String)> = vec![
            (levels[0], format!("{v_a:.4}")),
            (levels[1], format!("{v_b:.4}")),
        ];
        if flip_rows {
            rows.reverse();
        }

        let mut text = String::from(bom);
        if add_comment {
            text.push_str("# generated comment");
            text.push_str(eol);
        }
        text.push_str(&hdr.join(sep));
        text.push_str(eol);

        for (ri, (lv, val)) in rows.iter().enumerate() {
            if fault == 3 && ri == 1 {
                continue; // missing cell without default
            }
            let lv_use = if fault == 4 && ri == 0 { "unknown" } else { *lv };
            let val_use = if fault == 5 && ri == 0 {
                "1.5".to_string() // out of probability range
            } else if fault == 6 && ri == 0 {
                "".to_string() // blank cell
            } else {
                val.clone()
            };
            let mut cells = if flip_cols {
                vec![val_use, lv_use.to_string()]
            } else {
                vec![lv_use.to_string(), val_use]
            };
            if extra_meta {
                cells.push("ok".into());
            }
            if fault == 7 {
                if !extra_meta {
                    cells.push("ok".into());
                }
                cells.push("ok".into());
            }
            text.push_str(&cells.join(sep));
            text.push_str(eol);
        }

        let fname = format!("gen_{case_idx}.{ext}");
        let is_valid = fault < 3;
        if is_valid {
            h.assert_both_ok_identical(
                &format!("gen_{case_idx}"),
                &fname,
                &text,
                |src| patch_scalar_model(&format!("w[patch] : probability = read({src})")),
                &["--param", "gamma=0.15"],
            );
        } else {
            h.assert_both_refuse(
                &format!("gen_fault_{case_idx}_kind_{fault}"),
                &fname,
                &text,
                |src| patch_scalar_model(&format!("w[patch] : probability = read({src})")),
                &["--param", "gamma=0.15"],
            );
        }
    }
}
