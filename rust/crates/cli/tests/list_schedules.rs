//! End-to-end schedule & list table acceptance tests (proposal
//! `2026-11-30-tables-lists-and-one-file-format.md`):
//!
//! 1. London 4×15 list-vs-family equivalence matrix across `ode`,
//!    `chain_binomial`, `gillespie`, `pfilter`, and `fit run` (`pmmh`, `if2`,
//!    `pgas`) comparing: individual event family, `read()`, `external()`, and
//!    inline jagged list literals.
//! 2. Same-step collision refusals on `Grid`, `Exact`, exact duplicates, mixed
//!    `AtTimesExpr`, constant scalar table lookups (`read()` and `external()`),
//!    and `fit run` pre-flight, plus out-of-window non-collision.
//! 3. Empty schedules across `simulate` (with grouped `empty-schedule-window`
//!    and `external-table-columns` info notices), `inspect`, `fit run`,
//!    `predict`, and `contrasts`.
//! 4. `schedule_sources` provenance preserved in IR and excluded from
//!    `model_hash`.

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
            "list_sched-{tag}-{}-{}",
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

    fn camdl(&self, store: &str, args: &[&str]) -> Output {
        Command::new(&self.camdl)
            .current_dir(&self.dir)
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("HOME", self.dir.join("home"))
            .env("CAMDL_STORE", self.dir.join(store))
            .env("CAMDL_SKIP_VERSION_CHECK", "1")
            .env("CAMDLC", &self.camdlc)
            .env("CAMDL_IR_CACHE_DIR", self.dir.join("ir-cache"))
            .env("CAMDL_NO_IR_CACHE", "1")
            .args(args)
            .output()
            .expect("spawn camdl")
    }
}

fn london_base(tables_block: &str, events_block: &str) -> String {
    format!(
        r#"time_unit = 'days
compartments {{ S, I, R }}
dimensions {{ patch = [p0, p1, p2, p3] }}
stratify(by = patch)
let N[p in patch] = S[p] + I[p] + R[p]
parameters {{
  beta  : rate        in [0.05, 1.5] ~ log_normal(mu = -1.0, sigma = 0.3)
  gamma : rate        in [0.02, 0.8]
  cov   : probability in [0.05, 0.9]
  rho   : probability in [0.05, 0.95]
}}
{tables_block}
transitions {{
  infection[p in patch] : S[p] --> I[p] @ beta * S[p] * I[p] / N[p]
  recovery[p in patch]  : I[p] --> R[p] @ gamma * I[p]
}}
events {{
{events_block}
}}
init {{
  S[p0] = 500  I[p0] = 15
  S[p1] = 600  I[p1] = 12
  S[p2] = 450  I[p2] = 10
  S[p3] = 550  I[p3] = 8
}}
observations {{
  cases {{
    columns       {{ time : time, cases : count }}
    covers        = closing_at(time, 10 'days)
    projected     = sum(p in patch, incidence(infection[p]))
    emit_schedule = every 10 'days
    cases         ~ neg_binomial(mean = rho * projected + 1.0, r = 5.0)
  }}
}}
simulate {{ from = 0 'days  to = 90 'days  dt = 1 'days }}
"#
    )
}

const LONDON_CAMPAIGNS_TSV: &str = "\
patch\tcampaigns
p0\t10
p0\t35
p0\t70
p1\t12
p1\t24
p1\t48
p1\t60
p1\t84
p2\t15
p2\t30
p2\t55
p2\t80
p3\t20
p3\t45
p3\t75
";

fn write_london_models(h: &Harness) {
    h.write("campaigns.tsv", LONDON_CAMPAIGNS_TSV);

    // 1. Family of 15 individual events (one per campaign occurrence).
    let family_events = "\
  c_p0_0 : transfer(fraction = cov, from = S[p0], to = R[p0]) at [10]
  c_p0_1 : transfer(fraction = cov, from = S[p0], to = R[p0]) at [35]
  c_p0_2 : transfer(fraction = cov, from = S[p0], to = R[p0]) at [70]
  c_p1_0 : transfer(fraction = cov, from = S[p1], to = R[p1]) at [12]
  c_p1_1 : transfer(fraction = cov, from = S[p1], to = R[p1]) at [24]
  c_p1_2 : transfer(fraction = cov, from = S[p1], to = R[p1]) at [48]
  c_p1_3 : transfer(fraction = cov, from = S[p1], to = R[p1]) at [60]
  c_p1_4 : transfer(fraction = cov, from = S[p1], to = R[p1]) at [84]
  c_p2_0 : transfer(fraction = cov, from = S[p2], to = R[p2]) at [15]
  c_p2_1 : transfer(fraction = cov, from = S[p2], to = R[p2]) at [30]
  c_p2_2 : transfer(fraction = cov, from = S[p2], to = R[p2]) at [55]
  c_p2_3 : transfer(fraction = cov, from = S[p2], to = R[p2]) at [80]
  c_p3_0 : transfer(fraction = cov, from = S[p3], to = R[p3]) at [20]
  c_p3_1 : transfer(fraction = cov, from = S[p3], to = R[p3]) at [45]
  c_p3_2 : transfer(fraction = cov, from = S[p3], to = R[p3]) at [75]";
    h.write("family.camdl", &london_base("", family_events));

    let list_event = "  campaign[p in patch] : transfer(fraction = cov, from = S[p], to = R[p]) at campaigns[p]";
    h.write(
        "list_read.camdl",
        &london_base(
            "tables {\n  campaigns[patch] : instant[] = read(\"campaigns.tsv\")\n}",
            list_event,
        ),
    );
    h.write(
        "list_ext.camdl",
        &london_base(
            "tables {\n  campaigns[patch] : instant[] = external(\"campaigns\")\n}",
            list_event,
        ),
    );
    h.write(
        "list_inline.camdl",
        &london_base(
            "tables {\n  campaigns[patch] : instant[] = [[10, 35, 70], [12, 24, 48, 60, 84], [15, 30, 55, 80], [20, 45, 75]]\n}",
            list_event,
        ),
    );
}

#[test]
fn london_4x15_forward_equivalence_across_backends() {
    let h = Harness::new("london_fwd");
    write_london_models(&h);

    for backend in ["ode", "chain_binomial", "gillespie"] {
        let run = |store: &str, model: &str, extra: &[&str]| -> String {
            let mut args = vec![
                "simulate", model,
                "--backend", backend,
                "--param", "beta=0.35",
                "--param", "gamma=0.1",
                "--param", "cov=0.4",
                "--param", "rho=0.5",
                "--seed", "42",
                "--stdout",
                "--progress", "none",
            ];
            args.extend_from_slice(extra);
            let out = h.camdl(store, &args);
            assert!(
                out.status.success(),
                "[{backend} {model}] failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8_lossy(&out.stdout).into_owned()
        };

        let t_family = run("s_fam", "family.camdl", &[]);
        let t_read = run("s_read", "list_read.camdl", &[]);
        let t_ext = run("s_ext", "list_ext.camdl", &["--table", "campaigns=campaigns.tsv"]);
        let t_inline = run("s_inline", "list_inline.camdl", &[]);

        assert_eq!(t_family, t_read, "[{backend}] family vs read() diverged");
        assert_eq!(t_family, t_ext, "[{backend}] family vs external() diverged");
        assert_eq!(t_family, t_inline, "[{backend}] family vs inline jagged diverged");
    }
}

#[test]
fn london_4x15_inference_equivalence_pfilter_if2_pmmh_pgas() {
    let h = Harness::new("london_inf");
    write_london_models(&h);
    let cases_tsv = "time\tcases\n10\t22\n20\t35\n30\t40\n40\t30\n50\t20\n60\t12\n70\t8\n80\t5\n90\t3\n";
    h.write("cases.tsv", cases_tsv);

    let fit_toml = |model: &str, tables: &str, method: &str| {
        format!(
            "[model]\ncamdl = \"{model}\"\n\
             [data.observations]\ncases = \"cases.tsv\"\n\
             {tables}\
             [estimate]\nbeta = {{ bounds = [0.05, 1.5], start = 0.35 }}\n\
             [fixed]\ngamma = 0.1\ncov = 0.4\nrho = 0.5\n\
             {method}"
        )
    };

    // Standalone `camdl pfilter` equivalence between family and external list table.
    let pf_fam = h.camdl(
        "st_fam_pfilter",
        &[
            "pfilter", "family.camdl", "--data", "cases.tsv",
            "--param", "beta=0.35", "--param", "gamma=0.1", "--param", "cov=0.4", "--param", "rho=0.5",
            "--particles", "20", "--replicates", "1", "--seed", "17", "--progress", "none",
        ],
    );
    let pf_ext = h.camdl(
        "st_ext_pfilter",
        &[
            "pfilter", "list_ext.camdl", "--data", "cases.tsv", "--table", "campaigns=campaigns.tsv",
            "--param", "beta=0.35", "--param", "gamma=0.1", "--param", "cov=0.4", "--param", "rho=0.5",
            "--particles", "20", "--replicates", "1", "--seed", "17", "--progress", "none",
        ],
    );
    assert!(pf_fam.status.success(), "[pfilter family] failed:\n{}", String::from_utf8_lossy(&pf_fam.stderr));
    assert!(pf_ext.status.success(), "[pfilter list_ext] failed:\n{}", String::from_utf8_lossy(&pf_ext.stderr));
    assert_eq!(
        String::from_utf8_lossy(&pf_fam.stdout),
        String::from_utf8_lossy(&pf_ext.stdout),
        "[pfilter] family vs list_ext loglik diverged",
    );

    let methods = [
        (
            "if2",
            "[method]\nalgorithm = \"if2\"\nbackend = \"chain_binomial\"\nparticles = 20\niterations = 2\nchains = 1\ncooling = 0.8\n",
        ),
        (
            "pmmh",
            "[method]\nalgorithm = \"pmmh\"\nbackend = \"chain_binomial\"\nparticles = 15\niterations = 4\nburn_in = 1\nchains = 1\n",
        ),
        (
            "pgas",
            "[method]\nalgorithm = \"pgas\"\nbackend = \"chain_binomial\"\nparticles = 12\nsweeps = 3\nburn_in = 1\nchains = 1\n",
        ),
    ];

    for (tag, method_block) in methods {
        h.write(&format!("fit_fam_{tag}.toml"), &fit_toml("family.camdl", "", method_block));
        h.write(
            &format!("fit_ext_{tag}.toml"),
            &fit_toml("list_ext.camdl", "[data.tables]\ncampaigns = \"campaigns.tsv\"\n", method_block),
        );
        let out_fam = h.camdl(
            &format!("st_fam_{tag}"),
            &["fit", "run", &format!("fit_fam_{tag}.toml"), "--seed", "17", "--progress", "none"],
        );
        let out_ext = h.camdl(
            &format!("st_ext_{tag}"),
            &["fit", "run", &format!("fit_ext_{tag}.toml"), "--seed", "17", "--progress", "none"],
        );
        assert!(
            out_fam.status.success(),
            "[{tag} family] failed:\n{}",
            String::from_utf8_lossy(&out_fam.stderr)
        );
        assert!(
            out_ext.status.success(),
            "[{tag} list_ext] failed:\n{}",
            String::from_utf8_lossy(&out_ext.stderr)
        );

        // Compare summary metrics (loglik / parameter means) between family and list_ext!
        let find_file = |store: &str, name: &str| -> String {
            let mut stack = vec![h.dir.join(store)];
            while let Some(d) = stack.pop() {
                for e in std::fs::read_dir(&d).unwrap() {
                    let p = e.unwrap().path();
                    if p.is_dir() {
                        stack.push(p);
                    } else if p.file_name().is_some_and(|n| n == name) {
                        return std::fs::read_to_string(p).unwrap();
                    }
                }
            }
            panic!("no {name} under {store}");
        };
        let target_file = match tag {
            "if2" => "chain_evaluations.tsv",
            _ => "draws.tsv",
        };
        let fam_res = find_file(&format!("st_fam_{tag}"), target_file);
        let ext_res = find_file(&format!("st_ext_{tag}"), target_file);
        assert_eq!(fam_res, ext_res, "[{tag}] family vs list_ext {target_file} diverged");
    }
}

#[test]
fn listed_schedule_collisions_refused_on_grid_exact_mixed_scalar_and_fit_preflight() {
    let h = Harness::new("collisions");

    let make = |extra_params: &str, extra_tables: &str, sched: &str| {
        format!(
            r#"time_unit = 'days
compartments {{ S, I, R }}
dimensions {{ patch = [p0, p1] }}
stratify(by = patch)
let N[p in patch] = S[p] + I[p] + R[p]
parameters {{
  beta  : rate in [0.05, 1.5]
  gamma : rate in [0.02, 0.8]
  rho   : probability in [0.05, 0.95]
  {extra_params}
}}
{extra_tables}
transitions {{
  infection[p in patch] : S[p] --> I[p] @ beta * S[p] * I[p] / N[p]
  recovery[p in patch]  : I[p] --> R[p] @ gamma * I[p]
}}
events {{
  pulse[p in patch] : add(I[p], 5) {sched}
}}
init {{ S[p0] = 200  I[p0] = 5  S[p1] = 200  I[p1] = 5 }}
observations {{
  cases {{
    columns       {{ time : time, cases : count }}
    covers        = closing_at(time, 5 'days)
    projected     = sum(p in patch, incidence(infection[p]))
    emit_schedule = every 5 'days
    cases         ~ neg_binomial(mean = rho * projected + 1.0, r = 5.0)
  }}
}}
simulate {{ from = 0 'days  to = 20 'days  dt = 1 'days }}
"#
        )
    };

    // 1. Grid clock: [2.3, 2.4] snaps to same step on dt = 1 -> refused on chain_binomial, OK on ode!
    h.write("grid_snap.camdl", &make("", "", "at [2.3, 2.4]"));
    let out_cb = h.camdl("s1", &["simulate", "grid_snap.camdl", "--backend", "chain_binomial", "--param", "beta=0.2", "--param", "gamma=0.1", "--param", "rho=0.5", "--seed", "1", "--progress", "none"]);
    assert!(!out_cb.status.success(), "grid snap [2.3, 2.4] must be refused on chain_binomial");
    let out_ode = h.camdl("s2", &["simulate", "grid_snap.camdl", "--backend", "ode", "--param", "beta=0.2", "--param", "gamma=0.1", "--param", "rho=0.5", "--progress", "none"]);
    assert!(out_ode.status.success(), "[2.3, 2.4] must succeed on exact-clock ode:\n{}", String::from_utf8_lossy(&out_ode.stderr));

    // 2. Exact duplicate [2.0, 2.0] refused on BOTH chain_binomial and ode and gillespie!
    h.write("exact_dup.camdl", &make("", "", "at [2.0, 2.0]"));
    for backend in ["chain_binomial", "ode", "gillespie"] {
        let out = h.camdl(&format!("dup_{backend}"), &["simulate", "exact_dup.camdl", "--backend", backend, "--param", "beta=0.2", "--param", "gamma=0.1", "--param", "rho=0.5", "--seed", "1", "--progress", "none"]);
        assert!(!out.status.success(), "exact duplicate [2.0, 2.0] must be refused on {backend}");
    }

    // 3. Exact clock within EFFECT_EPS ([2.0, 2.000000000001]) refused on ode & gillespie.
    h.write("eps_dup.camdl", &make("", "", "at [2.0, 2.000000000001]"));
    for backend in ["ode", "gillespie"] {
        let out = h.camdl(&format!("eps_{backend}"), &["simulate", "eps_dup.camdl", "--backend", backend, "--param", "beta=0.2", "--param", "gamma=0.1", "--param", "rho=0.5", "--seed", "1", "--progress", "none"]);
        assert!(!out.status.success(), "within-eps collision must be refused on {backend}");
    }

    // 4. Out-of-window collision [200.1, 200.2] is NOT refused (window is [0, 20]).
    h.write("oow.camdl", &make("", "", "at [200.1, 200.2]"));
    let out_oow = h.camdl("s_oow", &["simulate", "oow.camdl", "--backend", "chain_binomial", "--param", "beta=0.2", "--param", "gamma=0.1", "--param", "rho=0.5", "--seed", "1", "--progress", "none"]);
    assert!(out_oow.status.success(), "out-of-window collision should not be refused:\n{}", String::from_utf8_lossy(&out_oow.stderr));

    // 5. Mixed AtTimesExpr `at [2.3, 2.4, t_p]`: constant collision still refused on chain_binomial!
    h.write("mixed.camdl", &make("t_p : instant in [1.0, 15.0]", "", "at [2.3, 2.4, t_p]"));
    let out_mix = h.camdl("s_mix", &["simulate", "mixed.camdl", "--backend", "chain_binomial", "--param", "beta=0.2", "--param", "gamma=0.1", "--param", "rho=0.5", "--param", "t_p=10.0", "--seed", "1", "--progress", "none"]);
    assert!(!out_mix.status.success(), "constant collision inside mixed AtTimesExpr must be refused");

    // 6. Scalar table lookup `at [start[p], start[p]]` folded to AtTimes (both read() and external()) and refused!
    h.write("starts.tsv", "patch\tstart\np0\t5.0\np1\t8.0\n");
    h.write("scalar_read.camdl", &make("", "tables {\n  start[patch] : instant = read(\"starts.tsv\")\n}", "at [start[p], start[p]]"));
    h.write("scalar_ext.camdl", &make("", "tables {\n  start[patch] : instant = external(\"starts\")\n}", "at [start[p], start[p]]"));
    let out_sr = h.camdl("s_sr", &["simulate", "scalar_read.camdl", "--backend", "ode", "--param", "beta=0.2", "--param", "gamma=0.1", "--param", "rho=0.5", "--progress", "none"]);
    assert!(!out_sr.status.success(), "duplicate scalar read() table lookup schedule must be refused");
    let out_se = h.camdl("s_se", &["simulate", "scalar_ext.camdl", "--table", "starts=starts.tsv", "--backend", "ode", "--param", "beta=0.2", "--param", "gamma=0.1", "--param", "rho=0.5", "--progress", "none"]);
    assert!(!out_se.status.success(), "duplicate scalar external() table lookup schedule must be refused");

    // 7. Fit pre-flight refuses colliding schedule before inference!
    h.write("cases.tsv", "time\tcases\n5\t3\n10\t4\n15\t5\n20\t4\n");
    h.write(
        "fit_collide.toml",
        "[model]\ncamdl = \"grid_snap.camdl\"\n\
         [data.observations]\ncases = \"cases.tsv\"\n\
         [estimate]\nbeta = { bounds = [0.05, 1.5], start = 0.3 }\n\
         [fixed]\ngamma = 0.1\nrho = 0.5\n\
         [method]\nalgorithm = \"pfilter\"\nbackend = \"chain_binomial\"\nparticles = 10\nreplicates = 1\n",
    );
    let out_fit = h.camdl("s_fit_col", &["fit", "run", "fit_collide.toml", "--progress", "none"]);
    assert!(!out_fit.status.success(), "fit pre-flight must refuse colliding listed schedule");
}

#[test]
fn empty_schedules_notices_inspect_fit_predict_and_contrasts() {
    let h = Harness::new("empty_e2e");
    // Header-only external list with extra unread metadata column `note` (to check external-table-columns notice).
    h.write("empty_camp.tsv", "patch\tcampaigns\tnote\n");
    h.write("cases.tsv", "time\tcases\n5\t3\n10\t4\n15\t5\n20\t4\n");

    let src = r#"time_unit = 'days
compartments { S, I, R }
dimensions { patch = [p0, p1] }
stratify(by = patch)
let N[p in patch] = S[p] + I[p] + R[p]
parameters {
  beta  : rate        in [0.05, 1.5] ~ log_normal(mu = -1.0, sigma = 0.3)
  gamma : rate        in [0.02, 0.8]
  cov   : probability in [0.05, 0.9]
  rho   : probability in [0.05, 0.95]
}
tables {
  campaigns[patch] : instant[] = external("campaigns", default = [])
}
transitions {
  infection[p in patch] : S[p] --> I[p] @ beta * S[p] * I[p] / N[p]
  recovery[p in patch]  : I[p] --> R[p] @ gamma * I[p]
}
events {
  vacc[p in patch] : transfer(fraction = cov, from = S[p], to = R[p]) at campaigns[p]
}
init { S[p0] = 200  I[p0] = 5  S[p1] = 200  I[p1] = 5 }
observations {
  cases {
    columns       { time : time, cases : count }
    covers        = closing_at(time, 5 'days)
    projected     = sum(p in patch, incidence(infection[p]))
    emit_schedule = every 5 'days
    cases         ~ neg_binomial(mean = rho * projected + 1.0, r = 5.0)
  }
}
quantities {
  final_R = value_at(R[p0] + R[p1], 20 'days)
}
scenarios {
  baseline { label = "baseline"  set = { beta = 0.3 } }
  high_beta { label = "high"  set = { beta = 0.5 } }
}
contrasts {
  delta_R = high_beta.quantities.final_R - baseline.quantities.final_R
}
simulate { from = 0 'days  to = 20 'days  dt = 1 'days }
"#;
    h.write("empty.camdl", src);

    // 1. simulate: succeeds, emits ONE grouped empty-schedule-window notice and ONE external-table-columns notice.
    let sim_out = h.camdl(
        "s_sim",
        &[
            "simulate", "empty.camdl",
            "--table", "campaigns=empty_camp.tsv",
            "--backend", "ode",
            "--param", "beta=0.3", "--param", "gamma=0.1", "--param", "cov=0.5", "--param", "rho=0.5",
            "--progress", "none",
        ],
    );
    let sim_err = String::from_utf8_lossy(&sim_out.stderr);
    assert!(sim_out.status.success(), "simulate with empty schedule failed:\n{sim_err}");
    assert!(
        sim_err.contains("unread columns: note"),
        "expected external-table-columns info notice in stderr:\n{sim_err}"
    );
    assert!(
        sim_err.contains("event `vacc` has no scheduled fires in") && sim_err.contains("all 2 members"),
        "expected grouped empty-schedule-window notice in stderr:\n{sim_err}"
    );
    // Grouped by family `vacc`, NOT emitted once per stratum (`vacc_p0` and `vacc_p1` separately).
    assert!(
        !sim_err.contains("vacc_p0") && !sim_err.contains("vacc_p1"),
        "empty-schedule-window notice must group by family name `vacc`, not per stratum:\n{sim_err}"
    );

    // 2. inspect succeeds.
    let insp = h.camdl("s_insp", &["inspect", "empty.camdl"]);
    assert!(insp.status.success(), "inspect failed:\n{}", String::from_utf8_lossy(&insp.stderr));

    // 3. fit run succeeds, and predict replays stored empty external table!
    h.write(
        "fit.toml",
        "[model]\ncamdl = \"empty.camdl\"\n\
         [data.observations]\ncases = \"cases.tsv\"\n\
         [data.tables]\ncampaigns = \"empty_camp.tsv\"\n\
         [estimate]\nbeta = { bounds = [0.05, 1.5], start = 0.3 }\n\
         [fixed]\ngamma = 0.1\ncov = 0.5\nrho = 0.5\n\
         [method]\nalgorithm = \"pmmh\"\nbackend = \"chain_binomial\"\nparticles = 15\niterations = 4\nburn_in = 1\nchains = 1\n",
    );
    let fit_out = h.camdl("s_fit", &["fit", "run", "fit.toml", "--seed", "7", "--progress", "none"]);
    let fit_err = String::from_utf8_lossy(&fit_out.stderr);
    assert!(fit_out.status.success(), "fit run with empty schedule failed:\n{fit_err}");

    let fit_leaf = fit_err
        .lines()
        .find_map(|l| l.trim().strip_prefix("stored ").and_then(|r| r.split(" · ").nth(1)))
        .unwrap_or_else(|| panic!("no stored run leaf in:\n{fit_err}"));
    let fit_path = h.dir.join("s_fit").join(fit_leaf);

    // 4. predict on the fitted model succeeds (replaying stored empty table).
    let pred_out = h.camdl(
        "s_fit",
        &["predict", fit_path.to_str().unwrap(), "--horizon", "10", "--n-draws", "2", "--progress", "none"],
    );
    assert!(
        pred_out.status.success(),
        "predict on fitted empty-schedule model failed:\n{}",
        String::from_utf8_lossy(&pred_out.stderr)
    );

    // 5. contrasts succeed via `simulate --scenario baseline,high_beta`.
    let con_out = h.camdl(
        "s_con",
        &[
            "simulate", "empty.camdl",
            "--table", "campaigns=empty_camp.tsv",
            "--backend", "ode",
            "--param", "gamma=0.1", "--param", "cov=0.5", "--param", "rho=0.5",
            "--scenario", "baseline,high_beta",
            "--progress", "none",
        ],
    );
    assert!(
        con_out.status.success(),
        "contrasts simulate on empty-schedule model failed:\n{}",
        String::from_utf8_lossy(&con_out.stderr)
    );
}

#[test]
fn schedule_sources_provenance_preserved_and_excluded_from_model_hash() {
    let h = Harness::new("prov");
    write_london_models(&h);

    let out = h.camdlc("list_ext.camdl");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let env: ir::envelope::IrEnvelope = serde_json::from_slice(&out.stdout).expect("valid IR");
    assert_eq!(env.model.interventions.len(), 4);
    for iv in &env.model.interventions {
        assert_eq!(
            iv.schedule_sources,
            vec!["campaigns".to_string()],
            "intervention '{}' must record schedule_sources = [\"campaigns\"]",
            iv.name
        );
    }

    // Mutating schedule_sources must NOT change model_ir_hash (it is provenance metadata).
    let h1 = ir::model_hash::model_ir_hash(&env.model);
    let mut m2 = env.model.clone();
    for iv in &mut m2.interventions {
        iv.schedule_sources.clear();
    }
    let h2 = ir::model_hash::model_ir_hash(&m2);
    assert_eq!(h1, h2, "schedule_sources must be excluded from model_hash");
}
