//! `level(D)` tables and the guards that read them, from model text to
//! trajectory: a model that groups cohorts through a table runs as the model
//! that writes the groups out, and two sources of one model are one run.
//!
//! What each construct compiles to is tested in `ocaml/test/test_level_tables.ml`.

mod compiled_model;
mod sim_store_cells;

use compiled_model::{compile, model_hash, simulate, Table, BACKENDS};

/// An SIR model of four cohorts in two contact groups. `noisy` adds one shared
/// gamma white noise per group to the infection rate.
struct Sir {
    dimensions: &'static str,
    tables: &'static str,
    infectious: &'static str,
    transitions: String,
    projected: &'static str,
}

impl Sir {
    fn source(&self, noisy: bool) -> String {
        let (parameter, noise) = if noisy {
            (
                "sigma_env[contact] : positive dim T in [0.001, 1.0]",
                "noise { env[g in contact] : gamma_white_noise(intensity = sigma_env[g]) }",
            )
        } else {
            ("", "")
        };
        let Sir { dimensions, tables, infectious, transitions, projected } = self;
        format!(
            r#"
time_unit = 'days
dimensions {{
  contact = [child, adult]
{dimensions}
}}
compartments {{ S, I, R }}
stratify(by = cohort)
parameters {{
  beta  : rate in [0.01, 2.0]
  gamma : rate in [0.01, 1.0]
  {parameter}
}}
tables {{
  mu[contact] : rate 'per_year = [0.01, 0.05]
  C[src: contact, dst: contact] : real = [[2.0, 1.0], [1.0, 2.0]]
{tables}
}}
{noise}
let I_grp[g in contact] = {infectious}
let N = S + I + R
transitions {{
{transitions}
}}
init {{
  S[a in cohort] = 500
  I[k00] = 10  I[k01] = 5  I[k02] = 3  I[k03] = 2
}}
observations {{
  u5_rec {{
    columns {{ time : time, n_rec : count }}
    projected = {projected}
    n_rec ~ poisson(rate = projected)
    covers = closing_at(time, 7 'days)
    emit_schedule = every 7 'days
  }}
}}
simulate {{ from = 0 'days  to = 28 'days }}
"#
        )
    }
}

fn infection(force: &str, group: &str, noisy: bool) -> String {
    let rate = format!("beta * S[a] * {force} / N");
    if noisy {
        format!("overdispersed({rate}, noise = env[{group}])")
    } else {
        rate
    }
}

/// The groups of a cohort are read from level tables.
fn grouped_by_tables(noisy: bool) -> String {
    let force = "sum(g in contact, C[src = mixing[a], dst = g] * I_grp[g])";
    Sir {
        dimensions: "  cohort = [k00..k03]\n  report = [u5, o5]",
        tables: "  mixing[cohort]    : level(contact) = [child, child, adult, adult]
  reporting[cohort] : level(report)  = [u5, u5, o5, o5]",
        infectious: "sum(a in cohort where mixing[a] == g, I[a])",
        transitions: format!(
            "  inf[a in cohort]      : S[a] --> I[a] @ {}
  recovery[a in cohort] : I[a] --> R[a] @ (gamma + mu[mixing[a]]) * I[a]",
            infection(force, "mixing[a]", noisy)
        ),
        projected: "sum(a in cohort where reporting[a] == u5, incidence(recovery[a]))",
    }
    .source(noisy)
}

/// The groups are a 0/1 membership matrix, and every transition has a member
/// per cohort and group, of which the guard keeps one.
fn grouped_by_a_matrix(noisy: bool) -> String {
    let force = "sum(h in contact, C[src = g, dst = h] * I_grp[h])";
    Sir {
        dimensions: "  cohort = [k00, k01, k02, k03]",
        tables: "  in_grp[cohort, contact] : positive = [[1, 0], [1, 0], [0, 1], [0, 1]]",
        infectious: "sum(a in cohort where in_grp[a, g] == 1, I[a])",
        transitions: format!(
            "  inf[a in cohort, g in contact] : S[a] --> I[a] @ {} where in_grp[a, g] == 1
  recovery[a in cohort, g in contact] : I[a] --> R[a]
    @ (gamma + mu[g]) * I[a] where in_grp[a, g] == 1",
            infection(force, "g", noisy)
        ),
        projected: "incidence(recovery[k00, child]) + incidence(recovery[k01, child])",
    }
    .source(noisy)
}

/// The table with the group taken off the names of its flow columns, which
/// only the model with a member per cohort and group has.
fn without_group_names(mut table: Table) -> Table {
    for name in &mut table.header {
        if let Some(base) = name.strip_suffix("_child").or_else(|| name.strip_suffix("_adult")) {
            *name = base.to_string();
        }
    }
    table
}

fn assert_groupings_run_alike(noisy: bool, backends: &[&str], params: &[&str]) {
    let dir = tempfile::tempdir().unwrap();
    let tables = compile(dir.path(), "tables", &grouped_by_tables(noisy));
    let matrix = compile(dir.path(), "matrix", &grouped_by_a_matrix(noisy));
    assert_ne!(model_hash(&tables), model_hash(&matrix), "the comparison needs two models");
    for backend in backends {
        let (a, b) =
            (simulate(&tables, backend, "1", params), simulate(&matrix, backend, "1", params));
        assert!(a.trajectory.at(28.0, "R_k00") > 0.0, "{backend}: the epidemic ran");
        assert_eq!(a.trajectory, without_group_names(b.trajectory.clone()), "{backend}");
        assert_eq!(a.stream("u5_rec"), b.stream("u5_rec"), "{backend}");
    }
}

#[test]
fn groups_from_a_table_run_as_groups_written_out() {
    assert_groupings_run_alike(false, &BACKENDS, &["--param", "beta=0.3", "--param", "gamma=0.1"]);
}

/// One fixed seed gives one trajectory only if both models draw from the same
/// noise drivers in the same order.
#[test]
fn noise_shared_through_a_table_is_the_noise_written_out() {
    assert_groupings_run_alike(
        true,
        &["chain-binomial"],
        &[
            "--param", "beta=0.3", "--param", "gamma=0.1",
            "--param", "sigma_env_child=0.05", "--param", "sigma_env_adult=0.08",
        ],
    );
}

/// `vax` in each place at the coverage of its province.
fn provinces(district_of: &str, province_of: &str) -> String {
    format!(
        r#"
time_unit = 'days
dimensions {{
  place    = [v1, v2, v3]
  district = [d1, d2, d_unused]
  province = [north, south]
}}
compartments {{ S, R }}
stratify(by = place)
parameters {{ coverage[province] : rate in [0.01, 1.0] }}
tables {{
  district_of[place]    : level(district) = {district_of}
  province_of[district] : level(province) = {province_of}
}}
transitions {{
  vax[v in place] : S[v] --> R[v] @ coverage[province_of[district_of[v]]] * S[v]
}}
init {{ S[v in place] = 100 }}
simulate {{ from = 0 'days  to = 5 'days }}
"#
    )
}

const COVERAGE: [&str; 4] = ["--param", "coverage_north=0.1", "--param", "coverage_south=0.2"];

/// The run id names a result by the numbers that produce it, so the file a
/// table was read from is no part of it, and neither is a cell nothing reads.
#[test]
fn sources_of_one_model_are_one_run() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("places.csv"), "place,district_of\nv3,d2\nv1,d1\nv2,d1\n")
        .unwrap();
    let compile = |name: &str, district_of: &str, province_of: &str| {
        compile(dir.path(), name, &provinces(district_of, province_of))
    };
    let inline = compile("inline", "[d1, d1, d2]", "[north, south, north]");
    let same = [
        compile("file", "read(\"places.csv\")", "[north, south, north]"),
        compile("unread_cell", "[d1, d1, d2]", "[north, south, south]"),
    ];
    let other = compile("read_cell", "[d1, d1, d2]", "[north, north, north]");

    let run_id = |ir| simulate(ir, "ode", "1", &COVERAGE).cell.run_id;
    let expected = run_id(&inline);
    assert_eq!(expected.len(), 64, "a run id has 64 hexadecimal digits: {expected:?}");
    for ir in &same {
        assert_eq!(model_hash(ir), model_hash(&inline), "{}", ir.display());
        assert_eq!(run_id(ir), expected, "{}", ir.display());
    }
    assert_ne!(model_hash(&other), model_hash(&inline));
    assert_ne!(run_id(&other), expected);
}

/// Each place is vaccinated at the rate its two lookups select, so the number
/// vaccinated each day falls exponentially at that rate. The trajectory file
/// prints flows to four decimals.
#[test]
fn a_nested_lookup_selects_the_rate_of_each_place() {
    let dir = tempfile::tempdir().unwrap();
    for (name, province_of, rate_v3) in
        [("south", "[north, south, north]", 0.2), ("north", "[north, north, north]", 0.1)]
    {
        let ir = compile(dir.path(), name, &provinces("[d1, d1, d2]", province_of));
        let trajectory = simulate(&ir, "ode", "0.05", &COVERAGE).trajectory;
        for (place, rate) in [("v1", 0.1_f64), ("v2", 0.1), ("v3", rate_v3)] {
            for day in 1..=5 {
                let left = |t: i32| 100.0 * (-rate * f64::from(t)).exp();
                let expected = left(day - 1) - left(day);
                let got = trajectory.at(f64::from(day), &format!("flow_vax_{place}"));
                assert!(
                    (got - expected).abs() < 1e-4,
                    "{name}: {got} vaccinated in {place} on day {day}, not {expected}"
                );
            }
        }
    }
}

/// Other names for the index variables, named axes, and named arguments in
/// another order are the same model.
#[test]
fn spellings_of_an_index_are_one_model() {
    let source = |infectious: &str, transitions: &str, projected: &str| {
        format!(
            r#"
time_unit = 'days
dimensions {{ place = [p0, p1, p2]  district = [d0, d1]  region = [north, south] }}
compartments {{ S, I, R }}
stratify(by = place)
parameters {{ beta[region] : rate in [0.01, 2.0]  gamma : rate in [0.01, 1.0] }}
tables {{
  dist_of[v: place]           : level(district) = [d0, d0, d1]
  reg_of[d: district]         : level(region)   = [north, south]
  C[src: region, dst: region] : real            = [[2.0, 0.5], [0.4, 1.5]]
}}
{infectious}
transitions {{ {transitions} }}
init {{ S[v in place] = 100  I[p0] = 6  I[p1] = 3  I[p2] = 2 }}
observations {{
  north_rec {{
    columns {{ time : time, n : count }}
    projected = {projected}
    n ~ poisson(rate = projected)
    covers = closing_at(time, 7 'days)
    emit_schedule = every 7 'days
  }}
}}
simulate {{ from = 0 'days  to = 21 'days }}
"#
        )
    };
    let dir = tempfile::tempdir().unwrap();
    let positional = compile(
        dir.path(),
        "positional",
        &source(
            "let I_reg[g in region] = sum(v in place where reg_of[dist_of[v]] == g, I[v])",
            "inf[v in place] : S[v] --> I[v]
               @ beta[reg_of[dist_of[v]]] * S[v]
                 * sum(g in region, C[reg_of[dist_of[v]], g] * I_reg[g]) / (300 'count)
             rec[v in place] : I[v] --> R[v] @ gamma * I[v]",
            "sum(v in place where reg_of[dist_of[v]] == north, incidence(rec[v]))",
        ),
    );
    let named = compile(
        dir.path(),
        "named",
        &source(
            "let I_reg[r in region] =
               sum(x in place where reg_of[d = dist_of[v = x]] == r, I[place = x])",
            "inf[x in place] : S[place = x] --> I[place = x]
               @ beta[reg_of[d = dist_of[v = x]]] * S[place = x]
                 * sum(r in region, C[dst = r, src = reg_of[d = dist_of[v = x]]] * I_reg[region = r])
                 / (300 'count)
             rec[x in place] : I[place = x] --> R[place = x] @ gamma * I[place = x]",
            "sum(x in place where reg_of[d = dist_of[v = x]] == north, incidence(rec[place = x]))",
        ),
    );
    assert_eq!(model_hash(&positional), model_hash(&named));
}
