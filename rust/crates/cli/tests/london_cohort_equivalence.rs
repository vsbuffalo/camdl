//! A 45-cohort child model with yearly promotion into adult compartments that
//! have no cohort, written twice. The explicit model assigns every cohort's
//! counts one by one and marks school age with a 0/1 table; the other uses
//! `advance(coh)`, five exits for the last cohort, and a `level(age_group)`
//! table that also selects each cohort's noise. The two must run alike.

mod compiled_model;
mod sim_store_cells;

use compiled_model::{compile, model_hash, model_of, simulate, BACKENDS};

/// One value per cohort: the first 15 are below school age.
fn by_school_age(below: &str, at: &str) -> String {
    (0..45).map(|i| if i < 15 { below } else { at }).collect::<Vec<_>>().join(", ")
}

/// A rate, or that rate multiplied by the noise `driver`.
fn rate(noisy: bool, expression: &str, driver: &str) -> String {
    if noisy {
        format!("overdispersed({expression}, noise = {driver})")
    } else {
        expression.to_string()
    }
}

/// What distinguishes the two spellings of the model.
struct Spelling {
    dimensions: String,
    tables: String,
    below_school: &'static str,
    at_school: &'static str,
    noise: &'static str,
    infection: String,
    events: String,
}

fn model(noisy: bool, spelling: Spelling) -> String {
    let Spelling { dimensions, tables, below_school, at_school, noise, infection, events } =
        spelling;
    let infection_adu = rate(noisy, "beta_hom * (I_pre + I_sch + IA) / N_all * SA", "env_adu");
    let (parameter, noise) = if noisy {
        (
            "sd_se : positive in [0.0, 2.0]",
            format!(
                "let sigma_se = sd_se * sd_se * 1.0 'days
noise {{
  {noise}
  env_adu : gamma_white_noise(intensity = sigma_se)
}}"
            ),
        )
    } else {
        ("", String::new())
    };
    format!(
        r#"
time_unit = 'days
dimensions {{
  coh = [k00..k44]
  {dimensions}
}}
compartments {{ M, S, E, I, R, SA, EA, IA, RA }}
stratify(by = coh, only = [M, S, E, I, R])
parameters {{
  beta_sch : rate in [0.01, 2.0]
  beta_hom : rate in [0.01, 2.0]
  sigma    : rate in [0.01, 1.0]
  gamma    : rate in [0.01, 1.0]
  waning   : rate in [0.001, 0.1]
  {parameter}
}}
tables {{
  {tables}
  term_starts : instant[] = [10 'days, 25 'days, 40 'days]
}}
let I_pre = sum(c in coh where {below_school}, I[c])
let I_sch = sum(c in coh where {at_school}, I[c])
let N_all = sum(c in coh, M[c] + S[c] + E[c] + I[c] + R[c]) + SA + EA + IA + RA
{noise}
transitions {{
  {infection}
  infection_adu      : SA   --> EA   @ {infection_adu}
  latency[c in coh]  : E[c] --> I[c] @ sigma * E[c]
  latency_adu        : EA   --> IA   @ sigma * EA
  recovery[c in coh] : I[c] --> R[c] @ gamma * I[c]
  recovery_adu       : IA   --> RA   @ gamma * IA
  birth              : --> M[k00] @ deterministic(50.0 'count / (1.0 'days))
  wane[c in coh]     : M[c] --> S[c] @ waning * M[c]
}}
events {{
{events}
}}
init {{
  # The last cohort starts with people in both M and R, which leave to RA.
  M[c in coh] = 25
  S[c in coh] = 200
  E[c in coh] = 4
  I[c in coh] = 3
  R[c in coh] = 150
  SA = 1000
  EA = 10
  IA = 5
  RA = 5000
}}
simulate {{ from = 0 'days  to = 45 'days }}
"#
    )
}

fn explicit(noisy: bool) -> String {
    let home = "beta_hom * (I_pre + I_sch) / N_all * S[c]";
    let school = "(beta_sch * I_sch + beta_hom * (I_pre + I_sch)) / N_all * S[c]";
    let mut events = String::new();
    for family in ["M", "S", "E", "I", "R"] {
        events += &format!(
            "  shift_{family}[(a, b) in consecutive(coh)] : {{ {family}[b] = {family}[a]  at = term_starts }}
  zero_{family} : {{ {family}[k00] = 0.0  at = term_starts }}\n"
        );
    }
    for (adult, leavers) in
        [("SA", "S[k44]"), ("EA", "E[k44]"), ("IA", "I[k44]"), ("RA", "R[k44] + M[k44]")]
    {
        events +=
            &format!("  leave_{adult} : {{ {adult} = {adult} + {leavers}  at = term_starts }}\n");
    }
    model(
        noisy,
        Spelling {
            dimensions: String::new(),
            tables: format!("in_school[coh] : real = [{}]", by_school_age("0", "1")),
            below_school: "in_school[c] == 0",
            at_school: "in_school[c] == 1",
            noise: "env_pre : gamma_white_noise(intensity = sigma_se)
  env_sch : gamma_white_noise(intensity = sigma_se)",
            infection: format!(
                "infection_pre[c in coh] : S[c] --> E[c] @ {} where in_school[c] == 0
  infection_sch[c in coh] : S[c] --> E[c] @ {} where in_school[c] == 1",
                rate(noisy, home, "env_pre"),
                rate(noisy, school, "env_sch")
            ),
            events,
        },
    )
}

fn lifted(noisy: bool) -> String {
    let force = "(beta_sch * in_school[c] * I_sch + beta_hom * (I_pre + I_sch)) / N_all * S[c]";
    let mut events = "  promote : advance(coh) at term_starts\n".to_string();
    for (family, adult) in [("S", "SA"), ("E", "EA"), ("I", "IA"), ("R", "RA"), ("M", "RA")] {
        events += &format!(
            "  leave_{family} : transfer(fraction = 1, from = {family}[k44], to = {adult}) at term_starts\n"
        );
    }
    model(
        noisy,
        Spelling {
            dimensions: "age_group = [pre, sch]".to_string(),
            tables: format!(
                "stage[coh] : level(age_group) = [{}]
  in_school[coh] : real = [{}]",
                by_school_age("pre", "sch"),
                by_school_age("0", "1")
            ),
            below_school: "stage[c] == pre",
            at_school: "stage[c] == sch",
            noise: "env[g in age_group] : gamma_white_noise(intensity = sigma_se)",
            infection: format!(
                "infection[c in coh] : S[c] --> E[c] @ {}",
                rate(noisy, force, "env[stage[c]]")
            ),
            events,
        },
    )
}

/// Runs both spellings and asserts that every compartment is equal on every
/// recorded day, and every flow whose transition has one name in both within
/// `flow_bound`. The trajectory file prints compartments as whole numbers and
/// flows to four decimals.
fn assert_run_alike(noisy: bool, backend: &str, dt: &str, flow_bound: f64) {
    let dir = tempfile::tempdir().unwrap();
    let (a, b) = (
        compile(dir.path(), "explicit", &explicit(noisy)),
        compile(dir.path(), "lifted", &lifted(noisy)),
    );
    assert_ne!(model_hash(&a), model_hash(&b), "the comparison needs two models");
    // One event per cohort pair, first cohort and adult compartment, against
    // the advancement and its five exits.
    assert_eq!(model_of(&a).interventions.len(), 5 * 44 + 5 + 4);
    assert_eq!(model_of(&b).interventions.len(), 1 + 5);

    let mut params = vec![
        "--param", "beta_sch=0.6",
        "--param", "beta_hom=0.2",
        "--param", "sigma=0.125",
        "--param", "gamma=0.2",
        "--param", "waning=0.005",
    ];
    if noisy {
        params.extend(["--param", "sd_se=0.15"]);
    }
    let (a, b) = (
        simulate(&a, backend, dt, &params).trajectory,
        simulate(&b, backend, dt, &params).trajectory,
    );
    assert_eq!(a.column("time"), b.column("time"));
    for leaver in ["M_k44", "R_k44"] {
        assert!(a.at(9.0, leaver) > 0.0, "{leaver} has someone to promote on day 10");
    }

    let by_cohort = |name: &str| (0..45).map(|i| format!("{name}_k{i:02}")).collect::<Vec<_>>();
    let cells = ["M", "S", "E", "I", "R"].map(by_cohort).concat();
    for cell in cells.iter().map(String::as_str).chain(["SA", "EA", "IA", "RA"]) {
        assert_eq!(a.column(cell), b.column(cell), "{backend}: {cell}, by day");
    }
    let flows = ["flow_latency", "flow_recovery", "flow_wane"].map(by_cohort).concat();
    for flow in flows.iter().map(String::as_str).chain(["flow_infection_adu", "flow_birth"]) {
        for (day, (x, y)) in a.column(flow).into_iter().zip(b.column(flow)).enumerate() {
            assert!((x - y).abs() <= flow_bound, "{backend}: {flow} on day {day}: {x} and {y}");
        }
    }
}

/// One seed gives one trajectory: the noise drivers and the order of the draws
/// are the same in both.
#[test]
fn the_two_spellings_draw_one_stochastic_trajectory() {
    assert_run_alike(true, "chain-binomial", "1", 0.0);
}

/// The rates add the same terms in another order, so a flow may differ in the
/// last printed digit.
#[test]
fn the_two_spellings_have_one_deterministic_solution() {
    assert_run_alike(false, "ode", "0.25", 1.01e-4);
}

/// An advancement keeps each Erlang stage; a `transfer` into another family
/// enters its first stage (specification §9.4.1). All the infectious of a
/// cohort start in one stage, which too few leave in two days to change the
/// whole numbers printed.
#[test]
fn a_leaver_enters_the_first_stage_while_the_promoted_keep_theirs() {
    let dir = tempfile::tempdir().unwrap();
    let ir = compile(
        dir.path(),
        "staged",
        r#"
time_unit = 'days
dimensions { coh = [k00..k02] }
compartments { S, I, R, IA, RA }
stratify(by = coh, only = [S, I, R])
transitions {
  rec[c in coh] : I[c] --> R[c] via erlang(stages = 3, mean = 1000000 'days)
  rec_a         : IA   --> RA   via erlang(stages = 3, mean = 1000000 'days)
}
events {
  promote : advance(coh) at [2]
  leave_I : transfer(fraction = 1, from = I[k02], to = IA) at [2]
}
init {
  stage(I[k01], 1) = 0  stage(I[k01], 2) = 100  stage(I[k01], 3) = 0
  stage(I[k02], 1) = 0  stage(I[k02], 2) = 0    stage(I[k02], 3) = 40
}
simulate { from = 0 'days  to = 3 'days }
"#,
    );
    for backend in BACKENDS {
        simulate(&ir, backend, "1", &[]).trajectory.assert_at(
            2.0,
            &[
                ("I_k01_s2", 0.0), ("I_k02_s1", 0.0), ("I_k02_s2", 100.0), ("I_k02_s3", 0.0),
                ("IA_s1", 40.0), ("IA_s2", 0.0), ("IA_s3", 0.0),
            ],
            backend,
        );
    }
}
