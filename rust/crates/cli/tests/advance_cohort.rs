//! `advance(D)` from model text to trajectory, on the three backends: which
//! cells move, when, and beside which other events and interventions.
//!
//! What the event lowers to is tested in `ocaml/test/test_advance.ml`; drains
//! that conflict with an advancement, in `advance_drain_conflicts.rs`.

mod compiled_model;
mod sim_store_cells;

use compiled_model::{attempt, compile, model_hash, model_of, simulate, BACKENDS};

/// `S` over three age groups with no dynamics but its `blocks`.
fn three_ages(blocks: &str) -> String {
    format!(
        r#"
time_unit = 'days
dimensions {{ age = [young, middle, old] }}
compartments {{ S, V }}
stratify(by = age)
init {{ S[young] = 100  S[middle] = 80  S[old] = 50 }}
{blocks}
simulate {{ from = 0 'days  to = 2 'days }}
"#
    )
}

#[test]
fn an_advancement_moves_what_the_written_out_transfers_move() {
    let dir = tempfile::tempdir().unwrap();
    let advance = compile(
        dir.path(),
        "advance",
        &three_ages("events { promote : advance(age) at [1, 2] }"),
    );
    let written = compile(
        dir.path(),
        "written",
        &three_ages(
            "events {
               step_young  : transfer(fraction = 1, from = S[young],  to = S[middle]) at [1, 2]
               step_middle : transfer(fraction = 1, from = S[middle], to = S[old])    at [1, 2]
             }",
        ),
    );
    for backend in BACKENDS {
        for (label, ir) in [("advance", &advance), ("written out", &written)] {
            let run = simulate(ir, backend, "1", &[]);
            let label = format!("{backend}, {label}");
            for (day, young, middle, old) in
                [(0.0, 100.0, 80.0, 50.0), (1.0, 0.0, 100.0, 130.0), (2.0, 0.0, 0.0, 230.0)]
            {
                run.trajectory.assert_at(
                    day,
                    &[("S_young", young), ("S_middle", middle), ("S_old", old)],
                    &label,
                );
            }
        }
    }
}

#[test]
fn births_on_a_promotion_date_are_promoted() {
    let dir = tempfile::tempdir().unwrap();
    let ir = compile(
        dir.path(),
        "births",
        &three_ages(
            "events {
               births  : add(S[young], 5) at [1]
               promote : advance(age) at [1, 2]
             }",
        ),
    );
    for backend in BACKENDS {
        simulate(&ir, backend, "1", &[]).trajectory.assert_at(
            1.0,
            &[("S_young", 0.0), ("S_middle", 105.0), ("S_old", 130.0)],
            backend,
        );
    }
}

/// Interventions apply after events, so a dose given to an age group on the
/// promotion date reaches the children who have just entered it.
#[test]
fn an_intervention_on_a_promotion_date_acts_on_the_promoted() {
    let dir = tempfile::tempdir().unwrap();
    let ir = compile(
        dir.path(),
        "vaccination",
        &three_ages(
            "events { promote : advance(age) at [1, 2] }
             interventions {
               entry_vacc : transfer(fraction = 0.5, from = S[middle], to = V[middle]) at [1]
             }",
        ),
    );
    for backend in BACKENDS {
        let without = simulate(&ir, backend, "1", &[]).trajectory;
        without.assert_at(1.0, &[("S_middle", 100.0), ("V_middle", 0.0)], backend);

        let with = simulate(&ir, backend, "1", &["--enable", "entry_vacc"]).trajectory;
        with.assert_at(
            1.0,
            &[("S_young", 0.0), ("S_middle", 50.0), ("S_old", 130.0), ("V_middle", 50.0)],
            backend,
        );
        with.assert_at(2.0, &[("V_middle", 0.0), ("V_old", 50.0)], backend);
    }
}

/// The last cohort leaves through events of its own, to compartments that have
/// no cohort: the immune and the recovered both to `RA`.
#[test]
fn the_last_cohort_leaves_before_the_one_below_arrives() {
    let dir = tempfile::tempdir().unwrap();
    let ir = compile(
        dir.path(),
        "boundary",
        r#"
time_unit = 'days
dimensions { cohort = [k00..k02] }
compartments { M, S, R, SA, RA }
stratify(by = cohort, only = [M, S, R])
init {
  M[k00] = 10  M[k01] = 5   M[k02] = 3
  S[k00] = 40  S[k01] = 11  S[k02] = 11
  R[k00] = 15  R[k01] = 7   R[k02] = 4
  SA = 46      RA = 20
}
events {
  promote : advance(cohort) at [1]
  exit_S  : transfer(fraction = 1, from = S[k02], to = SA) at [1]
  exit_M  : transfer(fraction = 1, from = M[k02], to = RA) at [1]
  exit_R  : transfer(fraction = 1, from = R[k02], to = RA) at [1]
}
simulate { from = 0 'days  to = 1 'days }
"#,
    );
    for backend in BACKENDS {
        simulate(&ir, backend, "1", &[]).trajectory.assert_at(
            1.0,
            &[
                ("M_k00", 0.0), ("M_k01", 10.0), ("M_k02", 5.0),
                ("S_k00", 0.0), ("S_k01", 40.0), ("S_k02", 11.0),
                ("R_k00", 0.0), ("R_k01", 15.0), ("R_k02", 7.0),
                ("SA", 57.0), ("RA", 27.0),
            ],
            backend,
        );
    }
}

/// Each Erlang stage moves to the same stage, and a family without the
/// dimension stays. A stage is left at rate 2e-6 per day, so in the one day
/// 1e-4 people are expected to leave: none does at this seed, and the ODE's
/// change is lost where the trajectory file prints counts as whole numbers.
#[test]
fn stages_move_to_the_same_stage() {
    let dir = tempfile::tempdir().unwrap();
    let ir = compile(
        dir.path(),
        "staged",
        r#"
time_unit = 'days
dimensions { age = [a0, a1]  patch = [p0] }
compartments { S, E, I, W }
stratify(by = age, only = [S, E, I])
stratify(by = patch, only = [W])
transitions {
  prog[a in age] : E[a] --> I[a] via erlang(stages = 2, mean = 1000000 'days)
}
init {
  S[a0] = 50  S[a1] = 20
  stage(E[a0], 1) = 30  stage(E[a0], 2) = 12
  stage(E[a1], 1) = 4   stage(E[a1], 2) = 5
  W[p0] = 99
}
events { promote : advance(age) at [1] }
simulate { from = 0 'days  to = 1 'days }
"#,
    );
    for backend in BACKENDS {
        simulate(&ir, backend, "1", &[]).trajectory.assert_at(
            1.0,
            &[
                ("E_a0_s1", 0.0), ("E_a0_s2", 0.0), ("E_a1_s1", 34.0), ("E_a1_s2", 17.0),
                ("S_a0", 0.0), ("S_a1", 70.0), ("W_p0", 99.0),
            ],
            backend,
        );
    }
}

#[test]
fn a_promotion_at_the_start_precedes_the_first_row() {
    let dir = tempfile::tempdir().unwrap();
    let ir = compile(
        dir.path(),
        "start",
        &three_ages("events { promote : advance(age) at [0] }"),
    );
    for backend in BACKENDS {
        simulate(&ir, backend, "1", &[]).trajectory.assert_at(
            0.0,
            &[("S_young", 0.0), ("S_middle", 100.0), ("S_old", 130.0)],
            backend,
        );
    }
}

/// A backend with a time grid applies both events on day 1, where they take
/// 1.5 times what the cell holds. The ODE applies them at their own times.
#[test]
fn a_drain_that_the_time_grid_moves_onto_a_promotion_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let ir = compile(
        dir.path(),
        "grid",
        &three_ages(
            "events {
               promote : advance(age) at [1]
               vacc    : transfer(fraction = 0.5, from = S[young], to = S[old]) at [1.2]
             }",
        ),
    );
    simulate(&ir, "ode", "1", &[]).trajectory.assert_at(
        2.0,
        &[("S_young", 0.0), ("S_middle", 100.0), ("S_old", 130.0)],
        "ode",
    );
    let message = attempt(&ir, "chain-binomial", "1", &[]).refusal();
    let expected = "`transfer` fractions from compartment 'S_young' sum to 1.5 (1 + 0.5) at t=1: \
                    events 'promote', 'vacc' each move a share of it at the same instant";
    assert!(message.contains(expected), "expected\n  {expected}\nin\n  {message}");
}

/// The dates of a promotion from every form of schedule. `S` has a second
/// dimension, whose levels keep their own counts.
#[test]
fn every_form_of_schedule_promotes_on_its_dates() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("dates.tsv"), "terms\n2\n4\n").unwrap();
    let source = |tables: &str, schedule: &str| {
        format!(
            r#"
time_unit = 'days
dimensions {{ age = [a0, a1, a2]  risk = [lo, hi] }}
compartments {{ S }}
stratify(by = age)
stratify(by = risk)
{tables}
init {{
  S[a0, lo] = 100  S[a1, lo] = 80  S[a2, lo] = 50
  S[a0, hi] = 10   S[a1, hi] = 8   S[a2, hi] = 5
}}
events {{ promote : advance(age) {schedule} }}
simulate {{ from = 0 'days  to = 5 'days }}
"#
        )
    };
    let dates = dir.path().join("dates.tsv");
    let external = format!("terms={}", dates.display());
    let forms: [(&str, &str, &str, Vec<&str>); 4] = [
        ("list", "", "at [2, 4]", vec![]),
        ("recurring", "", "{ every = 2 'days  from = 2 'days  to = 4 'days }", vec![]),
        ("file", "tables { terms : instant[] = read(\"dates.tsv\") }", "at terms", vec![]),
        (
            "external",
            "tables { terms : instant[] = external(\"terms\") }",
            "at terms",
            vec!["--table", &external],
        ),
    ];
    for (form, tables, schedule, args) in &forms {
        let ir = compile(dir.path(), form, &source(tables, schedule));
        for backend in BACKENDS {
            let trajectory = simulate(&ir, backend, "1", args).trajectory;
            // Counts by age, in each of the two risk groups.
            for (day, lo, hi) in [
                (1.0, [100.0, 80.0, 50.0], [10.0, 8.0, 5.0]),
                (2.0, [0.0, 100.0, 130.0], [0.0, 10.0, 13.0]),
                (3.0, [0.0, 100.0, 130.0], [0.0, 10.0, 13.0]),
                (4.0, [0.0, 0.0, 230.0], [0.0, 0.0, 23.0]),
            ] {
                let label = format!("{form}, {backend}");
                trajectory.assert_at(
                    day,
                    &[
                        ("S_a0_lo", lo[0]), ("S_a1_lo", lo[1]), ("S_a2_lo", lo[2]),
                        ("S_a0_hi", hi[0]), ("S_a1_hi", hi[1]), ("S_a2_hi", hi[2]),
                    ],
                    &label,
                );
            }
        }
    }
}

/// A promotion moves people along `age` only. With dynamics that never change
/// a person's risk group, the total of each risk group over age is constant.
/// The two backends with whole-number states give that total exactly.
#[test]
fn each_stratum_of_the_other_dimensions_keeps_its_total() {
    let dir = tempfile::tempdir().unwrap();
    let ir = compile(
        dir.path(),
        "conserved",
        r#"
time_unit = 'days
dimensions { age = [a0, a1, a2]  risk = [lo, hi] }
compartments { S, E, I, R }
stratify(by = age)
stratify(by = risk)
parameters {
  beta  : rate in [0.01, 2.0]
  gamma : rate in [0.01, 1.0]
}
let N = S + E + I + R
transitions {
  inf[a in age, r in risk]  : S[a, r] --> E[a, r] @ beta * S[a, r] * I / N
  prog[a in age, r in risk] : E[a, r] --> I[a, r] via erlang(stages = 2, mean = 3 'days)
  rec[a in age, r in risk]  : I[a, r] --> R[a, r] @ gamma * I[a, r]
}
events { promote : advance(age) { every = 5 'days  from = 5 'days  to = 15 'days } }
init { S[a in age, r in risk] = 300  I[a0, lo] = 20  I[a0, hi] = 5 }
simulate { from = 0 'days  to = 20 'days }
"#,
    );
    let params = ["--param", "beta=0.8", "--param", "gamma=0.2"];
    for backend in ["gillespie", "chain-binomial"] {
        let trajectory = simulate(&ir, backend, "1", &params).trajectory;
        assert!(trajectory.at(4.0, "I_a0_lo") > 0.0, "{backend}: someone to promote");
        trajectory.assert_at(5.0, &[("S_a0_lo", 0.0), ("I_a0_lo", 0.0)], backend);
        for (risk, total) in [("lo", 920.0), ("hi", 905.0)] {
            let mut sums = vec![0.0; trajectory.rows.len()];
            for age in ["a0", "a1", "a2"] {
                for cell in ["S", "E_s1", "E_s2", "I", "R"] {
                    let name = match cell.split_once('_') {
                        Some((family, stage)) => format!("{family}_{age}_{risk}_{stage}"),
                        None => format!("{cell}_{age}_{risk}"),
                    };
                    for (sum, x) in sums.iter_mut().zip(trajectory.column(&name)) {
                        *sum += x;
                    }
                }
            }
            assert_eq!(sums, vec![total; sums.len()], "{backend}: {risk}, by day");
        }
    }
}

/// A dimension read from a file with shuffled rows and an `order_by` key is the
/// same model as the inline range in key order. Another key order is another
/// model.
#[test]
fn an_ordered_dimension_file_is_the_model_of_its_key_order() {
    let dir = tempfile::tempdir().unwrap();
    let source = |dimension: &str| {
        format!(
            r#"
time_unit = 'days
dimensions {{ cohort = {dimension} }}
compartments {{ S }}
stratify(by = cohort)
init {{ S[c in cohort] = 10 }}
events {{ promote : advance(cohort) at [1] }}
simulate {{ from = 0 'days  to = 2 'days }}
"#
        )
    };
    let from_file = |name: &str, rows: &str| {
        std::fs::write(dir.path().join(format!("{name}.tsv")), format!("cohort\tord\n{rows}"))
            .unwrap();
        let dimension = format!("read(\"{name}.tsv\", column = \"cohort\", order_by = \"ord\")");
        compile(dir.path(), name, &source(&dimension))
    };
    let inline = compile(dir.path(), "inline", &source("[k00..k02]"));
    let shuffled = from_file("shuffled", "k02\t30\nk00\t10\nk01\t20\n");
    let reordered = from_file("reordered", "k02\t10\nk00\t20\nk01\t30\n");

    let model = model_of(&inline);
    let cells: Vec<&str> = model.compartments.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(cells, ["S_k00", "S_k01", "S_k02"]);
    assert_eq!(model.interventions.len(), 1);
    assert_eq!(model.interventions[0].actions.len(), 2);

    assert_eq!(model_hash(&inline), model_hash(&shuffled), "row order in the file must not matter");
    assert_ne!(
        model_hash(&inline),
        model_hash(&reordered),
        "the key order is the order of advancement"
    );
}
