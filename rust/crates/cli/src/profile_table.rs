//! The rows of a `camdl profile` table: one per grid cell, each from the
//! stored points of the cell.
//!
//! Each `(cell × seed × start)` is a stored profile point holding an
//! `mle.toml` (`final_loglik`, `[focal]`, `[mle]`). The profile at a cell is
//! the best of those starts, so a row carries the swept values, the best
//! finite log-likelihood over every seed and start of the cell, the
//! estimated parameters at that start, the spread of the finite
//! log-likelihoods, how many starts completed out of how many ran, and the
//! best start's `run_id` (in a cell where none completed, the first start's). The table is rendered from the stored points
//! (`crate::profile_store::ProfileTableRendering`), so a rerun served from
//! the store prints the same table. Nothing in it is hashed or stored.

/// One start's result, read from its stored point.
#[derive(Debug, Clone, PartialEq)]
pub struct StartOutcome {
    /// `final_loglik`; non-finite when the start failed.
    pub loglik: f64,
    /// The estimated parameters at this start's optimum, in table order.
    pub estimates: Vec<f64>,
    /// Whether the start completed with a finite log-likelihood.
    pub completed: bool,
    /// The point's run id.
    pub run_id: String,
}

/// One grid cell: its swept values and every start that ran there, in
/// (seed, start) order. `None` is a start with no readable result.
#[derive(Debug, Clone, PartialEq)]
pub struct CellRow {
    pub focal: Vec<f64>,
    pub starts: Vec<Option<StartOutcome>>,
}

impl CellRow {
    fn finite(&self) -> impl Iterator<Item = &StartOutcome> {
        self.starts.iter().flatten().filter(|s| s.loglik.is_finite())
    }

    /// The start with the highest finite log-likelihood; the first such in
    /// (seed, start) order on a tie.
    pub fn best(&self) -> Option<&StartOutcome> {
        self.finite().fold(None, |best: Option<&StartOutcome>, s| match best {
            Some(b) if b.loglik >= s.loglik => Some(b),
            _ => Some(s),
        })
    }

    /// The start whose point the row names: the best, or, in a cell where
    /// no start completed, the first stored one, so its point can be read.
    pub fn named(&self) -> Option<&StartOutcome> {
        self.best().or_else(|| self.starts.iter().flatten().next())
    }

    /// Starts that produced a finite log-likelihood.
    pub fn n_completed(&self) -> usize {
        self.finite().count()
    }

    /// `max − min` of the finite log-likelihoods; `None` when none is finite.
    pub fn spread(&self) -> Option<f64> {
        let (lo, hi) = self.finite().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), s| {
            (lo.min(s.loglik), hi.max(s.loglik))
        });
        (lo <= hi).then_some(hi - lo)
    }
}

/// The whole table.
#[derive(Debug, Clone)]
pub struct ProfileTable {
    pub focal_names: Vec<String>,
    pub estimated: Vec<String>,
    /// Which likelihood `loglik` is (`ic_free` makes it conditional on y₁).
    pub objective: crate::fit::config_v2::LikelihoodObjective,
    /// The class of the log-likelihood (`if2`, `ode_marginal`, ...).
    pub loglik_type: &'static str,
    pub rows: Vec<CellRow>,
}

/// A TSV cell: shortest round-trip decimal, `NaN` for a missing value.
fn tsv_num(v: Option<f64>) -> String {
    match v {
        Some(x) => format!("{x}"),
        None => "NaN".to_string(),
    }
}

impl ProfileTable {
    /// One header line, one line per cell. A cell with no finite start has
    /// `NaN` for its log-likelihood, estimates and spread, and the `run_id`
    /// of its first stored start ([`CellRow::named`]).
    pub fn to_tsv(&self) -> String {
        let mut header: Vec<&str> = self.focal_names.iter().map(String::as_str).collect();
        header.push("loglik");
        header.extend(self.estimated.iter().map(String::as_str));
        header.extend(["loglik_spread_starts", "starts_n_completed", "n_starts", "run_id"]);
        let mut out = header.join("\t");
        out.push('\n');
        for row in &self.rows {
            let best = row.best();
            let mut fields: Vec<String> = row.focal.iter().map(|v| tsv_num(Some(*v))).collect();
            fields.push(tsv_num(best.map(|b| b.loglik)));
            for i in 0..self.estimated.len() {
                fields.push(tsv_num(best.map(|b| b.estimates[i])));
            }
            fields.push(tsv_num(row.spread()));
            fields.push(row.n_completed().to_string());
            fields.push(row.starts.len().to_string());
            fields.push(row.named().map(|b| b.run_id.clone()).unwrap_or_default());
            out.push_str(&fields.join("\t"));
            out.push('\n');
        }
        out
    }

    /// The same rows as a JSON document; a missing value is `null`.
    pub fn to_json(&self) -> serde_json::Value {
        let cells: Vec<serde_json::Value> = self.rows.iter().map(|row| {
            let best = row.best();
            let focal: serde_json::Map<String, serde_json::Value> = self.focal_names.iter()
                .zip(&row.focal)
                .map(|(n, v)| (n.clone(), serde_json::json!(v)))
                .collect();
            let estimates: serde_json::Map<String, serde_json::Value> = self.estimated.iter()
                .enumerate()
                .map(|(i, n)| (n.clone(), serde_json::json!(best.map(|b| b.estimates[i]))))
                .collect();
            serde_json::json!({
                "focal": focal,
                "loglik": best.map(|b| b.loglik),
                "estimates": estimates,
                "loglik_spread_starts": row.spread(),
                "starts_n_completed": row.n_completed(),
                "n_starts": row.starts.len(),
                "run_id": row.named().map(|b| b.run_id.clone()),
            })
        }).collect();
        serde_json::json!({
            "focal": self.focal_names,
            "estimated": self.estimated,
            "likelihood_objective": self.objective,
            "loglik_type": self.loglik_type,
            "cells": cells,
        })
    }
}

/// One row of the all-points table: one `(cell × seed × start)` point.
#[derive(Debug, Clone, PartialEq)]
pub struct PointRow {
    pub focal: Vec<f64>,
    pub seed: u64,
    pub start: u32,
    pub origin: String,
    pub loglik: f64,
    pub estimates: Vec<f64>,
    pub completed: bool,
    pub run_id: String,
}

/// Every stored point of a profile invocation, in invocation order.
#[derive(Debug, Clone)]
pub struct ProfilePointsTable {
    pub focal_names: Vec<String>,
    pub estimated: Vec<String>,
    pub objective: crate::fit::config_v2::LikelihoodObjective,
    pub loglik_type: &'static str,
    pub rows: Vec<PointRow>,
}

impl ProfilePointsTable {
    /// One header line, one row per `(cell × seed × start)` point:
    /// `<focal...>\tseed\tstart\torigin\tfinal_loglik\t<estimated...>\tcompleted\trun_id`.
    pub fn to_tsv(&self) -> String {
        let mut header: Vec<&str> = self.focal_names.iter().map(String::as_str).collect();
        header.extend(["seed", "start", "origin", "final_loglik"]);
        header.extend(self.estimated.iter().map(String::as_str));
        header.extend(["completed", "run_id"]);
        let mut out = header.join("\t");
        out.push('\n');
        for row in &self.rows {
            let mut fields: Vec<String> = row.focal.iter().map(|v| format!("{v}")).collect();
            fields.push(row.seed.to_string());
            fields.push(row.start.to_string());
            fields.push(row.origin.clone());
            fields.push(format!("{}", row.loglik));
            for v in &row.estimates {
                fields.push(format!("{v}"));
            }
            fields.push(row.completed.to_string());
            fields.push(row.run_id.clone());
            out.push_str(&fields.join("\t"));
            out.push('\n');
        }
        out
    }

    /// The same points as a JSON document; a non-finite `final_loglik` is `null`.
    pub fn to_json(&self) -> serde_json::Value {
        let points: Vec<serde_json::Value> = self.rows.iter().map(|row| {
            let focal: serde_json::Map<String, serde_json::Value> = self.focal_names.iter()
                .zip(&row.focal)
                .map(|(n, v)| (n.clone(), serde_json::json!(v)))
                .collect();
            let estimates: serde_json::Map<String, serde_json::Value> = self.estimated.iter()
                .zip(&row.estimates)
                .map(|(n, v)| (n.clone(), serde_json::json!(if v.is_finite() { Some(*v) } else { None })))
                .collect();
            serde_json::json!({
                "focal": focal,
                "seed": row.seed,
                "start": row.start,
                "origin": row.origin,
                "final_loglik": if row.loglik.is_finite() { Some(row.loglik) } else { None },
                "estimates": estimates,
                "completed": row.completed,
                "run_id": row.run_id,
            })
        }).collect();
        serde_json::json!({
            "focal": self.focal_names,
            "estimated": self.estimated,
            "likelihood_objective": self.objective,
            "loglik_type": self.loglik_type,
            "points": points,
        })
    }
}

/// One start's `mle.toml`, as stored: `final_loglik`, `[diagnostics] completed`
/// (defaulting to `final_loglik.is_finite()`), and the `[mle]` value of each
/// name in `estimated`.
pub fn read_start(bytes: &[u8], estimated: &[String], run_id: String) -> Result<StartOutcome, String> {
    let what = crate::profile_store::MLE_FILE;
    let text = std::str::from_utf8(bytes).map_err(|e| format!("{what}: {e}"))?;
    let table: toml::Table = text.parse().map_err(|e| format!("cannot parse {what}: {e}"))?;
    // `render_mle_toml` writes an integral float as a bare integer.
    let num = |v: &toml::Value| v.as_float().or_else(|| v.as_integer().map(|i| i as f64));
    let loglik = table.get("final_loglik").and_then(num)
        .ok_or_else(|| format!("{what} has no numeric final_loglik"))?;
    let mle = table.get("mle").and_then(|m| m.as_table())
        .ok_or_else(|| format!("{what} has no [mle] table"))?;
    let estimates = estimated.iter()
        .map(|n| mle.get(n).and_then(num)
            .ok_or_else(|| format!("{what} [mle] has no value for {n}")))
        .collect::<Result<Vec<f64>, String>>()?;
    let completed = table
        .get("diagnostics")
        .and_then(|d| d.as_table())
        .and_then(|d| d.get("completed"))
        .and_then(|c| c.as_bool())
        .unwrap_or_else(|| loglik.is_finite());
    Ok(StartOutcome { loglik, estimates, completed, run_id })
}

/// Read `final_loglik` and the entire `[mle]` map from a stored point's
/// `mle.toml` (used by `from_profile` so a source point can supply any subset
/// of the target's estimated parameters).
pub fn read_start_map(bytes: &[u8]) -> Result<(f64, std::collections::HashMap<String, f64>), String> {
    let what = crate::profile_store::MLE_FILE;
    let text = std::str::from_utf8(bytes).map_err(|e| format!("{what}: {e}"))?;
    let table: toml::Table = text.parse().map_err(|e| format!("cannot parse {what}: {e}"))?;
    let num = |v: &toml::Value| v.as_float().or_else(|| v.as_integer().map(|i| i as f64));
    let loglik = table.get("final_loglik").and_then(num)
        .ok_or_else(|| format!("{what} has no numeric final_loglik"))?;
    let mle = table.get("mle").and_then(|m| m.as_table())
        .ok_or_else(|| format!("{what} has no [mle] table"))?;
    let mut map = std::collections::HashMap::with_capacity(mle.len());
    for (k, v) in mle {
        let val = num(v).ok_or_else(|| format!("{what} [mle] has non-numeric value for {k}"))?;
        map.insert(k.clone(), val);
    }
    Ok((loglik, map))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn start(loglik: f64, beta: f64, id: &str) -> Option<StartOutcome> {
        Some(StartOutcome { loglik, estimates: vec![beta], completed: loglik.is_finite(), run_id: id.into() })
    }

    fn table(rows: Vec<CellRow>) -> ProfileTable {
        ProfileTable {
            focal_names: vec!["gamma".into()],
            estimated: vec!["beta".into()],
            objective: crate::fit::config_v2::LikelihoodObjective::Full,
            loglik_type: "ode_marginal",
            rows,
        }
    }

    /// The best start is the highest finite log-likelihood; a failed start
    /// (non-finite, or no result) counts as run but not completed and never
    /// enters the spread.
    #[test]
    fn a_row_is_its_best_finite_start() {
        let row = CellRow {
            focal: vec![0.12],
            starts: vec![start(-30.0, 0.31, "a"), start(f64::NEG_INFINITY, 0.9, "b"),
                         None, start(-29.5, 0.33, "c")],
        };
        assert_eq!(row.best().unwrap().run_id, "c");
        assert_eq!(row.n_completed(), 2);
        assert_eq!(row.spread(), Some(0.5));
        assert_eq!(table(vec![row]).to_tsv(),
            "gamma\tloglik\tbeta\tloglik_spread_starts\tstarts_n_completed\tn_starts\trun_id\n\
             0.12\t-29.5\t0.33\t0.5\t2\t4\tc\n");
    }

    /// A cell where no start completed is kept, with nothing to report but
    /// the stored point that says so: the row names its first start's run id
    /// instead of dropping the grid point.
    #[test]
    fn a_cell_with_no_finite_start_is_a_row_of_nan() {
        let row = CellRow { focal: vec![0.15], starts: vec![None, start(f64::NEG_INFINITY, 0.9, "b")] };
        let t = table(vec![row]);
        assert_eq!(t.to_tsv().lines().nth(1).unwrap(), "0.15\tNaN\tNaN\tNaN\t0\t2\tb");
        let cell = &t.to_json()["cells"][0];
        assert!(cell["loglik"].is_null() && cell["estimates"]["beta"].is_null());
        assert_eq!(cell["starts_n_completed"], 0);
        assert_eq!(cell["run_id"], "b");
    }

    #[test]
    fn read_start_takes_an_integral_value_written_bare() {
        let bytes = b"final_loglik = -11\n\n[focal]\nR0 = 25\n\n[mle]\nbeta = 1\n";
        let s = read_start(bytes, &["beta".into()], "id".into()).unwrap();
        assert_eq!((s.loglik, s.estimates, s.completed), (-11.0, vec![1.0], true));
        assert!(read_start(bytes, &["gamma".into()], "id".into())
            .unwrap_err().contains("no value for gamma"));
    }

    #[test]
    fn points_table_renders_every_point_including_origin_and_completion() {
        let pt = ProfilePointsTable {
            focal_names: vec!["gamma".into()],
            estimated: vec!["beta".into()],
            objective: crate::fit::config_v2::LikelihoodObjective::Full,
            loglik_type: "if2",
            rows: vec![
                PointRow {
                    focal: vec![0.12],
                    seed: 7,
                    start: 0,
                    origin: "3".into(),
                    loglik: -29.5,
                    estimates: vec![0.33],
                    completed: true,
                    run_id: "aa".into(),
                },
                PointRow {
                    focal: vec![0.12],
                    seed: 7,
                    start: 1,
                    origin: "3".into(),
                    loglik: f64::NEG_INFINITY,
                    estimates: vec![0.9],
                    completed: false,
                    run_id: "bb".into(),
                },
            ],
        };
        assert_eq!(
            pt.to_tsv(),
            "gamma\tseed\tstart\torigin\tfinal_loglik\tbeta\tcompleted\trun_id\n\
             0.12\t7\t0\t3\t-29.5\t0.33\ttrue\taa\n\
             0.12\t7\t1\t3\t-inf\t0.9\tfalse\tbb\n"
        );
        let j = pt.to_json();
        assert_eq!(j["points"][0]["origin"], "3");
        assert_eq!(j["points"][0]["completed"], true);
        assert!(j["points"][1]["final_loglik"].is_null());
        assert_eq!(j["points"][1]["completed"], false);
    }
}
