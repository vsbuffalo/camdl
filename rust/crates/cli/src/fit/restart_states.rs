//! `chain_N/restart_states.tsv`: the state a forecast restarts each retained
//! PGAS draw from, one row per draw.
//!
//! A row is the draw's `(chain, draw)` key, the time of the last stop of the
//! fit's observation axis, the draw's estimated parameter values (written as
//! `draws.tsv` writes them, `{:.17e}`, so a reader compares them exactly),
//! the integer compartment counts there, and each interval slot's open bin
//! and the time it opened ([`sim::inference::restart::RestartState`]). The
//! first line records the format version, the structural hash of the model
//! the fit ran, the run's `t_start` and how many parameter and compartment
//! columns follow the key columns:
//!
//! ```text
//! # camdl-restart-states v1  model=<hash>  t_start=0  parameters=1  compartments=3
//! chain  draw  t   beta                     S  I  R  bin_cases  opened_cases
//! 0      500   42  1.07345827194025130e-1   9  6  5  0          42
//! ```
//!
//! This module is the file's only writer.

use sim::inference::restart::RestartState;

/// The file's name in a chain's directory.
pub(crate) const RESTART_STATES_TSV: &str = "restart_states.tsv";

/// The key of the per-chain counts in `pgas_summary.json`.
pub(crate) const RESTART_STATES_KEY: &str = "restart_states";

const MAGIC: &str = "# camdl-restart-states v1";

/// The columns of a chain's file after the key and time columns.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RestartLayout {
    pub params: Vec<String>,
    pub compartments: Vec<String>,
    pub slots: Vec<String>,
}

impl RestartLayout {
    /// The file's two header lines.
    pub(crate) fn header(&self, model_hash: &str, t_start: f64) -> String {
        let mut cols: Vec<String> = vec!["chain".into(), "draw".into(), "t".into()];
        cols.extend(self.params.iter().cloned());
        cols.extend(self.compartments.iter().cloned());
        for s in &self.slots {
            cols.push(format!("bin_{s}"));
            cols.push(format!("opened_{s}"));
        }
        format!(
            "{MAGIC}  model={model_hash}  t_start={}  parameters={}  compartments={}\n{}\n",
            fmt_time(t_start), self.params.len(), self.compartments.len(), cols.join("\t"))
    }

    /// One draw's row. `params` are the estimated parameters' values in
    /// [`Self::params`] order.
    pub(crate) fn row(&self, chain: usize, draw: usize, params: &[f64], state: &RestartState) -> Result<String, String> {
        if params.len() != self.params.len() || state.counts.len() != self.compartments.len() {
            return Err(format!(
                "a restart row of {} parameters and {} counts, for a layout of {} and {}",
                params.len(), state.counts.len(), self.params.len(), self.compartments.len()));
        }
        let names: Vec<&str> = state.bins.iter().map(|b| b.slot.as_str()).collect();
        if names != self.slots.iter().map(String::as_str).collect::<Vec<_>>() {
            return Err(format!("a restart row with the bins {names:?}, for a layout of {:?}", self.slots));
        }
        let mut cells: Vec<String> = vec![chain.to_string(), draw.to_string(), fmt_time(state.t)];
        cells.extend(params.iter().map(|v| format!("{v:.17e}")));
        cells.extend(state.counts.iter().map(|c| c.to_string()));
        for b in &state.bins {
            cells.push(b.count.to_string());
            cells.push(fmt_time(b.opened_at));
        }
        Ok(cells.join("\t") + "\n")
    }
}

/// A time, as the shortest decimal that reads back to the same `f64`.
fn fmt_time(t: f64) -> String {
    format!("{t:?}")
}

