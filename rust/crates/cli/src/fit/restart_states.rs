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
//! This module is the file's only writer and reader.

use std::collections::BTreeMap;
use std::path::Path;

use sim::inference::restart::{OpenBin, RestartState};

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

/// One row read back.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RestartRow {
    pub chain: usize,
    pub draw: usize,
    /// The estimated parameters, by name, as written.
    pub params: Vec<(String, f64)>,
    pub state: RestartState,
}

/// One chain's file read back.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RestartFile {
    pub model_hash: String,
    pub t_start: f64,
    pub rows: Vec<RestartRow>,
}

/// Read one chain's file.
pub(crate) fn parse(text: &str) -> Result<RestartFile, String> {
    let mut lines = text.lines();
    let first = lines.next().ok_or("the file is empty")?;
    let rest = first.strip_prefix(MAGIC)
        .ok_or_else(|| format!("its first line is not `{MAGIC} …`"))?;
    let field = |key: &str| -> Result<&str, String> {
        rest.split_whitespace().find_map(|kv| kv.strip_prefix(key).and_then(|v| v.strip_prefix('=')))
            .ok_or_else(|| format!("its first line has no `{key}=`"))
    };
    let model_hash = field("model")?.to_string();
    let t_start: f64 = field("t_start")?.parse().map_err(|e| format!("t_start: {e}"))?;
    let n_params: usize = field("parameters")?.parse().map_err(|e| format!("parameters: {e}"))?;
    let n_comp: usize = field("compartments")?.parse().map_err(|e| format!("compartments: {e}"))?;
    let header: Vec<&str> = lines.next().ok_or("the file has no column line")?.split('\t').collect();
    let fixed = 3 + n_params + n_comp;
    if header.len() < fixed || !(header.len() - fixed).is_multiple_of(2) || header[..3] != ["chain", "draw", "t"] {
        return Err(format!("its column line {header:?} does not match {n_params} parameters and {n_comp} compartments"));
    }
    let params: Vec<String> = header[3..3 + n_params].iter().map(|s| s.to_string()).collect();
    let mut slots = Vec::new();
    for pair in header[fixed..].chunks(2) {
        match (pair[0].strip_prefix("bin_"), pair[1].strip_prefix("opened_")) {
            (Some(a), Some(b)) if a == b => slots.push(a.to_string()),
            _ => return Err(format!("the columns {pair:?} are not a `bin_<slot>`, `opened_<slot>` pair")),
        }
    }
    let mut rows = Vec::new();
    for (i, line) in lines.enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let at = |e: String| format!("row {}: {e}", i + 1);
        let cells: Vec<&str> = line.split('\t').collect();
        if cells.len() != header.len() {
            return Err(at(format!("{} cells for {} columns", cells.len(), header.len())));
        }
        let int = |s: &str| s.parse::<usize>().map_err(|e| at(format!("{s:?}: {e}")));
        let real = |s: &str| s.parse::<f64>().map_err(|e| at(format!("{s:?}: {e}")));
        let counts = cells[3 + n_params..fixed].iter()
            .map(|s| s.parse::<i64>().map_err(|e| at(format!("{s:?}: {e}"))))
            .collect::<Result<Vec<_>, _>>()?;
        let mut bins = Vec::with_capacity(slots.len());
        for (k, slot) in slots.iter().enumerate() {
            let count = cells[fixed + 2 * k].parse::<u64>().map_err(|e| at(format!("bin_{slot}: {e}")))?;
            bins.push(OpenBin { slot: slot.clone(), opened_at: real(cells[fixed + 2 * k + 1])?, count });
        }
        rows.push(RestartRow {
            chain: int(cells[0])?,
            draw: int(cells[1])?,
            params: params.iter().cloned().zip(cells[3..3 + n_params].iter().map(|s| real(s)).collect::<Result<Vec<_>, _>>()?).collect(),
            state: RestartState { t: real(cells[2])?, counts, bins },
        });
    }
    Ok(RestartFile { model_hash, t_start, rows })
}

/// Every chain's file under `method_dir` (`chain_*/restart_states.tsv`), by
/// the chain directory's name. A chain directory without the file is absent
/// from the map.
#[expect(clippy::disallowed_methods, reason = "reads each chain's `restart_states.tsv` under a method directory: a `fit_store::RunFiles` copy of a stored run read out through the store, whose identity the prediction depends on")]
pub(crate) fn read_all(method_dir: &Path) -> Result<BTreeMap<String, RestartFile>, String> {
    let mut out = BTreeMap::new();
    let entries = std::fs::read_dir(method_dir)
        .map_err(|e| format!("cannot list {}: {e}", method_dir.display()))?;
    for e in entries.flatten() {
        let path = e.path().join(RESTART_STATES_TSV);
        if !path.is_file() {
            continue;
        }
        let name = e.file_name().to_string_lossy().into_owned();
        let text = std::fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let file = parse(&text).map_err(|e| format!("{name}/{RESTART_STATES_TSV}: {e}"))?;
        out.insert(name, file);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> RestartLayout {
        RestartLayout { params: vec!["beta".into()], compartments: vec!["S".into(), "I".into(), "R".into()], slots: vec!["cases".into()] }
    }

    fn state() -> RestartState {
        RestartState { t: 42.0, counts: vec![9, 6, 5], bins: vec![OpenBin { slot: "cases".into(), opened_at: 35.0, count: 2 }] }
    }

    #[test]
    fn a_row_reads_back_as_written() {
        let l = layout();
        let beta = 0.107_345_827_194_025_13;
        let text = l.header("abc", 0.0) + &l.row(0, 500, &[beta], &state()).unwrap();
        let f = parse(&text).unwrap();
        assert_eq!((f.model_hash.as_str(), f.t_start), ("abc", 0.0));
        assert_eq!(f.rows, vec![RestartRow { chain: 0, draw: 500, params: vec![("beta".into(), beta)], state: state() }]);
        assert_eq!(f.rows[0].params[0].1.to_bits(), beta.to_bits(), "the parameter value is exact");
    }

    #[test]
    fn a_row_of_another_layout_is_refused() {
        let l = layout();
        let wrong = RestartState { bins: vec![OpenBin { slot: "deaths".into(), opened_at: 0.0, count: 0 }], ..state() };
        assert!(l.row(0, 1, &[0.1], &wrong).unwrap_err().contains("deaths"));
        assert!(l.row(0, 1, &[0.1, 0.2], &state()).is_err());
    }
}
