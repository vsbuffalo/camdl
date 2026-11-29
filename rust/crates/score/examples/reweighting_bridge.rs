//! The reweighting measurement's access to camdl's importance weights and
//! weighted quantiles (`tests/external/reweighting_oracle/gen/measure.py`).
//!
//! It reads requests from standard input, one per line, tab-separated, and
//! writes one answer line per request, in order, to standard output. Numbers
//! are written in Rust's shortest form that reads back to the same `f64`, so
//! the harness receives every value bit for bit.
//!
//! - `weights <id> <log ratios>`: the log importance ratios of S draws of one
//!   chain, comma-separated. The answer is `<id> <khat> <threshold>
//!   <kish_ess> <r_eff> <psis_ess> <reliability> <raw> <smoothed>`, where
//!   `raw` is the ratios normalised without smoothing
//!   ([`score::psis::normalised_weights`]) and `smoothed` the weights of
//!   [`score::importance::ImportanceWeights::from_log_ratios`], each
//!   comma-separated; `khat`, `r_eff` and `psis_ess` are `NA` where they
//!   were not estimated, and `reliability` is `reliable` or the reasons
//!   joined by `+`.
//! - `quantiles <id> <levels> <draw weights> <samples>`: a mixture of draws
//!   whose weights are given, each draw represented by K equally weighted
//!   predictive samples. `samples` holds one group per draw, separated by
//!   `;`, each a comma-separated list of `value:count` with counts summing to
//!   the same K for every draw. Each sample gets weight w_m / K, the draw's
//!   weight times its particle weight, and the answer is `<id>` followed by
//!   the quantile of [`score::weighted::WeightedSample::quantile`] at each
//!   level, comma-separated.
//!
//! A request it cannot answer ends the program with a message naming the
//! request, and a non-zero status.

use std::io::{BufRead, Write};

use score::convergence::ChainIndex;
use score::importance::{ImportanceWeights, Reliability, WhyUnreliable};
use score::psis::normalised_weights;
use score::weighted::{WeightedSample, Weights};

fn parse_list(field: &str) -> Result<Vec<f64>, String> {
    field
        .split(',')
        .map(|v| v.parse::<f64>().map_err(|e| format!("`{v}`: {e}")))
        .collect()
}

fn join(values: &[f64]) -> String {
    values.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(",")
}

fn reliability(r: &Reliability) -> String {
    match r {
        Reliability::Reliable => "reliable".to_string(),
        Reliability::Unreliable(why) => why
            .iter()
            .map(|w| match w {
                WhyUnreliable::KhatAboveThreshold => "khat_above_threshold",
                WhyUnreliable::KhatNotEstimable => "khat_not_estimable",
                WhyUnreliable::FewerThanTenDraws => "fewer_than_ten_draws",
                WhyUnreliable::RelativeEfficiencyNotEstimable => "r_eff_not_estimable",
            })
            .collect::<Vec<_>>()
            .join("+"),
    }
}

fn weights(id: &str, ratios: &str) -> Result<String, String> {
    let log_ratios = parse_list(ratios)?;
    let raw = normalised_weights(&log_ratios);
    let chains = vec![ChainIndex(0); log_ratios.len()];
    let iw = ImportanceWeights::from_log_ratios(log_ratios, &chains).map_err(|e| format!("{e:?}"))?;
    let smoothed = Weights::try_from(&iw).map_err(|e| e.to_string())?;
    let d = iw.diagnostics();
    let na = |x: Option<f64>| x.map_or("NA".to_string(), |v| format!("{v}"));
    let khat = na(d.khat());
    Ok(format!(
        "{id}\t{khat}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        d.threshold(),
        d.kish_ess(),
        na(d.r_eff()),
        na(d.psis_ess()),
        reliability(d.reliability()),
        join(&raw),
        join(smoothed.as_slice()),
    ))
}

fn quantiles(id: &str, levels: &str, draw_weights: &str, samples: &str) -> Result<String, String> {
    let levels = parse_list(levels)?;
    let draw_weights = parse_list(draw_weights)?;
    let groups: Vec<&str> = samples.split(';').collect();
    if groups.len() != draw_weights.len() {
        return Err(format!("{} draw weights for {} sample groups", draw_weights.len(), groups.len()));
    }
    let mut values = Vec::new();
    let mut sample_weights = Vec::new();
    let mut per_draw: Option<u64> = None;
    for (group, &w) in groups.iter().zip(&draw_weights) {
        let mut atoms = Vec::new();
        for atom in group.split(',') {
            let (v, c) = atom.split_once(':').ok_or_else(|| format!("`{atom}` is not value:count"))?;
            let v: f64 = v.parse().map_err(|e| format!("`{v}`: {e}"))?;
            let c: u64 = c.parse().map_err(|e| format!("`{c}`: {e}"))?;
            atoms.push((v, c));
        }
        let k: u64 = atoms.iter().map(|a| a.1).sum();
        match per_draw {
            None => per_draw = Some(k),
            Some(k0) if k0 != k => return Err(format!("draws hold {k0} and {k} samples")),
            Some(_) => {}
        }
        for (v, c) in atoms {
            for _ in 0..c {
                values.push(v);
                sample_weights.push(w / k as f64);
            }
        }
    }
    let weights = Weights::new(sample_weights).map_err(|e| e.to_string())?;
    let sample = WeightedSample::new(&values, &weights).map_err(|e| e.to_string())?;
    let q: Vec<f64> = levels.iter().map(|&p| sample.quantile(p)).collect();
    Ok(format!("{id}\t{}", join(&q)))
}

fn answer(line: &str) -> Result<String, String> {
    let fields: Vec<&str> = line.split('\t').collect();
    match fields.as_slice() {
        ["weights", id, ratios] => weights(id, ratios),
        ["quantiles", id, levels, draw_weights, samples] => quantiles(id, levels, draw_weights, samples),
        _ => Err("expected `weights` with 2 fields, or `quantiles` with 4".to_string()),
    }
}

fn main() {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    for (n, line) in stdin.lock().lines().enumerate() {
        let line = line.unwrap_or_else(|e| {
            eprintln!("reweighting_bridge: cannot read request {}: {e}", n + 1);
            std::process::exit(2)
        });
        if line.is_empty() {
            continue;
        }
        match answer(&line) {
            Ok(a) => writeln!(out, "{a}").expect("write to standard output"),
            Err(e) => {
                let head: String = line.chars().take(80).collect();
                eprintln!("reweighting_bridge: request {} (`{head}…`): {e}", n + 1);
                std::process::exit(1)
            }
        }
    }
    out.flush().expect("flush standard output");
}
