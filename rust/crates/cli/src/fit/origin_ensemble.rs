//! The posterior draws a forecast from a PGAS fit's states runs: each draw's
//! parameters with the restart state the fit stored for it
//! (`chain_N/restart_states.tsv`), checked to belong together.
//!
//! The fit source of a forecast (proposal
//! `docs/dev/proposals/2026-11-29-pgas-terminal-state-source.md`) starts draw
//! m's forward simulation from the state x_T^m the sampler drew with θ_m in
//! the same sweep, so the pair is a draw from p(θ, x_T | y_{1:T}). A state
//! paired with another draw's parameters is a plausible-looking state, and
//! its forecast a plausible-looking band of the wrong distribution, so
//! [`OriginEnsemble::from_fit`] compares the stored parameter values with the
//! draw's in `draws.tsv` bit for bit. No draw is dropped and no draw runs
//! from another source: a fit missing a state for any draw of the cloud is
//! refused.

use std::collections::BTreeMap;

use sim::inference::restart::RestartState;

use super::forecast_output::DrawRef;
use super::predict::PosteriorDraws;
use super::restart_states::{read_all, RestartRow};
use sim::time::TIME_TIE_EPS;

/// The draw counts a forecast from the fit's states reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct EnsembleCounts {
    /// Draws in the cloud, after any chain selection.
    pub posterior: usize,
    /// Of those, draws with a stored restart state: always `posterior`.
    pub with_state: usize,
    /// Draws the forecast runs.
    pub selected: usize,
}

/// One selected draw: its place in the cloud and the state stored with it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct OriginDraw {
    pub cloud_index: usize,
    pub draw: DrawRef,
    pub state: RestartState,
}

/// What the forecast expects of every stored state.
pub(crate) struct Expected<'a> {
    /// The forecast's origin, the end of the training rows.
    pub origin: f64,
    /// The structural hash of the model the forecast runs before its origin,
    /// which must be the model the fit ran.
    pub model_hash: &'a str,
    pub t_start: f64,
    /// The model's integer compartments, in the order the states hold them.
    pub compartments: usize,
}

/// The selected draws with their states, in selection order, and a digest
/// of what they hold. Its one constructor is [`OriginEnsemble::from_fit`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct OriginEnsemble {
    draws: Vec<OriginDraw>,
    counts: EnsembleCounts,
    digest: String,
}

impl OriginEnsemble {
    /// The draws `selection` picks from `posterior`'s cloud, each with the
    /// restart state its fit stored, or the refusal: a draw of the cloud
    /// without a state, a state whose parameters are not its draw's, a state
    /// at another time than the origin, a file of another model or run start,
    /// or a state of another number of compartments. `selection` holds
    /// indices into the cloud, as [`PosteriorDraws::subsample`] returns them.
    pub(crate) fn from_fit(
        posterior: &PosteriorDraws,
        selection: &[usize],
        expected: &Expected<'_>,
    ) -> Result<OriginEnsemble, String> {
        let keys = posterior.keys().ok_or_else(|| {
            "a forecast from the fit's states needs each posterior draw's (chain, draw) key, and this \
             fit's draws.tsv has none; forecast with --state-source filter".to_string()
        })?;
        let refit = "re-fit with `camdl fit run` (a PGAS fit stores a restart state for every retained \
                     draw), or forecast with --state-source filter";
        let files = read_all(&keys.method_dir)?;
        let mut by_key: BTreeMap<(usize, usize), &RestartRow> = BTreeMap::new();
        for (dir, file) in &files {
            if file.model_hash != expected.model_hash {
                return Err(format!(
                    "{dir}/restart_states.tsv holds the states of model {}, but the forecast runs model {} \
                     before its origin; the stored states are conditioned on the model the fit ran",
                    file.model_hash, expected.model_hash));
            }
            if file.t_start.to_bits() != expected.t_start.to_bits() {
                return Err(format!(
                    "{dir}/restart_states.tsv was written for a run starting at t = {}, but the forecast's \
                     starts at t = {}", file.t_start, expected.t_start));
            }
            for row in &file.rows {
                if by_key.insert((row.chain, row.draw), row).is_some() {
                    return Err(format!(
                        "two restart states are stored for (chain {}, draw {})", row.chain, row.draw));
                }
            }
        }
        let missing: Vec<(usize, usize)> = keys.per_draw.iter()
            .map(|k| k.ok_or_else(|| "internal error: a posterior draw without a (chain, draw) key".to_string()))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .filter(|k| !by_key.contains_key(k))
            .collect();
        let posterior_n = keys.per_draw.len();
        if !missing.is_empty() {
            let chains: std::collections::BTreeSet<usize> = missing.iter().map(|k| k.0).collect();
            return Err(format!(
                "this PGAS fit stores no restart state for {} of its {posterior_n} posterior draws (chains \
                 {chains:?}); a forecast from the fit's states runs every draw from its own state and \
                 does not substitute another source for some of them. Either {refit}",
                missing.len()));
        }
        let mut draws = Vec::with_capacity(selection.len());
        for &i in selection {
            let key = keys.per_draw[i].expect("every key was checked above");
            let draw = DrawRef { cloud_row: keys.rows[i], key: Some(key) };
            let row = by_key[&key];
            let values = &posterior.draws()[i];
            for (name, v) in &row.params {
                let same = values.get(name).is_some_and(|w| w.to_bits() == v.to_bits());
                if !same {
                    return Err(format!(
                        "the restart state stored for {} has {name} = {v:e}, but the draw has {name} = {}; \
                         a state is used only with the parameters it was drawn with",
                        draw.describe(),
                        values.get(name).map_or("no value".to_string(), |w| format!("{w:e}"))));
                }
            }
            if (row.state.t - expected.origin).abs() > TIME_TIE_EPS {
                return Err(format!(
                    "the restart state stored for {} is at t = {}, but the forecast's origin is t = {}; the \
                     fit's states are at the end of its training rows",
                    draw.describe(), row.state.t, expected.origin));
            }
            if row.state.counts.len() != expected.compartments {
                return Err(format!(
                    "the restart state stored for {} holds {} compartment counts; the model has {}",
                    draw.describe(), row.state.counts.len(), expected.compartments));
            }
            draws.push(OriginDraw { cloud_index: i, draw, state: row.state.clone() });
        }
        let counts = EnsembleCounts { posterior: posterior_n, with_state: posterior_n, selected: draws.len() };
        let digest = digest(expected.origin, &draws, &by_key);
        Ok(OriginEnsemble { draws, counts, digest })
    }

    /// The selected draws, in selection order.
    pub(crate) fn draws(&self) -> &[OriginDraw] {
        &self.draws
    }

    pub(crate) fn counts(&self) -> EnsembleCounts {
        self.counts
    }

    /// The SHA-256, in hex, of the origin and every selected draw's key,
    /// parameter values and restart state, in selection order.
    pub(crate) fn digest(&self) -> &str {
        &self.digest
    }
}

fn digest(origin: f64, draws: &[OriginDraw], rows: &BTreeMap<(usize, usize), &RestartRow>) -> String {
    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend(origin.to_bits().to_le_bytes());
    for d in draws {
        let key = d.draw.key.expect("a selected draw has a key");
        bytes.extend((key.0 as u64).to_le_bytes());
        bytes.extend((key.1 as u64).to_le_bytes());
        for (name, v) in &rows[&key].params {
            bytes.extend(name.as_bytes());
            bytes.push(0);
            bytes.extend(v.to_bits().to_le_bytes());
        }
        bytes.extend(d.state.t.to_bits().to_le_bytes());
        for c in &d.state.counts {
            bytes.extend(c.to_le_bytes());
        }
        for b in &d.state.bins {
            bytes.extend(b.slot.as_bytes());
            bytes.push(0);
            bytes.extend(b.opened_at.to_bits().to_le_bytes());
            bytes.extend(b.count.to_le_bytes());
        }
    }
    crate::hashing::sha256_hex(&bytes)
}

#[cfg(test)]
#[path = "origin_ensemble_tests.rs"]
mod tests;
