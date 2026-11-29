//! The state a chain-binomial bootstrap filter continues from after one stop
//! of its observation axis, taken from a sampled latent path.
//!
//! Between stops a filter's particle carries its integer compartment counts
//! and, for each interval slot of the observation model (one per incidence
//! stream, two per flow-ratio stream), the flow counted since the slot last
//! reset. Its per-transition flow tallies and rate-noise integrals are zero
//! at every stop, its weight is reset to zero there, and the effect schedule
//! and the clock follow from the stop's time. A [`RestartState`] therefore
//! holds the time, the counts and the slots' open bins, and nothing else;
//! [`crate::inference::particle_filter::SwarmCheckpoint::replicate`] builds a
//! swarm from it.

use super::multi_stream_obs::MultiStreamObsModel;
use super::pgas::{ObsAtSubstep, PGASTrajectory};

/// What the chain-binomial filter needs to continue after one stop: the
/// stop's time, the integer counts and each interval slot's open bin.
#[derive(Clone, Debug, PartialEq)]
pub struct RestartState {
    pub t: f64,
    pub counts: Vec<i64>,
    /// One entry per interval slot of the observation model, in its `acc`
    /// order.
    pub bins: Vec<OpenBin>,
}

/// One interval slot's bin at a stop: the flow it has counted since it last
/// reset, and the time of that reset (`t_start` when it has not reset).
#[derive(Clone, Debug, PartialEq)]
pub struct OpenBin {
    /// The slot's name, as `MultiStreamObsModel::incidence_streams` names it.
    pub slot: String,
    pub opened_at: f64,
    pub count: u64,
}

impl RestartState {
    /// The state at the end of `path`, by the observation model's own bin
    /// bookkeeping over the path's flows: at each substep `obs_at_substep`
    /// scores (and at an observation scored at `t_start`), the substeps' flows
    /// since the last such substep are folded into the bins
    /// (`fold_into_acc`) and the slots due there reset (`reset_due_acc`), as
    /// `complete_data_loglik` and the bootstrap filter do. The counts are the
    /// path's coherent counts after its last substep. Refused when the path
    /// does not end on its last scored stop, or its record is incoherent.
    pub fn at_end_of(
        path: &PGASTrajectory,
        obs_model: &MultiStreamObsModel,
        obs_at_substep: &ObsAtSubstep,
        t_start: f64,
    ) -> Result<RestartState, String> {
        let coherent = path.coherent_counts_after()?;
        let counts = coherent.last().cloned()
            .ok_or_else(|| "the path has no substep, so it reaches no stop".to_string())?;
        let n_slots = obs_model.n_interval_streams();
        let mut acc = vec![0u64; n_slots];
        let mut opened = vec![t_start; n_slots];
        let n_tr = path.substeps[0].flows.len();
        let mut flows = vec![0u64; n_tr];
        let mut last_stop: Option<usize> = None;
        let close = |obs_idx: usize, flows: &mut Vec<u64>, acc: &mut Vec<u64>, opened: &mut Vec<f64>| {
            obs_model.fold_into_acc(flows, acc);
            let t = obs_model.obs_time(obs_idx);
            for (k, due) in obs_model.resets_at(obs_idx).enumerate() {
                if due {
                    opened[k] = t;
                }
            }
            obs_model.reset_due_acc(obs_idx, acc);
            flows.fill(0);
        };
        if let Some(obs_idx) = obs_at_substep.at_origin() {
            close(obs_idx, &mut flows, &mut acc, &mut opened);
            last_stop = Some(obs_idx);
        }
        for (s, rec) in path.substeps.iter().enumerate() {
            if rec.flows.len() != n_tr {
                return Err(format!("substep {s} records {} flows, the first {n_tr}", rec.flows.len()));
            }
            for (f, &x) in flows.iter_mut().zip(&rec.flows) {
                *f += x;
            }
            if let Some(&obs_idx) = obs_at_substep.get(&s) {
                close(obs_idx, &mut flows, &mut acc, &mut opened);
                last_stop = Some(obs_idx);
            }
        }
        let last = last_stop.ok_or_else(|| "the path reaches no stop of the observation axis".to_string())?;
        let end = path.substeps.last().map(|r| r.t0 + r.dt_substep).unwrap_or(t_start);
        let t = obs_model.obs_time(last);
        if (end - t).abs() > crate::time::TIME_TIE_EPS || flows.iter().any(|&f| f != 0) {
            return Err(format!(
                "the path ends at t = {end}, after its last scored stop at t = {t}; a restart state \
                 is taken at a stop"));
        }
        let names = obs_model.incidence_streams();
        let bins = names.into_iter().zip(acc).zip(opened)
            .map(|(((slot, _), count), opened_at)| OpenBin { slot, opened_at, count })
            .collect();
        Ok(RestartState { t, counts, bins })
    }

    /// The state a filter over `obs_model` holds after its stop `stop`, from
    /// this state of a filter over another observation model with the same
    /// interval slots and the same stops up to `stop`: the slots `obs_model`
    /// resets at `stop` (`reset_due_acc`) are zeroed and opened there.
    ///
    /// A filter folds a stop's flows into the bins and then zeroes the slots
    /// due there; a slot is due at the start of each of its declared periods.
    /// A forecast's observation model is the fit's with the targets appended,
    /// so at the training end it can reset a slot (a target's period opens
    /// there) that the fit's model kept open. A reset only zeroes a bin, and
    /// it is the last thing a filter does to the bins at a stop, so applying
    /// the extra resets to the fit's state gives the forecast filter's state.
    /// Refused when `stop` is not at the state's time, or the slots differ.
    pub fn with_resets_of(mut self, obs_model: &MultiStreamObsModel, stop: usize) -> Result<RestartState, String> {
        let t = obs_model.obs_time(stop);
        if (t - self.t).abs() > crate::time::TIME_TIE_EPS {
            return Err(format!("stop {stop} is at t = {t}, the restart state at t = {}", self.t));
        }
        let slots = obs_model.incidence_streams();
        if slots.len() != self.bins.len() || slots.iter().zip(&self.bins).any(|((n, _), b)| *n != b.slot) {
            return Err(format!(
                "the restart state's interval bins {:?} are not the observation model's {:?}",
                self.bins.iter().map(|b| &b.slot).collect::<Vec<_>>(),
                slots.iter().map(|(n, _)| n).collect::<Vec<_>>()));
        }
        for (bin, due) in self.bins.iter_mut().zip(obs_model.resets_at(stop)) {
            if due {
                bin.count = 0;
                bin.opened_at = self.t;
            }
        }
        Ok(self)
    }

    /// Each of `slots`' bin counts, in that order: the `acc` vector of a
    /// particle of an observation model with these slots. Refused unless the
    /// state's bins name exactly these slots.
    pub fn acc_for(&self, slots: &[String]) -> Result<Vec<u64>, String> {
        let named = |b: &OpenBin| slots.contains(&b.slot);
        if self.bins.len() != slots.len() || !self.bins.iter().all(named) {
            let have: Vec<&str> = self.bins.iter().map(|b| b.slot.as_str()).collect();
            return Err(format!(
                "the restart state holds the interval bins {have:?}; the observation model has {slots:?}"));
        }
        Ok(slots.iter()
            .map(|s| self.bins.iter().find(|b| b.slot == *s).map_or(0, |b| b.count))
            .collect())
    }
}
