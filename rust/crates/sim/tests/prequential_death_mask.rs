//! The bootstrap filter's prequential record carries the filter's own death
//! mask: at each stop, which particles it held dead when the record was taken,
//! after the stop's weights were set and before it resampled.
//!
//! The fixture is a mock process whose step fails with a recoverable error
//! (`NumericalCollapse`) for about a quarter of the particles in the windows
//! ending at stops 1, 2 and 4, and never elsewhere, observed through a density
//! that is finite at every live state. So a particle's joint log weight in the
//! record is −∞ exactly when the filter holds it dead, which is an oracle for
//! the mask independent of it. Stop 1 assimilates nothing, so the particles
//! that die there are still held dead at stop 2, and the ESS the filter
//! reports there is its count of live particles; stop 2 resamples, so stop 3
//! starts with no particle dead.

use sim::error::{CollapseKind, SimError};
use sim::inference::{
    bootstrap_filter,
    particle_filter::PFilterResult,
    traits::{ObservationModel, ProcessModel, SMCConfig},
    ParticleState,
};
use sim::rng::StatefulRng;

const N_PARTICLES: usize = 400;
const N_OBS: usize = 6;
/// The stop that assimilates nothing.
const NOT_ASSIMILATED: usize = 1;
/// The steps (at `t`, ending at stop `t`) in which particles die.
const DEATH_STEPS: [f64; 3] = [1.0, 2.0, 4.0];

/// A counter that grows by 1 to 3 per step, whose step fails at the
/// [`DEATH_STEPS`] with probability 1/4.
struct DyingCounter;

impl ProcessModel for DyingCounter {
    type State = ParticleState;
    type Scratch = ();

    fn n_compartments(&self) -> usize {
        1
    }
    fn n_transitions(&self) -> usize {
        1
    }
    fn initial_state_draw(&self, _params: &[f64], _rng: &mut StatefulRng) -> Result<ParticleState, SimError> {
        Ok(ParticleState::new(1, 1, 0))
    }
    fn step(
        &self,
        state: &mut ParticleState,
        _params: &[f64],
        t: f64,
        _dt: f64,
        _staged: Option<&sim::resolved_expr::StagedEval>,
        rng: &mut StatefulRng,
        _scratch: &mut (),
        _due_effects: &[usize],
    ) -> Result<(), SimError> {
        let u = rng.uniform();
        if DEATH_STEPS.contains(&t) && u < 0.25 {
            return Err(SimError::NumericalCollapse { kind: CollapseKind::UnOpNan, t });
        }
        state.counts[0] += 1 + (rng.uniform() * 3.0) as i64;
        Ok(())
    }
    fn new_scratch(&self) {}
}

/// One stream, observed at `t = 1..=6` with value `2t`, under a Gaussian
/// density in the counter, finite at every state; the stop
/// [`NOT_ASSIMILATED`] holds no value.
struct GaussianCount;

impl GaussianCount {
    fn density(&self, state: &ParticleState, obs_idx: usize) -> f64 {
        let y = 2.0 * (obs_idx + 1) as f64;
        -0.5 * ((y - state.counts[0] as f64) / 2.0).powi(2)
    }
}

impl ObservationModel<ParticleState> for GaussianCount {
    fn log_likelihood(&self, state: &ParticleState, obs_idx: usize, _params: &[f64]) -> f64 {
        self.density(state, obs_idx)
    }
    fn log_likelihood_per_stream(&self, state: &ParticleState, obs_idx: usize, _params: &[f64]) -> Vec<f64> {
        vec![if obs_idx == NOT_ASSIMILATED { 0.0 } else { self.density(state, obs_idx) }]
    }
    fn assimilates_at(&self, obs_idx: usize) -> bool {
        obs_idx != NOT_ASSIMILATED
    }
    fn n_observations(&self) -> usize {
        N_OBS
    }
    fn obs_time(&self, obs_idx: usize) -> f64 {
        (obs_idx + 1) as f64
    }
    fn sample(&self, state: &ParticleState, _obs_idx: usize, _params: &[f64], rng: &mut StatefulRng) -> Vec<f64> {
        vec![state.counts[0] as f64 + rng.uniform()]
    }
}

fn smc(record: bool) -> SMCConfig {
    SMCConfig {
        n_particles: N_PARTICLES,
        dt: 1.0,
        t_start: 0.0,
        skip_first_obs_from_loglik: false,
        record_ancestry: false,
        path_recording: Default::default(),
        record_prequential: record,
        record_predictions: false,
        record_stream_means: false,
        max_substeps: sim::inference::degeneracy::ITER_BUDGET,
        binomial: sim::rng::BinomialAlgorithm::Btpe,
    }
}

fn run(seed: u64, record: bool) -> PFilterResult {
    bootstrap_filter(&DyingCounter, &GaussianCount, &[], &smc(record), seed).expect("a quarter of the swarm dies, not all")
}

fn n_true(mask: &[bool]) -> usize {
    mask.iter().filter(|&&d| d).count()
}

/// At every stop the recorded mask is the filter's: a particle is marked dead
/// exactly where its recorded joint weight is −∞; where nothing is assimilated
/// the live particles it leaves are the ESS the filter reports; a particle
/// that died there is still dead at the next stop; and the first stop after a
/// resample, where no step fails, has no dead particle.
#[test]
fn the_record_carries_the_filters_death_mask() {
    for seed in [1_u64, 7, 20261128] {
        let r = run(seed, true);
        let preq = r.prequential.as_ref().unwrap();
        assert_eq!(preq.dead.len(), N_OBS);
        for (k, mask) in preq.dead.iter().enumerate() {
            assert_eq!(mask.len(), N_PARTICLES, "seed {seed}, stop {k}");
            let at_neg_inf: Vec<bool> = preq.log_liks[k].iter().map(|&w| w == f64::NEG_INFINITY).collect();
            assert_eq!(mask, &at_neg_inf, "seed {seed}, stop {k}: dead exactly where the weight is −∞");
        }
        let counts: Vec<usize> = preq.dead.iter().map(|m| n_true(m)).collect();
        let live_at_1 = N_PARTICLES - counts[NOT_ASSIMILATED];
        assert_eq!(r.ess_trace[NOT_ASSIMILATED], live_at_1 as f64, "seed {seed}: the filter's own live count at stop 1");
        assert!(counts[1] > 0 && counts[4] > 0, "seed {seed}: particles die at stops 1 and 4: {counts:?}");
        assert!(counts[2] > counts[1], "seed {seed}: more die at stop 2: {counts:?}");
        assert!(
            preq.dead[1].iter().zip(&preq.dead[2]).all(|(&a, &b)| !a || b),
            "seed {seed}: a particle dead at a stop that does not resample is dead at the next"
        );
        assert_eq!((counts[0], counts[3], counts[5]), (0, 0, 0), "seed {seed}: no death before stop 1, or after a resample with no failure: {counts:?}");
    }
}

/// The mask is recorded and not acted on: with and without the record, the
/// filter's log-likelihood, its increments, its ESS trace and its final
/// particles are bit-identical on a swarm in which particles die.
#[test]
fn recording_the_mask_changes_nothing_the_filter_computes() {
    for seed in [1_u64, 7, 20261128] {
        let (with, without) = (run(seed, true), run(seed, false));
        assert_eq!(with.log_likelihood.to_bits(), without.log_likelihood.to_bits(), "seed {seed}");
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&with.ll_increments), bits(&without.ll_increments), "seed {seed}");
        assert_eq!(bits(&with.ess_trace), bits(&without.ess_trace), "seed {seed}");
        let counts = |r: &PFilterResult| r.final_states.as_ref().unwrap().iter().map(|s| s.counts.clone()).collect::<Vec<_>>();
        assert_eq!(counts(&with), counts(&without), "seed {seed}");
    }
}
