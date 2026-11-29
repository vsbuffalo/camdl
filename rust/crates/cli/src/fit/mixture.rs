//! The predictive mixture of one predicted row, with the particles whose
//! simulation failed.
//!
//! Draw `m` of a prediction has parameter weight `w_m` (the weights sum to
//! one) and `N_m` particles, of which `n_m` are alive when the row is
//! predicted. A particle whose simulation step fails is held dead by the
//! filter, at weight zero, until the next resampling. Each live particle `i`
//! of draw `m` has the joint weight `u_mi = w_m / N_m`, and a dead particle
//! has weight zero, so the weights sum to the surviving mass
//! `s = Σ_m w_m n_m / N_m`, which is one when no particle is dead.
//!
//! Two distributions are read off these weights.
//!
//! - **Joint**: `Σ_{m, i live} u_mi p(y | x_mi, θ_m)` is the density of the
//!   observed value `y` and of no computational failure together. Its log
//!   is a row's log score ([`LogScores::joint`]). It is the quantity the
//!   filter's likelihood increment at the row estimates, so per-row log
//!   scores of it sum to the filter's log-likelihood.
//! - **Conditional on survival**: the weights `v_mi = u_mi / s`, which sum to
//!   one. Its log density is the joint one minus `log s`
//!   ([`LogScores::given_survival`]), and the bands, quantiles, CRPS, PIT,
//!   WIS, coverage and predictive mean of a row are all computed from it
//!   ([`PredictiveSample`]). No weight is normalised within a draw.
//!
//! The states of a mixture are its live particles, draw by draw in draw
//! order; the log densities and samples handed to it are laid out the same
//! way. When every particle of every draw has the same weight `w_m / N_m`
//! (equal parameter weights and equal particle counts), every `v` is equal
//! and the rules are the unweighted ones of [`score::trace`] and
//! [`crate::quantile`], so a row is summarised to the bit as by those; any
//! other mixture is summarised by [`score::weighted`].

use score::weighted::{WeightedSample, Weights};

/// One draw's part of a mixture.
#[derive(Debug, Clone, PartialEq)]
struct DrawPart {
    /// The parameter weight `w_m`.
    weight: f64,
    /// `N_m`, the particles (or trajectories) the draw contributes.
    particles: usize,
    /// `n_m`, how many of them are alive at the row.
    live: usize,
}

/// The conditional weights of a mixture's states.
#[derive(Debug, Clone, PartialEq)]
enum Conditional {
    /// Every particle of every draw has the same weight, so every state has
    /// conditional weight `1 / n_live`.
    Uniform,
    /// `v` for each state, in state order.
    Weighted(Weights),
}

/// The predictive mixture of one row: each draw's parameter weight, its
/// particle count and how many of its particles are alive.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Mixture {
    draws: Vec<DrawPart>,
    /// `s`, exactly one when no particle of a draw of positive weight is dead.
    surviving_mass: f64,
    conditional: Conditional,
}

/// How much of a row's mixture survived: the surviving mass `s` and the
/// counts behind it, summed over draws.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Survival {
    /// `s = Σ_m w_m n_m / N_m`; one when nothing failed.
    pub surviving_mass: f64,
    /// `Σ_m N_m`.
    pub n_particles: usize,
    /// `Σ_m n_m`.
    pub n_live: usize,
}

impl Survival {
    /// Whether some particle of a draw of positive weight failed.
    pub(crate) fn failed(&self) -> bool {
        self.surviving_mass < 1.0
    }
}

/// How many rows of a prediction or a score had a particle fail, and the
/// smallest surviving mass among those rows. A manifest records it under
/// `survival`, and `camdl predict` and `camdl score` warn when any row had
/// a failure.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Failures {
    pub rows: usize,
    /// `None` when no row had a failure.
    pub min_surviving_mass: Option<f64>,
}

impl Failures {
    /// Counts one row.
    pub(crate) fn add(&mut self, s: &Survival) {
        if s.failed() {
            self.rows += 1;
            let m = s.surviving_mass;
            self.min_surviving_mass = Some(self.min_surviving_mass.map_or(m, |x| x.min(m)));
        }
    }

    /// `rows_with_failure` and `min_surviving_mass`, as a manifest's
    /// `survival` record holds them.
    pub(crate) fn json_fields(&self) -> [(&'static str, serde_json::Value); 2] {
        [
            ("rows_with_failure", self.rows.into()),
            ("min_surviving_mass", self.min_surviving_mass.map_or(serde_json::Value::Null, Into::into)),
        ]
    }

    /// The counts a manifest's `survival` record holds; none when it has no
    /// such record.
    pub(crate) fn of_manifest(doc: &serde_json::Value) -> Result<Failures, String> {
        let Some(s) = doc.get("survival") else { return Ok(Failures::default()) };
        let rows = s["rows_with_failure"].as_u64().ok_or("the manifest's `survival` has no `rows_with_failure`")?;
        Ok(Failures { rows: rows as usize, min_surviving_mass: s["min_surviving_mass"].as_f64() })
    }

    /// The clause a warning opens with: how many rows had a failure and the
    /// smallest surviving mass. `None` when no row had one.
    pub(crate) fn clause(&self, rows: &str) -> Option<String> {
        let m = self.min_surviving_mass?;
        Some(format!(
            "{} {rows} had particles whose simulation step failed (smallest surviving mass {}). The failures are \
             computational, a step the simulator could not evaluate, and not necessarily events of the scientific \
             model",
            self.rows,
            crate::quantile::fmt_value(m)
        ))
    }
}

/// The two log scores of a row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LogScores {
    /// `log Σ u p`: the log density of the outcome and of no computational
    /// failure together.
    pub joint: f64,
    /// `log Σ v p = joint − log s`: the log density of the outcome given that
    /// the computation survived.
    pub given_survival: f64,
}

impl Mixture {
    /// The mixture of draws with parameter weights `weights` and, per draw,
    /// the death mask over its particles at the row (`true` for a particle
    /// the filter held dead). Refuses a mask count other than the number of
    /// weights, a draw with no particle, and a mixture in which no particle
    /// of a draw of positive weight is alive.
    pub(crate) fn new(weights: &Weights, dead: &[&[bool]]) -> Result<Mixture, String> {
        let w = weights.as_slice();
        if w.len() != dead.len() {
            return Err(format!("internal error: {} parameter weights for {} draws' death masks", w.len(), dead.len()));
        }
        let mut draws = Vec::with_capacity(w.len());
        for (m, (&weight, mask)) in w.iter().zip(dead).enumerate() {
            if mask.is_empty() {
                return Err(format!("internal error: draw {m} of the mixture has no particle"));
            }
            draws.push(DrawPart { weight, particles: mask.len(), live: mask.iter().filter(|&&d| !d).count() });
        }
        if !draws.iter().any(|d| d.live > 0 && d.weight > 0.0) {
            return Err("every particle of every draw of positive weight failed at this row".into());
        }
        // The mass that failed, subtracted from one, so that a mixture with
        // no dead particle has a surviving mass of exactly one.
        let failed: f64 = draws
            .iter()
            .filter(|d| d.live < d.particles)
            .map(|d| d.weight * (d.particles - d.live) as f64 / d.particles as f64)
            .sum();
        let u: Vec<f64> = draws.iter().map(|d| d.weight / d.particles as f64).collect();
        let conditional = if u.iter().all(|x| x.to_bits() == u[0].to_bits()) {
            Conditional::Uniform
        } else {
            let states: Vec<f64> = draws.iter().zip(&u).flat_map(|(d, &x)| std::iter::repeat_n(x, d.live)).collect();
            let total: f64 = states.iter().sum();
            Conditional::Weighted(
                Weights::new(states.iter().map(|x| x / total).collect())
                    .map_err(|e| format!("internal error: the conditional weights: {e}"))?,
            )
        };
        Ok(Mixture { draws, surviving_mass: 1.0 - failed, conditional })
    }

    /// `n_draws` draws at equal weight, each contributing `per_draw`
    /// particles or trajectories, none of which failed. With no draw it is
    /// the mixture of a row no draw reached, which has no state to score.
    pub(crate) fn complete(n_draws: usize, per_draw: usize) -> Mixture {
        let weight = 1.0 / n_draws as f64;
        Mixture {
            draws: (0..n_draws).map(|_| DrawPart { weight, particles: per_draw, live: per_draw }).collect(),
            surviving_mass: 1.0,
            conditional: Conditional::Uniform,
        }
    }

    /// The surviving mass and the counts behind it, over the draws of
    /// positive weight: a draw at weight zero (one whose filter gave an
    /// earlier row zero likelihood) is no part of the mixture, and its
    /// particles are counted neither as particles nor as failures.
    pub(crate) fn survival(&self) -> Survival {
        let weighted = || self.draws.iter().filter(|d| d.weight > 0.0);
        Survival {
            surviving_mass: self.surviving_mass,
            n_particles: weighted().map(|d| d.particles).sum(),
            n_live: weighted().map(|d| d.live).sum(),
        }
    }

    /// The number of states: the live particles of every draw.
    pub(crate) fn n_states(&self) -> usize {
        self.draws.iter().map(|d| d.live).sum()
    }

    fn check_len(&self, n: usize, what: &str) -> Result<(), String> {
        match self.n_states() {
            0 => Err("no draw reached this row, so it has no predictive state".into()),
            k if k == n => Ok(()),
            k => Err(format!("internal error: {n} {what} for the {k} live particles of the mixture")),
        }
    }

    /// The joint and the survivor-conditional log scores of the outcome,
    /// from `log_densities`, its log density at each state. Refuses a length
    /// other than the number of states and a NaN.
    pub(crate) fn log_scores(&self, log_densities: &[f64]) -> Result<LogScores, String> {
        self.check_len(log_densities.len(), "log densities")?;
        if let Some(i) = log_densities.iter().position(|x| x.is_nan()) {
            return Err(format!("state {i}'s log density of the outcome is NaN"));
        }
        let log_s = self.surviving_mass.ln();
        match &self.conditional {
            // Every particle has weight 1/Σ N_m, so the joint density is the
            // mean over every particle with a dead one at density zero,
            // computed as `log_mean_exp` computes it over every particle.
            Conditional::Uniform => {
                let n_particles: usize = self.draws.iter().map(|d| d.particles).sum();
                let joint = numerics::log_sum_exp(log_densities) - (n_particles as f64).ln();
                Ok(LogScores { joint, given_survival: joint - log_s })
            }
            Conditional::Weighted(v) => {
                let given_survival = score::weighted::log_score(log_densities, v).map_err(|e| e.to_string())?;
                Ok(LogScores { joint: given_survival + log_s, given_survival })
            }
        }
    }

    /// The survivor-conditional predictive distribution of `samples`, one
    /// predictive draw per state. Refuses a length other than the number of
    /// states and a sample that is not finite.
    pub(crate) fn sample(&self, samples: &[f64]) -> Result<PredictiveSample, String> {
        self.check_len(samples.len(), "predictive samples")?;
        if let Some(x) = samples.iter().find(|x| !x.is_finite()) {
            return Err(format!("a predictive sample is not finite ({x})"));
        }
        match &self.conditional {
            Conditional::Uniform => {
                let mut sorted = samples.to_vec();
                sorted.sort_by(f64::total_cmp);
                Ok(PredictiveSample::Unweighted { samples: samples.to_vec(), sorted })
            }
            Conditional::Weighted(v) => {
                Ok(PredictiveSample::Weighted(WeightedSample::new(samples, v).map_err(|e| e.to_string())?))
            }
        }
    }
}

/// A row's predictive distribution conditional on survival: its samples
/// under the weights `v`.
#[derive(Debug, Clone)]
pub(crate) enum PredictiveSample {
    /// Every sample at the same weight: the samples in state order, and
    /// sorted.
    Unweighted { samples: Vec<f64>, sorted: Vec<f64> },
    Weighted(WeightedSample),
}

impl PredictiveSample {
    /// The quantile at level `p` (type 7 at equal weights).
    pub(crate) fn quantile(&self, p: f64) -> f64 {
        match self {
            PredictiveSample::Unweighted { sorted, .. } => score::trace::sample_quantile_sorted(sorted, p),
            PredictiveSample::Weighted(w) => w.quantile(p),
        }
    }

    /// The band a predictive table writes: the quantiles at
    /// [`crate::quantile::QUANTILE_LEVELS`].
    pub(crate) fn band(&self) -> Result<Vec<f64>, String> {
        match self {
            PredictiveSample::Unweighted { samples, .. } => crate::quantile::band(samples),
            PredictiveSample::Weighted(w) => {
                Ok(crate::quantile::QUANTILE_LEVELS.iter().map(|(p, _)| w.quantile(*p)).collect())
            }
        }
    }

    /// The predictive mean.
    pub(crate) fn mean(&self) -> f64 {
        match self {
            PredictiveSample::Unweighted { samples, .. } => samples.iter().sum::<f64>() / samples.len() as f64,
            PredictiveSample::Weighted(w) => w.mean(),
        }
    }

    /// The CRPS of the outcome `y` (the fair estimator at equal weights).
    pub(crate) fn crps(&self, y: f64) -> f64 {
        match self {
            PredictiveSample::Unweighted { samples, .. } => score::trace::crps_sample_fair(samples, y),
            PredictiveSample::Weighted(w) => w.crps(y),
        }
    }

    /// The randomized PIT of `y`, with `u` the uniform draw.
    pub(crate) fn pit(&self, y: f64, u: f64) -> f64 {
        match self {
            PredictiveSample::Unweighted { samples, .. } => score::trace::pit_sample_randomized(samples, y, u),
            PredictiveSample::Weighted(w) => w.pit_randomized(y, u),
        }
    }

    /// The weighted interval score of `y` on the forecast hubs' levels;
    /// `None` when the quantiles are not ordered.
    pub(crate) fn wis(&self, y: f64) -> Option<score::interval::Wis> {
        use score::interval::{intervals_of, weighted_interval_score, HUB_LEVELS};
        let hub: Vec<f64> = HUB_LEVELS.iter().map(|&p| self.quantile(p)).collect();
        let (median, intervals) = intervals_of(&HUB_LEVELS, &hub)?;
        weighted_interval_score(median, &intervals, y)
    }

    /// Whether `y` lies in the central interval at `level`, ends included.
    pub(crate) fn covers(&self, level: f64, y: f64) -> bool {
        let tail = (1.0 - level) / 2.0;
        self.quantile(tail) <= y && y <= self.quantile(1.0 - tail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, what: &str) {
        assert!((a - b).abs() <= 1e-13 * b.abs().max(1.0), "{what}: {a} vs {b}");
    }

    /// The three draws of the hand-worked example: weights 0.5, 0.3 and
    /// 0.2, four particles each, of which 4, 2 and 3 are alive.
    fn three_draws() -> Mixture {
        let weights = Weights::new(vec![0.5, 0.3, 0.2]).unwrap();
        let dead: [&[bool]; 3] = [&[false; 4], &[false, true, false, true], &[true, false, false, false]];
        Mixture::new(&weights, &dead).unwrap()
    }

    /// The live particles' densities of the outcome and their predictive
    /// samples, in state order: draw 1's four, draw 2's two, draw 3's three.
    const DENSITY: [f64; 9] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.1, 0.1, 0.4];
    const SAMPLE: [f64; 9] = [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 5.0, 6.0, 7.0];

    /// Every number below is worked by hand.
    ///
    /// The joint weights `u = w/N` are 0.125 (draw 1), 0.075 (draw 2) and
    /// 0.05 (draw 3), so the surviving mass is s = 0.5 + 2·0.075 + 3·0.05 =
    /// 0.8, and the conditional weights `v = u/s` are 0.15625, 0.09375 and
    /// 0.0625, which sum to 4·0.15625 + 2·0.09375 + 3·0.0625 = 1.
    ///
    /// - Joint density: 0.125·(0.1 + 0.2 + 0.3 + 0.4) + 0.075·(0.5 + 0.6) +
    ///   0.05·(0.1 + 0.1 + 0.4) = 0.125 + 0.0825 + 0.03 = 0.2375.
    /// - Density given survival: 0.2375 / 0.8 = 0.296875.
    /// - Mean: 0.15625·10 + 0.09375·30 + 0.0625·18 = 5.5.
    /// - Median, by the weighted type-7 rule: Σv² = 4·0.15625² + 2·0.09375² +
    ///   3·0.0625² = 130/1024, so n* = 1024/130 and the window of the median
    ///   is [447/1024, 577/1024]. The cumulative weight after the sorted
    ///   samples 1, 2, 3, 4 is 160, 320, 480, 640 in units of 1/1024, so the
    ///   window holds 33/1024 of the sample 3 and 97/1024 of the sample 4:
    ///   Q(0.5) = (33·3 + 97·4)/130 = 487/130.
    /// - PIT of y = 5 with uniform 0.5: P(X < 5) = 0.625, P(X = 5) = 0.0625,
    ///   so 0.625 + 0.5·0.0625 = 0.65625.
    /// - CRPS of y = 5: Σ v|x − 5| = 0.15625·10 + 0.0625·3 + 0.09375·20 =
    ///   3.625. Over the gaps of the sorted samples, ½Σ_{i≠j} v_i v_j|x_i −
    ///   x_j| = Σ_k gap_k·S_k·(1 − S_k), S_k the weight at or below the gap,
    ///   = (160·864 + 320·704 + 480·544 + 640·384 + 704·320 + 768·256 +
    ///   3·832·192 + 10·928·96)/1024² = 2.5390625, and Σ_{i≠j} v_i v_j = 1 −
    ///   130/1024 = 894/1024, so CRPS = 3.625 − 2600/894 = 2563/3576.
    ///
    /// Renormalising each draw over its own live particles (weight w_m/n_m
    /// per live particle) gives total mass 1, density 0.5·0.25 + 0.3·0.55 +
    /// 0.2·0.2 = 0.33, and its own quantile, CRPS, PIT and mean, each
    /// asserted to differ.
    #[test]
    fn unequal_weights_and_unequal_survival_are_one_globally_normalised_mixture() {
        let m = three_draws();
        let s = m.survival();
        assert_eq!((s.n_particles, s.n_live), (12, 9));
        close(s.surviving_mass, 0.8, "surviving mass");
        let ll: Vec<f64> = DENSITY.iter().map(|p| p.ln()).collect();
        let scores = m.log_scores(&ll).unwrap();
        close(scores.joint, 0.2375_f64.ln(), "joint log score");
        close(scores.given_survival, 0.296875_f64.ln(), "log score given survival");
        let p = m.sample(&SAMPLE).unwrap();
        close(p.mean(), 5.5, "mean");
        close(p.quantile(0.5), 487.0 / 130.0, "median");
        close(p.pit(5.0, 0.5), 0.65625, "PIT");
        close(p.crps(5.0), 2563.0 / 3576.0, "CRPS");

        // Each draw renormalised over its own live particles.
        let per_draw = Weights::new(
            [4usize, 2, 3]
                .iter()
                .zip([0.5, 0.3, 0.2])
                .flat_map(|(&n, w)| std::iter::repeat_n(w / n as f64, n))
                .collect(),
        )
        .unwrap();
        let wrong = WeightedSample::new(&SAMPLE, &per_draw).unwrap();
        let wrong_log = score::weighted::log_score(&ll, &per_draw).unwrap();
        close(wrong_log, 0.33_f64.ln(), "the per-draw density");
        let differ = |a: f64, b: f64, what: &str| assert!((a - b).abs() > 1e-3, "{what}: {a} and {b} agree");
        differ(s.surviving_mass, 1.0, "surviving mass");
        differ(scores.joint, wrong_log, "joint log score");
        differ(scores.given_survival, wrong_log, "log score given survival");
        differ(p.mean(), wrong.mean(), "mean");
        differ(p.quantile(0.5), wrong.quantile(0.5), "median");
        differ(p.pit(5.0, 0.5), wrong.pit_randomized(5.0, 0.5), "PIT");
        differ(p.crps(5.0), wrong.crps(5.0), "CRPS");
    }

    /// At equal weights and equal particle counts every live particle has
    /// the same conditional weight however many died in each draw: the
    /// conditional summaries are today's unweighted rules on the pooled live
    /// samples, and the joint log score is the log mean density over every
    /// particle with a dead one at density zero.
    #[test]
    fn equal_weights_and_unequal_survival_are_the_unweighted_rules_on_the_live_samples() {
        let weights = Weights::equal(3).unwrap();
        let dead: [&[bool]; 3] = [&[false; 4], &[false, true, false, true], &[true, false, false, false]];
        let m = Mixture::new(&weights, &dead).unwrap();
        let s = m.survival();
        close(s.surviving_mass, 9.0 / 12.0, "surviving mass");
        let ll: Vec<f64> = DENSITY.iter().map(|p| p.ln()).collect();
        let with_dead: Vec<f64> = dead
            .iter()
            .flat_map(|d| d.iter())
            .scan(ll.iter(), |live, &d| Some(if d { f64::NEG_INFINITY } else { *live.next().unwrap() }))
            .collect();
        assert_eq!(with_dead.len(), 12);
        let scores = m.log_scores(&ll).unwrap();
        assert_eq!(scores.joint.to_bits(), crate::fit::forecast_score::log_mean_exp(&with_dead).unwrap().to_bits());
        close(scores.given_survival, crate::fit::forecast_score::log_mean_exp(&ll).unwrap(), "given survival");
        let p = m.sample(&SAMPLE).unwrap();
        let mut sorted = SAMPLE.to_vec();
        sorted.sort_by(f64::total_cmp);
        assert_eq!(p.mean().to_bits(), (SAMPLE.iter().sum::<f64>() / 9.0).to_bits());
        for level in [0.05, 0.25, 0.5, 0.75, 0.95] {
            assert_eq!(p.quantile(level).to_bits(), score::trace::sample_quantile_sorted(&sorted, level).to_bits());
        }
        assert_eq!(p.band().unwrap(), crate::quantile::band(&SAMPLE).unwrap());
        assert_eq!(p.crps(5.0).to_bits(), score::trace::crps_sample_fair(&SAMPLE, 5.0).to_bits());
        assert_eq!(p.pit(5.0, 0.5).to_bits(), score::trace::pit_sample_randomized(&SAMPLE, 5.0, 0.5).to_bits());
    }

    /// With no particle dead the surviving mass is exactly one, and the two
    /// log scores are the same number.
    #[test]
    fn a_mixture_with_no_failure_has_surviving_mass_one() {
        let m = Mixture::complete(3, 4);
        assert_eq!(m.survival(), Survival { surviving_mass: 1.0, n_particles: 12, n_live: 12 });
        assert!(!m.survival().failed());
        let ll: Vec<f64> = (0..12).map(|k| -(k as f64)).collect();
        let scores = m.log_scores(&ll).unwrap();
        assert_eq!(scores.joint.to_bits(), scores.given_survival.to_bits());
        assert_eq!(scores.joint.to_bits(), crate::fit::forecast_score::log_mean_exp(&ll).unwrap().to_bits());
        let weighted = Mixture::new(&Weights::new(vec![0.5, 0.3, 0.2]).unwrap(), &[&[false; 2], &[false; 2], &[false; 2]]).unwrap();
        assert_eq!(weighted.survival().surviving_mass, 1.0);
    }

    /// A draw at weight zero whose particles are all marked dead, as a draw
    /// is after its filter gave a row zero likelihood, is no part of the
    /// mixture: the surviving mass stays one and the counts leave it out, so
    /// the collapsed draw is not reported as a computational failure.
    #[test]
    fn a_draw_at_weight_zero_is_no_failure_and_is_not_counted() {
        let weights = Weights::new(vec![0.6, 0.0, 0.4]).unwrap();
        let dead: [&[bool]; 3] = [&[false; 4], &[true; 4], &[false; 4]];
        let m = Mixture::new(&weights, &dead).unwrap();
        assert_eq!(m.survival(), Survival { surviving_mass: 1.0, n_particles: 8, n_live: 8 });
        assert!(!m.survival().failed());
    }

    #[test]
    fn a_mixture_refuses_what_it_cannot_weight() {
        let w = Weights::equal(2).unwrap();
        assert!(Mixture::new(&w, &[&[false; 2]]).is_err(), "one mask per draw");
        assert!(Mixture::new(&w, &[&[false; 2], &[]]).is_err(), "a draw has a particle");
        assert!(Mixture::new(&w, &[&[true; 2], &[true; 2]]).is_err(), "some particle survives");
        let m = three_draws();
        assert!(m.log_scores(&[0.0; 8]).is_err(), "one density per live particle");
        assert!(m.log_scores(&[f64::NAN; 9]).is_err());
        assert!(m.sample(&[1.0; 8]).is_err());
        assert!(m.sample(&[f64::INFINITY; 9]).is_err());
        assert!(Mixture::complete(0, 1).log_scores(&[]).is_err(), "a row no draw reached has no score");
    }
}
