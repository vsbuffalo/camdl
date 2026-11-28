//! What one `camdl predict` computes: one or more prediction requests, each
//! a choice of what is assimilated into the latent state ([`Conditioning`]),
//! from which origin each prediction is issued ([`Origins`]) and what is
//! predicted ([`TargetSelection`]).
//!
//! The command line (`--condition`, `--horizon`) is resolved once, against
//! the kind of fit the parameters come from, by
//! [`ResolvedPredict::from_command`]; a stored prediction's identity is read
//! back by [`ResolvedPredict::from_settings`]. The engines, the options that
//! key a prediction and `camdl compare` read the resolved value, and nothing
//! after resolution reads the flags. The defaults and refusals are those of
//! `docs/camdl-run-spec.md` §2.2.2.

use crate::args::types::ForwardBackend;
use crate::fit::predict::{NotFilterable, TreatmentKind};
use crate::run_meta::FitAlgorithm;

/// Whether observations are assimilated into the latent state before each
/// prediction (`--condition`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, clap::ValueEnum, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Conditioning {
    /// Nothing is assimilated: each draw runs forward from the start of the
    /// run, and every prediction is a free-forward one.
    #[value(name = "none")]
    None,
    /// A particle filter assimilates the rows before each prediction.
    #[value(name = "filter")]
    Filter,
}

impl Conditioning {
    /// The value of the `condition` column of the files that predict the
    /// data's rows.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Conditioning::None => "none",
            Conditioning::Filter => "filter",
        }
    }
}

/// The origin each prediction is issued from: the time leads are measured
/// from.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Origins {
    /// Every prediction is issued from the start of the run.
    RunStart,
    /// Each data row is predicted from the latest time before its end at
    /// which some row of some stream ends: one-step prediction.
    PreviousObservation,
    /// Every target is predicted from one origin.
    Single(OriginSpec),
}

/// The one origin of a forecast.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum OriginSpec {
    /// The end of the last training row, `NA` rows included.
    TrainingEnd,
    /// A time after the training rows at which some row ends, in model time.
    At(f64),
}

/// What is predicted.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum TargetSelection {
    /// The data's own rows, in the bound files.
    DataRows,
    /// Each stream's declared periods ending after the origin and at most
    /// `reach` model time units after it.
    Declared { reach: f64 },
}

/// The engine that computes an admitted request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Engine {
    /// One forward simulation per draw from the start of the run.
    FreeForward,
    /// One particle filter per draw, predicting each row before assimilating
    /// it.
    OneStep,
    /// One particle filter per draw through the training rows, then forward
    /// to the targets.
    Forecast,
}

impl Engine {
    /// The name a score's `score.json` gives the engine (the keys of its
    /// `modes`), which `camdl compare` reads a score's rows by.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Engine::FreeForward => "free_forward",
            Engine::OneStep => "one_step",
            Engine::Forecast => "forecast",
        }
    }

    /// The `--condition` that asks for this engine alone; a forecast is
    /// asked for by `--horizon` and needs none.
    pub(crate) fn condition(self) -> Option<Conditioning> {
        match self {
            Engine::FreeForward => Some(Conditioning::None),
            Engine::OneStep => Some(Conditioning::Filter),
            Engine::Forecast => None,
        }
    }
}

/// One prediction request: what is assimilated, from which origins, of what.
/// Constructed only through [`PredictionRequest::new`], which admits the
/// combinations camdl computes.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "RequestFields")]
pub(crate) struct PredictionRequest {
    conditioning: Conditioning,
    origins: Origins,
    targets: TargetSelection,
}

/// A request's fields as a stored identity spells them, before
/// [`PredictionRequest::new`] admits them.
#[derive(serde::Deserialize)]
struct RequestFields {
    conditioning: Conditioning,
    origins: Origins,
    targets: TargetSelection,
}

impl TryFrom<RequestFields> for PredictionRequest {
    type Error = Unsupported;
    fn try_from(f: RequestFields) -> Result<Self, Unsupported> {
        PredictionRequest::new(f.conditioning, f.origins, f.targets)
    }
}

/// A combination of conditioning, origins and targets that camdl does not
/// compute.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Unsupported {
    conditioning: Conditioning,
    origins: Origins,
    targets: TargetSelection,
}

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let conditioning = match self.conditioning {
            Conditioning::None => "no conditioning",
            Conditioning::Filter => "filtered conditioning",
        };
        let origins = match self.origins {
            Origins::RunStart => "issued from the start of the run".to_string(),
            Origins::PreviousObservation => "each issued from the observation before it".to_string(),
            Origins::Single(OriginSpec::TrainingEnd) => "issued from the end of the training rows".to_string(),
            Origins::Single(OriginSpec::At(t)) => format!("issued from t = {t}"),
        };
        let targets = match self.targets {
            TargetSelection::DataRows => "the data's rows".to_string(),
            TargetSelection::Declared { reach } => format!("the declared periods within {reach} time units"),
        };
        write!(f, "camdl does not compute a prediction of {targets} {origins} with {conditioning}")?;
        match (self.conditioning, self.origins, self.targets) {
            (Conditioning::None, Origins::Single(_), TargetSelection::Declared { .. }) => {
                f.write_str(": a forecast is made from the state the training rows condition")
            }
            (Conditioning::Filter, Origins::Single(OriginSpec::At(_)), _) => {
                f.write_str(": a forecast is made from the end of the training rows")
            }
            _ => Ok(()),
        }
    }
}

impl PredictionRequest {
    /// Admits the combinations camdl computes, free-forward, one-step and a
    /// forecast from the end of the training rows, and refuses every other
    /// one with a message naming it.
    pub(crate) fn new(
        conditioning: Conditioning,
        origins: Origins,
        targets: TargetSelection,
    ) -> Result<Self, Unsupported> {
        use {Conditioning as C, Origins as O, TargetSelection as T};
        match (conditioning, origins, targets) {
            (C::None, O::RunStart, T::DataRows)
            | (C::Filter, O::PreviousObservation, T::DataRows)
            | (C::Filter, O::Single(OriginSpec::TrainingEnd), T::Declared { .. }) => {
                Ok(PredictionRequest { conditioning, origins, targets })
            }
            _ => Err(Unsupported { conditioning, origins, targets }),
        }
    }

    /// The free-forward request: no conditioning, from the start of the run,
    /// of the data's rows.
    pub(crate) fn free_forward() -> Self {
        PredictionRequest { conditioning: Conditioning::None, origins: Origins::RunStart, targets: TargetSelection::DataRows }
    }

    /// The one-step request: filtered, each row from the observation before
    /// it, of the data's rows.
    pub(crate) fn one_step() -> Self {
        PredictionRequest {
            conditioning: Conditioning::Filter,
            origins: Origins::PreviousObservation,
            targets: TargetSelection::DataRows,
        }
    }

    /// The forecast of the declared periods within `reach` model time units
    /// of the end of the training rows, filtered through them.
    pub(crate) fn forecast(reach: f64) -> Self {
        PredictionRequest {
            conditioning: Conditioning::Filter,
            origins: Origins::Single(OriginSpec::TrainingEnd),
            targets: TargetSelection::Declared { reach },
        }
    }

    pub(crate) fn conditioning(&self) -> Conditioning {
        self.conditioning
    }

    pub(crate) fn origins(&self) -> Origins {
        self.origins
    }

    /// The engine that computes this request. Every admitted combination has
    /// exactly one.
    pub(crate) fn engine(&self) -> Engine {
        match (self.conditioning, self.targets) {
            (Conditioning::None, _) => Engine::FreeForward,
            (Conditioning::Filter, TargetSelection::DataRows) => Engine::OneStep,
            (Conditioning::Filter, TargetSelection::Declared { .. }) => Engine::Forecast,
        }
    }

    /// A forecast's reach in model time units; `None` for data-row targets.
    pub(crate) fn reach(&self) -> Option<f64> {
        match self.targets {
            TargetSelection::Declared { reach } => Some(reach),
            TargetSelection::DataRows => None,
        }
    }
}

/// Everything one `camdl predict` computes: one or more admitted requests, no
/// two with the same engine, in engine order. A forecast is computed alone.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
#[serde(transparent)]
pub(crate) struct ResolvedPredict {
    requests: Vec<PredictionRequest>,
}

/// The options of `camdl predict` that choose its requests, as given.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RequestFlags<'a> {
    /// `--condition`.
    pub condition: Option<Conditioning>,
    /// `--horizon`, as written.
    pub horizon: Option<&'a str>,
}

/// What resolution reads of the source of a prediction's parameters: the
/// backend its draws run on, whether they are a posterior or one point, and
/// for a fit, the method leaf the refusals name.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FitKind<'a> {
    pub backend: ForwardBackend,
    pub treatment: TreatmentKind,
    pub leaf: &'a str,
    pub method: Option<FitAlgorithm>,
}

impl<'a> FitKind<'a> {
    /// The kind of the parameter source `draws` reads.
    pub(crate) fn of(draws: &'a crate::fit::predict::PosteriorDraws) -> Self {
        FitKind { backend: draws.backend, treatment: draws.treatment(), leaf: &draws.name, method: draws.method }
    }

    /// A point given in a model file and run on `backend`.
    pub(crate) fn fixed_point(backend: ForwardBackend) -> Self {
        FitKind { backend, treatment: TreatmentKind::PlugIn, leaf: "", method: None }
    }

    fn filterable(&self) -> Result<(), NotFilterable> {
        match self.backend {
            ForwardBackend::ChainBinomial => Ok(()),
            ForwardBackend::Ode => Err(NotFilterable::Deterministic),
            ForwardBackend::Gillespie => Err(NotFilterable::NotAnInferenceBackend),
        }
    }
}

impl crate::args::PredictFlags {
    /// The options among these that choose the prediction's requests.
    pub(crate) fn request_flags(&self) -> RequestFlags<'_> {
        RequestFlags { condition: self.condition, horizon: self.horizon.as_deref() }
    }
}

impl RequestFlags<'_> {
    /// Whether these options are a combination some fit can admit: the
    /// refusals that do not depend on the fit.
    pub(crate) fn check(&self) -> Result<(), String> {
        let Some(h) = self.horizon else { return Ok(()) };
        let word = h.trim().replace('_', "-");
        if matches!(word.as_str(), "free-forward" | "one-step" | "forecast") {
            return Err("--horizon sets a forecast's reach (a duration such as \"4 weeks\"); a free-forward \
                        or one-step prediction is chosen with --condition none or --condition filter, and \
                        --horizon alone asks for a forecast."
                .to_string());
        }
        match self.condition {
            Some(Conditioning::None) => Err(format!(
                "--condition none with --horizon {h:?} asks for a forecast from a state no row conditions, \
                 which camdl does not compute: a forecast filters the training rows. Drop --condition none \
                 to forecast, or drop --horizon for the free-forward prediction of the data's rows."
            )),
            None | Some(Conditioning::Filter) => Ok(()),
        }
    }

    /// The engines these options ask of a fit of kind `fit`, or the refusal
    /// of the combination. Without `--condition` or `--horizon`, every engine
    /// that applies to the fit's backend: free-forward, and one-step on a
    /// backend a particle filter runs on. `--horizon` alone, or with
    /// `--condition filter`, asks for a forecast.
    pub(crate) fn engines(&self, fit: &FitKind) -> Result<Vec<Engine>, String> {
        self.check()?;
        match (self.condition, self.horizon) {
            (Some(Conditioning::None), Some(_)) => unreachable!("refused by `check`"),
            (None | Some(Conditioning::Filter), Some(_)) => {
                match crate::fit::forecast_output::forecast_backend_refusal(fit) {
                    Some(why) => Err(why),
                    None => Ok(vec![Engine::Forecast]),
                }
            }
            (Some(Conditioning::None), None) => Ok(vec![Engine::FreeForward]),
            (Some(Conditioning::Filter), None) => match fit.filterable() {
                Ok(()) => Ok(vec![Engine::OneStep]),
                Err(why) => Err(match fit.treatment {
                    TreatmentKind::Posterior => crate::fit::predict::one_step_refusal(why, fit.method, fit.leaf),
                    TreatmentKind::PlugIn => crate::fit::predict::fixed_point_one_step_refusal(why),
                }),
            },
            (None, None) => Ok(match fit.filterable() {
                Ok(()) => vec![Engine::FreeForward, Engine::OneStep],
                Err(_) => vec![Engine::FreeForward],
            }),
        }
    }
}

impl ResolvedPredict {
    /// Requests that are non-empty and of distinct engines, put in engine
    /// order; a forecast must be the only request.
    pub(crate) fn new(mut requests: Vec<PredictionRequest>) -> Result<Self, String> {
        requests.sort_by_key(PredictionRequest::engine);
        if requests.is_empty() {
            return Err("a prediction makes at least one request".into());
        }
        if requests.windows(2).any(|w| w[0].engine() == w[1].engine()) {
            return Err("a prediction makes each request once".into());
        }
        if requests.len() > 1 && requests.iter().any(|r| r.engine() == Engine::Forecast) {
            return Err("a forecast is computed alone, not alongside predictions of the data's rows".into());
        }
        Ok(ResolvedPredict { requests })
    }

    /// The requests `flags` make of a fit of kind `fit`, or the refusal named
    /// in `docs/camdl-run-spec.md` §2.2.2. `reach` reads `--horizon` into
    /// model time units; it is called only for a forecast the fit admits.
    pub(crate) fn from_command(
        flags: RequestFlags,
        fit: &FitKind,
        reach: impl FnOnce(&str) -> Result<f64, String>,
    ) -> Result<Self, String> {
        let engines = flags.engines(fit)?;
        let mut reach = Some(reach);
        let requests = engines
            .into_iter()
            .map(|e| {
                Ok(match e {
                    Engine::FreeForward => PredictionRequest::free_forward(),
                    Engine::OneStep => PredictionRequest::one_step(),
                    Engine::Forecast => {
                        let parse = reach.take().expect("one forecast request");
                        PredictionRequest::forecast(parse(flags.horizon.expect("a forecast is asked by --horizon"))?)
                    }
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        ResolvedPredict::new(requests)
    }

    /// The requests a stored prediction's identity `settings` records under
    /// `requests`.
    pub(crate) fn from_settings(settings: &serde_json::Value) -> Result<Self, String> {
        let requests: Vec<PredictionRequest> = serde_json::from_value(settings["requests"].clone())
            .map_err(|e| format!("the prediction's options hold no valid `requests`: {e}"))?;
        ResolvedPredict::new(requests)
    }

    /// The request `camdl predict` makes of a chain-binomial fit with no
    /// option: free-forward and one-step.
    pub(crate) fn default_filtered() -> Self {
        ResolvedPredict { requests: vec![PredictionRequest::free_forward(), PredictionRequest::one_step()] }
    }

    /// The free-forward request alone.
    pub(crate) fn free_forward() -> Self {
        ResolvedPredict { requests: vec![PredictionRequest::free_forward()] }
    }

    pub(crate) fn requests(&self) -> &[PredictionRequest] {
        &self.requests
    }

    /// Whether a request is computed by `engine`.
    pub(crate) fn has(&self, engine: Engine) -> bool {
        self.requests.iter().any(|r| r.engine() == engine)
    }

    /// The reach of the forecast, when the prediction is one.
    pub(crate) fn forecast_reach(&self) -> Option<f64> {
        self.requests.iter().find_map(PredictionRequest::reach)
    }

    /// Whether some request runs a particle filter.
    pub(crate) fn runs_filter(&self) -> bool {
        self.requests.iter().any(|r| r.conditioning() == Conditioning::Filter)
    }

    /// The options of `camdl predict` that resolve to these requests on the
    /// fit they were resolved against: `--condition`, and `--horizon` as a
    /// bare number of model time units. Only the default of a chain-binomial
    /// fit makes two requests, and no `--condition` asks for it again.
    pub(crate) fn flags(&self) -> (Option<Conditioning>, Option<String>) {
        match self.requests.as_slice() {
            [one] => (one.engine().condition(), one.reach().map(|r| format!("{r}"))),
            _ => (None, None),
        }
    }

    /// The mode a prediction is stored under, which names its folder.
    pub(crate) fn store_mode(&self) -> crate::fit_store::PredictMode {
        use crate::fit_store::PredictMode;
        match self.requests.as_slice() {
            [one] => match one.engine() {
                Engine::FreeForward => PredictMode::FreeForward,
                Engine::OneStep => PredictMode::OneStep,
                Engine::Forecast => PredictMode::Forecast,
            },
            _ => PredictMode::All,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const POSTERIOR: &str = "pmmh";

    fn posterior(backend: ForwardBackend) -> FitKind<'static> {
        FitKind { backend, treatment: TreatmentKind::Posterior, leaf: POSTERIOR, method: Some(FitAlgorithm::Pmmh) }
    }

    /// A stored optimizer fit's winner: one point from a fit's leaf.
    fn winner(backend: ForwardBackend) -> FitKind<'static> {
        FitKind { backend, treatment: TreatmentKind::PlugIn, leaf: "if2", method: Some(FitAlgorithm::If2) }
    }

    fn resolve(fit: &FitKind, condition: Option<Conditioning>, horizon: Option<&str>) -> Result<ResolvedPredict, String> {
        ResolvedPredict::from_command(RequestFlags { condition, horizon }, fit, |h| {
            assert_eq!(h, "4 weeks");
            Ok(28.0)
        })
    }

    fn engines(r: &ResolvedPredict) -> Vec<Engine> {
        r.requests().iter().map(PredictionRequest::engine).collect()
    }

    /// Each column of the defaults table on a fit whose draws a particle
    /// filter runs: a chain-binomial posterior, a stored optimizer's winner
    /// and a fixed point.
    #[test]
    fn a_chain_binomial_fit_resolves_each_column_of_the_defaults_table() {
        let cb = ForwardBackend::ChainBinomial;
        for fit in [posterior(cb), winner(cb), FitKind::fixed_point(cb)] {
            let default = resolve(&fit, None, None).unwrap();
            assert_eq!(default.requests(), [PredictionRequest::free_forward(), PredictionRequest::one_step()]);
            assert_eq!(default, ResolvedPredict::default_filtered());
            assert_eq!(resolve(&fit, Some(Conditioning::None), None).unwrap().requests(), [PredictionRequest::free_forward()]);
            assert_eq!(resolve(&fit, Some(Conditioning::Filter), None).unwrap().requests(), [PredictionRequest::one_step()]);
            for condition in [None, Some(Conditioning::Filter)] {
                let fc = resolve(&fit, condition, Some("4 weeks")).unwrap();
                assert_eq!(fc.requests(), [PredictionRequest::forecast(28.0)]);
                assert_eq!(fc.forecast_reach(), Some(28.0));
                assert!(fc.runs_filter());
            }
            let refused = resolve(&fit, Some(Conditioning::None), Some("4 weeks")).unwrap_err();
            assert!(refused.contains("--condition none with --horizon \"4 weeks\""), "{refused}");
            assert!(refused.contains("forecast filters the training rows"), "{refused}");
        }
    }

    /// Each column on an ODE fit: the default leaves one-step out without a
    /// message, while `--condition filter` asks for it and is refused, as is a
    /// forecast, each with the message that names why.
    #[test]
    fn an_ode_fit_leaves_filter_out_by_default_and_refuses_it_when_asked() {
        let ode = ForwardBackend::Ode;
        for fit in [posterior(ode), winner(ode), FitKind::fixed_point(ode)] {
            let default = resolve(&fit, None, None).unwrap();
            assert_eq!(engines(&default), [Engine::FreeForward]);
            assert!(!default.runs_filter());
            assert_eq!(resolve(&fit, Some(Conditioning::None), None).unwrap(), default);

            let filter = resolve(&fit, Some(Conditioning::Filter), None).unwrap_err();
            assert!(filter.contains("identical to") && filter.contains("free-forward band"), "{filter}");
            assert!(filter.contains("--condition none"), "redirects to free-forward: {filter}");

            for condition in [None, Some(Conditioning::Filter)] {
                let forecast = resolve(&fit, condition, Some("4 weeks")).unwrap_err();
                assert!(forecast.contains("ODE"), "{forecast}");
                assert!(forecast.contains("--condition none"), "{forecast}");
            }
        }
        let leaf = resolve(&posterior(ode), Some(Conditioning::Filter), None).unwrap_err();
        assert!(leaf.contains("the 'pmmh' method leaf ran on the ODE backend"), "{leaf}");
        let leaf = resolve(&posterior(ode), None, Some("4 weeks")).unwrap_err();
        assert!(leaf.contains("the 'pmmh' method leaf ran on the ODE backend; a fixed-origin forecast"), "{leaf}");
        let point = resolve(&FitKind::fixed_point(ode), None, Some("4 weeks")).unwrap_err();
        assert!(point.starts_with("a fixed-origin forecast on the ODE backend"), "{point}");
    }

    /// A fixed point on the Gillespie backend predicts free-forward by
    /// default and refuses a filter.
    #[test]
    fn a_gillespie_point_predicts_free_forward_only() {
        let fit = FitKind::fixed_point(ForwardBackend::Gillespie);
        assert_eq!(engines(&resolve(&fit, None, None).unwrap()), [Engine::FreeForward]);
        let filter = resolve(&fit, Some(Conditioning::Filter), None).unwrap_err();
        assert!(filter.contains("Gillespie backend runs no particle filter"), "{filter}");
        assert!(resolve(&fit, None, Some("4 weeks")).unwrap_err().contains("Gillespie"));
    }

    /// The reach is read only for a forecast the fit admits, and its error is
    /// the resolution's.
    #[test]
    fn the_reach_is_read_only_for_an_admitted_forecast() {
        let cb = posterior(ForwardBackend::ChainBinomial);
        let flags = RequestFlags { condition: None, horizon: Some("4 parsecs") };
        let err = ResolvedPredict::from_command(flags, &cb, |_| Err("unknown unit 'parsecs'".into())).unwrap_err();
        assert_eq!(err, "unknown unit 'parsecs'");
        let ode = posterior(ForwardBackend::Ode);
        let refused = ResolvedPredict::from_command(flags, &ode, |_| panic!("an ODE forecast reads no reach"));
        assert!(refused.unwrap_err().contains("ODE"));
        let word = RequestFlags { condition: None, horizon: Some("one_step") };
        let err = ResolvedPredict::from_command(word, &cb, |_| panic!("a mode word is not a reach")).unwrap_err();
        assert!(err.contains("--condition filter"), "{err}");
    }

    /// The combinations admitted are free-forward, one-step and a forecast
    /// from the training end; every other one is refused naming it.
    #[test]
    fn only_the_three_computed_combinations_are_admitted() {
        use {Conditioning as C, Origins as O, TargetSelection as T};
        let declared = T::Declared { reach: 7.0 };
        let admitted = [
            (C::None, O::RunStart, T::DataRows),
            (C::Filter, O::PreviousObservation, T::DataRows),
            (C::Filter, O::Single(OriginSpec::TrainingEnd), declared),
        ];
        for (c, o, t) in admitted {
            assert!(PredictionRequest::new(c, o, t).is_ok(), "{c:?} {o:?} {t:?}");
        }
        let origins = [O::RunStart, O::PreviousObservation, O::Single(OriginSpec::TrainingEnd), O::Single(OriginSpec::At(30.0))];
        for c in [C::None, C::Filter] {
            for o in origins {
                for t in [T::DataRows, declared] {
                    if admitted.contains(&(c, o, t)) {
                        continue;
                    }
                    let refused = PredictionRequest::new(c, o, t).unwrap_err().to_string();
                    assert!(refused.starts_with("camdl does not compute a prediction of"), "{refused}");
                }
            }
        }
        let unconditioned = PredictionRequest::new(C::None, O::Single(OriginSpec::TrainingEnd), declared).unwrap_err();
        assert_eq!(
            unconditioned.to_string(),
            "camdl does not compute a prediction of the declared periods within 7 time units issued from the end \
             of the training rows with no conditioning: a forecast is made from the state the training rows condition"
        );
        let later = PredictionRequest::new(C::Filter, O::Single(OriginSpec::At(30.0)), declared).unwrap_err();
        assert!(later.to_string().contains("issued from t = 30"), "{later}");
    }

    /// The requests a prediction records read back as the same requests, and
    /// the options they give resolve to them again on the fit they came from.
    #[test]
    fn the_recorded_requests_read_back_and_resolve_again() {
        let cb = posterior(ForwardBackend::ChainBinomial);
        let ode = posterior(ForwardBackend::Ode);
        let cases = [
            (cb, None, None),
            (cb, Some(Conditioning::None), None),
            (cb, Some(Conditioning::Filter), None),
            (cb, None, Some("4 weeks")),
            (ode, None, None),
        ];
        for (fit, condition, horizon) in cases {
            let resolved = resolve(&fit, condition, horizon).unwrap();
            let settings = serde_json::json!({ "requests": resolved });
            assert_eq!(ResolvedPredict::from_settings(&settings).unwrap(), resolved, "{settings}");
            let (condition, horizon) = resolved.flags();
            let again = ResolvedPredict::from_command(RequestFlags { condition, horizon: horizon.as_deref() }, &fit, |h| {
                h.parse::<f64>().map_err(|e| e.to_string())
            });
            assert_eq!(again.unwrap(), resolved);
        }
        assert_eq!(
            serde_json::to_string(&ResolvedPredict::default_filtered()).unwrap(),
            r#"[{"conditioning":"none","origins":"run_start","targets":"data_rows"},{"conditioning":"filter","origins":"previous_observation","targets":"data_rows"}]"#
        );
        assert_eq!(
            serde_json::to_string(&resolve(&cb, None, Some("4 weeks")).unwrap()).unwrap(),
            r#"[{"conditioning":"filter","origins":{"single":"training_end"},"targets":{"declared":{"reach":28.0}}}]"#
        );
    }

    /// A stored request camdl does not compute, and a list that repeats a
    /// request or adds data rows to a forecast, are refused when read back.
    #[test]
    fn a_recorded_list_camdl_does_not_compute_is_refused() {
        let at = serde_json::json!({ "requests": [
            { "conditioning": "filter", "origins": { "single": { "at": 30.0 } }, "targets": { "declared": { "reach": 7.0 } } },
        ]});
        assert!(ResolvedPredict::from_settings(&at).unwrap_err().contains("issued from t = 30"));
        assert!(ResolvedPredict::new(vec![]).is_err());
        assert!(ResolvedPredict::new(vec![PredictionRequest::one_step(), PredictionRequest::one_step()]).is_err());
        assert!(ResolvedPredict::new(vec![PredictionRequest::free_forward(), PredictionRequest::forecast(7.0)]).is_err());
        let reordered = ResolvedPredict::new(vec![PredictionRequest::one_step(), PredictionRequest::free_forward()]).unwrap();
        assert_eq!(reordered, ResolvedPredict::default_filtered(), "the requests are put in engine order");
        assert!(ResolvedPredict::from_settings(&serde_json::json!({ "mode": "all" })).is_err());
    }
}
