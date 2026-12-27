//! What one `camdl predict` computes: one or more prediction requests, each
//! a choice of what is assimilated into the latent state ([`Conditioning`]),
//! from which origin each prediction is issued ([`Origins`]), what is
//! predicted ([`TargetSelection`]) and whether the rows after the training
//! rows change the weights of the parameter draws ([`ParameterUpdate`]).
//!
//! The command line (`--condition`, `--horizon`, `--origin`,
//! `--parameter-update`) is resolved once, against the kind of fit the
//! parameters come from, by [`ResolvedPredict::from_command`], and a
//! forecast's origin against the end of the fit's training rows by
//! [`ResolvedPredict::at_training_end`]; a stored prediction's identity is
//! read back by [`ResolvedPredict::from_settings`]. The engines, the options that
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

/// Whether the conditioning rows after the training rows change the weights
/// of the parameter draws (`--parameter-update`). Under either value the rows
/// update each draw's latent state; where no such row has a value the two
/// make the same prediction, and the identity records the value either way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, clap::ValueEnum, serde::Serialize, serde::Deserialize)]
pub enum ParameterUpdate {
    /// Every draw keeps its weight in the training posterior: the rows after
    /// the training rows are taken to say nothing about the parameters.
    #[value(name = "fixed")]
    #[serde(rename = "fixed")]
    Fixed,
    /// Each draw is weighted by the likelihood its own filter gives the rows
    /// after the training rows, Pareto-smoothed: importance sampling from the
    /// training posterior towards the posterior given those rows as well.
    #[default]
    #[value(name = "reweight")]
    #[serde(rename = "reweight")]
    ImportanceReweight,
}

/// How a forecast computes each posterior draw's latent state at its origin
/// (`--state-source`). Both condition on the same rows, the forecast's
/// conditioning rows; they differ in the numerical method.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, clap::ValueEnum, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StateSource {
    /// A bootstrap particle filter per draw through the conditioning rows.
    #[value(name = "filter")]
    Filter,
    /// The restart state the fit's sampler drew with each draw (PGAS),
    /// simulated forward in `--replicates` replicates.
    #[value(name = "fit")]
    Fit,
}

/// The state source a forecast resolves to when `--state-source` is not
/// given and the fit source is admissible.
pub(crate) const DEFAULT_STATE_SOURCE: StateSource = StateSource::Filter;

/// Why a forecast cannot run from the fit's stored states, when it cannot.
/// Each reason is a fact of the request, known before any state is read.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum FitSourceBar {
    /// The fit stores no latent state with its draws: the reason, as a
    /// clause naming the fit.
    NoStates(String),
    /// The forecast is from an origin after the training rows.
    LaterOrigin,
    /// The forecast conditions on rows after the training rows.
    ConditionedRows,
    /// The forecast has scenario or sweep arms.
    Arms,
    /// A target begins before the origin, which needs the flow over part of
    /// the training rows; a stored state holds that only when the target
    /// begins where its stream's bin opened.
    TargetUnderWay { stream: String, start: f64 },
}

impl FitSourceBar {
    fn reason(&self) -> String {
        match self {
            FitSourceBar::NoStates(why) => why.clone(),
            FitSourceBar::LaterOrigin => "the forecast is from an origin after the training rows, and the \
                fit's states are conditioned on the training rows alone".into(),
            FitSourceBar::ConditionedRows => "the forecast conditions on rows after the training rows, and the \
                fit's states are conditioned on the training rows alone".into(),
            FitSourceBar::Arms => "the forecast has scenario or sweep arms, whose agreement with the fitted \
                model before the origin is checked on the filters' records".into(),
            FitSourceBar::TargetUnderWay { stream, start } => format!(
                "the target of '{stream}' beginning at t = {start} begins before the origin, and a stored state \
                 holds the flow since its stream's bin opened, which need not be that time"),
        }
    }
}

/// The state source of a forecast: `flag` when given, else
/// [`DEFAULT_STATE_SOURCE`] where the fit source is admissible and `filter`
/// where it is not. `bar` is the first reason the fit source is not
/// admissible, `None` when it is. An explicit `fit` that is not admissible is
/// refused; no source is substituted for the one asked for.
pub(crate) fn resolve_state_source(flag: Option<StateSource>, bar: Option<&FitSourceBar>) -> Result<StateSource, String> {
    match (flag, bar) {
        (Some(StateSource::Fit), Some(bar)) => Err(format!(
            "--state-source fit cannot be used here: {}. Forecast with --state-source filter.", bar.reason())),
        (Some(s), _) => Ok(s),
        (None, Some(_)) => Ok(StateSource::Filter),
        (None, None) => Ok(DEFAULT_STATE_SOURCE),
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
    /// A time after the end of the training rows at which some row of the
    /// rows the forecast conditions on ends, in model time (`--origin`).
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
    /// One particle filter per draw through the rows up to the origin, then
    /// forward to the targets.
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

/// One prediction request: what is assimilated, from which origins, of what,
/// and whether the rows after the training rows reweight the draws.
/// Constructed only through [`PredictionRequest::new`], which admits the
/// combinations camdl computes.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "RequestFields")]
pub(crate) struct PredictionRequest {
    conditioning: Conditioning,
    origins: Origins,
    targets: TargetSelection,
    parameters: ParameterUpdate,
}

/// A request's fields as a stored identity spells them, before
/// [`PredictionRequest::new`] admits them.
#[derive(serde::Deserialize)]
struct RequestFields {
    conditioning: Conditioning,
    origins: Origins,
    targets: TargetSelection,
    parameters: ParameterUpdate,
}

impl TryFrom<RequestFields> for PredictionRequest {
    type Error = Unsupported;
    fn try_from(f: RequestFields) -> Result<Self, Unsupported> {
        Ok(PredictionRequest::new(f.conditioning, f.origins, f.targets)?.with_parameters(f.parameters))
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
            _ => Ok(()),
        }
    }
}

impl PredictionRequest {
    /// Admits the combinations camdl computes, free-forward, one-step and a
    /// forecast from one origin, the end of the training rows or a later
    /// one, and refuses every other one with a message naming it.
    pub(crate) fn new(
        conditioning: Conditioning,
        origins: Origins,
        targets: TargetSelection,
    ) -> Result<Self, Unsupported> {
        use {Conditioning as C, Origins as O, TargetSelection as T};
        match (conditioning, origins, targets) {
            (C::None, O::RunStart, T::DataRows)
            | (C::Filter, O::PreviousObservation, T::DataRows)
            | (C::Filter, O::Single(OriginSpec::TrainingEnd | OriginSpec::At(_)), T::Declared { .. }) => {
                Ok(PredictionRequest { conditioning, origins, targets, parameters: ParameterUpdate::default() })
            }
            _ => Err(Unsupported { conditioning, origins, targets }),
        }
    }

    /// The free-forward request: no conditioning, from the start of the run,
    /// of the data's rows.
    pub(crate) fn free_forward() -> Self {
        PredictionRequest {
            conditioning: Conditioning::None,
            origins: Origins::RunStart,
            targets: TargetSelection::DataRows,
            parameters: ParameterUpdate::default(),
        }
    }

    /// The one-step request: filtered, each row from the observation before
    /// it, of the data's rows.
    pub(crate) fn one_step() -> Self {
        PredictionRequest {
            conditioning: Conditioning::Filter,
            origins: Origins::PreviousObservation,
            targets: TargetSelection::DataRows,
            parameters: ParameterUpdate::default(),
        }
    }

    /// The forecast of the declared periods within `reach` model time units
    /// of `origin`, filtered through the rows up to it.
    pub(crate) fn forecast_from(origin: OriginSpec, reach: f64) -> Self {
        PredictionRequest {
            conditioning: Conditioning::Filter,
            origins: Origins::Single(origin),
            targets: TargetSelection::Declared { reach },
            parameters: ParameterUpdate::default(),
        }
    }

    /// The same request under the parameter-update policy `parameters`; the
    /// constructors give [`ParameterUpdate::ImportanceReweight`].
    pub(crate) fn with_parameters(self, parameters: ParameterUpdate) -> Self {
        PredictionRequest { parameters, ..self }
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

    /// A forecast's origin when it is later than the end of the training
    /// rows, in model time; `None` for any other request.
    pub(crate) fn later_origin(&self) -> Option<f64> {
        match self.origins {
            Origins::Single(OriginSpec::At(o)) => Some(o),
            Origins::Single(OriginSpec::TrainingEnd) | Origins::RunStart | Origins::PreviousObservation => None,
        }
    }
}

/// Everything one `camdl predict` computes: one or more admitted requests, no
/// two with the same engine, in engine order, all under one parameter-update
/// policy. A forecast is computed alone.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
#[serde(transparent)]
pub(crate) struct ResolvedPredict {
    requests: Vec<PredictionRequest>,
}

/// The options of `camdl predict` that ask for some requests again
/// ([`ResolvedPredict::flags`]): `--condition`, `--horizon` and `--origin`.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct RequestOptions {
    pub condition: Option<Conditioning>,
    pub horizon: Option<String>,
    pub origin: Option<String>,
    pub parameter_update: ParameterUpdate,
}

/// The options of `camdl predict` that choose its requests, as given.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RequestFlags<'a> {
    /// `--condition`.
    pub condition: Option<Conditioning>,
    /// `--horizon`, as written.
    pub horizon: Option<&'a str>,
    /// `--origin`, as written.
    pub origin: Option<&'a str>,
    /// `--parameter-update`; absent is [`ParameterUpdate::ImportanceReweight`].
    pub parameter_update: Option<ParameterUpdate>,
}

/// How resolution reads the times `--horizon` and `--origin` give into model
/// time, under the fit's model.
pub(crate) trait ForecastTimes {
    /// `--horizon`, a duration: the forecast's reach in model time units.
    fn reach(&self, horizon: &str) -> Result<f64, String>;
    /// `--origin`, a model time or a date under the model's `origin`.
    fn origin(&self, origin: &str) -> Result<f64, String>;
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
        RequestFlags {
            condition: self.condition,
            horizon: self.horizon.as_deref(),
            origin: self.origin.as_deref().or(self.origins.as_deref()),
            parameter_update: self.parameter_update,
        }
    }
}

impl RequestFlags<'_> {
    /// Whether these options are a combination some fit can admit: the
    /// refusals that do not depend on the fit.
    pub(crate) fn check(&self) -> Result<(), String> {
        let Some(h) = self.horizon else {
            return match self.origin {
                Some(o) => Err(format!(
                    "--origin {o:?} moves a forecast's origin, and no forecast is asked for: a forecast is asked \
                     for by --horizon DURATION, the reach of its targets past the origin. Add --horizon, or drop \
                     --origin."
                )),
                None => Ok(()),
            };
        };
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
        if requests.windows(2).any(|w| w[0].parameters != w[1].parameters) {
            return Err("a prediction's requests share one parameter-update policy".into());
        }
        Ok(ResolvedPredict { requests })
    }

    /// The requests `flags` make of a fit of kind `fit`, or the refusal named
    /// in `docs/camdl-run-spec.md` §2.2.2. `times` reads `--horizon` and
    /// `--origin` into model time; it is called only for a forecast the fit
    /// admits. A forecast given `--origin` is issued from that time, which
    /// [`Self::at_training_end`] then judges against the training rows.
    pub(crate) fn from_command(flags: RequestFlags, fit: &FitKind, times: &dyn ForecastTimes) -> Result<Self, String> {
        let engines = flags.engines(fit)?;
        let parameters = flags.parameter_update.unwrap_or_default();
        let requests = engines
            .into_iter()
            .map(|e| {
                Ok(match e {
                    Engine::FreeForward => PredictionRequest::free_forward(),
                    Engine::OneStep => PredictionRequest::one_step(),
                    Engine::Forecast => {
                        let reach = times.reach(flags.horizon.expect("a forecast is asked by --horizon"))?;
                        let origin = match flags.origin {
                            Some(o) => OriginSpec::At(times.origin(o)?),
                            None => OriginSpec::TrainingEnd,
                        };
                        PredictionRequest::forecast_from(origin, reach)
                    }
                }
                .with_parameters(parameters))
            })
            .collect::<Result<Vec<_>, String>>()?;
        ResolvedPredict::new(requests)
    }

    /// These requests with a forecast's origin judged against `extent`, the
    /// end of the fit's training rows. An origin within [`TIME_TIE_EPS`] of
    /// it is the end of the training rows, so `--origin` at the training end
    /// asks for the forecast, and the identity, that no `--origin` asks for.
    /// An origin before it is refused, each time written as `describe`
    /// writes it: a forecast from there would condition its state on fewer
    /// rows than the parameters were fitted to.
    ///
    /// [`TIME_TIE_EPS`]: sim::time::TIME_TIE_EPS
    pub(crate) fn at_training_end(self, extent: f64, describe: impl Fn(f64) -> String) -> Result<Self, String> {
        use sim::time::TIME_TIE_EPS;
        let requests = self
            .requests
            .into_iter()
            .map(|r| match r.origins {
                Origins::Single(OriginSpec::At(o)) if (o - extent).abs() <= TIME_TIE_EPS => {
                    Ok(PredictionRequest { origins: Origins::Single(OriginSpec::TrainingEnd), ..r })
                }
                Origins::Single(OriginSpec::At(o)) if o < extent => Err(format!(
                    "--origin {} is before the end of the fit's training rows, {}: a forecast from it would \
                     condition its state on fewer rows than the parameters were fitted to. A forecast is issued \
                     from the end of the training rows, or from a later time at which a row of the data ends; \
                     give an origin at or after {}.",
                    describe(o),
                    describe(extent),
                    describe(extent)
                )),
                _ => Ok(r),
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(ResolvedPredict { requests })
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

    /// The origin of the forecast, when the prediction is one issued later
    /// than the end of the training rows.
    pub(crate) fn later_origin(&self) -> Option<f64> {
        self.requests.iter().find_map(PredictionRequest::later_origin)
    }

    /// The parameter-update policy every request is under.
    pub(crate) fn parameter_update(&self) -> ParameterUpdate {
        self.requests[0].parameters
    }

    /// Whether some request runs a particle filter.
    pub(crate) fn runs_filter(&self) -> bool {
        self.requests.iter().any(|r| r.conditioning() == Conditioning::Filter)
    }

    /// The options of `camdl predict` that resolve to these requests on the
    /// fit they were resolved against: `--condition`, `--horizon` and
    /// `--origin` as bare numbers of model time units, and
    /// `--parameter-update`. Only the default of a chain-binomial fit makes
    /// two requests, and no `--condition` asks for it again.
    pub(crate) fn flags(&self) -> RequestOptions {
        let parameter_update = self.parameter_update();
        match self.requests.as_slice() {
            [one] => RequestOptions {
                condition: one.engine().condition(),
                horizon: one.reach().map(|r| format!("{r}")),
                origin: one.later_origin().map(|o| format!("{o}")),
                parameter_update,
            },
            _ => RequestOptions { parameter_update, ..RequestOptions::default() },
        }
    }

    /// The kinds of request, which name the prediction's folder.
    pub(crate) fn kinds(&self) -> crate::fit_store::RequestKinds {
        use crate::fit_store::RequestKinds;
        match self.requests.as_slice() {
            [one] => match one.engine() {
                Engine::FreeForward => RequestKinds::FreeForward,
                Engine::OneStep => RequestKinds::OneStep,
                Engine::Forecast => RequestKinds::Forecast,
            },
            _ => RequestKinds::FreeForwardAndOneStep,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The state source: the flag when given, the default where the fit
    /// source is admissible, the filter where it is not, and an explicit
    /// `fit` that is not admissible refused with its reason and the way out.
    #[test]
    fn the_state_source_is_never_substituted_for_the_one_asked_for() {
        let bars = [
            FitSourceBar::NoStates("the 'pmmh' fit stores no latent state".into()),
            FitSourceBar::LaterOrigin,
            FitSourceBar::ConditionedRows,
            FitSourceBar::Arms,
            FitSourceBar::TargetUnderWay { stream: "weekly".into(), start: 21.0 },
        ];
        for bar in &bars {
            let err = resolve_state_source(Some(StateSource::Fit), Some(bar)).unwrap_err();
            assert!(err.contains(&bar.reason()) && err.contains("--state-source filter"), "{err}");
            assert_eq!(resolve_state_source(None, Some(bar)), Ok(StateSource::Filter));
            assert_eq!(resolve_state_source(Some(StateSource::Filter), Some(bar)), Ok(StateSource::Filter));
        }
        assert_eq!(resolve_state_source(None, None), Ok(DEFAULT_STATE_SOURCE));
        assert_eq!(resolve_state_source(Some(StateSource::Fit), None), Ok(StateSource::Fit));
        assert_eq!(resolve_state_source(Some(StateSource::Filter), None), Ok(StateSource::Filter));
    }

    const POSTERIOR: &str = "pmmh";

    fn posterior(backend: ForwardBackend) -> FitKind<'static> {
        FitKind { backend, treatment: TreatmentKind::Posterior, leaf: POSTERIOR, method: Some(FitAlgorithm::Pmmh) }
    }

    /// A stored optimizer fit's winner: one point from a fit's leaf.
    fn winner(backend: ForwardBackend) -> FitKind<'static> {
        FitKind { backend, treatment: TreatmentKind::PlugIn, leaf: "if2", method: Some(FitAlgorithm::If2) }
    }

    /// Reads `4 weeks` as 28 and an origin as a number, and refuses every
    /// other horizon.
    struct Days;

    impl ForecastTimes for Days {
        fn reach(&self, h: &str) -> Result<f64, String> {
            assert_eq!(h, "4 weeks");
            Ok(28.0)
        }
        fn origin(&self, o: &str) -> Result<f64, String> {
            o.parse::<f64>().map_err(|e| e.to_string())
        }
    }

    /// Reads every time as a bare number, as the options a stored request
    /// gives back spell them.
    struct Numbers;

    impl ForecastTimes for Numbers {
        fn reach(&self, h: &str) -> Result<f64, String> {
            h.parse::<f64>().map_err(|e| e.to_string())
        }
        fn origin(&self, o: &str) -> Result<f64, String> {
            o.parse::<f64>().map_err(|e| e.to_string())
        }
    }

    /// Refuses every time with `why`, or panics when `why` is `None`.
    struct Refusing(Option<&'static str>);

    impl ForecastTimes for Refusing {
        fn reach(&self, _: &str) -> Result<f64, String> {
            Err(self.0.expect("no time is read").to_string())
        }
        fn origin(&self, _: &str) -> Result<f64, String> {
            Err(self.0.expect("no time is read").to_string())
        }
    }

    fn resolve(fit: &FitKind, condition: Option<Conditioning>, horizon: Option<&str>) -> Result<ResolvedPredict, String> {
        resolve_from(fit, condition, horizon, None)
    }

    fn resolve_from(
        fit: &FitKind,
        condition: Option<Conditioning>,
        horizon: Option<&str>,
        origin: Option<&str>,
    ) -> Result<ResolvedPredict, String> {
        ResolvedPredict::from_command(RequestFlags { condition, horizon, origin, parameter_update: None }, fit, &Days)
    }

    fn resolve_under(
        fit: &FitKind,
        condition: Option<Conditioning>,
        horizon: Option<&str>,
        parameter_update: Option<ParameterUpdate>,
    ) -> Result<ResolvedPredict, String> {
        ResolvedPredict::from_command(RequestFlags { condition, horizon, origin: None, parameter_update }, fit, &Days)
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
                assert_eq!(fc.requests(), [PredictionRequest::forecast_from(OriginSpec::TrainingEnd, 28.0)]);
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
        let flags = RequestFlags { condition: None, horizon: Some("4 parsecs"), origin: None, parameter_update: None };
        let err = ResolvedPredict::from_command(flags, &cb, &Refusing(Some("unknown unit 'parsecs'"))).unwrap_err();
        assert_eq!(err, "unknown unit 'parsecs'");
        let ode = posterior(ForwardBackend::Ode);
        let refused = ResolvedPredict::from_command(flags, &ode, &Refusing(None));
        assert!(refused.unwrap_err().contains("ODE"));
        let word = RequestFlags { condition: None, horizon: Some("one_step"), origin: None, parameter_update: None };
        let err = ResolvedPredict::from_command(word, &cb, &Refusing(None)).unwrap_err();
        assert!(err.contains("--condition filter"), "{err}");
    }

    /// The combinations admitted are free-forward, one-step and a forecast
    /// from the training end or a later origin; every other one is refused
    /// naming it.
    #[test]
    fn only_the_four_computed_combinations_are_admitted() {
        use {Conditioning as C, Origins as O, TargetSelection as T};
        let declared = T::Declared { reach: 7.0 };
        let admitted = [
            (C::None, O::RunStart, T::DataRows),
            (C::Filter, O::PreviousObservation, T::DataRows),
            (C::Filter, O::Single(OriginSpec::TrainingEnd), declared),
            (C::Filter, O::Single(OriginSpec::At(30.0)), declared),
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
        let later = PredictionRequest::new(C::Filter, O::Single(OriginSpec::At(30.0)), T::DataRows).unwrap_err();
        assert!(later.to_string().contains("of the data's rows issued from t = 30"), "{later}");
    }

    /// The requests a prediction records read back as the same requests, and
    /// the options they give resolve to them again on the fit they came from.
    #[test]
    fn the_recorded_requests_read_back_and_resolve_again() {
        let cb = posterior(ForwardBackend::ChainBinomial);
        let ode = posterior(ForwardBackend::Ode);
        let cases = [
            (cb, None, None, None),
            (cb, Some(Conditioning::None), None, None),
            (cb, Some(Conditioning::Filter), None, None),
            (cb, None, Some("4 weeks"), None),
            (cb, None, Some("4 weeks"), Some("30.5")),
            (ode, None, None, None),
        ];
        for (fit, condition, horizon, origin) in cases {
            let resolved = resolve_from(&fit, condition, horizon, origin).unwrap();
            let settings = serde_json::json!({ "requests": resolved });
            assert_eq!(ResolvedPredict::from_settings(&settings).unwrap(), resolved, "{settings}");
            let options = resolved.flags();
            let flags = RequestFlags {
                condition: options.condition,
                horizon: options.horizon.as_deref(),
                origin: options.origin.as_deref(),
                parameter_update: Some(options.parameter_update),
            };
            let again = ResolvedPredict::from_command(flags, &fit, &Numbers);
            assert_eq!(again.unwrap(), resolved);
        }
        assert_eq!(
            serde_json::to_string(&ResolvedPredict::default_filtered()).unwrap(),
            r#"[{"conditioning":"none","origins":"run_start","targets":"data_rows","parameters":"reweight"},{"conditioning":"filter","origins":"previous_observation","targets":"data_rows","parameters":"reweight"}]"#
        );
        assert_eq!(
            serde_json::to_string(&resolve(&cb, None, Some("4 weeks")).unwrap()).unwrap(),
            r#"[{"conditioning":"filter","origins":{"single":"training_end"},"targets":{"declared":{"reach":28.0}},"parameters":"reweight"}]"#
        );
        assert_eq!(
            serde_json::to_string(&resolve_from(&cb, None, Some("4 weeks"), Some("30")).unwrap()).unwrap(),
            r#"[{"conditioning":"filter","origins":{"single":{"at":30.0}},"targets":{"declared":{"reach":28.0}},"parameters":"reweight"}]"#
        );
    }

    /// `--origin` asks for a forecast from that time, and without `--horizon`
    /// is refused, naming the reason. Judged against the end of the training
    /// rows, an origin within the tie tolerance of it is the forecast from
    /// the end of the training rows, one after it stays, and one before it is
    /// refused, saying so.
    #[test]
    fn an_origin_asks_for_a_forecast_from_it_and_is_judged_against_the_training_end() {
        let cb = posterior(ForwardBackend::ChainBinomial);
        let later = resolve_from(&cb, None, Some("4 weeks"), Some("35")).unwrap();
        assert_eq!(later.requests(), [PredictionRequest::forecast_from(OriginSpec::At(35.0), 28.0)]);
        assert_eq!(later.later_origin(), Some(35.0));
        let filter = resolve_from(&cb, Some(Conditioning::Filter), Some("4 weeks"), Some("35")).unwrap();
        assert_eq!(filter, later);

        for condition in [None, Some(Conditioning::Filter), Some(Conditioning::None)] {
            let err = resolve_from(&cb, condition, None, Some("35")).unwrap_err();
            assert_eq!(
                err,
                "--origin \"35\" moves a forecast's origin, and no forecast is asked for: a forecast is asked for by \
                 --horizon DURATION, the reach of its targets past the origin. Add --horizon, or drop --origin."
            );
        }
        let err = RequestFlags { condition: None, horizon: None, origin: Some("35"), parameter_update: None }.check().unwrap_err();
        assert!(err.starts_with("--origin \"35\""), "{err}");

        let describe = |t: f64| format!("t = {t}");
        let at_end = later.clone().at_training_end(35.0 + 1e-10, describe).unwrap();
        assert_eq!(at_end, resolve(&cb, None, Some("4 weeks")).unwrap(), "the forecast from the training end");
        assert_eq!(at_end.later_origin(), None);
        assert_eq!(later.clone().at_training_end(28.0, describe).unwrap(), later, "an origin after the training end stays");
        let err = later.at_training_end(42.0, describe).unwrap_err();
        assert_eq!(
            err,
            "--origin t = 35 is before the end of the fit's training rows, t = 42: a forecast from it would condition \
             its state on fewer rows than the parameters were fitted to. A forecast is issued from the end of the \
             training rows, or from a later time at which a row of the data ends; give an origin at or after t = 42."
        );
        let one_step = ResolvedPredict::default_filtered();
        assert_eq!(one_step.clone().at_training_end(42.0, describe).unwrap(), one_step, "no forecast, nothing to judge");
    }

    /// `--parameter-update` is a field of every request, `reweight` when it is
    /// not given, and the recorded requests hold it under either value, so two
    /// predictions that differ only in it are two identities. Every request of
    /// one prediction is under one policy.
    #[test]
    fn every_request_records_its_parameter_update() {
        let cb = posterior(ForwardBackend::ChainBinomial);
        for (condition, horizon) in [(None, None), (Some(Conditioning::None), None), (Some(Conditioning::Filter), None), (None, Some("4 weeks"))] {
            let default = resolve_under(&cb, condition, horizon, None).unwrap();
            let reweight = resolve_under(&cb, condition, horizon, Some(ParameterUpdate::ImportanceReweight)).unwrap();
            let fixed = resolve_under(&cb, condition, horizon, Some(ParameterUpdate::Fixed)).unwrap();
            assert_eq!(default, reweight, "reweight is the default");
            assert_eq!(default.parameter_update(), ParameterUpdate::ImportanceReweight);
            assert_eq!(fixed.parameter_update(), ParameterUpdate::Fixed);
            assert!(fixed.requests().iter().all(|r| r.parameters == ParameterUpdate::Fixed), "{fixed:?}");
            let json = |r: &ResolvedPredict| serde_json::to_string(r).unwrap();
            assert_ne!(json(&default), json(&fixed), "the two policies are recorded apart");
            assert!(json(&fixed).contains(r#""parameters":"fixed""#), "{}", json(&fixed));
            let settings = serde_json::json!({ "requests": fixed });
            assert_eq!(ResolvedPredict::from_settings(&settings).unwrap(), fixed, "{settings}");
        }
        let mixed = ResolvedPredict::new(vec![
            PredictionRequest::free_forward(),
            PredictionRequest::one_step().with_parameters(ParameterUpdate::Fixed),
        ]);
        assert!(mixed.unwrap_err().contains("one parameter-update policy"));
        let unrecorded = serde_json::json!({ "requests": [
            { "conditioning": "filter", "origins": "previous_observation", "targets": "data_rows" },
        ]});
        assert!(ResolvedPredict::from_settings(&unrecorded).unwrap_err().contains("parameters"), "a request records its policy");
    }

    /// A stored request camdl does not compute, and a list that repeats a
    /// request or adds data rows to a forecast, are refused when read back.
    #[test]
    fn a_recorded_list_camdl_does_not_compute_is_refused() {
        let at = serde_json::json!({ "requests": [
            { "conditioning": "filter", "origins": { "single": { "at": 30.0 } }, "targets": "data_rows",
              "parameters": "reweight" },
        ]});
        assert!(ResolvedPredict::from_settings(&at).unwrap_err().contains("issued from t = 30"));
        assert!(ResolvedPredict::new(vec![]).is_err());
        assert!(ResolvedPredict::new(vec![PredictionRequest::one_step(), PredictionRequest::one_step()]).is_err());
        assert!(ResolvedPredict::new(vec![PredictionRequest::free_forward(), PredictionRequest::forecast_from(OriginSpec::TrainingEnd, 7.0)]).is_err());
        let reordered = ResolvedPredict::new(vec![PredictionRequest::one_step(), PredictionRequest::free_forward()]).unwrap();
        assert_eq!(reordered, ResolvedPredict::default_filtered(), "the requests are put in engine order");
        assert!(ResolvedPredict::from_settings(&serde_json::json!({ "mode": "all" })).is_err());
    }
}
