//! The one builder of a method's report.
//!
//! Every format `fit summary` writes, and the end of `fit run`, build a
//! [`MethodReport`] here from one [`MethodFacts`].

use std::collections::BTreeMap;

use serde::Serialize;

use super::{Check, ChainWarmup, MethodFacts};
use score::convergence::{ChainIndex, Verdict};
use crate::fit::config_v2::{GateConfig, LoglikEvalConfig};
use crate::fit::method_result::{If2Record, If2Run, MethodResult};
use crate::version;

/// What the report needs to show `instant`-kind estimands as calendar
/// dates: the model's `origin`, its time unit and which parameters are
/// instants. Built once per report from the fit's model and shared by every
/// format. When the model declares no `origin`, `date_for` returns `None`,
/// the estimands are shown as numbers only, and no format changes shape.
#[derive(Debug, Clone, Default)]
pub(crate) struct CalendarContext {
    /// `origin` date string from the model (`Some` iff declared).
    pub(crate) origin: Option<String>,
    /// Model `time_unit` (`days`/`weeks`/`months`/`years`); the divisor
    /// for the internal-time ↔ date map.
    pub(crate) time_unit: String,
    /// Names of parameters declared `instant`-kind. Only these render
    /// as dates; `duration`-kind and all other kinds stay numeric.
    pub(crate) instant_params: std::collections::HashSet<String>,
}

impl CalendarContext {
    /// The context of `model`: its origin, time unit and `instant`-kind
    /// parameters.
    pub(crate) fn of_model(model: &ir::Model) -> Self {
        CalendarContext {
            origin: model.origin.clone(),
            time_unit: model.time_unit.clone(),
            instant_params: model
                .parameters
                .iter()
                .filter(|p| p.param_kind == Some(ir::parameter::ParamKind::Instant))
                .map(|p| p.name.clone())
                .collect(),
        }
    }

    /// The calendar date of `value` for parameter `param`, or `None` when
    /// `param` is not an `instant` estimand or no `origin` is set. The text,
    /// JSON, Markdown and LaTeX formats all date values through this
    /// function.
    pub(crate) fn date_for(&self, param: &str, value: f64) -> Option<String> {
        let origin = self.origin.as_deref()?;
        if !self.instant_params.contains(param) {
            return None;
        }
        // `internal_to_date` only errors on a malformed origin or an
        // unknown time_unit; both would have failed earlier loads, so a
        // None here is a safe numeric-only fallback rather than a crash.
        ir::caltime::internal_to_date(origin, value, &self.time_unit).ok()
    }

    /// A warning for a model that declares `instant`-kind (calendar-date)
    /// parameters but no `origin`. Without an origin the map from model time
    /// to dates is undefined, so these estimands are shown as numbers and
    /// the calendar dates the model's author intended do not appear.
    /// `None` when there are no instant parameters or an origin is set.
    pub(crate) fn missing_origin_warning(&self) -> Option<String> {
        if self.origin.is_some() || self.instant_params.is_empty() {
            return None;
        }
        let mut names: Vec<&str> =
            self.instant_params.iter().map(|s| s.as_str()).collect();
        names.sort_unstable();
        Some(format!(
            "instant-kind parameter(s) {} render as calendar dates, but \
             the model declares no `origin` — they will be shown as raw \
             internal-time numbers instead.\n  \
             Add an `origin` to the model (e.g. `origin: 2020-01-01`) to \
             map internal time to dates.",
            names.join(", ")))
    }
}


/// A params TOML as a flat name→value map, read by
/// `util::load_params_toml`, which skips the `[provenance]` table; `None`
/// when the file cannot be read.
pub(crate) fn read_param_values(path: &str) -> Option<std::collections::HashMap<String, f64>> {
    crate::util::load_params_toml(path).ok()
}

/// Two parameter dictionaries agree iff every shared key has values equal
/// to a relative tolerance of 1e-9 (absolute below magnitude 1). Keys in
/// only one of them are ignored: `final_params.toml` and `mle_params.toml`
/// legitimately have non-overlapping fields (e.g. mle_params has more fixed
/// params rolled in), so only the shared subset can disagree.
pub(crate) fn params_agree(
    a: &std::collections::HashMap<String, f64>,
    b: &std::collections::HashMap<String, f64>,
) -> bool {
    for (k, v) in a {
        if let Some(other) = b.get(k) {
            let scale = v.abs().max(other.abs()).max(1.0);
            if (v - other).abs() > 1e-9 * scale {
                return false;
            }
        }
    }
    true
}


/// One method's report, the value every format of `fit summary` renders.
/// IF2 fills the `gate`, `parameters`, `chains`, `provenance` and
/// `heuristic` blocks. The other methods (PGAS, PMMH, NLopt, pfilter) leave
/// them empty or `None`, and their content is the typed `method_result`,
/// which for PGAS and PMMH carries the posterior summaries, R̂ and ESS.
#[derive(Debug, Clone, Serialize)]
pub struct MethodReport {
    pub name: String,
    /// Inference method, as the fit config names it (`"if2"`, `"pgas"`,
    /// `"pmmh"`, `"pfilter"`, an NLopt algorithm such as `"nl-sbplx"`).
    pub method: String,
    pub n_chains: usize,
    /// IF2: best loglik-eval result. PMMH: `map_loglik`. NLopt: the
    /// optimum's log-likelihood. pfilter: the mean log-likelihood estimate.
    /// PGAS: `None` (no point estimate).
    pub best_loglik: Option<f64>,
    /// The class of `best_loglik`: `complete_data` for PGAS's joint value,
    /// a marginal kind otherwise. Derived from the typed `method_result`;
    /// `None` only when there is none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loglik_type: Option<crate::fit::loglik::LoglikType>,
    pub initial_loglik: Option<f64>,
    pub camdl_version: Option<String>,
    /// Compound IF2 gate. `None` for Bayesian methods (the gate
    /// doesn't apply).
    pub gate: Option<GateReport>,
    /// IF2 estimated parameters with Â. Empty for Bayesian methods
    /// (consult `method_result` for posterior_mean / ess).
    pub parameters: Vec<ParameterReport>,
    /// IF2 per-chain loglik-eval table. Empty for Bayesian.
    pub chains: Vec<ChainReport>,
    /// IF2 provenance cross-check (final_params ↔ mle_params, etc.).
    /// `None` for Bayesian.
    pub provenance: Option<ProvenanceReport>,
    /// Typed `MethodResult` payload — pattern-match for headline
    /// scalars. Always populated for methods that loaded successfully.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub method_result: Option<MethodResult>,
    /// Advisory IF2 interpretation block. `None` for Bayesian
    /// methods.
    #[serde(rename = "_heuristic")]
    pub heuristic: Option<HeuristicReport>,
    /// Calendar dates for `instant`-kind estimands (param name → ISO
    /// date), present when the model declares an `origin`: of IF2's and
    /// NLopt's point estimates and of PGAS's and PMMH's posterior means.
    /// Empty, and omitted from JSON, for a model with no origin. The
    /// Markdown and LaTeX formats read it to annotate the posterior table's
    /// mean cell.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub param_dates: BTreeMap<String, String>,
    /// The checks the run made before sampling, as it showed them.
    pub checks: Vec<Check>,
    /// Each chain's adaptive warm-up (PMMH, `mh`); empty when nothing adapted.
    pub warmup: Vec<ChainWarmup>,
    /// The method's findings, one record per finding, as `diagnostics.json`
    /// holds them.
    pub findings: Vec<sim::inference::diagnostic::Diagnostic>,
    /// The verdict, from R̂ alone (`report::verdict`), so a consumer reads it
    /// rather than recomputing it.
    pub verdict: Verdict,
    /// The run's opening block (`run.json` `inputs.header`); absent when the
    /// leaf records none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub header: Option<crate::fit::report::RunHeader>,
    /// Where the leaf landed and the method's wall time.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stored: Option<crate::fit::report::Stored>,
    /// Entries of `diagnostics.json` that could not be read, one sentence
    /// each; absent when every entry read. A finding missing from `findings`
    /// is named here, never silently dropped.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub findings_unreadable: Vec<String>,
    /// What the summary's text reads from the leaf beside the typed result.
    /// Not serialized: the JSON carries the typed result and the findings,
    /// and this is the text view's own read-back.
    #[serde(skip)]
    pub chain_detail: Option<super::ChainDetail>,
}

/// What a method's run came to. A run that fails has no `MethodResult`, and
/// still has a report: the header and findings, which exist before sampling
/// ends, and the error that stopped it. The checks the run showed are not
/// carried: the run's end has shown them already, and nothing else renders a
/// failed run.
#[derive(Debug, Clone)]
pub enum MethodOutcome {
    Completed(MethodReport),
    /// Every chain failed to start, no chain reached a finite log-likelihood,
    /// or the method returned an error.
    Failed {
        header: super::RunHeader,
        findings: Vec<sim::inference::diagnostic::Diagnostic>,
        /// The error as the command reports it.
        error: String,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct GateReport {
    pub max_a_hat: f64,
    pub max_a_param: Option<String>,
    pub a_thresh: f64,
    pub a_passes: bool,
    pub delta_db: Option<f64>,
    pub threshold_db: Option<f64>,
    pub sigma_max: Option<f64>,
    pub db_passes: Option<bool>,
    pub overall_pass: Option<bool>,
    /// Parameters whose Â is unavailable (not finite). Any entry makes the
    /// verdict incomplete, which is not a pass.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub a_unavailable: Vec<String>,
    /// `"resolved"` when the thresholds are the record's `resolved_gate`;
    /// `"default_fallback"` when the record has none and
    /// `GateConfig::default()` was used. A reader of a `default_fallback`
    /// verdict is reading thresholds the fit may not have been run with.
    pub threshold_source: String,
    pub resolved_gate: Option<GateConfig>,
    pub resolved_loglik_eval: Option<LoglikEvalConfig>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ParameterReport {
    pub name: String,
    pub estimate: f64,
    pub chain_agreement: Option<f64>,
    /// Declared `perturb_only_at_t0 = true` in `[estimate]` — an
    /// initial-state parameter, perturbed at t=0 only under IF2.
    pub perturb_only_at_t0: bool,
    /// Calendar date of `estimate` for an `instant`-kind parameter when the
    /// model declares an `origin`; `None`, and omitted from JSON, otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimate_date: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChainReport {
    /// The chain's number, the `chain_N/` directory it names, read from the
    /// record's `chain_eval_ids` and not from the row position, which stops
    /// matching the chain once IF2 has dropped a chain.
    pub chain_id: ChainIndex,
    pub clean_loglik: f64,
    pub clean_se: f64,
    pub is_winner: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProvenanceReport {
    pub final_params_matches_mle_params: Option<bool>,
    pub fit_state_winner_matches_final_params: Option<bool>,
    /// The readable camdl version that produced the fit, when it is not this
    /// build's ([`crate::version::build_note`] says how it differs: another
    /// commit, or only uncommitted changes).
    pub stale_camdl_version: Option<String>,
    /// Whether `final_params.toml` and `mle_params.toml` were there to
    /// compare, so the text can name the absent one.
    #[serde(skip)]
    pub final_params_present: bool,
    #[serde(skip)]
    pub mle_params_present: bool,
}

impl ProvenanceReport {
    pub(crate) fn any_failed(&self) -> bool {
        matches!(self.final_params_matches_mle_params, Some(false))
            || matches!(self.fit_state_winner_matches_final_params, Some(false))
    }
}

impl MethodReport {
    /// For `--strict`: whether this method's provenance cross-check reported
    /// a disagreement. False for every method but IF2, which is the only
    /// one with a provenance check.
    pub(crate) fn provenance_failed(&self) -> bool {
        self.provenance
            .as_ref()
            .map(|p| p.any_failed())
            .unwrap_or(false)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct HeuristicReport {
    pub overall_status: String,
    pub interpretation: Option<String>,
}


/// The one builder of a [`MethodReport`]: every format and both producers
/// (the end of `fit run`, from memory; `fit summary`'s loader, from the leaf)
/// go through it. Exhaustive over [`MethodResult`], so a new method does not
/// compile until it has a report.
pub(crate) fn build_method_report(facts: MethodFacts, cal: &CalendarContext) -> MethodReport {
    let dir = facts.method_dir.to_string_lossy().into_owned();
    let mut report = match &facts.result {
        MethodResult::If2(if2) => if2_method_report(&facts.name, &dir, if2, cal),
        MethodResult::Pgas(_) | MethodResult::Pmmh(_) => {
            bayesian_method_report(&facts.name, &facts.method, Some(facts.result.clone()), cal)
        }
        MethodResult::Nlopt(r) => point_method_report(
            &facts.name, &facts.method, r.n_chains, Some(r.best_loglik), &facts.result,
            r.theta_hat.iter().filter_map(|(k, v)| cal.date_for(k, *v).map(|d| (k.clone(), d))).collect(),
        ),
        MethodResult::Pfilter(r) => point_method_report(
            &facts.name, &facts.method, 0, Some(r.ll_mean), &facts.result, BTreeMap::new(),
        ),
    };
    report.verdict = crate::fit::report::verdict(&facts.result);
    report.checks = facts.checks;
    report.warmup = facts.warmup;
    report.findings = facts.findings;
    report.header = facts.header;
    report.stored = facts.stored;
    report.findings_unreadable = facts.findings_unreadable;
    report.chain_detail = facts.chain_detail;
    report
}

/// The report of a method with no IF2 gate and no posterior: NLopt's
/// optimum, pfilter's likelihood at fixed parameters. The typed result
/// carries the content.
fn point_method_report(
    name: &str,
    method: &str,
    n_chains: usize,
    best_loglik: Option<f64>,
    result: &MethodResult,
    param_dates: BTreeMap<String, String>,
) -> MethodReport {
    MethodReport {
        name: name.to_string(),
        method: method.to_string(),
        n_chains,
        best_loglik,
        loglik_type: Some(crate::fit::loglik::LoglikType::from(result)),
        initial_loglik: None,
        camdl_version: Some(version::VERSION_SHORT.to_string()),
        gate: None,
        parameters: Vec::new(),
        chains: Vec::new(),
        provenance: None,
        method_result: Some(result.clone()),
        heuristic: None,
        param_dates,
        checks: Vec::new(),
        warmup: Vec::new(),
        findings: Vec::new(),
        verdict: Verdict::NotApplicable,
        header: None,
        stored: None,
        findings_unreadable: Vec::new(),
        chain_detail: None,
    }
}


/// The report of a PGAS or PMMH run: `method_result` carries the content,
/// and the IF2 blocks are `None` or empty.
pub(crate) fn bayesian_method_report(
    name: &str,
    method: &str,
    method_result: Option<MethodResult>,
    cal: &CalendarContext,
) -> MethodReport {
    let (n_chains, best_loglik) = match &method_result {
        Some(MethodResult::Pgas(r)) => (r.diagnostics.n_chains, None),
        Some(MethodResult::Pmmh(r)) => (r.diagnostics.n_chains, Some(r.map_loglik)),
        _ => (0, None),
    };
    // Date-annotate instant-kind posterior means (keyed off the
    // posterior mean, the value the md/latex tables render).
    let dates_from = |pm: &BTreeMap<String, f64>| -> BTreeMap<String, String> {
        pm.iter()
            .filter_map(|(name, mean)| cal.date_for(name, *mean).map(|d| (name.clone(), d)))
            .collect()
    };
    let param_dates: BTreeMap<String, String> = match &method_result {
        Some(MethodResult::Pgas(r)) => dates_from(&r.posterior_mean),
        Some(MethodResult::Pmmh(r)) => dates_from(&r.posterior_mean),
        _ => BTreeMap::new(),
    };
    let loglik_type = method_result.as_ref().map(crate::fit::loglik::LoglikType::from);
    MethodReport {
        name: name.to_string(),
        method: method.to_string(),
        n_chains,
        best_loglik,
        loglik_type,
        initial_loglik: None,
        camdl_version: Some(version::VERSION_SHORT.to_string()),
        gate: None,
        parameters: Vec::new(),
        chains: Vec::new(),
        provenance: None,
        method_result,
        heuristic: None,
        param_dates,
        checks: Vec::new(),
        warmup: Vec::new(),
        findings: Vec::new(),
        verdict: Verdict::NotApplicable,
        header: None,
        stored: None,
        findings_unreadable: Vec::new(),
        chain_detail: None,
    }
}

pub(crate) fn if2_method_report(
    method: &str,
    method_dir: &str,
    if2: &If2Run,
    cal: &CalendarContext,
) -> MethodReport {
    let state = &if2.record;
    let method_result = Some(MethodResult::If2(if2.clone()));
    // The gate measurement `render::if2_gate_section` draws, as structured
    // data.
    let (gate_cfg, threshold_source) = match &state.resolved_gate {
        Some(g) => (g.clone(), "resolved".to_string()),
        None    => (GateConfig::default(), "default_fallback".to_string()),
    };
    // The one IF2 measurement the text block, `fit table` and the source
    // check also read (`gating::assess_if2`).
    let assessed = crate::fit::gating::assess_if2(state, &gate_cfg);
    let max_a = assessed.worst().map(|(_, a)| a).unwrap_or(0.0);
    let max_a_param = assessed.worst().map(|(n, _)| n);
    let a_passes = assessed.a_passes();
    let delta_db = assessed.spread.map(|leg| leg.delta_db);
    let threshold_db = assessed.spread.map(|leg| leg.threshold_db);
    let sigma_max = assessed.spread.map(|leg| leg.sigma_max);
    let db_passes = assessed.spread.map(|leg| leg.passes());
    // `None` when nothing was assessed (one chain): neither a pass nor a fail.
    let overall_pass = (!assessed.is_not_assessed()).then(|| assessed.passes());
    let a_unavailable = assessed.unavailable.clone();

    let gate = GateReport {
        max_a_hat: max_a,
        max_a_param,
        a_thresh: gate_cfg.a_thresh,
        a_passes,
        delta_db, threshold_db, sigma_max, db_passes, overall_pass, a_unavailable,
        threshold_source,
        resolved_gate: state.resolved_gate.clone(),
        resolved_loglik_eval: state.resolved_loglik_eval.clone(),
    };

    let parameters = if2_parameters(state, Some(std::path::Path::new(method_dir)), cal);
    let param_dates: BTreeMap<String, String> = parameters
        .iter()
        .filter_map(|p| p.estimate_date.clone().map(|d| (p.name.clone(), d)))
        .collect();

    // Chains, labelled by `chain_eval_ids` as the text table is: IF2 drops
    // PF-degenerate chains before the loglik-eval, so a row's position is not
    // a chain number once any chain is missing. When the ids do not match
    // the rows in number, the table is omitted rather than mislabelled.
    let n = state.chain_eval_logliks.len();
    let best_idx = state.chain_eval_logliks.iter().enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i);
    let chains: Vec<ChainReport> = if state.chain_eval_ids.len() == n {
        (0..n).map(|i| ChainReport {
            chain_id: state.chain_eval_ids[i],
            clean_loglik: state.chain_eval_logliks[i],
            clean_se: state.chain_eval_ses.get(i).copied().unwrap_or(f64::NAN),
            is_winner: Some(i) == best_idx,
        }).collect()
    } else {
        Vec::new()
    };

    let provenance = if2_provenance(state, method_dir);

    let overall_status = match overall_pass {
        Some(true)  => "pass".to_string(),
        Some(false) => "fail".to_string(),
        None        => "indeterminate".to_string(),
    };
    let interpretation = if !a_passes && db_passes == Some(false) {
        Some("chains disagree on basin (Â and decibans-spread both fail)".to_string())
    } else if !a_passes {
        Some("per-parameter chain agreement insufficient".to_string())
    } else if db_passes == Some(false) {
        Some("chains agree per-parameter but disagree on basin quality".to_string())
    } else {
        None
    };

    MethodReport {
        name: method.to_string(),
        method: "if2".into(),
        n_chains: state.n_chains,
        best_loglik: Some(if2.best_loglik),
        // `method_result` is always `Some` here, so the recorded kind is
        // never read.
        loglik_type: method_result
            .as_ref()
            .map(crate::fit::loglik::LoglikType::from)
            .or(state.loglik_type),
        initial_loglik: if state.initial_loglik.is_finite() {
            Some(state.initial_loglik)
        } else { None },
        camdl_version: state.camdl_version.clone(),
        gate: Some(gate),
        parameters,
        chains,
        provenance: Some(provenance),
        method_result,
        heuristic: Some(HeuristicReport { overall_status, interpretation }),
        param_dates,
        checks: Vec::new(),
        warmup: Vec::new(),
        findings: Vec::new(),
        verdict: Verdict::NotApplicable,
        header: None,
        stored: None,
        findings_unreadable: Vec::new(),
        chain_detail: None,
    }
}

/// The estimated parameters at the selected chain's θ̂, by name, with their Â
/// and calendar dates. Fixed parameters are left out: the estimated set is
/// Â's keys, else the fit's record of it, else every recorded value.
pub(crate) fn if2_parameters(
    state: &If2Record,
    method_dir: Option<&std::path::Path>,
    cal: &CalendarContext,
) -> Vec<ParameterReport> {
    let t0_set: std::collections::HashSet<&str> =
        state.initial_state_params.iter().map(|s| s.as_str()).collect();
    let mut keys: Vec<&String> = state.start_values.keys().collect();
    keys.sort();
    let estimated = crate::fit::method_result::estimated_names(method_dir, &state.tail_chain_agreement);
    keys.into_iter()
        .filter(|k| estimated.as_ref().is_none_or(|set| set.contains(k.as_str())))
        .map(|k| {
            let estimate = state.start_values[k];
            ParameterReport {
                name: k.clone(),
                estimate,
                chain_agreement: state.tail_chain_agreement.get(k).copied(),
                perturb_only_at_t0: t0_set.contains(k.as_str()),
                estimate_date: cal.date_for(k, estimate),
            }
        })
        .collect()
}

/// The IF2 provenance cross-check: `final_params.toml` against
/// `mle_params.toml`, and the recorded winner against `final_params.toml`.
pub(crate) fn if2_provenance(state: &If2Record, method_dir: &str) -> ProvenanceReport {
    let final_params = read_param_values(&format!("{}/final_params.toml", method_dir));
    let mle_params = read_param_values(&format!("{}/mle_params.toml", method_dir));
    let final_matches_mle = match (&final_params, &mle_params) {
        (Some(f), Some(m)) => Some(params_agree(f, m)),
        _ => None,
    };
    let state_matches_final = match &final_params {
        Some(f) if !state.start_values.is_empty() => {
            let mut ok = true;
            for (k, fv) in f {
                if let Some(sv) = state.start_values.get(k) {
                    if (sv - fv).abs() > 1e-9 * fv.abs().max(1.0) {
                        ok = false;
                        break;
                    }
                }
            }
            Some(ok)
        }
        _ => None,
    };
    let stale = state.camdl_version.as_deref()
        .filter(|v| version::build_note(v, str::to_string).is_some())
        .map(str::to_string);
    ProvenanceReport {
        final_params_matches_mle_params: final_matches_mle,
        fit_state_winner_matches_final_params: state_matches_final,
        stale_camdl_version: stale,
        final_params_present: final_params.is_some(),
        mle_params_present: mle_params.is_some(),
    }
}
