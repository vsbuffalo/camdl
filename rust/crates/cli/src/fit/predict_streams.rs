//! Which of the model's observation streams a `camdl predict` covers (D76).
//!
//! Every mode follows one contract. A stream the fit bound data to is
//! _eligible_; a stream with no bound data that nobody asked for is _skipped_,
//! named with the reason `no_bound_data`, and does not affect the exit status.
//! A stream the user asked for by `--stream` that produces nothing, for a
//! reason known before anything is computed, refuses the whole request:
//! nothing is written and the exit status is 1. When no stream is eligible at
//! all there is nothing to produce, and the command fails before any work.
//! A stream with a held-out row that the free-forward prediction cannot
//! predict ([`held_out_refusal`]) follows the same rule: skipped with
//! the reason `held_out_rows_refused` and a warning, or, asked for, refusing
//! the request ([`StreamSelection::refuse`]).
//!
//! | situation                                                             | exit |
//! | --------------------------------------------------------------------- | ---- |
//! | every eligible stream produced                                        | 0    |
//! | every eligible stream produced, streams with no data skipped          | 0    |
//! | a stream with no bound data asked for by `--stream` (nothing written) | 1    |
//! | a stream with unpredictable held-out rows skipped                     | 0    |
//! | such a stream asked for by `--stream` (nothing written)               | 1    |
//! | no stream eligible (nothing written)                                  | 1    |
//! | an eligible stream fails while it is produced                         | 1    |

use super::failures::{SkipReason, SkippedStream};
use ir::observation::ObservationModel;

/// The streams one `camdl predict` covers, and the ones it leaves out.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StreamSelection {
    /// The eligible leaves, by name, in the model's order.
    eligible: Vec<String>,
    /// The leaves `--stream` named; empty when it was not given.
    requested: Vec<String>,
    /// Streams left out without failing the run.
    pub skipped: Vec<SkippedStream>,
}

impl StreamSelection {
    /// Whether the leaf `name` is produced.
    pub(crate) fn includes(&self, name: &str) -> bool {
        self.eligible.iter().any(|e| e == name)
    }

    /// Whether `--stream` named the leaf `name`, by its own name or its
    /// logical stream's.
    pub(crate) fn was_requested(&self, name: &str) -> bool {
        self.requested.iter().any(|r| r == name)
    }

    /// Leave out each eligible stream of `refused`, a stream whose held-out
    /// rows the free-forward prediction cannot all predict
    /// ([`held_out_refusal`]), with the reason: it is skipped with
    /// [`SkipReason::HeldOutRowsRefused`], and the streams left out are
    /// returned with their reasons for the caller to warn of. Refused
    /// outright, naming every such stream, when `--stream` asked for one, and
    /// when no eligible stream is left.
    pub(crate) fn refuse(&mut self, refused: Vec<(String, String)>) -> Result<Vec<(String, String)>, String> {
        let asked: Vec<String> = refused
            .iter()
            .filter(|(stream, _)| self.was_requested(stream))
            .map(|(stream, why)| {
                format!(
                    "--stream asked for stream `{stream}`, whose held-out rows the free-forward \
                     prediction cannot all predict: {why}"
                )
            })
            .collect();
        if !asked.is_empty() {
            return Err(format!("{}\nNothing was written.", asked.join("\n")));
        }
        for (stream, why) in &refused {
            self.eligible.retain(|e| e != stream);
            self.skipped.push(SkippedStream {
                stream: stream.clone(),
                reason: SkipReason::HeldOutRowsRefused { refusal: why.clone() },
            });
        }
        if self.eligible.is_empty() {
            let why: Vec<String> = self
                .skipped
                .iter()
                .map(|s| match &s.reason {
                    SkipReason::HeldOutRowsRefused { refusal } => format!("stream `{}`: {refusal}", s.stream),
                    _ => s.describe(),
                })
                .collect();
            return Err(format!("no observation stream can be predicted:\n  {}", why.join("\n  ")));
        }
        Ok(refused)
    }
}

/// Classify the model's observation leaves under the D76 contract.
///
/// `bound` says whether the fit bound data to a leaf's source. `requested` is
/// `--stream`, each entry a logical stream name (which selects all of its
/// leaves) or a leaf name. Refused outright, before anything is computed: a
/// requested name the model does not declare, a requested stream the fit
/// bound no data to (every such stream is named), and a selection with no
/// eligible stream.
pub(crate) fn select_streams(
    observations: &[ObservationModel],
    bound: impl Fn(&ObservationModel) -> bool,
    requested: &[String],
) -> Result<StreamSelection, String> {
    let matches = |o: &ObservationModel, r: &str| o.source == r || o.name == r;
    for r in requested {
        if !observations.iter().any(|o| matches(o, r)) {
            let mut declared: Vec<&str> = observations.iter().map(|o| o.source.as_str()).collect();
            declared.dedup();
            return Err(format!(
                "--stream {r:?} names no observation stream this model declares (it declares: {})",
                declared.join(", ")));
        }
    }
    let mut out = StreamSelection {
        eligible: Vec::new(),
        requested: Vec::new(),
        skipped: Vec::new(),
    };
    let mut unbound_asked: Vec<String> = Vec::new();
    for o in observations {
        let asked = requested.iter().any(|r| matches(o, r));
        if !requested.is_empty() && !asked {
            continue;
        }
        if asked {
            out.requested.push(o.name.clone());
        }
        match (bound(o), asked) {
            (true, _) => out.eligible.push(o.name.clone()),
            (false, false) => out.skipped.push(SkippedStream {
                stream: o.name.clone(),
                reason: SkipReason::NoBoundData,
            }),
            (false, true) => unbound_asked.push(format!(
                "--stream asked for stream `{}`, but the fit bound no data to its source '{}', \
                 so there are no observed rows to predict it from. Bind a file to '{}' in the \
                 fit's [data.observations] and re-run the fit, or drop it from --stream.",
                o.name, o.source, o.source)),
        }
    }
    if !unbound_asked.is_empty() {
        return Err(format!("{}\nNothing was written.", unbound_asked.join("\n")));
    }
    if out.eligible.is_empty() {
        let why: Vec<String> = out.skipped.iter().map(|s| s.describe()).collect();
        return Err(format!("no observation stream can be predicted:\n  {}", why.join("\n  ")));
    }
    Ok(out)
}

/// Why the free-forward prediction cannot predict every one of `rows`, the
/// held-out rows of the stream `obs` (a fixed point's rows after
/// `--holdout-after`, or a stored fit's held-out rows of its training file),
/// or `None` when it can. A row is predicted over what it measures, at the
/// design columns it holds, so two kinds of row have no valid prediction:
/// one that ends after `run_end` (`simulate { to }`), where the run is not
/// simulated, and one with no value of a design column the stream's
/// likelihood reads (`tested` in `binomial(n = tested)`), which would be
/// drawn at zero. Each such row is named by its time.
pub(crate) fn held_out_refusal(
    obs: &ObservationModel,
    rows: &[crate::fit::observed_rows::ObservedRow],
    run_end: f64,
) -> Option<String> {
    use crate::quantile::fmt_time;
    let at = |rows: &[&crate::fit::observed_rows::ObservedRow]| {
        rows.iter().map(|r| format!("t = {}", fmt_time(r.label))).collect::<Vec<_>>().join(", ")
    };
    let mut why = Vec::new();
    let late: Vec<_> = rows.iter().filter(|r| ends_after(r, run_end)).collect();
    if !late.is_empty() {
        why.push(format!(
            "its held-out row(s) at {} end after the end of the run, t = {} (`simulate {{ to }}`), which is not \
             simulated; extend `simulate {{ to }}` past them to predict them, or drop them from the file",
            at(&late),
            fmt_time(run_end)
        ));
    }
    for column in sim::inference::multi_stream_obs::aux_refs_in_likelihood(&obs.likelihood) {
        let missing: Vec<_> = rows.iter().filter(|r| !r.design.iter().any(|(k, _)| *k == column)).collect();
        if !missing.is_empty() {
            why.push(format!(
                "its held-out row(s) at {} have no value of `{column}`, which its likelihood reads, so there is \
                 no value to draw their predictions at",
                at(&missing)
            ));
        }
    }
    (!why.is_empty()).then(|| why.join("; "))
}

/// `rows`, a stored fit's held-out rows of the stream `obs` after the rows
/// the prediction is bound (the last of them `last_bound`), divided into the
/// longest prefix the free-forward prediction can predict and the rows it
/// leaves out, with why. A row is left out when it does not end after the
/// row before it (the rows `--data` supplied are not the fit's file), or
/// when [`held_out_refusal`] refuses it; every row after the first such row
/// is left out with it, since a stream's predicted rows follow one another
/// in file order and are matched to their outcomes by position. The rows
/// left out come with what would make them predictable ([`Remedy`]).
pub(crate) fn predictable_prefix(
    obs: &ObservationModel,
    last_bound: Option<&crate::fit::observed_rows::ObservedRow>,
    mut rows: Vec<crate::fit::observed_rows::ObservedRow>,
    run_end: f64,
) -> (Vec<crate::fit::observed_rows::ObservedRow>, Option<(super::failures::OmittedRows, Remedy)>) {
    let mut end = last_bound.map(|r| r.measures.end());
    let mut first_bad: Option<usize> = None;
    let mut out_of_order = false;
    for (i, r) in rows.iter().enumerate() {
        if end.is_some_and(|e| r.measures.end() <= e + sim::time::TIME_TIE_EPS) {
            (first_bad, out_of_order) = (Some(i), true);
            break;
        }
        if held_out_refusal(obs, std::slice::from_ref(r), run_end).is_some() {
            first_bad = Some(i);
            break;
        }
        end = Some(r.measures.end());
    }
    let Some(i) = first_bad else { return (rows, None) };
    let omitted = rows.split_off(i);
    let mut reason = match (out_of_order, held_out_refusal(obs, &omitted, run_end)) {
        (false, Some(why)) => why,
        _ => format!(
            "its held-out row at t = {} does not end after the row before it, so the held-out rows the fit \
             recorded do not follow the rows --data supplies",
            crate::quantile::fmt_time(omitted[0].label)
        ),
    };
    if out_of_order || omitted.iter().any(|r| held_out_refusal(obs, std::slice::from_ref(r), run_end).is_none()) {
        reason.push_str("; every held-out row after the first of these is left out with it");
    }
    let remedy = match omitted.iter().any(|r| ends_after(r, run_end)) {
        true => Remedy::ExtendRun,
        false => Remedy::SupplyFile,
    };
    let times = omitted.iter().map(|r| r.label).collect();
    (rows, Some((super::failures::OmittedRows { stream: obs.name.clone(), times, reason }, remedy)))
}

/// Whether `row` ends after `run_end`, the end of the run.
pub(crate) fn ends_after(row: &crate::fit::observed_rows::ObservedRow, run_end: f64) -> bool {
    row.measures.end() > run_end + sim::time::TIME_TIE_EPS
}

/// What would make the held-out rows a free-forward prediction leaves out
/// predictable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Remedy {
    /// Some row ends after the end of the run, which no file can change: a
    /// prediction reads rows only within the run.
    ExtendRun,
    /// The rows need the file the fit was given: the stored problem keeps
    /// no design column of its held-out rows, and a prediction given rows
    /// that do not follow the supplied ones reads the fit's own.
    SupplyFile,
}

impl Remedy {
    /// The sentence a warning about the rows of the stream bound to
    /// `source` adds to their reason, which for a row after the end of the
    /// run already names its remedy.
    pub(crate) fn sentence(self, source: &str) -> Option<String> {
        match self {
            Remedy::ExtendRun => None,
            Remedy::SupplyFile => {
                Some(format!("Give the rows with --data {source}=FILE, the file the fit was given, to predict them"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ir::observation::*;

    fn leaf(name: &str, source: &str) -> ObservationModel {
        ObservationModel {
            name: name.into(),
            source: source.into(),
            columns: vec![
                ObsColumn { name: "time".into(), role: ColumnRole::Time },
                ObsColumn { name: source.into(), role: ColumnRole::Value(ir::parameter::ParamKind::Count) },
            ],
            scored: source.into(),
            emit_schedule: None,
            stratum: vec![],
            covers: Some(Covers::Until { offset: 0.0, span: 1.0 }),
            projection: Projection::CumulativeFlow("infection".into()),
            projection_state_grad: Default::default(),
            projection_flow_grad: Default::default(),
            likelihood: Likelihood::Poisson(PoissonLikelihood {
                rate: ir::Diffable::new(ir::expr::Expr::Projected(ir::expr::ProjectedExpr { projected: () })),
            }),
        }
    }

    fn model() -> Vec<ObservationModel> {
        vec![leaf("daily", "daily"), leaf("weekly", "weekly")]
    }

    fn daily_only(o: &ObservationModel) -> bool {
        o.source == "daily"
    }

    fn names(v: &[String]) -> Vec<&str> {
        v.iter().map(String::as_str).collect()
    }

    /// Row 2 of the D76 table: an unbound stream nobody asked for is skipped
    /// with `no_bound_data`, not refused, and nothing fails.
    #[test]
    fn an_unbound_stream_not_asked_for_is_skipped() {
        let s = select_streams(&model(), daily_only, &[]).unwrap();
        assert_eq!(names(&s.eligible), ["daily"]);
        assert_eq!(s.skipped, vec![SkippedStream { stream: "weekly".into(), reason: SkipReason::NoBoundData }]);
    }

    /// Row 4: two streams asked for, one with no data: the request is
    /// refused, naming the unbound stream, whatever the mode.
    #[test]
    fn an_unbound_stream_asked_for_beside_a_bound_one_refuses_the_request() {
        let req = ["daily".to_string(), "weekly".to_string()];
        let err = select_streams(&model(), daily_only, &req).unwrap_err();
        assert!(err.starts_with("--stream asked for stream `weekly`, but the fit bound no data")
            && err.ends_with("Nothing was written."), "{err}");
        let s = select_streams(&model(), |_| true, &req).unwrap();
        assert!(s.was_requested("weekly") && s.was_requested("daily"));
    }

    /// Rows 3 and 5: with no eligible stream left, the selection is refused,
    /// naming why each stream is out.
    #[test]
    fn d76_row5_no_eligible_stream_is_refused() {
        let err = select_streams(&model(), daily_only, &["weekly".to_string()]).unwrap_err();
        assert!(err.contains("stream `weekly`") && err.contains("bound no data"), "{err}");
        let err = select_streams(&model(), |_| false, &[]).unwrap_err();
        assert!(err.contains("skipped stream `daily` (no_bound_data)"), "{err}");
        assert!(err.contains("skipped stream `weekly` (no_bound_data)"), "{err}");
    }

    /// A logical name selects every leaf of its stream; a name the model does
    /// not declare is refused, naming the streams it does.
    #[test]
    fn a_logical_name_selects_its_leaves_and_an_unknown_name_is_refused() {
        let obs = vec![leaf("cases_a", "cases"), leaf("cases_b", "cases"), leaf("deaths", "deaths")];
        let s = select_streams(&obs, |_| true, &["cases".to_string()]).unwrap();
        assert_eq!(names(&s.eligible), ["cases_a", "cases_b"]);
        let err = select_streams(&obs, |_| true, &["hosp".to_string()]).unwrap_err();
        assert!(err.contains("\"hosp\"") && err.contains("cases, deaths"), "{err}");
    }
}
