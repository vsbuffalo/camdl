//! The labels a prediction and every score of it carry when an input it read
//! was observed after the forecast origin. `forecast.json` and `score.json`
//! write them, and `camdl compare` reads them back to keep a labelled score
//! from being differenced against an unlabelled one, so the strings have one
//! definition, here.

/// A forecast that read a data-table forcing stated `realised`
/// (`--covariate FORCING=realised`).
pub(crate) const REALISED_COVARIATES: &str = "conditional on covariates observed after the origin";

/// A forecast that read a design file stated `realised`
/// (`--design-provenance SOURCE=realised`).
pub(crate) const REALISED_DESIGN: &str = "conditional on design values observed after the origin";

/// The labels of a forecast whose options record `forecast` (the `forecast`
/// member of a prediction's resolved options, [`crate::fit::predict::ForecastKey`]
/// as its encoding writes it), in a fixed order: `forecast.json` writes them,
/// and every score of the forecast copies them from the stored options.
pub(crate) fn of_forecast(forecast: &serde_json::Value) -> Vec<&'static str> {
    let realised = |member: &str| {
        forecast[member].as_object().is_some_and(|m| m.values().any(|v| v == "realised"))
    };
    let mut labels = Vec::new();
    if realised("covariates") {
        labels.push(REALISED_COVARIATES);
    }
    if realised("design") {
        labels.push(REALISED_DESIGN);
    }
    labels
}

/// Whether a manifest's `labels` array holds `label`.
pub(crate) fn carries(manifest: &serde_json::Value, label: &str) -> bool {
    manifest["labels"].as_array().is_some_and(|l| l.iter().any(|x| x == label))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A forecast is labelled for each kind of input it stated `realised`, and
    /// for nothing else.
    #[test]
    fn a_forecasts_labels_follow_its_realised_inputs() {
        let none = serde_json::json!({ "targets": "ab", "covariates": { "pop": "hold" }, "design": { "survey": "prospective" } });
        assert!(of_forecast(&none).is_empty());
        let both = serde_json::json!({ "covariates": { "pop": "realised" }, "design": { "survey": "realised" } });
        assert_eq!(of_forecast(&both), vec![REALISED_COVARIATES, REALISED_DESIGN]);
        assert_eq!(of_forecast(&serde_json::Value::Null), Vec::<&str>::new());
    }

    /// A manifest whose `labels` holds the label carries it; one without it,
    /// or with no `labels`, does not.
    #[test]
    fn a_manifest_carries_the_labels_it_lists() {
        let labelled = serde_json::json!({ "labels": ["held out as declared, not verified", REALISED_COVARIATES] });
        assert!(carries(&labelled, REALISED_COVARIATES));
        assert!(!carries(&serde_json::json!({ "labels": [] }), REALISED_COVARIATES));
        assert!(!carries(&serde_json::json!({}), REALISED_COVARIATES));
    }
}
