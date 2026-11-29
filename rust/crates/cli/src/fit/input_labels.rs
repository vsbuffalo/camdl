//! The labels a prediction and every score of it carry when an input it read
//! was observed after the forecast origin. `forecast.json` and `score.json`
//! write them, and `camdl compare` reads them back to keep a labelled score
//! from being differenced against an unlabelled one, so the strings have one
//! definition, here.

/// A forecast that read a data-table forcing stated `realised`
/// (`--covariate FORCING=realised`).
pub(crate) const REALISED_COVARIATES: &str = "conditional on covariates observed after the origin";

/// Whether a manifest's `labels` array holds `label`.
pub(crate) fn carries(manifest: &serde_json::Value, label: &str) -> bool {
    manifest["labels"].as_array().is_some_and(|l| l.iter().any(|x| x == label))
}

#[cfg(test)]
mod tests {
    use super::*;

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
