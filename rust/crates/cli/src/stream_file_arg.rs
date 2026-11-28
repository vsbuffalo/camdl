//! A `STREAM=FILE` argument, as `camdl score --data` and `--data-held-out`
//! take it, and the bound stream source its name stands for.

use std::collections::BTreeMap;

/// One `STREAM=FILE` argument as typed: the name before its first `=` and the
/// path after it. The name is a stream source or the name of an observation
/// block that reads one ([`bound_source`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StreamFileArg<'a> {
    pub name: &'a str,
    pub path: &'a str,
}

impl<'a> StreamFileArg<'a> {
    /// `spec` split at its first `=`; `None` when it has none.
    pub(crate) fn split(spec: &'a str) -> Option<Self> {
        spec.split_once('=').map(|(name, path)| StreamFileArg { name, path })
    }

    /// `spec` split at its first `=`. A `spec` without one is refused with a
    /// message naming `flag`, the option it was given to.
    pub(crate) fn parse(flag: &str, spec: &'a str) -> Result<Self, String> {
        Self::split(spec).ok_or_else(|| format!("{flag} {spec:?}: expected STREAM=FILE"))
    }
}

/// The key of `bound`, a map by stream source, that `name` stands for: `name`
/// itself when it is a key, otherwise the source of `model`'s observation
/// block called `name` when that source is a key. `None` when it is neither.
pub(crate) fn bound_source<'b, V>(model: &ir::Model, bound: &'b BTreeMap<String, V>, name: &str) -> Option<&'b String> {
    bound.get_key_value(name).map(|(s, _)| s).or_else(|| {
        let source = model.observations.iter().find(|o| o.name == name)?.source.as_str();
        bound.get_key_value(source).map(|(s, _)| s)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spec_splits_at_its_first_equals_sign() {
        assert_eq!(
            StreamFileArg::parse("--data", "cases=a=b.tsv"),
            Ok(StreamFileArg { name: "cases", path: "a=b.tsv" })
        );
        assert_eq!(StreamFileArg::split("cases"), None);
        assert_eq!(
            StreamFileArg::parse("--data-held-out", "cases.tsv"),
            Err("--data-held-out \"cases.tsv\": expected STREAM=FILE".to_string())
        );
    }

    /// A source is found by its own name, or by the name of a block that reads
    /// it; a block whose source is not bound names nothing.
    #[test]
    fn a_name_stands_for_a_source_or_a_block_that_reads_one() {
        use ir::observation::*;
        let block = |name: &str, source: &str| ObservationModel {
            name: name.into(),
            source: source.into(),
            columns: vec![],
            scored: name.into(),
            emit_schedule: None,
            stratum: vec![],
            covers: None,
            projection: Projection::CumulativeFlow("infection".into()),
            projection_state_grad: Default::default(),
            likelihood: Likelihood::Poisson(PoissonLikelihood {
                rate: ir::Diffable::new(ir::expr::Expr::Projected(ir::expr::ProjectedExpr { projected: () })),
            }),
        };
        let mut model = crate::test_support::tiny_model();
        model.observations = vec![block("hosp_adults", "hosp"), block("deaths", "deaths")];
        let bound = BTreeMap::from([("hosp".to_string(), ()), ("cases".to_string(), ())]);
        assert_eq!(bound_source(&model, &bound, "hosp").map(String::as_str), Some("hosp"));
        assert_eq!(bound_source(&model, &bound, "cases").map(String::as_str), Some("cases"));
        assert_eq!(bound_source(&model, &bound, "hosp_adults").map(String::as_str), Some("hosp"));
        assert_eq!(bound_source(&model, &bound, "deaths"), None);
        assert_eq!(bound_source(&model, &bound, "survey"), None);
    }
}
