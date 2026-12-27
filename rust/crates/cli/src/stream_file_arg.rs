//! A `STREAM=FILE` argument, as `camdl score --data` and `--data-held-out`
//! take it, the bound stream source its name stands for, and a held-out
//! file completed into the whole file it continues.

use std::collections::BTreeMap;
use std::path::Path;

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

/// Each held-out file `held_out` (`STREAM=FILE`, `--data-held-out`) of a
/// bound stream source, written into `dir` as the whole file it completes and
/// returned as a `STREAM=FILE` of that file: the stored training lines of the
/// source (`training`, a file per source), then the held-out file's lines
/// after its header, beside the path of the held-out file it completes. The
/// training lines are a stored fit's, or a fixed point's data through
/// `--holdout-after`. Refused: a stream named by both `--data` (`whole`) and
/// `--data-held-out`; a header that differs from the training file's; and a
/// held-out row of a stream that ends at or before that stream's last
/// training row, naming the first.
#[expect(clippy::disallowed_methods, reason = "reads each `--data-held-out` file, declared `#[input(identity)]` on `ScoreArgs`, on compare's arguments and on `PosteriorFlags`, and the stored training lines a scratch copy holds, to complete it into the whole file it continues")]
pub(crate) fn complete_held_out(
    model_ir: &Path,
    config_dt: f64,
    training: &BTreeMap<String, String>,
    whole: &[String],
    held_out: &[String],
    skip_unbound: bool,
    dir: &Path,
) -> Result<Vec<(String, String)>, String> {
    let (model, _) = crate::util::load_ir(&model_ir.to_string_lossy())?;
    let dt = crate::dt_rule::resolved_dt(model.simulation.dt, config_dt);
    let opts = crate::caltime_load::TimeOpts {
        origin: model.origin.as_deref(),
        time_unit: &model.time_unit,
        dt,
        t_start: model.simulation.t_start,
        format: crate::caltime_load::TimeFormat::Auto,
    };
    let source_of = |name: &str| bound_source(&model, training, name).cloned();
    let whole_sources: Vec<String> =
        whole.iter().filter_map(|spec| StreamFileArg::split(spec).and_then(|a| source_of(a.name))).collect();
    let mut out = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for spec in held_out {
        let StreamFileArg { name, path } = StreamFileArg::parse("--data-held-out", spec)?;
        let Some(source) = source_of(name) else {
            if skip_unbound {
                continue;
            }
            return Err(format!(
                "--data-held-out {name}=…: no stream source `{name}` is bound; the bound sources are {}",
                training.keys().map(|s| format!("`{s}`")).collect::<Vec<_>>().join(", ")
            ));
        };
        if whole_sources.contains(&source) {
            return Err(format!(
                "--data and --data-held-out both give the rows of stream `{source}`: --data is a whole file, \
                 beginning with the stream's training rows, and --data-held-out the rows after the training rows \
                 alone; give one"
            ));
        }
        if seen.contains(&source) {
            return Err(format!("--data-held-out names stream `{source}` twice"));
        }
        seen.push(source.clone());
        let held = std::fs::read(path).map_err(|e| format!("--data-held-out {spec}: cannot read {path}: {e}"))?;
        let base = std::fs::read(&training[&source]).map_err(|e| format!("the training rows of `{source}`: {e}"))?;
        let header = |b: &[u8]| -> Vec<u8> {
            b.split(|c| *c == b'\n').next().unwrap_or_default().strip_suffix(b"\r").map(<[u8]>::to_vec).unwrap_or_else(|| b.split(|c| *c == b'\n').next().unwrap_or_default().to_vec())
        };
        if header(&held) != header(&base) {
            return Err(format!(
                "--data-held-out {spec}: its header is `{}`, and the stream's training file has `{}`; a held-out \
                 file has the columns of the stream's data file",
                String::from_utf8_lossy(&header(&held)),
                String::from_utf8_lossy(&header(&base))
            ));
        }
        // Every held-out row ends after the stream's last training row.
        for o in model.observations.iter().filter(|o| o.source == source) {
            let siblings: Vec<&ir::observation::ObservationModel> =
                model.observations.iter().filter(|x| x.source == o.source).collect();
            let before = crate::fit::runner::load_observations(&training[&source], o, &siblings, &opts)?;
            let after = crate::fit::runner::load_observations(path, o, &siblings, &opts)
                .map_err(|e| format!("--data-held-out {spec}: {e}"))?;
            let Some(last) = before.last().map(|r| r.measures.end()) else { continue };
            if let Some((i, r)) =
                after.iter().enumerate().find(|(_, r)| r.measures.end() <= last + sim::time::TIME_TIE_EPS)
            {
                return Err(format!(
                    "--data-held-out {spec}: row {} of '{}' (time {}) ends at t = {}, at or before the stream's last \
                     training row (t = {}); a held-out file holds only the rows after the training rows",
                    i + 1,
                    o.name,
                    crate::quantile::fmt_time(r.label),
                    crate::quantile::fmt_time(r.measures.end()),
                    crate::quantile::fmt_time(last)
                ));
            }
        }
        let mut bytes = base.clone();
        if !bytes.ends_with(b"\n") {
            bytes.push(b'\n');
        }
        let body = held.splitn(2, |c| *c == b'\n').nth(1).unwrap_or_default();
        bytes.extend_from_slice(body);
        let ext = Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or("tsv");
        let completed = dir.join(format!("{source}.{ext}"));
        std::fs::write(&completed, bytes).map_err(|e| format!("cannot write {}: {e}", completed.display()))?;
        out.push((format!("{source}={}", completed.display()), path.to_string()));
    }
    Ok(out)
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
            projection_flow_grad: Default::default(),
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
