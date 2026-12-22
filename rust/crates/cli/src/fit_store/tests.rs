use super::*;
use store::{Begin, Given, Identity, Reuse, RunInfo, StoreRequest};

/// Two daily incidence streams of one SIR, which one wide file can carry.
const MODEL: &str = r#"
time_unit = 'days
compartments { S, I, R }
parameters {
  beta  : rate         in [0.05, 1.0]  ~ log_normal(mu = -1.0, sigma = 0.5)
  gamma : rate         in [0.01, 0.5]  ~ log_normal(mu = -2.0, sigma = 0.5)
  N0    : count
  I0    : count
  rho   : probability  in [0.05, 0.95]
}
let N = S + I + R
transitions {
  infection : S --> I  @ beta * S * I / N
  recovery  : I --> R  @ gamma * I
}
init { S = N0 - I0  I = I0 }
observations {
  cases {
    columns       { time : time, cases : count }
    covers        = closing_at(time, 1 'days)
    projected     = incidence(infection)
    emit_schedule = every 1 'days
    cases ~ poisson(rate = rho * projected)
  }
  recoveries {
    columns       { time : time, recoveries : count }
    covers        = closing_at(time, 1 'days)
    projected     = incidence(recovery)
    emit_schedule = every 1 'days
    recoveries ~ poisson(rate = projected)
  }
}
simulate { from = 0 'days  to = 20 'days }
"#;

/// Twenty days of both streams in one table, a hole in each.
fn wide() -> String {
    let mut s = String::from("time\tcases\trecoveries\n");
    for d in 1..=20 {
        let cases = if d == 4 { "NA".to_string() } else { (d * 3).to_string() };
        let rec = if d == 15 { "NA".to_string() } else { (d * 2).to_string() };
        s.push_str(&format!("{d}\t{cases}\t{rec}\n"));
    }
    s
}

const METHOD: &str = "[method]\nalgorithm = \"if2\"\nbackend = \"chain_binomial\"\nchains = 1\nparticles = 50\n\
                      iterations = 2\ncooling = 0.7\nstarts = \"from_prior\"\n";

/// A fit file over `data` (the body of `[data]`), with IF2's perturbation SD
/// `sd` for beta.
fn fit_toml(data: &str, sd: f64) -> String {
    fit_toml_with(data, "start = 0.4", &format!("beta = {sd}"))
}

/// A fit file over `data`, with `beta_extra` in beta's `[estimate]` entry and
/// `perturbation` the body of `[method.perturbation]`.
fn fit_toml_with(data: &str, beta_extra: &str, perturbation: &str) -> String {
    format!(
        "[model]\ncamdl = \"model.camdl\"\n[data]\n{data}\n[estimate]\n\
         beta = {{ bounds = [0.1, 0.9], {beta_extra} }}\n\
         gamma = {{ bounds = [0.01, 0.5], prior = {{ uniform = {{}} }} }}\n\
         [fixed]\nN0 = 1000\nI0 = 5\nrho = 0.5\n{METHOD}[method.perturbation]\n{perturbation}\n"
    )
}

struct Fixture {
    dir: tempfile::TempDir,
    model: ir::Model,
}

/// `src` compiled by the camdlc this checkout built, in a directory that
/// holds the wide table.
fn compiled(src: &str) -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("model.camdl"), src).unwrap();
    std::fs::write(dir.path().join("wide.tsv"), wide()).unwrap();
    let camdlc = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../ocaml/_build/default/bin/camdlc.exe");
    assert!(camdlc.exists(), "camdlc missing at {}: run `make build-ocaml`", camdlc.display());
    let out = std::process::Command::new(&camdlc).arg(dir.path().join("model.camdl")).output().unwrap();
    assert!(out.status.success(), "camdlc: {}", String::from_utf8_lossy(&out.stderr));
    let ir_path = dir.path().join("model.ir.json");
    std::fs::write(&ir_path, &out.stdout).unwrap();
    let model = crate::util::load_ir(ir_path.to_str().unwrap()).unwrap().0;
    Fixture { dir, model }
}

fn fixture() -> Fixture {
    compiled(MODEL)
}

impl Fixture {
    fn config(&self, text: &str) -> FitConfig {
        let path = self.dir.path().join("fit.toml");
        std::fs::write(&path, text).unwrap();
        FitConfig::parse_anchored_at(text, &path, &path).unwrap()
    }
}

struct Opened {
    _root: tempfile::TempDir,
    store: Store,
    info: RunInfo,
}

fn open() -> Opened {
    let root = tempfile::tempdir().unwrap();
    let store = Store::open(
        &root.path().join("camdl-store"),
        crate::camdl_store::ambient(),
        crate::camdl_store::camdl_top_level(),
        crate::camdl_store::camdl_kinds(),
    )
    .unwrap();
    let info = RunInfo::new(&Given::default(), &(), &StoreRequest::default()).unwrap();
    Opened { _root: root, store, info }
}

fn model_dep(o: &Opened, model: &ir::Model) -> Dep<CompiledModel> {
    let envelope = ir::IrEnvelope::wrap(model.clone(), None, declared::DeclaredSection::not_recorded());
    let parts = crate::camdl_store::CompiledParts::split(
        envelope,
        "model".into(),
        crate::camdl_store::SourceText { bytes: MODEL.as_bytes(), path: Path::new("model.camdl"), rendered: crate::camdl_store::Rendered::nothing() },
    )
    .unwrap();
    crate::camdl_store::put_compiled(&o.store, &o.info, parts.model, parts.source, &parts.attributes, &parts.provenance).unwrap()
}

fn try_resolved(fx: &Fixture, o: &Opened, config: &FitConfig) -> Result<ResolvedProblem, String> {
    try_resolved_as(fx, o, config, DataOrigin::Files)
}

fn try_resolved_as(fx: &Fixture, o: &Opened, config: &FitConfig, origin: DataOrigin) -> Result<ResolvedProblem, String> {
    resolve_problem(
        &config.problem,
        &fx.model,
        model_dep(o, &fx.model),
        ModelSourceFile { bytes: MODEL.as_bytes().to_vec(), camdl: true },
        origin,
    )
}

/// A problem posed on the data files `config` names.
fn real_data(fx: &Fixture, o: &Opened, config: &FitConfig) -> ResolvedProblem {
    try_resolved(fx, o, config).unwrap()
}

fn resolved(fx: &Fixture, o: &Opened, config: &FitConfig) -> ResolvedProblem {
    try_resolved(fx, o, config).unwrap()
}

fn store_problem(o: &Opened, problem: &ResolvedProblem) -> Stored<FitProblem> {
    let attributes = ProblemAttributes { model: "model".into(), sweep_point: None };
    match crate::camdl_store::begin::<FitProblem>(&o.store, &problem.identity, &attributes, &o.info, Reuse::IfCompleted, problem_files(problem)).unwrap() {
        Begin::Claimed(mut run) => {
            write_problem(&mut run, problem).unwrap();
            run.finish().unwrap()
        }
        Begin::Reused(stored) => stored,
        Begin::Busy(_) => panic!("busy"),
    }
}

/// The run `fit run` keys for `config` on `problem`, as `fit_command` builds
/// it: the steps resolved from `model`'s domains, then the method and starts.
fn run_identity(model: &ir::Model, problem: &Stored<FitProblem>, config: &FitConfig) -> (FitRunIdentity, RunAttributes) {
    let method = config.inference.method.as_ref().unwrap();
    let steps = crate::fit::steps::resolve_for(method, &config.problem, model).unwrap();
    let (settings, length) = MethodIdentity::of(method, &steps, &model.reparameterizations).unwrap();
    let attributes = RunAttributes { method: method.algorithm.method_name().to_string(), seed: 1 };
    let chain = ChainIdentity {
        problem: problem.dep_all(),
        method: settings,
        jacobian_model: None,
        seed: ProcessSeed { seed: 1 },
        starts: StartSource::of(method, &config.problem.estimate, model, StartInput::None).unwrap(),
    };
    (FitRunIdentity { chain, length, resumed_from: None }, attributes)
}

fn store_run(o: &Opened, model: &ir::Model, problem: &Stored<FitProblem>, config: &FitConfig) -> Stored<FitRun> {
    let (id, attributes) = run_identity(model, problem, config);
    match crate::camdl_store::begin::<FitRun>(&o.store, &id, &attributes, &o.info, Reuse::IfCompleted, [crate::result_files::fit_run::FitRunFile::Common(crate::result_files::fit_run::CommonFile::Method)]).unwrap() {
        Begin::Claimed(mut run) => {
            write_method(&mut run, config.inference.method.as_ref().unwrap()).unwrap();
            run.finish().unwrap()
        }
        _ => panic!("the run is new"),
    }
}

/// Each stream's rows as `problem` binds them, cut to the first `prefix`
/// rows of each when given.
fn bound_rows(model: &ir::Model, problem: &Problem, prefix: Option<&TrainingPartitionRecord>) -> BTreeMap<String, String> {
    let data = problem.data.as_ref().unwrap();
    let bindings = crate::fit::stream_bindings::StreamBindings::resolve(model, data).unwrap();
    let opts = time_opts(model, 1.0);
    bindings
        .leaves()
        .map(|(leaf, source)| {
            let obs = model.observations.iter().find(|o| o.name == leaf).unwrap();
            let siblings: Vec<_> = model.observations.iter().filter(|o| o.source == source).collect();
            let mut rows =
                crate::fit::runner::load_observations(&bindings.training_by_source()[source], obs, &siblings, &opts)
                    .unwrap();
            if let Some(p) = prefix {
                rows.truncate(p.streams.iter().find(|s| s.stream == leaf).unwrap().rows);
            }
            (leaf.to_string(), format!("{rows:?}"))
        })
        .collect()
}

/// A wide table bound to every stream is stored once per source it is bound
/// to, cut to the training lines, and the rebuilt problem binds each stream to
/// exactly the rows it trained on: the same rows, holes and positions
/// included, as the wide table cut by the partition.
/// Two model files that differ only in a `#'` doc line compile to one model
/// part, and each reader of the stored model is given the documentation of
/// the file its invocation compiled, not of the file that was stored first.
/// An id names the latest invocation; a label names its own.
#[test]
fn a_reader_is_given_the_documentation_of_its_own_model_file() {
    let documented = |doc: &str| MODEL.replacen("  beta  : rate", &format!("  #' {doc}\n  beta  : rate"), 1);
    let o = open();
    let mut deps = Vec::new();
    for (label, doc) in [("first", "the first doc"), ("second", "the second doc")] {
        let src = documented(doc);
        let fx = compiled(&src);
        let ir = std::fs::read_to_string(fx.dir.path().join("model.ir.json")).unwrap();
        let envelope = ir::envelope_from_str(&ir).unwrap();
        let parts = crate::camdl_store::CompiledParts::split(
            envelope,
            "model".into(),
            crate::camdl_store::SourceText {
                bytes: src.as_bytes(),
                path: Path::new("model.camdl"),
                rendered: crate::camdl_store::Rendered::nothing(),
            },
        )
        .unwrap();
        let info = RunInfo::new(&Given::default(), &(), &StoreRequest::new(Some(label), false, None).unwrap()).unwrap();
        deps.push(
            crate::camdl_store::put_compiled(&o.store, &info, parts.model, parts.source, &parts.attributes, &parts.provenance)
                .unwrap(),
        );
        info.finish(&o.store).unwrap();
    }
    assert_eq!(deps[0].id(), deps[1].id(), "a doc comment does not change the compiled model");
    let doc = |handle: Handle| {
        let mut envelope = stored_envelope(&o.store, &deps[0], "model").unwrap();
        crate::camdl_store::shown_for(&o.store, &handle, deps[0].id().key()).unwrap().restore(&handle, &mut envelope);
        envelope.docs.parameters["beta"].text.clone().unwrap()
    };
    assert_eq!(doc(Handle::IdPrefix(deps[0].id().key().to_hex())), "the second doc");
    assert_eq!(doc(Handle::Label { name: "first".into(), back: 0 }), "the first doc");
    assert_eq!(doc(Handle::Label { name: "second".into(), back: 0 }), "the second doc");
}

#[test]
fn a_wide_table_stored_per_stream_binds_identical_rows() {
    let fx = fixture();
    let o = open();
    for data in ["file = \"wide.tsv\"\nholdout_after = 10", "file = \"wide.tsv\""] {
        let config = fx.config(&fit_toml(data, 0.02));
        let problem = resolved(&fx, &o, &config);
        let stored = store_problem(&o, &problem);
        let fit = read_fit(&o.store, &Handle::IdPrefix(stored.id().key().to_hex())).unwrap();
        let rd = fit.config.problem.data.as_ref().unwrap();
        assert!(rd.file.is_none() && rd.holdout_after.is_none() && rd.holdout.is_none(), "{data}");
        assert_eq!(rd.observations.keys().collect::<Vec<_>>(), ["cases", "recoveries"], "{data}");
        let scratch = tempfile::tempdir().unwrap();
        let rebuilt = fit.bind_in(scratch.path()).unwrap();
        let original = bound_rows(&fx.model, &config.problem, Some(&fit.partition));
        assert_eq!(bound_rows(&fx.model, &rebuilt, None), original, "{data}");
        let cases = String::from_utf8(fit.training[0].1.bytes.clone()).unwrap();
        if data.contains("holdout_after") {
            assert_eq!(original["cases"].matches("position").count(), 10, "ten training rows");
            assert_eq!(cases.lines().count(), 11, "the header and the ten training lines: {cases}");
        } else {
            assert_eq!(cases, wide(), "with nothing held out the stored file is the source's bytes");
        }
    }
}

/// A long-form file sorted by stratum rather than by time: each stratum
/// trains on its first rows, which are not the file's first lines. The stored
/// file keeps each stratum's training lines, and binds each stratum to
/// exactly its training rows.
#[test]
fn a_long_form_file_sorted_by_stratum_binds_identical_rows() {
    let ir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../ocaml/golden/sir_two_patch_long_obs.ir.json");
    let model = crate::util::load_ir(ir.to_str().unwrap()).unwrap().0;
    let dir = tempfile::tempdir().unwrap();
    let mut long = String::from("time\tpatch\tcases\n");
    for patch in ["urban", "rural"] {
        for (i, t) in [7, 14, 21, 28].iter().enumerate() {
            long.push_str(&format!("{t}\t{patch}\t{}\n", 10 + i));
        }
    }
    std::fs::write(dir.path().join("long.tsv"), &long).unwrap();
    let fx = Fixture { dir, model };
    let config = fx.config(
        "[model]\ncamdl = \"model.camdl\"\n[data]\nholdout_after = 14\n[data.observations]\ncases = \"long.tsv\"\n\
         [estimate]\nbeta = { bounds = [0.01, 0.5] }\n[fixed]\ngamma = 0.1\nrho = 0.6\nk = 5.0\n",
    );
    let o = open();
    let stored = store_problem(&o, &resolved(&fx, &o, &config));
    let fit = read_fit(&o.store, &Handle::IdPrefix(stored.id().key().to_hex())).unwrap();
    assert!(fit.partition.streams.iter().all(|p| p.rows == 2), "each stratum trains on two rows");
    let kept = String::from_utf8(fit.training[0].1.bytes.clone()).unwrap();
    assert_eq!(kept, "time\tpatch\tcases\n7\turban\t10\n14\turban\t11\n7\trural\t10\n14\trural\t11\n");
    let scratch = tempfile::tempdir().unwrap();
    let rebuilt = fit.bind_in(scratch.path()).unwrap();
    assert_eq!(bound_rows(&fx.model, &rebuilt, None), bound_rows(&fx.model, &config.problem, Some(&fit.partition)));
}

/// Streams that read one source but train on different numbers of its lines
/// cannot be stored with only training rows: here `recoveries` reads source
/// `cases` and measures the day that opens at its time, so its row at the
/// cutoff is held out while `cases`'s row on that line trains. The problem is
/// refused, naming it. Two sources bound to one file are stored apart and
/// are not refused.
#[test]
fn streams_of_one_file_training_on_different_lines_are_refused() {
    let opening = MODEL.replace(
        "covers        = closing_at(time, 1 'days)\n    projected     = incidence(recovery)",
        "covers        = starting_on(time, 1 'days)\n    projected     = incidence(recovery)",
    );
    assert_ne!(opening, MODEL);
    let o = open();
    let apart = compiled(&opening);
    let config = apart.config(&fit_toml("file = \"wide.tsv\"\nholdout_after = 10", 0.02));
    let stored = store_problem(&o, &resolved(&apart, &o, &config));
    let fit = read_fit(&o.store, &Handle::IdPrefix(stored.id().key().to_hex())).unwrap();
    let rows: Vec<usize> = fit.partition.streams.iter().map(|p| p.rows).collect();
    assert_eq!(rows, [10, 9], "the two streams train on different numbers of rows");
    let fx = compiled(&opening.replace("  recoveries {", "  recoveries from cases {"));
    let o = open();
    let config = fx.config(&fit_toml("file = \"wide.tsv\"\nholdout_after = 10", 0.02));
    let err = try_resolved(&fx, &o, &config).err().expect("refused");
    assert!(err.contains("train on different numbers of its lines") && err.contains("'recoveries'"), "{err}");
}

/// The held-out rows are stored as dates without values: the file, the
/// position, the label and the period of each row past the cutoff.
#[test]
fn held_out_rows_are_stored_without_their_values() {
    let fx = fixture();
    let o = open();
    let config = fx.config(&fit_toml("file = \"wide.tsv\"\nholdout_after = 10", 0.02));
    let stored = store_problem(&o, &resolved(&fx, &o, &config));
    let text = String::from_utf8(read_stored(&stored, &held_out_file("cases")).unwrap()).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[0], "file\tposition\tlabel\tmeasures\tstart\tend");
    assert_eq!(lines.len(), 11, "ten held-out rows: {text}");
    assert_eq!(lines[1], "training\t10\t11\tperiod\t10\t11");
    assert!(!text.contains("33"), "no value of the stream is stored: {text}");
    let none = fx.config(&fit_toml("file = \"wide.tsv\"", 0.02));
    assert!(resolved(&fx, &o, &none).identity.held_out.is_empty(), "nothing is held out without a holdout");
}

/// The tree is the proposal's: the problem under `fit/`, named by the model;
/// the run inside it under `runs/`, grouped by the method and named by the
/// seed typed; a posterior prediction inside the run under `predict/`.
#[test]
fn the_tree_is_the_layout() {
    let fx = fixture();
    let o = open();
    let config = fx.config(&fit_toml("file = \"wide.tsv\"", 0.02));
    let problem = store_problem(&o, &resolved(&fx, &o, &config));
    let run = store_run(&o, &fx.model, &problem, &config);
    let root = o.store.root().to_path_buf();
    let rel = |p: &Path| p.strip_prefix(&root).unwrap().components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect::<Vec<_>>();
    let named = |dir: &str, label: &str| {
        let (l, hex) = dir.rsplit_once('-').unwrap();
        l == label && hex.len() == 12 && hex.chars().all(|c| c.is_ascii_hexdigit())
    };
    let p = rel(problem.folder());
    assert_eq!(p.len(), 3, "{p:?}");
    assert!(p[0].starts_with(crate::version::VERSION_SHORT.replace('+', "_").as_str()), "{p:?}");
    assert_eq!(p[1], "fit");
    assert!(named(&p[2], "model"), "{p:?}");
    let r = rel(run.folder());
    assert_eq!(&r[..3], &p[..], "{r:?}");
    assert_eq!(r[3], "runs");
    assert!(named(&r[4], "if2") && named(&r[5], "seed_1"), "{r:?}");
    for f in ["problem.toml", "partition.json", "inputs/cases.tsv", "inputs/recoveries.tsv", "model.camdl"] {
        assert!(problem.folder().join(f).is_file(), "{f}");
    }
    assert!(run.folder().join(METHOD_FILE).is_file());

    let id = PredictIdentity {
        source: ParameterSource::Posterior { draws: run.dep_all(), problem: problem.dep_all() },
        data: BTreeMap::new(),
        conditioning: BTreeMap::new(),
        target_rows: BTreeMap::new(),
        quantities: None,
        options: PredictOptions { requests: RequestKinds::Forecast, settings: "{\"reach\":\"7 days\"}".into(), design: BTreeMap::new() },
    };
    let attributes = PredictionAttributes { requests: RequestKinds::Forecast.label().into(), scenarios: Vec::new(), model: "model".into() };
    let prediction = match crate::camdl_store::begin::<Prediction>(&o.store, &id, &attributes, &o.info, Reuse::IfCompleted, crate::result_files::fit::PredictionFile::parse("predictive.json")).unwrap() {
        Begin::Claimed(run) => {
            run.result_file("predictive.json").unwrap().write_all(b"{}").unwrap();
            run.finish().unwrap()
        }
        _ => panic!("the prediction is new"),
    };
    let q = rel(prediction.folder());
    assert_eq!(&q[..6], &r[..], "{q:?}");
    assert_eq!(q[6], "predict");
    assert!(named(&q[7], "forecast"), "{q:?}");
}

/// A prediction declares the tables its manifests list: a stream table the
/// predictive manifest lists and `camdl predict` never wrote is refused as
/// missing when the prediction is stored; a predictive table no manifest
/// lists is left out of the set, and so refused; the forecast's produced
/// streams and its samples file are declared. The quantities manifest lists
/// one table per quantity it names, under `quantities-model/`, followed by a
/// chain selection's suffix when it has one; the contrasts manifest lists its
/// files. A quantity or contrast table no
/// manifest lists is refused, and one listed and never written is missing.
#[test]
fn a_prediction_declares_the_tables_its_manifests_list() {
    use crate::result_files::fit::PredictionFile;
    use crate::result_files::ResultFile;
    let scratch = tempfile::tempdir().unwrap();
    let write = |name: &str, text: &str| {
        let p = scratch.path().join(name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    };
    write("predictive.json", r#"{"streams": [{"file": "predictive/cases.tsv"}, {"file": "predictive/deaths.tsv"}], "skipped": ["hosp"]}"#);
    write("predictive/cases.tsv", "t\n");
    write("predictive/hosp.tsv", "t\n");
    write("forecast.json", r#"{"produced": ["cases"], "samples": {"file": "forecast-samples.tsv"}}"#);
    write("forecast/cases.tsv", "t\n");
    write("forecast-samples.tsv", "t\n");
    write("contrasts.json", r#"{"contrasts": [{"name": "averted", "file": "contrasts/averted.tsv"}]}"#);
    write("contrasts/averted.tsv", "t\n");
    write("contrasts/stray.tsv", "t\n");
    write("quantities.json", r#"{"quantities": [{"name": "peak", "scenario": "a"}, {"name": "peak", "scenario": "b"}, {"name": "onset"}]}"#);
    write("quantities-model/peak.tsv", "t\n");
    write("quantities-model/stray.tsv", "t\n");
    write("quantities-excl1.json", r#"{"quantities": [{"name": "size"}]}"#);
    write("quantities-model-excl1/size.tsv", "t\n");
    write("report.json", "{}");
    let declared: Vec<String> = PredictionFile::of_dir(scratch.path()).unwrap().iter().map(ResultFile::stored).collect();
    assert_eq!(
        declared,
        [
            "contrasts.json", "contrasts/averted.tsv", "forecast-samples.tsv", "forecast.json", "forecast/cases.tsv",
            "predictive.json", "predictive/cases.tsv", "predictive/deaths.tsv", "quantities-excl1.json",
            "quantities-model-excl1/size.tsv", "quantities-model/onset.tsv", "quantities-model/peak.tsv",
            "quantities.json", "report.json",
        ]
    );

    let fx = fixture();
    let o = open();
    let config = fx.config(&fit_toml("file = \"wide.tsv\"", 0.02));
    let problem = store_problem(&o, &resolved(&fx, &o, &config));
    let run = store_run(&o, &fx.model, &problem, &config);
    let id = PredictIdentity {
        source: ParameterSource::Posterior { draws: run.dep_all(), problem: problem.dep_all() },
        data: BTreeMap::new(),
        conditioning: BTreeMap::new(),
        target_rows: BTreeMap::new(),
        quantities: None,
        options: PredictOptions { requests: RequestKinds::FreeForwardAndOneStep, settings: "{}".into(), design: BTreeMap::new() },
    };
    let attributes = PredictionAttributes { requests: RequestKinds::FreeForwardAndOneStep.label().into(), scenarios: Vec::new(), model: "model".into() };
    let declared = PredictionFile::of_dir(scratch.path()).unwrap();
    let Begin::Claimed(prediction) =
        crate::camdl_store::begin::<Prediction>(&o.store, &id, &attributes, &o.info, Reuse::IfCompleted, declared).unwrap()
    else {
        panic!("the prediction is new")
    };
    for name in ["predictive.json", "predictive/cases.tsv", "predictive/hosp.tsv", "forecast.json", "forecast/cases.tsv",
                 "forecast-samples.tsv", "contrasts.json", "contrasts/averted.tsv", "contrasts/stray.tsv",
                 "quantities.json", "quantities-model/peak.tsv", "quantities-model/stray.tsv",
                 "quantities-excl1.json", "quantities-model-excl1/size.tsv", "report.json"] {
        prediction.result_file(name).unwrap().write_all(b"x").unwrap();
    }
    match prediction.finish() {
        Err(store::Error::FileSetMismatch { mut missing, mut unexpected, .. }) => {
            missing.sort();
            unexpected.sort();
            assert_eq!(missing, ["predictive/deaths.tsv", "quantities-model/onset.tsv"], "a listed table never written");
            assert_eq!(
                unexpected,
                ["contrasts/stray.tsv", "predictive/hosp.tsv", "quantities-model/stray.tsv"],
                "a table no manifest lists"
            );
        }
        other => panic!("{other:?}"),
    }

    // A quantity or contrast table written with no manifest of its part is
    // refused, never declared as written; the model's block under a chain
    // selection reads its tables under `quantities-model-excl…/`.
    for (manifest, table) in [("quantities-excl1.json", "contrasts/averted.tsv"), ("contrasts.json", "quantities-model/peak.tsv")] {
        let d = tempfile::tempdir().unwrap();
        let put = |name: &str, text: &str| {
            let p = d.path().join(name);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, text).unwrap();
        };
        put(manifest, r#"{"quantities": [{"name": "size"}], "contrasts": []}"#);
        if manifest.starts_with("quantities") {
            put("quantities-model-excl1/size.tsv", "t\n");
        }
        put(table, "t\n");
        let err = PredictionFile::of_dir(d.path()).unwrap_err();
        assert!(err.contains(&format!("wrote `{table}` and no")), "{err}");
    }
    let d = tempfile::tempdir().unwrap();
    std::fs::write(d.path().join("quantities-excl1.json"), r#"{"quantities": [{"name": "size"}]}"#).unwrap();
    let declared: Vec<String> = PredictionFile::of_dir(d.path()).unwrap().iter().map(ResultFile::stored).collect();
    assert_eq!(declared, ["quantities-excl1.json", "quantities-model-excl1/size.tsv"]);
}

/// A completed run that wrote a file its method does not store is refused by
/// name: an MH run's output refuses IF2's `mle_params.toml`. A file no fit
/// run has is opened as an attempt file, outside the manifest, and named, so
/// a failing run can say what it kept.
#[test]
fn a_method_output_refuses_a_file_its_method_does_not_store() {
    use crate::fit::output::{LiveRun, RunWriter as _};
    use crate::result_files::fit_run::{Mh, PlannedMethod};
    let fx = fixture();
    let o = open();
    let config = fx.config(&fit_toml("file = \"wide.tsv\"", 0.02));
    let problem = store_problem(&o, &resolved(&fx, &o, &config));
    let (id, attributes) = run_identity(&fx.model, &problem, &config);
    let Begin::Claimed(run) = o.store.begin::<FitRun>(&id, &attributes, &o.info, Reuse::IfCompleted).unwrap() else {
        panic!("the run is new")
    };
    let live = LiveRun::new(run);
    live.put("draws.tsv", b"chain\tdraw\n").unwrap();
    live.put("mle_params.toml", b"beta = 0.4\n").unwrap();
    let err = live.declare("mh", &PlannedMethod::Mh(Mh), 1, None).unwrap_err();
    assert!(err.contains("the mh method wrote `mle_params.toml`") && err.contains("chain_0/trace"), "{err}");
    drop(live);

    let Begin::Claimed(run) = o.store.begin::<FitRun>(&id, &attributes, &o.info, Reuse::IfCompleted).unwrap() else {
        panic!("a failed run is claimed again")
    };
    let live = LiveRun::new(run);
    live.put("draws.tsv", b"chain\tdraw\n").unwrap();
    live.put("scratch.txt", b"x\n").unwrap();
    assert_eq!(live.stray(), vec!["scratch.txt".to_string()], "the file no fit run has is named");
    let folder = live.folder().to_path_buf();
    live.take().unwrap().fail("fitting", "stopped").unwrap();
    assert!(folder.join("draws.tsv").is_file());
    assert_eq!(std::fs::read_to_string(folder.join("scratch.txt")).unwrap(), "x\n", "kept in the failed folder");
    let record: serde_json::Value = serde_json::from_slice(&std::fs::read(folder.join("run.json")).unwrap()).unwrap();
    assert_eq!(record["status"], "failed", "{record}");
}

/// Writes into `live` every file of a two-chain MH run whose presence does
/// not depend on the outcome, and `chain_starts.tsv` recording each chain's
/// end.
fn mh_files(live: &crate::fit::output::LiveRun, ends: [&str; 2]) {
    use crate::fit::output::RunWriter as _;
    use crate::result_files::fit_run::{MethodFiles, Mh};
    use crate::result_files::ResultFile as _;
    for f in Mh.files(2) {
        if f.stored() != "chain_starts.tsv" {
            live.put(&f.stored(), b"x\n").unwrap();
        }
    }
    let rows: String = ends.iter().enumerate().map(|(c, e)| format!("{c}\t0\t{e}\tsingle\t0.4\t\t\n")).collect();
    live.put("chain_starts.tsv", format!("# camdl chain_starts\nchain_id\tattempt\tstatus\tsource\tbeta\tess\treason\n{rows}").as_bytes()).unwrap();
}

/// A completed run is stored only with every file its recorded outcome
/// states: a two-chain MH run that wrote no chain's trace is refused at
/// `finish`, naming each chain's missing files; with them it is stored; a
/// chain `chain_starts.tsv` records as refused has its trace and no resume
/// state, and a resume state it wrote is refused.
#[test]
fn a_completed_run_missing_a_chains_files_is_refused() {
    use crate::fit::output::{LiveRun, RunWriter as _};
    use crate::result_files::fit_run::{Mh, PlannedMethod};
    let fx = fixture();
    let o = open();
    let config = fx.config(&fit_toml("file = \"wide.tsv\"", 0.02));
    let problem = store_problem(&o, &resolved(&fx, &o, &config));
    let (id, attributes) = run_identity(&fx.model, &problem, &config);
    let claim = || match o.store.begin::<FitRun>(&id, &attributes, &o.info, Reuse::IfCompleted).unwrap() {
        Begin::Claimed(run) => LiveRun::new(run),
        _ => panic!("the run is claimed"),
    };
    let plan = PlannedMethod::Mh(Mh);

    let live = claim();
    mh_files(&live, ["accepted", "accepted"]);
    live.declare("mh", &plan, 2, None).unwrap();
    match live.take().unwrap().finish() {
        Err(store::Error::FileSetMismatch { missing, unexpected, .. }) => {
            assert_eq!(missing, ["chain_0/resume_state.bin", "chain_0/trace.tsv", "chain_1/resume_state.bin", "chain_1/trace.tsv"]);
            assert!(unexpected.is_empty(), "{unexpected:?}");
        }
        other => panic!("a run with no chain's trace is refused: {other:?}"),
    }

    let chain_files = ["chain_0/trace.tsv", "chain_0/resume_state.bin", "chain_1/trace.tsv", "chain_1/resume_state.bin"];
    let live = claim();
    mh_files(&live, ["accepted", "refused"]);
    for f in chain_files {
        live.put(f, b"x\n").unwrap();
    }
    let err = live.declare("mh", &plan, 2, None).unwrap_err();
    assert!(err.contains("`chain_1/resume_state.bin`"), "a refused chain writes no resume state: {err}");
    drop(live);

    let live = claim();
    mh_files(&live, ["accepted", "refused"]);
    for f in chain_files.iter().filter(|f| **f != "chain_1/resume_state.bin") {
        live.put(f, b"x\n").unwrap();
    }
    live.declare("mh", &plan, 2, None).unwrap();
    let stored = live.take().unwrap().finish().expect("every file the outcome states is there");
    assert!(stored.folder().join("chain_1/trace.tsv").is_file() && !stored.folder().join("chain_1/resume_state.bin").exists());
}

/// A posterior prediction's parameter source encodes as it did when the
/// source had no other variant: an enum writes its variant's name first, so
/// adding `FixedPoint` re-keys no stored posterior prediction. Checked
/// against an enum with the same tag and version and only the posterior
/// variant.
#[test]
fn the_fixed_point_variant_re_keys_no_posterior_prediction() {
    #[derive(store::Identity, Clone, Debug)]
    #[identity(tag = "parameter_source", version = 1)]
    enum PosteriorOnly {
        Posterior { draws: Dep<FitRun>, problem: Dep<FitProblem> },
    }
    let fx = fixture();
    let o = open();
    let config = fx.config(&fit_toml("file = \"wide.tsv\"", 0.02));
    let problem = store_problem(&o, &resolved(&fx, &o, &config));
    let run = store_run(&o, &fx.model, &problem, &config);
    let now = ParameterSource::Posterior { draws: run.dep_all(), problem: problem.dep_all() };
    let before = PosteriorOnly::Posterior { draws: run.dep_all(), problem: problem.dep_all() };
    assert_eq!(now.key(), before.key());
}

/// The step and the start are the run's: two fit files that differ only in
/// `[method.perturbation]` pose one problem and are two runs on it, keyed
/// apart by the method; a run read back carries every parameter's resolved
/// step and its start; a problem read back carries neither.
#[test]
fn the_step_belongs_to_the_run() {
    use crate::fit::config_v2::Algorithm;
    let fx = fixture();
    let o = open();
    let a = fx.config(&fit_toml("file = \"wide.tsv\"", 0.02));
    let b = fx.config(&fit_toml("file = \"wide.tsv\"", 0.08));
    let (pa, pb) = (resolved(&fx, &o, &a), resolved(&fx, &o, &b));
    assert_eq!(pa.identity.key(), pb.identity.key(), "the step is not the problem's");
    let problem = store_problem(&o, &pa);
    let (ra, _) = run_identity(&fx.model, &problem, &a);
    let (rb, _) = run_identity(&fx.model, &problem, &b);
    assert_ne!(ra.key(), rb.key(), "the step is the run's");
    assert_ne!(ra.chain.method.key(), rb.chain.method.key(), "the step is the method's");

    let run = store_run(&o, &fx.model, &problem, &b);
    let fit = read_fit(&o.store, &Handle::IdPrefix(run.id().key().to_hex())).unwrap();
    assert_eq!(fit.problem.id(), problem.id());
    assert_eq!(fit.config.problem.estimate["beta"].start, Some(0.4));
    assert!(fit.config.problem.estimate["gamma"].prior.is_some(), "the prior is the problem's");
    let method = fit.config.inference.method.as_ref().unwrap();
    let Algorithm::IF2 { perturbation, .. } = &method.algorithm else { panic!("an IF2 run") };
    let sd = |name: &str| perturbation.get(name).and_then(|p| p.as_scalar()).and_then(|p| p.sd).map(|s| s.get());
    // beta as written; gamma, left out, at its map's default (a positive
    // kind on [0.01, 0.5]: the log-interval default).
    assert_eq!((sd("beta"), sd("gamma")), (Some(0.08), Some(sim::inference::types::IF2_LOG_INTERVAL_STEP)));
    // The resolved table keys as the written one: the method read back is
    // the same run.
    let (again, _) = run_identity(&fx.model, &problem, &fit.config);
    assert_eq!(again.key(), rb.key(), "method.toml reads back to the run's identity");

    let by_problem = read_fit(&o.store, &Handle::IdPrefix(problem.id().key().to_hex())).unwrap();
    assert!(by_problem.run.is_none() && by_problem.config.inference.method.is_none());
    assert_eq!(by_problem.config.problem.estimate["beta"].start, None, "a problem holds no start");
}

/// `[predict]` changes nothing a run computes: two fit files that differ only
/// in it pose one problem and key one run. A run read back carries the
/// `[predict]` of the fit file it keeps, and a run that keeps none, or a
/// problem, carries none.
#[test]
fn the_predict_table_is_kept_with_the_run_and_keys_nothing() {
    let fx = fixture();
    let o = open();
    let text = fit_toml("file = \"wide.tsv\"", 0.02);
    let with_text = format!("{text}[predict]\nparticles = 1234\n");
    let (plain, with) = (fx.config(&text), fx.config(&with_text));
    let (pp, pw) = (resolved(&fx, &o, &plain), resolved(&fx, &o, &with));
    assert_eq!(pp.identity.key(), pw.identity.key(), "[predict] is not the problem's");
    let problem = store_problem(&o, &pp);
    let (rp, _) = run_identity(&fx.model, &problem, &plain);
    let (rw, attributes) = run_identity(&fx.model, &problem, &with);
    assert_eq!(rp.key(), rw.key(), "[predict] is not the run's");

    use crate::result_files::fit_run::{CommonFile, FitRunFile};
    let declared = [FitRunFile::Common(CommonFile::Method), FitRunFile::Common(CommonFile::FitConfig)];
    let run = match crate::camdl_store::begin::<FitRun>(&o.store, &rw, &attributes, &o.info, Reuse::IfCompleted, declared).unwrap() {
        Begin::Claimed(mut run) => {
            write_method(&mut run, with.inference.method.as_ref().unwrap()).unwrap();
            run.provenance_file(FIT_TOML_FILE).unwrap().write_all(with_text.as_bytes()).unwrap();
            run.finish().unwrap()
        }
        _ => panic!("the run is new"),
    };
    let fit = read_fit(&o.store, &Handle::IdPrefix(run.id().key().to_hex())).unwrap();
    assert_eq!(fit.config.inference.predict, with.inference.predict);
    assert_eq!(fit.config.inference.predict.particles.map(|n| n.get()), Some(1234));
    assert_eq!(predict_defaults(&run).unwrap(), with.inference.predict);
    let by_problem = read_fit(&o.store, &Handle::IdPrefix(problem.id().key().to_hex())).unwrap();
    assert_eq!(by_problem.config.inference.predict, config_v2::PredictDefaults::default());

    let o = open();
    let problem = store_problem(&o, &pp);
    let bare = store_run(&o, &fx.model, &problem, &plain);
    assert_eq!(predict_defaults(&bare).unwrap(), config_v2::PredictDefaults::default(), "a run that keeps no fit file");
}

/// An IF2 file and a PGAS file of one problem pose one problem: the step
/// table and the initial-state flag are the IF2 method's, not the problem's.
#[test]
fn an_if2_file_and_a_pgas_file_of_one_problem_share_a_problem() {
    let fx = fixture();
    let o = open();
    let if2 = fx.config(&fit_toml_with("file = \"wide.tsv\"", "start = 0.4",
        "beta = { sd = 0.05, initial_state = true }"));
    let pgas_text = fit_toml_with("file = \"wide.tsv\"", "start = 0.4", "").replace(METHOD,
        "[method]\nalgorithm = \"pgas\"\nbackend = \"chain_binomial\"\nchains = 1\nparticles = 50\n\
         sweeps = 2\nstarts = \"from_prior\"\n").replace("[method.perturbation]\n", "");
    let pgas = fx.config(&pgas_text);
    assert_eq!(resolved(&fx, &o, &if2).identity.key(), resolved(&fx, &o, &pgas).identity.key());
}

/// A step written at its map's default and the same step left out are one
/// run: the identity holds the resolved step, not the table as written.
/// beta on [0.1, 0.9] is a positive kind, so its map is the log-interval
/// one, whose default IF2 step is 1/20.
#[test]
fn a_step_written_at_its_default_keys_as_the_step_left_out() {
    let fx = fixture();
    let o = open();
    assert_eq!(sim::inference::types::IF2_LOG_INTERVAL_STEP, 0.05);
    let written = fx.config(&fit_toml("file = \"wide.tsv\"", 0.05));
    let omitted = fx.config(&fit_toml_with("file = \"wide.tsv\"", "start = 0.4", ""));
    let problem = store_problem(&o, &resolved(&fx, &o, &written));
    let (a, _) = run_identity(&fx.model, &problem, &written);
    let (b, _) = run_identity(&fx.model, &problem, &omitted);
    assert_eq!(a.key(), b.key());
}

/// IF2's timing is keyed: `beta = 0.05` and `beta = { sd = 0.05,
/// initial_state = true }` are two runs.
#[test]
fn an_initial_state_flag_keys_the_run() {
    let fx = fixture();
    let o = open();
    let every = fx.config(&fit_toml("file = \"wide.tsv\"", 0.05));
    let t0 = fx.config(&fit_toml_with("file = \"wide.tsv\"", "start = 0.4",
        "beta = { sd = 0.05, initial_state = true }"));
    let problem = store_problem(&o, &resolved(&fx, &o, &every));
    let (a, _) = run_identity(&fx.model, &problem, &every);
    let (b, _) = run_identity(&fx.model, &problem, &t0);
    assert_ne!(a.key(), b.key());
}

/// `[estimate].start` is the run's: two files that differ only in beta's
/// start pose one problem and are two runs.
#[test]
fn a_start_keys_the_run_and_not_the_problem() {
    let fx = fixture();
    let o = open();
    let a = fx.config(&fit_toml_with("file = \"wide.tsv\"", "start = 0.4", "beta = 0.05"));
    let b = fx.config(&fit_toml_with("file = \"wide.tsv\"", "start = 0.6", "beta = 0.05"));
    let (pa, pb) = (resolved(&fx, &o, &a), resolved(&fx, &o, &b));
    assert_eq!(pa.identity.key(), pb.identity.key(), "a start is not the problem's");
    let problem = store_problem(&o, &pa);
    let (ra, _) = run_identity(&fx.model, &problem, &a);
    let (rb, _) = run_identity(&fx.model, &problem, &b);
    assert_ne!(ra.key(), rb.key(), "a start is the run's");
}

/// A per-parameter start box (`[estimate.<p>] starts = [lo, hi]`) is part of
/// the run's start source, not the scientific problem: changing it preserves
/// the problem key, re-keys the run, and round-trips through `method.toml`.
#[test]
fn a_start_box_keys_the_run_and_not_the_problem() {
    let fx = fixture();
    let o = open();
    let a = fx.config(&fit_toml_with("file = \"wide.tsv\"", "starts = [0.2, 0.8], start_scale = \"log\"", "beta = 0.05"));
    let b = fx.config(&fit_toml_with("file = \"wide.tsv\"", "starts = [0.3, 0.7], start_scale = \"log\"", "beta = 0.05"));
    let (pa, pb) = (resolved(&fx, &o, &a), resolved(&fx, &o, &b));
    assert_eq!(pa.identity.key(), pb.identity.key(), "a start box is not the problem's");
    let problem = store_problem(&o, &pa);
    let (ra, _) = run_identity(&fx.model, &problem, &a);
    let (rb, _) = run_identity(&fx.model, &problem, &b);
    assert_ne!(ra.key(), rb.key(), "a start box keys the run");
    let rendered = method_toml(a.inference.method.as_ref().unwrap(), &ra.chain).expect("method_toml renders");
    let back = read_method_toml(&rendered).expect("method_toml parses back");
    assert_eq!(back.estimate["beta"].starts, Some((0.2, 0.8)));
}

/// `starts = { from_table = "starts.tsv" }` keys the run by the table's bytes
/// (not its filename), preserves the problem key, and produces a distinct run
/// key from `starts = { from_posterior = "starts.tsv" }` on the same file.
#[test]
fn from_table_keys_by_file_bytes_and_differs_from_from_posterior() {
    let fx = fixture();
    let o = open();
    let tsv1 = fx.dir.path().join("starts_a.tsv");
    let tsv2 = fx.dir.path().join("starts_b.tsv");
    let tsv_edited = fx.dir.path().join("starts_edited.tsv");
    std::fs::write(&tsv1, "beta\tgamma\n0.2\t0.1\n0.4\t0.2\n").unwrap();
    std::fs::write(&tsv2, "beta\tgamma\n0.2\t0.1\n0.4\t0.2\n").unwrap();
    std::fs::write(&tsv_edited, "beta\tgamma\n0.2\t0.1\n0.5\t0.2\n").unwrap();

    let cfg_with = |starts_line: &str| {
        let mut toml = fit_toml_with("file = \"wide.tsv\"", "start = 0.4", "beta = 0.05");
        toml = toml.replace("starts = \"from_prior\"", starts_line);
        fx.config(&toml)
    };
    let a = cfg_with("starts = { from_table = \"starts_a.tsv\" }");
    let b = cfg_with("starts = { from_table = \"starts_b.tsv\" }");
    let c = cfg_with("starts = { from_table = \"starts_edited.tsv\" }");
    let p = cfg_with("starts = { from_posterior = \"starts_a.tsv\" }");

    let pa = resolved(&fx, &o, &a);
    let problem = store_problem(&o, &pa);
    let key_for = |cfg: &FitConfig| {
        let method = cfg.inference.method.as_ref().unwrap();
        let rule = method.starts.clone().unwrap();
        let rs = crate::fit::chain_starts::resolve_starts(&rule, false, None).unwrap();
        let input = rs.source.unwrap().input;
        let starts = StartSource::of(method, &cfg.problem.estimate, &fx.model, input).unwrap();
        let steps = crate::fit::steps::resolve_for(method, &cfg.problem, &fx.model).unwrap();
        let (settings, length) = MethodIdentity::of(method, &steps, &fx.model.reparameterizations).unwrap();
        FitRunIdentity {
            chain: ChainIdentity {
                problem: problem.dep_all(),
                method: settings,
                jacobian_model: None,
                seed: ProcessSeed { seed: 1 },
                starts,
            },
            length,
            resumed_from: None,
        }
        .key()
    };
    let (ka, kb, kc, kp) = (key_for(&a), key_for(&b), key_for(&c), key_for(&p));
    assert_eq!(ka, kb, "identical start-table bytes at two paths share one run key");
    assert_ne!(ka, kc, "editing a row in starts.tsv re-keys the run");
    assert_ne!(ka, kp, "from_table and from_posterior on the same TSV have distinct run keys");
}

#[test]
fn start_source_v5_hashes_resolved_scales_for_box_rules_only() {
    use crate::fit::config_v2::StartScale;
    use store::ContentAddressed;
    let fx = fixture();
    let cfg_with = |est_beta: &str, starts_line: &str| {
        let toml = fit_toml_with("file = \"wide.tsv\"", est_beta, "beta = 0.05")
            .replace("starts = \"from_prior\"", starts_line);
        fx.config(&toml)
    };
    let source_of = |cfg: &FitConfig| {
        let method = cfg.inference.method.as_ref().unwrap();
        StartSource::of(method, &cfg.problem.estimate, &fx.model, StartInput::None).unwrap()
    };

    // Under uniform_unconstrained on `beta` (rate in [0.1, 0.9] from fit_toml_with), kind-derived scale is Log.
    let implicit = source_of(&cfg_with("start = 0.4", "starts = \"uniform_unconstrained\""));
    let explicit_log = source_of(&cfg_with(
        "start = 0.4, start_scale = \"log\"",
        "starts = \"uniform_unconstrained\"",
    ));
    let explicit_lin = source_of(&cfg_with(
        "start = 0.4, start_scale = \"linear\"",
        "starts = \"uniform_unconstrained\"",
    ));
    assert_eq!(implicit.scales.get("beta"), Some(&StartScale::Log));
    assert_eq!(
        implicit.content_hash(),
        explicit_log.content_hash(),
        "writing the kind-derived scale explicitly on bounds must hash identically to omitting it",
    );
    assert_ne!(
        implicit.content_hash(),
        explicit_lin.content_hash(),
        "changing start_scale under a box-drawing rule must re-key",
    );

    // Under all five non-box rules (`single`, `from_table`, `from_posterior`,
    // `from_mle`, `from_params`), `scales` is empty and changing `start_scale`
    // does not re-key.
    for starts_line in [
        "starts = \"single\"",
        "starts = { from_table = \"t.tsv\" }",
        "starts = { from_posterior = \"p.tsv\" }",
        "starts = { from_mle = \"m.toml\" }",
        "starts = { from_params = \"q.toml\" }",
    ] {
        let s_lin = source_of(&cfg_with("start = 0.4, start_scale = \"linear\"", starts_line));
        let s_log = source_of(&cfg_with("start = 0.4, start_scale = \"log\"", starts_line));
        assert!(s_lin.scales.is_empty(), "{starts_line}: scales must be empty");
        assert!(s_log.scales.is_empty(), "{starts_line}: scales must be empty");
        assert_eq!(
            s_lin.content_hash(),
            s_log.content_hash(),
            "{starts_line}: changing start_scale must not re-key",
        );
    }

    // Under `from_prior`, a parameter WITH a sampleable prior is omitted from `scales`,
    // while a parameter with `prior = { flat = {} }` draws from the box and enters `scales`.
    let fp_with_prior = source_of(&cfg_with(
        "prior = { log_normal = { mu = -1.0, sigma = 0.3 } }",
        "starts = \"from_prior\"",
    ));
    assert!(!fp_with_prior.scales.contains_key("beta"));
    let fp_flat = source_of(&cfg_with(
        "prior = { flat = {} }",
        "starts = \"from_prior\"",
    ));
    assert_eq!(fp_flat.scales.get("beta"), Some(&StartScale::Log));
}

/// A run stored before the steps moved to `[method]` wrote `rw_sd` and
/// `perturb_only_at_t0` in its `method.toml`'s `[estimate]`. Reading it sets
/// them aside and keeps the start; a live config with them is refused.
#[test]
fn a_stored_method_toml_with_the_old_step_keys_is_read_without_them() {
    let old = "[method]\nalgorithm = \"if2\"\nbackend = \"chain_binomial\"\nchains = 1\nparticles = 50\n\
               iterations = 2\ncooling = 0.7\nstarts = \"from_prior\"\n\
               [estimate.beta]\nrw_sd = 0.02\nstart = 0.4\n[estimate.I0]\nperturb_only_at_t0 = true\n";
    let read = read_method_toml(old).expect("a stored copy reads");
    assert_eq!(read.estimate["beta"].start, Some(0.4));
    assert_eq!(read.estimate["I0"].start, None);
    let live = fit_toml_with("file = \"wide.tsv\"", "start = 0.4, rw_sd = 0.02", "");
    let err = FitConfig::from_toml_str(&live).expect_err("a live config with rw_sd is refused");
    assert!(err.contains("[method.perturbation]") && err.contains("beta"), "{err}");
}

/// A method's length is the run's, outside its settings: a PMMH run of 200
/// and one of 400 iterations share one method group.
#[test]
fn a_method_length_is_outside_its_settings() {
    let parse = |n: u32| -> Method {
        let text = format!(
            "algorithm = \"pmmh\"\nbackend = \"chain_binomial\"\nchains = 1\nparticles = 50\n\
             iterations = {n}\nstarts = \"from_prior\"\n"
        );
        toml::from_str(&text).unwrap()
    };
    let steps = crate::fit::steps::ResolvedSteps::Proposal { active: Default::default(), unused: Vec::new() };
    let (a, la) = MethodIdentity::of(&parse(200), &steps, &[]).unwrap();
    let (b, lb) = MethodIdentity::of(&parse(400), &steps, &[]).unwrap();
    assert_eq!((la, lb), (200, 400));
    assert_eq!(a.key(), b.key());
    assert_eq!(a.record().algorithm(), "pmmh");
}

/// `prior_only` decides only whether a run is refused, so two PMMH methods
/// differing only in it share one method key.
#[test]
fn prior_only_is_outside_the_method_key() {
    let parse = |policy: &str| -> Method {
        let text = format!(
            "algorithm = \"pmmh\"\nbackend = \"chain_binomial\"\nchains = 1\nparticles = 50\n\
             iterations = 200\nstarts = \"from_prior\"\nprior_only = \"{policy}\"\n"
        );
        toml::from_str(&text).unwrap()
    };
    let steps = crate::fit::steps::ResolvedSteps::Proposal { active: Default::default(), unused: Vec::new() };
    let (warn, _) = MethodIdentity::of(&parse("warn"), &steps, &[]).unwrap();
    let (refuse, _) = MethodIdentity::of(&parse("refuse"), &steps, &[]).unwrap();
    assert_eq!(warn.key(), refuse.key());
}

/// `[estimate]` keeps the file's order through the stored problem, which
/// camdl reads in order: a set written `gamma` before `beta` reads back in that
/// order, not sorted.
#[test]
fn the_estimated_set_keeps_its_order() {
    let fx = fixture();
    let o = open();
    let text = fit_toml("file = \"wide.tsv\"", 0.02);
    let (head, rest) = text.split_once("beta = ").unwrap();
    let (beta, rest) = rest.split_once('\n').unwrap();
    let (gamma, rest) = rest.split_once('\n').unwrap();
    let swapped = format!("{head}{gamma}\nbeta = {beta}\n{rest}");
    let config = fx.config(&swapped);
    assert_eq!(config.problem.estimate.keys().collect::<Vec<_>>(), ["gamma", "beta"]);
    let stored = store_problem(&o, &resolved(&fx, &o, &config));
    let fit = read_fit(&o.store, &Handle::IdPrefix(stored.id().key().to_hex())).unwrap();
    assert_eq!(fit.config.problem.estimate.keys().collect::<Vec<_>>(), ["gamma", "beta"]);
}

/// A NaN or infinite method setting is refused rather than keyed: JSON writes
/// both as `null`, so `cooling = nan` and `cooling = inf` would share a key.
#[test]
fn a_non_finite_method_setting_is_refused() {
    for cooling in ["nan", "inf"] {
        let text = format!(
            "algorithm = \"if2\"\nbackend = \"chain_binomial\"\nchains = 1\nparticles = 50\n\
             iterations = 2\ncooling = {cooling}\nstarts = \"from_prior\"\n"
        );
        let method: Method = toml::from_str(&text).unwrap();
        let steps = crate::fit::steps::ResolvedSteps::If2 { params: Default::default(), simplex: Vec::new(), unused: Vec::new() };
        assert!(MethodIdentity::of(&method, &steps, &[]).is_err(), "cooling = {cooling}");
        let fx = fixture();
        assert!(StartSource::of(&method, &Default::default(), &fx.model, StartInput::None).is_err(), "cooling = {cooling}");
    }
}

/// A NaN or infinite prior argument is refused rather than keyed: JSON writes
/// both as `null`, so `mean = nan` and `mean = inf` would pose one problem.
#[test]
fn a_non_finite_prior_argument_is_refused() {
    for mean in ["nan", "inf"] {
        let text = format!("[beta]\nprior = {{ normal = {{ mean = {mean}, sd = 1.0 }} }}\n");
        let estimate: IndexMap<String, crate::fit::config_v2::EstimateSpecV2> =
            toml::from_str(&text).unwrap();
        assert!(problem_estimate(&estimate).is_err(), "mean = {mean}");
    }
}

/// A stored fit hands its readers the compile it was posed on and the bytes
/// of each input, read through the store, and no path into its folder.
#[test]
fn a_stored_fit_gives_its_compile_and_its_inputs() {
    let fx = fixture();
    let o = open();
    let config = fx.config(&fit_toml("file = \"wide.tsv\"\nholdout_after = 10", 0.02));
    let problem = resolved(&fx, &o, &config);
    let stored = store_problem(&o, &problem);
    let fit = read_fit(&o.store, &Handle::IdPrefix(stored.id().key().to_hex())).unwrap();
    assert_eq!(fit.model.digest(), problem.identity.model.digest());
    assert_eq!(fit.model.id(), problem.identity.model.id());
    let names: Vec<&str> = fit.training.iter().map(|(_, i)| i.name.as_str()).collect();
    assert_eq!(names, ["inputs/cases.tsv", "inputs/recoveries.tsv"]);
    assert_eq!(fit.config.problem.data.as_ref().unwrap().observations["cases"], "inputs/cases.tsv",
        "the config names the stored file; it is not a path into the folder");
    assert_eq!(fit.held_out.keys().collect::<Vec<_>>(), ["cases", "recoveries"]);
}

/// A problem whose data a `[synthetic]` table generated keeps what generated
/// it: the true parameters file, stored and checked, the dataset's one seed
/// and the table's settings, so the problem read back is the one posed. The
/// truth is part of the problem: another truth is another problem.
#[test]
fn a_synthetic_problem_reads_back_with_its_truth() {
    use store::ContentAddressed;
    let fx = fixture();
    let o = open();
    let truth = "beta = 0.4\ngamma = 0.2\n";
    std::fs::write(fx.dir.path().join("truth.toml"), truth).unwrap();
    let with = |seed: u64| {
        fit_toml("file = \"wide.tsv\"", 0.02).replace(
            "[estimate]",
            &format!("[synthetic]\ntrue_params = \"{}\"\nsim_seeds = [{seed}]\n[estimate]",
                fx.dir.path().join("truth.toml").display()),
        )
    };
    let config = fx.config(&with(7));
    let generated = |c: &FitConfig| try_resolved_as(&fx, &o, c, DataOrigin::Generated).unwrap();
    let problem = generated(&config);
    let stored = store_problem(&o, &problem);
    let fit = read_fit(&o.store, &Handle::IdPrefix(stored.id().key().to_hex())).unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let bound = fit.bind_in(scratch.path()).unwrap();
    let spec = bound.synthetic.as_ref().expect("the [synthetic] table is part of the stored problem");
    assert_eq!(std::fs::read_to_string(&spec.true_params).unwrap(), truth, "the truth is the file's bytes");
    assert_eq!(spec.sim_seeds.to_vec().unwrap(), [7]);
    assert_eq!(spec.backend, config.problem.synthetic.as_ref().unwrap().backend);
    assert!(bound.data.is_some(), "the generated data is the problem's data");

    let other_seed = generated(&fx.config(&with(8)));
    assert_ne!(other_seed.identity.content_hash(), problem.identity.content_hash(), "the seed is the problem's");
    std::fs::write(fx.dir.path().join("truth.toml"), "beta = 0.5\ngamma = 0.2\n").unwrap();
    let other_truth = generated(&fx.config(&with(7)));
    assert_ne!(other_truth.identity.content_hash(), problem.identity.content_hash(), "the truth is the problem's");
}

/// A fit of real data whose file also declares `[synthetic]` (the truth `fit
/// recovery` compares an estimate with) stores the truth with the problem,
/// outside its identity: the problem is the data's, so another truth is the
/// same problem. Any number of `sim_seeds` is accepted, and the problem read
/// back carries the table and the truth.
#[test]
fn a_real_data_fit_keeps_its_recovery_truth_outside_its_identity() {
    use store::ContentAddressed;
    let fx = fixture();
    let o = open();
    let truth = fx.dir.path().join("truth.toml");
    std::fs::write(&truth, "beta = 0.4\ngamma = 0.2\n").unwrap();
    let text = fit_toml("file = \"wide.tsv\"", 0.02).replace(
        "[estimate]",
        &format!("[synthetic]\ntrue_params = \"{}\"\nsim_seeds = [1, 2, 3]\n[estimate]", truth.display()),
    );
    let config = fx.config(&text);
    let problem = real_data(&fx, &o, &config);
    let stored = store_problem(&o, &problem);
    let fit = read_fit(&o.store, &Handle::IdPrefix(stored.id().key().to_hex())).unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let bound = fit.bind_in(scratch.path()).unwrap();
    let spec = bound.synthetic.as_ref().expect("the recovery truth is read back with the problem");
    assert_eq!(std::fs::read_to_string(&spec.true_params).unwrap(), "beta = 0.4\ngamma = 0.2\n");
    assert_eq!(spec.sim_seeds.to_vec().unwrap(), [1, 2, 3]);

    std::fs::write(&truth, "beta = 0.5\ngamma = 0.2\n").unwrap();
    let other = real_data(&fx, &o, &fx.config(&text));
    assert_eq!(other.identity.content_hash(), problem.identity.content_hash(), "the truth does not key a real-data fit");
}

/// A compile whose derivative tables differ (what a camdlc with an edited
/// autodiff emits) is another compiled model, and so poses another fit
/// problem: every run of it re-keys. A method that reads no gradient re-keys
/// too, since the problem names the whole compile; that over-keying costs a
/// recompute and is accepted, where reusing a run fitted under other
/// gradients would not be.
#[test]
fn a_change_to_the_derivative_tables_re_keys_the_fit() {
    use ir::deriv::DerivEntry;
    use ir::expr::Expr;
    use store::ContentAddressed;
    let fx = fixture();
    let o = open();
    let config = fx.config(&fit_toml("file = \"wide.tsv\"", 0.02));
    let mut edited = fx.model.clone();
    let t = edited.transitions.first_mut().expect("the fixture has a transition");
    t.rate_grad.insert("beta".to_string(), DerivEntry::Grad(Expr::const_(2.0)));
    let as_problem = |model: &ir::Model| {
        resolve_problem(
            &config.problem,
            model,
            model_dep(&o, model),
            ModelSourceFile { bytes: MODEL.as_bytes().to_vec(), camdl: true },
            DataOrigin::Files,
        )
        .unwrap()
    };
    assert_ne!(model_dep(&o, &edited).id(), model_dep(&o, &fx.model).id(), "another compiled model");
    assert_ne!(as_problem(&edited).identity.content_hash(), as_problem(&fx.model).identity.content_hash(),
        "and so another fit problem");
}

/// A loader for [`lines_through_conditioning`]'s tests: a file of lines
/// `who<TAB>end` under a header, where a line gives a row ending at `end` to
/// the leaf `who` names, or to both leaves `a` and `b` when `who` is `both`.
fn who_loader(path: &str, leaf: &str) -> Result<Vec<ObservedRow>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut rows = Vec::new();
    for line in text.lines().skip(1) {
        let (who, end) = line.split_once('\t').ok_or("a line without a tab")?;
        if who == leaf || who == "both" {
            let end: f64 = end.parse().map_err(|e| format!("{e}"))?;
            rows.push(instant_row(rows.len(), end));
        }
    }
    Ok(rows)
}

fn instant_row(position: usize, end: f64) -> ObservedRow {
    ObservedRow {
        position,
        label: end,
        measures: Measures::Instant(end),
        temporal: vec![crate::caltime_load::TemporalCell::Number(end)],
        cell: Some(sim::inference::ObsCell::Scalar(1.0)),
        aux: vec![],
        design: vec![],
    }
}

/// The conditioning rows of a source read by two leaves are its first lines
/// per leaf: in a file whose lines each give one leaf a row, the lines kept
/// are exactly those, in whatever order the file interleaves the leaves. A
/// line shared by both leaves, kept for one and past the other's
/// conditioning rows, would give the second an extra row, and is refused.
#[test]
fn the_lines_through_the_conditioning_rows_are_each_leafs_first_lines() {
    let rows = |n: usize| -> Vec<ObservedRow> { (1..=n).map(|i| instant_row(i - 1, i as f64)).collect() };
    let file = "who\tend\na\t1\nb\t1\na\t2\nb\t2\na\t3\nb\t3\n";
    let conditioning = BTreeMap::from([("a".to_string(), rows(3)), ("b".to_string(), rows(1))]);
    let cut = lines_through_conditioning(file.as_bytes(), "tsv", "src", &["a", "b"], &conditioning, &who_loader).unwrap();
    assert_eq!(String::from_utf8(cut).unwrap(), "who\tend\na\t1\nb\t1\na\t2\na\t3\n");

    let shared = "who\tend\nboth\t1\nboth\t2\nboth\t3\n";
    let equal = BTreeMap::from([("a".to_string(), rows(2)), ("b".to_string(), rows(2))]);
    let cut = lines_through_conditioning(shared.as_bytes(), "tsv", "src", &["a", "b"], &equal, &who_loader).unwrap();
    assert_eq!(String::from_utf8(cut).unwrap(), "who\tend\nboth\t1\nboth\t2\n", "equal counts share their lines");
    let unequal = BTreeMap::from([("a".to_string(), rows(2)), ("b".to_string(), rows(1))]);
    let err = lines_through_conditioning(shared.as_bytes(), "tsv", "src", &["a", "b"], &unequal, &who_loader).unwrap_err();
    assert!(err.contains("'b' conditions on 1 of its rows, and the lines that hold them give it 2"), "{err}");
}
