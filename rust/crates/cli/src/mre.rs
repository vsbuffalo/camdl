//! `camdl mre`: minimal-reproducible-example bundles.
//!
//! Packages the input closure of a fit or a simulation (the model, the
//! model's compile-time `read()` files, observed data, parameter files) into
//! one `.tar.gz`, so a bug report reproduces from one file. The user guide is
//! `docs/mre.md`.
//!
//! The bundle is self-contained by a contained-relative-layout rule: every
//! input must live under one root directory (the fit.toml's directory for
//! `mre fit`, the working directory for `mre simulate`), so copying preserves
//! each file's relative path and neither the bundled fit.toml nor the
//! reproduce command needs rewriting. An absolute path or one that escapes
//! the root with `../` would not resolve after unpacking, so it is an error.
//! Chain starts read from an upstream artifact (`from_mle`, `from_posterior`,
//! `from_params`) are not bundled, and a fit that uses them is refused with
//! guidance.

use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::args::{MreFitArgs, MreSimulateArgs};
use crate::fit::config_v2::{DataSpec, FitConfig};

const SCHEMA_VERSION: u32 = 1;

// ── camdlc --emit-deps sidecar ───────────────────────────────────────────────

#[derive(Deserialize)]
struct DepFile {
    #[serde(default)]
    reads: Vec<DepEntry>,
}
#[derive(Deserialize)]
struct DepEntry {
    resolved: String,
}

// ── manifest ─────────────────────────────────────────────────────────────────

#[derive(Serialize)]
struct MreManifest {
    schema_version: u32,
    kind: String,          // "fit"
    reproduce: String,     // the exact command the maintainer runs
    camdl_version: String, // the binary that packed it
    data_included: bool,
    inputs: Vec<BundledInput>,
}

#[derive(Serialize, Clone)]
struct BundledInput {
    role: String,
    /// Bundle-relative destination path.
    dest: String,
    bytes: u64,
    sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    rows: Option<u64>,
}

// ── a file to bundle, before it is copied ────────────────────────────────────

/// What a bundled file is: its manifest label, and whether it is observed
/// data, which the consent banner lists ([`InputRole::is_data`]).
#[derive(Clone, Copy)]
enum InputRole {
    Model,
    ReadClosure,
    FitConfig,      // fit: the fit.toml
    Data,           // fit: `[data]`
    FixedFile,      // fit: `[fixed] from_file`
    SyntheticTruth, // fit: `[synthetic] true_params`
    Table,          // simulate: `--table NAME=FILE`
    Params,         // simulate: `--params FILE`
    ParamVec,       // simulate: `--param-vec PREFIX=FILE`
    Draws,          // simulate: `--draws FILE` (path form only)
    Fit,            // simulate: `--fit fit.toml` (priors for `--draws prior`)
}

impl InputRole {
    fn as_str(self) -> &'static str {
        match self {
            InputRole::Model => "model",
            InputRole::ReadClosure => "read_closure",
            InputRole::FitConfig => "fit_config",
            InputRole::Data => "data",
            InputRole::FixedFile => "fixed_file",
            InputRole::SyntheticTruth => "synthetic_truth",
            InputRole::Table => "table",
            InputRole::Params => "params",
            InputRole::ParamVec => "param_vec",
            InputRole::Draws => "draws",
            InputRole::Fit => "fit",
        }
    }

    fn is_data(self) -> bool {
        matches!(self, InputRole::Data)
    }
}

struct InputRef {
    role: InputRole,
    /// Absolute source path on disk.
    src: PathBuf,
    /// Bundle-relative destination (== path relative to the project root).
    dest: String,
}

/// A resolved bundle plan: the file closure, the manifest `kind`, and the exact
/// reproduce command. It holds everything `write_bundle` needs, whichever
/// command built it.
struct BundlePlan {
    inputs: Vec<InputRef>,
    kind: &'static str,
    reproduce: String,
}

// ── entry points ─────────────────────────────────────────────────────────────

pub(crate) fn cmd_mre_fit(args: &MreFitArgs, compile: crate::util::CompileSettings) {
    let out = crate::out::Out::new(false);
    let bundle = args
        .bundle
        .clone()
        .unwrap_or_else(|| default_bundle_path(&args.config));
    if let Err(e) = collect_fit(args, compile).and_then(|plan| write_bundle(&out, &plan, &bundle)) {
        out.fail(format!("error: {e}"));
    }
}

pub(crate) fn cmd_mre_simulate(args: &MreSimulateArgs, compile: crate::util::CompileSettings) {
    let argv: Vec<String> = std::env::args().collect();
    let out = crate::out::Out::new(false);
    let bundle = args
        .bundle
        .clone()
        .unwrap_or_else(|| default_bundle_path(&args.sim.model));
    if let Err(e) = collect_simulate(args, &argv, compile).and_then(|plan| write_bundle(&out, &plan, &bundle)) {
        out.fail(format!("error: {e}"));
    }
}

// ── default bundle path ───────────────────────────────────────────────────────

/// `<stem>.mre.tar.gz` in the cwd, from a config or model path.
fn default_bundle_path(from: &Path) -> PathBuf {
    let stem = from
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "mre".to_string());
    PathBuf::from(format!("{stem}.mre.tar.gz"))
}

// ── fit collector ──────────────────────────────────────────────────────────────

/// Enumerates a fit's input closure as a [`BundlePlan`]. Every path comes from
/// the parsed `FitConfig` and the model's compile-time `read()` closure. The
/// fit.toml's directory is the root, so the config's own destination is its
/// bare name and the reproduce command points at that.
#[expect(clippy::disallowed_methods, reason = "reads the fit config `camdl mre fit` bundles; `mre` writes a tarball and stores no result")]
fn collect_fit(args: &MreFitArgs, compile: crate::util::CompileSettings) -> Result<BundlePlan, String> {
    let config = args.config.as_path();
    if !config.exists() {
        return Err(format!("fit config not found: {}", config.display()));
    }
    // The project root: the fit.toml's directory. Every input must live under
    // it (the contained-relative-layout rule).
    let root = config
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    let cfg_text = fs::read_to_string(config)
        .map_err(|e| format!("cannot read {}: {e}", config.display()))?;
    let cfg = FitConfig::from_toml_str(&cfg_text)
        .map_err(|e| format!("cannot parse {} as a fit.toml: {e}", config.display()))?;

    check_supported(&cfg)?;
    let cfg = &cfg.problem;

    let mut inputs: Vec<InputRef> = Vec::new();

    // The fit.toml itself. root == its directory, so its dest is the bare name.
    let cfg_ref = input_ref(InputRole::FitConfig, config, &root)?;
    let reproduce = shell_join(&reproduce_head(compile, &["fit", "run", &cfg_ref.dest]));
    inputs.push(cfg_ref);

    // Model + its compile-time read() closure (asked of the compiler).
    let model_path = root.join(&cfg.model.camdl);
    if !model_path.exists() {
        return Err(format!("model not found: {} (from [model] camdl = \"{}\")",
            model_path.display(), cfg.model.camdl));
    }
    inputs.push(input_ref(InputRole::Model, &model_path, &root)?);
    for resolved in read_closure(&model_path, compile)? {
        inputs.push(input_ref(InputRole::ReadClosure, Path::new(&resolved), &root)?);
    }

    // Observed data (unless --no-data) + fixed params + synthetic truth.
    if !args.no_data {
        if let Some(ds) = &cfg.data {
            for rel in data_files(ds) {
                inputs.push(input_ref(InputRole::Data, &root.join(&rel), &root)?);
            }
        }
    }
    if let Some(ff) = &cfg.fixed.from_file {
        inputs.push(input_ref(InputRole::FixedFile, &root.join(ff), &root)?);
    }
    if let Some(sy) = &cfg.synthetic {
        inputs.push(input_ref(InputRole::SyntheticTruth, &root.join(&sy.true_params), &root)?);
    }

    // Dedup by destination (a read() file could coincide with another input).
    inputs.sort_by(|a, b| a.dest.cmp(&b.dest));
    inputs.dedup_by(|a, b| a.dest == b.dest);

    Ok(BundlePlan { inputs, kind: "fit", reproduce })
}

// ── simulate collector ──────────────────────────────────────────────────────────

/// Enumerates a forward simulation's input closure as a [`BundlePlan`]: the
/// model and its compile-time `read()` closure, plus the file-bearing flags
/// (`--table`, `--params`, `--param-vec`, `--draws PATH`, `--fit`). The root is
/// the cwd (a simulate command has no config to anchor on); every input must be
/// relative-and-contained under it, enforced by `rel_to_root`. A forward sim has
/// no observed data, so there is nothing to exclude (`mre simulate` has no
/// `--no-data`).
fn collect_simulate(args: &MreSimulateArgs, argv: &[String], compile: crate::util::CompileSettings) -> Result<BundlePlan, String> {
    let a = &args.sim;
    let root = std::env::current_dir()
        .map_err(|e| format!("cannot resolve current directory: {e}"))?;

    let mut inputs: Vec<InputRef> = Vec::new();

    if !a.model.exists() {
        return Err(format!("model not found: {}", a.model.display()));
    }
    inputs.push(input_ref(InputRole::Model, &a.model, &root)?);
    // A `.camdl` source has a compile-time read() closure; a pre-compiled
    // `.ir.json` has its tables already baked in (nothing to recompile).
    if a.model.extension().and_then(|e| e.to_str()) == Some("camdl") {
        for resolved in read_closure(&a.model, compile)? {
            inputs.push(input_ref(InputRole::ReadClosure, Path::new(&resolved), &root)?);
        }
    }

    for t in &a.model_overrides.table {
        inputs.push(input_ref(InputRole::Table, &t.path, &root)?);
    }
    for p in &a.model_overrides.params {
        inputs.push(input_ref(InputRole::Params, p, &root)?);
    }
    for pv in &a.param_vec {
        inputs.push(input_ref(InputRole::ParamVec, Path::new(&pv.file), &root)?);
    }
    // `--draws` is a path only when it is not the `uniform`/`prior` keyword.
    if let Some(d) = &a.draws {
        if d != "uniform" && d != "prior" {
            inputs.push(input_ref(InputRole::Draws, Path::new(d), &root)?);
        }
    }
    // `--fit` supplies priors under `--draws prior`.
    if let Some(f) = &a.fit {
        inputs.push(input_ref(InputRole::Fit, f, &root)?);
    }

    inputs.sort_by(|x, y| x.dest.cmp(&y.dest));
    inputs.dedup_by(|x, y| x.dest == y.dest);

    Ok(BundlePlan { inputs, kind: "simulate", reproduce: simulate_reproduce(argv, compile)? })
}

/// Flags whose value is a write-destination path, dropped from the reproduce
/// command. Where the reproduced run writes its outputs is the maintainer's
/// choice, and an absolute output path would not resolve on another machine
/// (the reason inputs must be contained). The mre-only `-b`/`--bundle` is
/// dropped for the same reason. Input paths cannot be absolute (`rel_to_root`
/// refuses them), so after these are removed every path left in the reproduce
/// command is contained and relative. A new output flag must be added here.
const SIM_DROP_WITH_VALUE: &[&str] = &[
    "-b", "--bundle",
    "-o", "--output",
    "--obs", "--obs-dir", "--obs-only", "--obs-only-dir",
    "--draws-out",
];

/// The global flags a reproduce command carries: the compile settings the
/// bundle was made under, which change the IR the bundled run compiles to
/// (`--no-licm`, or `CAMDL_NO_LICM`), whether given before or after the
/// subcommand.
fn global_flags(compile: crate::util::CompileSettings) -> &'static [&'static str] {
    if compile.licm_disabled { &["--no-licm"] } else { &[] }
}

/// The start of a reproduce command: `camdl`, the global flags
/// ([`global_flags`]), then `subcommand`'s words.
fn reproduce_head(compile: crate::util::CompileSettings, subcommand: &[&str]) -> Vec<String> {
    std::iter::once("camdl")
        .chain(global_flags(compile).iter().copied())
        .chain(subcommand.iter().copied())
        .map(str::to_string)
        .collect()
}

/// Reconstructs the `camdl simulate …` reproduce command from the captured argv,
/// dropping the write-destination flags above. A `--no-licm` among the
/// simulate tokens is said once, as a global flag ([`global_flags`]). Because
/// `mre simulate` flattens the real `SimulateArgs`, every other token after
/// `simulate` is a genuine simulate flag; the contained-relative layout makes
/// the (relative) input paths resolve unchanged inside the bundle, so no
/// rewriting is needed.
fn simulate_reproduce(argv: &[String], compile: crate::util::CompileSettings) -> Result<String, String> {
    let start = argv
        .iter()
        .position(|t| t == "simulate")
        .ok_or("internal: no `simulate` token in argv")?;
    let mut out = reproduce_head(compile, &["simulate"]);
    let mut it = argv[start + 1..].iter();
    while let Some(tok) = it.next() {
        if tok == "--no-licm" {
            continue;
        }
        if SIM_DROP_WITH_VALUE.contains(&tok.as_str()) {
            it.next(); // drop the flag's value too (space form)
        } else if let Some(eq) = tok.find('=') {
            if !SIM_DROP_WITH_VALUE.contains(&&tok[..eq]) {
                out.push(tok.clone()); // a non-output `--flag=value`
            }
        } else {
            out.push(tok.clone());
        }
    }
    Ok(shell_join(&out))
}

/// Join argv into a copy-pasteable command line, single-quoting tokens that
/// contain whitespace (the reproduce string is documentation, not executed by
/// us, so a minimal POSIX quoter suffices).
fn shell_join(tokens: &[String]) -> String {
    tokens
        .iter()
        .map(|t| {
            if t.is_empty() || t.contains(char::is_whitespace) {
                format!("'{}'", t.replace('\'', "'\\''"))
            } else {
                t.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

// ── shared bundle writer ────────────────────────────────────────────────────────

/// Copies the closure into a temporary directory, preserving each file's
/// relative path, writes `manifest.toml` and `README.md`, packs the directory
/// as a gzipped tar at `bundle`, and prints the report, with a consent banner
/// when observed data is included. It reads only the [`BundlePlan`], not how
/// the closure was found.
fn write_bundle(out: &crate::out::Out, plan: &BundlePlan, bundle: &Path) -> Result<(), String> {
    let staging = tempfile::tempdir()
        .map_err(|e| format!("cannot create staging dir: {e}"))?;
    let method_root = staging.path();

    let mut manifest_inputs: Vec<BundledInput> = Vec::new();
    let mut data_banner: Vec<(String, u64)> = Vec::new();
    for inp in &plan.inputs {
        let dst = method_root.join(&inp.dest);
        copy_into(&inp.src, &dst)?;
        let (bytes, sha) = digest_file(&dst)?;
        let rows = if inp.role.is_data() { Some(count_data_rows(&dst)?) } else { None };
        if inp.role.is_data() {
            data_banner.push((inp.dest.clone(), rows.unwrap_or(0)));
        }
        manifest_inputs.push(BundledInput {
            role: inp.role.as_str().to_string(),
            dest: inp.dest.clone(),
            bytes,
            sha256: sha,
            rows,
        });
    }

    let data_included = !data_banner.is_empty();
    let manifest = MreManifest {
        schema_version: SCHEMA_VERSION,
        kind: plan.kind.to_string(),
        reproduce: plan.reproduce.clone(),
        camdl_version: crate::version::VERSION_SHORT.to_string(),
        data_included,
        inputs: manifest_inputs,
    };
    let manifest_toml = toml::to_string_pretty(&manifest)
        .map_err(|e| format!("cannot serialize manifest: {e}"))?;
    fs::write(method_root.join("manifest.toml"), manifest_toml)
        .map_err(|e| format!("cannot write manifest: {e}"))?;
    fs::write(method_root.join("README.md"), readme(&plan.reproduce, data_included))
        .map_err(|e| format!("cannot write README: {e}"))?;

    // ── tarball ──
    let bundle_name = bundle
        .file_name()
        .map(|n| n.to_string_lossy().trim_end_matches(".tar.gz").to_string())
        .unwrap_or_else(|| "mre".to_string());
    write_tarball(bundle, &bundle_name, method_root)?;

    // ── report + consent banner ──
    if data_included {
        let listed = data_banner
            .iter()
            .map(|(name, rows)| format!("{name} ({rows} rows)"))
            .collect::<Vec<_>>()
            .join(", ");
        out.say(format_args!("\u{26a0}  This bundle contains observed data: {listed}."));
        out.say("   Share only with the maintainer. (Use --no-data for a structure-only bundle.)");
    }
    out.data_line(format_args!("\u{2713} wrote {} ({} files)", bundle.display(), plan.inputs.len()));
    out.data_line(format_args!("  reproduce: {}", plan.reproduce));
    Ok(())
}

// ── helpers ──────────────────────────────────────────────────────────────────

/// Compiles the model and returns the resolved paths its depfile lists, the
/// files the model's `read()` calls load.
#[expect(clippy::disallowed_methods, reason = "reads the depfile camdlc wrote to a temporary file; `mre` writes a tarball and stores no result")]
fn read_closure(model_path: &Path, compile: crate::util::CompileSettings) -> Result<Vec<String>, String> {
    let tmp = tempfile::Builder::new()
        .suffix(".deps.json")
        .tempfile()
        .map_err(|e| format!("cannot create depfile: {e}"))?;
    let model_str = model_path
        .to_str()
        .ok_or_else(|| format!("non-UTF8 model path: {}", model_path.display()))?;
    crate::util::camdlc_emit_deps(model_str, tmp.path(), compile)
        .map_err(|e| format!("compiling {} failed:\n{e}", model_path.display()))?;
    let text = fs::read_to_string(tmp.path())
        .map_err(|e| format!("cannot read depfile: {e}"))?;
    let df: DepFile = serde_json::from_str(&text)
        .map_err(|e| format!("cannot parse depfile: {e}"))?;
    Ok(df.reads.into_iter().map(|e| e.resolved).collect())
}

/// Refuses a fit whose chain starts read an upstream artifact, which `mre`
/// does not bundle.
fn check_supported(cfg: &FitConfig) -> Result<(), String> {
    let Some(method) = &cfg.inference.method else { return Ok(()) };
    if let Some(starts) = &method.starts {
        if starts.source().is_some() {
            return Err(unsupported_seed(&starts.spelled()));
        }
    }
    Ok(())
}

fn unsupported_seed(what: &str) -> String {
    format!(
        "`camdl mre` does not yet bundle fits whose starts read an upstream \
         artifact: `[method]` has starts = {what}.\n  \
         Make the fit self-contained (starts = \"lhs\" / \"single\" / \"from_prior\") \
         or wait for a later mre version that bundles seed artifacts."
    )
}

/// Data file paths (relative to the project root) named by a `[data]` spec.
fn data_files(ds: &DataSpec) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if let Some(f) = &ds.file {
        out.push(f.clone());
    }
    for v in ds.observations.values() {
        out.push(v.clone());
    }
    if let Some(h) = &ds.holdout {
        for v in h.values() {
            out.push(v.clone());
        }
    }
    out.sort();
    out.dedup();
    out
}

fn input_ref(role: InputRole, file: &Path, root: &Path) -> Result<InputRef, String> {
    Ok(InputRef { role, src: file.to_path_buf(), dest: rel_to_root(root, file)? })
}

/// A bundled input's destination: its path relative to the project root.
/// An error if the file does not resolve under the root, since its path would
/// not resolve after the bundle is unpacked elsewhere.
fn rel_to_root(root: &Path, file: &Path) -> Result<String, String> {
    let rc = root
        .canonicalize()
        .map_err(|e| format!("cannot resolve project dir {}: {e}", root.display()))?;
    let fc = file
        .canonicalize()
        .map_err(|e| format!("input not found: {} ({e})", file.display()))?;
    fc.strip_prefix(&rc)
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .map_err(|_| {
            format!(
                "input escapes the project directory: {}\n  \
                 `camdl mre` requires every input to live under the fit.toml's \
                 directory ({}). Absolute or `../` paths aren't portable (gh#211) \
                 — move the file under the project, or make its path relative.",
                file.display(),
                rc.display()
            )
        })
}

fn copy_into(src: &Path, dst: &Path) -> Result<(), String> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    fs::copy(src, dst)
        .map(|_| ())
        .map_err(|e| format!("cannot copy {} → bundle: {e}", src.display()))
}

#[expect(clippy::disallowed_methods, reason = "hashes a file `camdl mre` bundles, for the bundle's inventory; `mre` stores no result")]
fn digest_file(path: &Path) -> Result<(u64, String), String> {
    let bytes = fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut h = Sha256::new();
    h.update(&bytes);
    Ok((bytes.len() as u64, hex::encode(h.finalize())))
}

/// Count non-empty, non-comment data rows (minus the header) for the inventory.
#[expect(clippy::disallowed_methods, reason = "counts the rows of a data file `camdl mre` bundles, for the bundle's inventory; `mre` stores no result")]
fn count_data_rows(path: &Path) -> Result<u64, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut rows: u64 = 0;
    let mut seen_header = false;
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if !seen_header {
            seen_header = true; // first real line is the header
            continue;
        }
        rows += 1;
    }
    Ok(rows)
}

fn write_tarball(out: &Path, bundle_name: &str, method_root: &Path) -> Result<(), String> {
    let f = fs::File::create(out).map_err(|e| format!("cannot create {}: {e}", out.display()))?;
    let enc = flate2::write::GzEncoder::new(f, flate2::Compression::default());
    let mut tar = tar::Builder::new(enc);
    tar.append_dir_all(bundle_name, method_root)
        .map_err(|e| format!("cannot write tarball: {e}"))?;
    let enc = tar.into_inner().map_err(|e| format!("cannot finalize tar: {e}"))?;
    enc.finish().map_err(|e| format!("cannot finish gzip: {e}"))?;
    Ok(())
}

fn readme(reproduce: &str, data_included: bool) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "# camdl MRE bundle\n");
    let _ = writeln!(s, "Minimal reproducible example for a `camdl` bug report.\n");
    let _ = writeln!(s, "## Reproduce\n\n```\n{reproduce}\n```\n");
    let _ = writeln!(s, "All paths are bundle-relative; run from this directory after unpacking.\n");
    if data_included {
        let _ = writeln!(s, "> This bundle includes observed data. Handle per your data-sharing policy.\n");
    } else {
        let _ = writeln!(s, "> Structure-only bundle (no observed data values).\n");
    }
    let _ = writeln!(s, "See `manifest.toml` for the full input inventory.");
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: &str = r#"
[model]
camdl = "m.camdl"
[estimate.beta]
[fixed]
gamma = 0.1
[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 2
particles = 100
iterations = 5
cooling = 0.7
"#;

    fn cfg_from(s: &str) -> FitConfig {
        FitConfig::from_toml_str(s).expect("parse fit.toml")
    }

    #[test]
    fn supported_default_init_is_ok() {
        assert!(check_supported(&cfg_from(BASE)).is_ok());
    }

    #[test]
    fn sourced_starts_is_rejected() {
        let s = format!("{BASE}starts = {{ from_mle = \"@scout\" }}\n");
        let err = check_supported(&cfg_from(&s)).unwrap_err();
        assert!(err.contains("from_mle @scout"), "expected guidance naming the source: {err}");
    }

    #[test]
    fn data_files_collects_file_and_holdout() {
        let s = format!(
            "{BASE}[data]\nfile = \"cases.tsv\"\n[data.holdout]\ncases = \"holdout.tsv\"\n"
        );
        let cfg = cfg_from(&s);
        let files = data_files(cfg.problem.data.as_ref().unwrap());
        assert_eq!(files, vec!["cases.tsv".to_string(), "holdout.tsv".to_string()]);
    }

    #[test]
    fn rel_to_root_contains_and_rejects_escapes() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let sub = root.join("data");
        std::fs::create_dir_all(&sub).unwrap();
        let f = sub.join("x.tsv");
        std::fs::write(&f, b"x").unwrap();
        // contained → relative dest, forward slashes
        assert_eq!(rel_to_root(root, &f).unwrap(), "data/x.tsv");
        // a file outside the root (absolute, escaping) → hard error
        let outside = tempfile::NamedTempFile::new().unwrap();
        assert!(rel_to_root(root, outside.path()).is_err());
    }

    #[test]
    fn simulate_reproduce_keeps_inputs_drops_outputs_and_bundle_flags() {
        let argv: Vec<String> = [
            "camdl", "mre", "simulate", "model/m.camdl",
            "--params", "p.toml",          // input → kept
            "--seed", "7",                 // run-shaping → kept
            "--obs-only", "/tmp/abs/o.tsv", // absolute output (space form) → dropped
            "-b", "/tmp/out.tar.gz",       // mre-only → dropped
            "--obs=/tmp/x.tsv",            // output (`=` form) → dropped
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let repro = simulate_reproduce(&argv, crate::util::CompileSettings::default()).unwrap();
        assert_eq!(repro, "camdl simulate model/m.camdl --params p.toml --seed 7");
    }
}
