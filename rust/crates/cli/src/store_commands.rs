//! The run store's maintenance commands on camdl's command line: `status`,
//! `verify`, `clean` and `reindex`, each the store library's
//! [`store::StoreCommand`] run against the store `--store`, `CAMDL_STORE` or
//! `./camdl-store` names, and `import`, the library's
//! [`store::Store::import`]. What each does is the library's
//! (`docs/camdl-run-spec.md` §4.4). The library's `list` and `show` are not
//! mounted: camdl's own `list`, `show` and `cat` read the run store and
//! `results/` together.

use std::io::Write as _;
use std::path::PathBuf;

/// Runs `command` against the run store `root` names, printing its report to
/// stdout. A root with no `store.json` is refused rather than made a store.
/// A `verify` that finds a damaged result exits 1 after its report.
pub(crate) fn cmd_store(command: store::StoreCommand, root: Option<PathBuf>) {
    let out = crate::out::Out::new(false);
    let request = crate::camdl_store::unlabelled_request(root);
    let root = crate::camdl_store::root_of(&request);
    if !root.join("store.json").exists() {
        out.fail(format!("error: no run store at {} (it has no store.json)", root.display()));
    }
    let store = crate::camdl_store::open(&request).unwrap_or_else(|e| out.fail(format!("error: {e}")));
    let mut report = Vec::new();
    let verdict = command.run(&store, &mut report).unwrap_or_else(|e| out.fail(format!("error: {e}")));
    let _ = out.data().write_all(&report);
    if let store::Verdict::Damaged { results } = verdict {
        out.fail(format!("error: {results} damaged result(s)"));
    }
}

/// `camdl import COPY`: places the results of a copy of another run store in
/// the store the request names, creating it when absent, and records them in
/// one invocation under `--label`. Prints one line per result imported, saying
/// whether it was placed or was stored here already, and its folder, and one
/// notice per folder of a kind this build does not store, which is not
/// placed. A refused copy exits 1 with the store's reason, and nothing is
/// placed.
pub(crate) fn cmd_import(args: crate::args::ImportArgs) {
    let out = crate::out::Out::new(false);
    let copy = args.copy.clone();
    let (_, _, exports, request, given) = store::Inputs::split(args).into_parts();
    let (manifest, link_root) = exports.into_parts();
    let (label, root) = request.into_parts();
    let link_root = crate::link_tree::link_root(link_root.as_deref());
    let bindings = crate::bindings::claim(&out, manifest.as_deref(), link_root, label.as_deref());
    let request = crate::camdl_store::store_request(label, false, root).unwrap_or_else(|e| out.fail(format!("error: {e}")));
    let store = crate::camdl_store::open(&request).unwrap_or_else(|e| out.fail(format!("error: {e}")));
    let info = store::RunInfo::new(&given, &(), &request).unwrap_or_else(|e| out.fail(format!("error: {e}")));
    let imported = match store.import(&copy, &info) {
        Ok(r) => r,
        Err(e) => {
            // Ends the invocation record, if the import began one, as
            // failed, before the process exits.
            drop(info);
            out.fail(format!("error: {e}"))
        }
    };
    let invocation = info.finish(&store).unwrap_or_else(|e| out.fail(format!("error: {e}")));
    let line = |what: &str, key: store::Key| match store.locate(key) {
        Ok(l) => out.data_line(format_args!("{what:<8} {} {}  {}", l.kind(), key.short12(), l.folder().display())),
        Err(e) => out.fail(format!("error: {e}")),
    };
    for key in &imported.placed {
        line("placed", *key);
    }
    for key in &imported.present {
        line("present", *key);
    }
    for u in &imported.not_placed {
        out.say(format_args!(
            "import: not placed: {}, a result of kind `{}`, which this build does not store",
            u.folder.display(),
            u.kind
        ));
    }
    out.say(format_args!(
        "import: {} placed, {} already stored, recorded as invocation {}",
        imported.placed.len(),
        imported.present.len(),
        invocation.seq()
    ));
    if let (Some(label), Some(before)) = (invocation.label(), invocation.took_label_from()) {
        out.say(format_args!("import: @{label} now names invocation {}, which held it from invocation {before}", invocation.seq()));
    }
    crate::bindings::write(&out, &bindings, &store, &invocation);
}

#[derive(Clone, store::Inputs)]
struct LabelRecorded {
    #[input(recorded)]
    handle: String,
    #[input(recorded)]
    from_file: Option<PathBuf>,
}

/// `camdl dev label`: attaches or moves labels on completed results in the run
/// store by recording new invocations whose listings reuse the targeted results
/// and their dependency/source closures. Completed result folders are never
/// modified.
pub(crate) fn cmd_dev_label(args: crate::args::DevLabelArgs) {
    let out = crate::out::Out::new(false);
    let base_request = crate::camdl_store::unlabelled_request(args.store.store.clone());
    let root = crate::camdl_store::root_of(&base_request);
    if !root.join("store.json").exists() {
        out.fail(format!("error: no run store at {} (it has no store.json)", root.display()));
    }
    let store = crate::camdl_store::open(&base_request).unwrap_or_else(|e| out.fail(format!("error: {e}")));

    let pairs: Vec<(Option<usize>, String, String)> = match &args.from_file {
        Some(path) => parse_label_file(path).unwrap_or_else(|e| out.fail(format!("error: {e}"))),
        None => {
            let handle = args.handle.clone().unwrap_or_else(|| out.fail("error: HANDLE is required"));
            let label = args.label.clone().unwrap_or_else(|| out.fail("error: LABEL is required"));
            vec![(None, handle, label)]
        }
    };

    // Preflight every row before writing any invocation record so a bad row
    // leaves the store untouched.
    let mut validated: Vec<(store::PlannedLabel, store::Label, Option<u64>)> = Vec::with_capacity(pairs.len());
    for (line_no, handle, label_text) in pairs {
        let prefix = |msg: String| match (&args.from_file, line_no) {
            (Some(p), Some(n)) => format!("{}: line {n}: {msg}", p.display()),
            _ => msg,
        };
        let label = store::Label::parse(&label_text).unwrap_or_else(|e| out.fail(format!("error: {}", prefix(e.to_string()))));
        let planned = store.plan_label(&handle).unwrap_or_else(|e| out.fail(format!("error: {}", prefix(e.to_string()))));
        let prev = store
            .check_label_available(&label)
            .unwrap_or_else(|e| out.fail(format!("error: {}", prefix(e.to_string()))));
        validated.push((planned, label, prev));
    }

    if args.dry_run {
        let mut assigned_in_file: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
        for (i, (planned, label, prev)) in validated.iter().enumerate() {
            let note = if let Some(prev_row) = assigned_in_file.insert(label.as_str().to_string(), i + 1) {
                format!(" (moves from row {prev_row} in this file)")
            } else if let Some(seq) = prev {
                format!(" (moves from invocation {seq})")
            } else {
                String::new()
            };
            out.data_line(format_args!(
                "dry-run   {} {}  @{label}{note}",
                planned.primary_kind,
                planned.primary_run_id.short12()
            ));
        }
        out.say(format_args!("label: dry-run validated {} assignment(s); nothing written", validated.len()));
        return;
    }

    let total = validated.len();
    for (planned, label, _) in validated {
        let primary_kind = planned.primary_kind.clone();
        let primary_id = planned.primary_run_id;
        let handle = planned.handle.clone();
        let request = crate::camdl_store::store_request(Some(label.as_str().to_string()), false, Some(root.clone()))
            .unwrap_or_else(|e| out.fail(format!("error: {e}")));
        let (_, _, _, _, given) = store::Inputs::split(LabelRecorded { handle, from_file: args.from_file.clone() }).into_parts();
        let info = store::RunInfo::new(&given, &(), &request).unwrap_or_else(|e| out.fail(format!("error: {e}")));
        if let Err(e) = store.apply_label(planned, &info) {
            drop(info);
            out.fail(format!("error: {e}"));
        }
        let invocation = info.finish(&store).unwrap_or_else(|e| out.fail(format!("error: {e}")));
        out.data_line(format_args!(
            "labelled  {primary_kind} {}  @{label}  (invocation {})",
            primary_id.short12(),
            invocation.seq()
        ));
        if let Some(before) = invocation.took_label_from() {
            out.say(format_args!(
                "label: @{label} now names invocation {}, moved from invocation {before} (earlier holder is @{label}~1)",
                invocation.seq()
            ));
        }
    }
    out.say(format_args!("label: recorded {total} label assignment(s)"));
}

#[expect(clippy::disallowed_methods, reason = "reads the user-supplied --from-file TSV mapping")]
fn parse_label_file(path: &std::path::Path) -> Result<Vec<(Option<usize>, String, String)>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut rows = Vec::new();
    let mut saw_header = false;
    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = raw_line.split('\t').collect();
        if parts.len() != 2 {
            return Err(format!(
                "{}: line {line_no}: expected two tab-separated columns (<handle>\\t<label>), got {} field(s)",
                path.display(),
                parts.len()
            ));
        }
        let handle = parts[0].trim();
        let label = parts[1].trim();
        if rows.is_empty()
            && !saw_header
            && matches!(handle.to_ascii_lowercase().as_str(), "run_id" | "handle" | "run")
            && label.eq_ignore_ascii_case("label")
        {
            saw_header = true;
            continue;
        }
        if handle.is_empty() {
            return Err(format!("{}: line {line_no}: empty handle in column 1", path.display()));
        }
        if label.is_empty() {
            return Err(format!("{}: line {line_no}: empty label in column 2", path.display()));
        }
        rows.push((Some(line_no), handle.to_string(), label.to_string()));
    }
    if rows.is_empty() {
        return Err(format!("{}: contains no handle-to-label mappings", path.display()));
    }
    Ok(rows)
}
