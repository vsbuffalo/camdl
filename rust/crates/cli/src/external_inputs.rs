//! Binding a model's external inputs: the files that supply its
//! `external("NAME")` tables and `data = external("NAME")` forcings, and
//! expanding any `AtUnbound` schedules that reference bound tables.
//!
//! A model declares an external input by name only; the file is chosen when
//! the model is run, with `--table NAME=FILE` on the command line or
//! `[data.tables] NAME = "FILE"` in a fit config. [`bind`] is the only
//! function that reads a bound file into the model: it replaces each
//! [`TableValues::External`] with [`TableValues::Scalars`] or
//! [`TableValues::Lists`], each [`InterpSource::External`] with the knots read
//! from it, and each [`InterventionSchedule::AtUnbound`] with `AtTimes` or
//! `AtTimesExpr`, so the model that reaches `sim::CompiledModel::new` carries
//! no external source and no unbound schedule.
//!
//! The file's bytes are a run input, held where each command holds its
//! inputs (a simulation cell's parameters, a fit problem's
//! `FitProblemIdentity::tables`); the model's own hash covers only the
//! declaration.
//!
//! An external table's file uses the exact same long-format delimited rules
//! as compile-time `read("path")` (proposal
//! `2026-11-30-tables-lists-and-one-file-format.md` §4): separator from the
//! extension (`.csv` → `,`, `.tsv` → `\t`), leading UTF-8 BOM stripped,
//! line splitting strips only `\r\n`/`\n` (never trailing tabs), blank and `#`
//! lines skipped, cells trimmed of ASCII spaces, first remaining line the
//! header with no duplicate column names, every data row matching header
//! width, index columns matched by axis label, value column matched by table
//! name, levels validated against `model.model_structure.dimensions`, values
//! validated against `table.kind` before applying `scale`, ISO dates accepted
//! on `instant` tables (with `origin`) and refused on `duration` tables.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use ir::expr::{BinOp, Expr, UnOp};
use ir::intervention::{FireSource, InterventionSchedule, ScheduleEntry};
use ir::parameter::ParamKind;
use ir::table::{CellCount, ExternalTable, Table, TableAxis, TableDefault, TableValues};
use ir::time_func::{ExternalSeries, InterpSource, TimeFuncKind};

/// Where a binding was written, so a refusal can quote it back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindingOrigin {
    /// `--table NAME=FILE`.
    Cli,
    /// `[data.tables] NAME = "FILE"` in a fit config.
    FitConfig,
}

impl BindingOrigin {
    /// The binding as the user wrote it.
    fn spell(self, name: &str, path: &Path) -> String {
        match self {
            BindingOrigin::Cli => format!("--table {name}={}", path.display()),
            BindingOrigin::FitConfig => format!("[data.tables] {name} = \"{}\"", path.display()),
        }
    }
}

/// One bound file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Binding {
    pub path:   PathBuf,
    pub origin: BindingOrigin,
}

/// External name → the file bound to it. The command line is laid over a
/// fit config ([`ExternalBindings::overlay`]), as `--data` is over
/// `[data.observations]`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExternalBindings {
    entries: BTreeMap<String, Binding>,
}

impl ExternalBindings {
    /// No bindings: a model with no external input binds against this.
    pub fn none() -> Self {
        Self::default()
    }

    /// `--table NAME=FILE` pairs.
    pub fn from_cli<I, S, P>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (S, P)>,
        S: Into<String>,
        P: Into<PathBuf>,
    {
        Self::with_origin(pairs, BindingOrigin::Cli)
    }

    /// A fit config's `[data.tables]`, its paths already anchored at the
    /// config's directory.
    pub fn from_fit_config<I, S, P>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (S, P)>,
        S: Into<String>,
        P: Into<PathBuf>,
    {
        Self::with_origin(pairs, BindingOrigin::FitConfig)
    }

    /// `self` with every binding in `top` replacing the one of the same name.
    pub fn overlay(mut self, top: ExternalBindings) -> Self {
        self.entries.extend(top.entries);
        self
    }

    fn with_origin<I, S, P>(pairs: I, origin: BindingOrigin) -> Self
    where
        I: IntoIterator<Item = (S, P)>,
        S: Into<String>,
        P: Into<PathBuf>,
    {
        let entries = pairs
            .into_iter()
            .map(|(name, path)| (name.into(), Binding { path: path.into(), origin }))
            .collect();
        ExternalBindings { entries }
    }

    pub fn get(&self, name: &str) -> Option<&Binding> {
        self.entries.get(name)
    }

    /// (name, binding), sorted by name.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Binding)> {
        self.entries.iter().map(|(n, b)| (n.as_str(), b))
    }
}

/// One bound file as [`bind`] read it: the path, the bytes, their digest, and
/// (when read by at least one external table) the columns read vs left unread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundFile {
    pub path:           PathBuf,
    pub bytes:          Vec<u8>,
    pub digest:         store::Key,
    /// Column headers read by at least one table (or forcing) from this file,
    /// in header order. Populated when at least one external table reads this
    /// file.
    pub columns_read:   Vec<String>,
    /// Column headers left unread by every reader of this file, in header
    /// order. Populated when at least one external table reads this file.
    pub columns_unread: Vec<String>,
}

/// Every file [`bind`] read, by external name. The values bound into the model,
/// the digests a run's identity folds and the copy a fit stores all come from
/// this one read, so they cannot disagree about which bytes were used.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BoundFiles {
    files: BTreeMap<String, BoundFile>,
}

impl BoundFiles {
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    /// (name, file), sorted by name.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &BoundFile)> {
        self.files.iter().map(|(n, f)| (n.as_str(), f))
    }

    /// Informational notices (`Severity::Info`, code `"external-table-columns"`),
    /// one per bound file read by at least one external table, naming the
    /// columns read and those left unread.
    pub fn column_notices(&self) -> Vec<crate::out::notice::Notice> {
        let mut out = Vec::new();
        for (name, bf) in &self.files {
            if bf.columns_read.is_empty() && bf.columns_unread.is_empty() {
                continue;
            }
            let read_list = bf.columns_read.join(", ");
            let msg = if bf.columns_unread.is_empty() {
                format!(
                    "external input '{name}' ({}): read columns: {read_list} (no unread columns)",
                    bf.path.display(),
                )
            } else {
                format!(
                    "external input '{name}' ({}): read columns: {read_list}; unread columns: {}",
                    bf.path.display(),
                    bf.columns_unread.join(", "),
                )
            };
            out.push(crate::out::notice::Notice::info("external-table-columns", msg));
        }
        out
    }
}

/// Emit each bound table file's `external-table-columns` informational notice
/// through `out`.
pub fn emit_column_notices(out: &crate::out::Out, bound: &BoundFiles) {
    for n in bound.column_notices() {
        out.notice(&n);
    }
}

/// A declaration in the model that reads an external input.
#[derive(Debug, Clone, PartialEq)]
enum Reader {
    Table { table: String },
    Forcing { forcing: String },
}

impl Reader {
    fn describe(&self) -> String {
        match self {
            Reader::Table { table } => format!("table '{table}'"),
            Reader::Forcing { forcing } => format!("forcing '{forcing}'"),
        }
    }
}

/// Why a model's external inputs could not be bound. Every variant names the
/// external input; the ones about a file name the file and the binding that
/// chose it.
#[derive(Debug, Clone, PartialEq)]
pub enum BindError {
    /// The model reads `name` and nothing binds it.
    Unbound { name: String, readers: Vec<String> },
    /// A binding names an input the model does not declare.
    Undeclared { name: String, binding: String, declared: Vec<String> },
    /// The bound file could not be read.
    Unreadable { name: String, binding: String, error: String },
    /// The bound file does not hold what a declaration reads from it.
    Mismatch { name: String, binding: String, reader: String, problem: String },
    /// An `AtUnbound` schedule could not be expanded against the bound tables.
    Schedule { intervention: String, problem: String },
}

impl std::fmt::Display for BindError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BindError::Unbound { name, readers } => write!(
                f,
                "external input '{name}' has no file: {} read{} it.\n  \
                 Fix: bind one with `--table {name}=FILE`, or in the fit config \
                 `[data.tables] {name} = \"FILE\"`.",
                readers.join(" and "),
                if readers.len() == 1 { "s" } else { "" },
            ),
            BindError::Undeclared { name, binding, declared } => {
                let declared = if declared.is_empty() {
                    "the model declares no external input".to_string()
                } else {
                    format!("the model's external inputs are: {}", declared.join(", "))
                };
                write!(
                    f,
                    "external input '{name}' is bound ({binding}) but the model does \
                     not declare it; {declared}.\n  \
                     Fix: correct the name, or remove the binding."
                )
            }
            BindError::Unreadable { name, binding, error } => {
                write!(f, "external input '{name}': cannot read the file ({binding}): {error}")
            }
            BindError::Mismatch { name, binding, reader, problem } => write!(
                f,
                "external input '{name}' ({binding}) does not match what {reader} \
                 reads from it: {problem}"
            ),
            BindError::Schedule { intervention, problem } => write!(
                f,
                "schedule of '{intervention}': {problem}"
            ),
        }
    }
}

impl std::error::Error for BindError {}

/// The model's external inputs: each name and the declarations that read it.
fn declared(model: &ir::Model) -> BTreeMap<String, Vec<Reader>> {
    let mut out: BTreeMap<String, Vec<Reader>> = BTreeMap::new();
    for t in &model.tables {
        if let TableValues::External(e) = &t.values {
            out.entry(e.external.clone()).or_default().push(Reader::Table { table: t.name.clone() });
        }
    }
    for tf in &model.time_functions {
        if let TimeFuncKind::Interpolated(i) = &tf.kind {
            if let InterpSource::External(e) = &i.source {
                out.entry(e.external.clone())
                    .or_default()
                    .push(Reader::Forcing { forcing: tf.name.clone() });
            }
        }
    }
    out
}

/// Whether `model` declares any external input or unbound schedule still to be
/// bound/expanded.
pub fn declares_any(model: &ir::Model) -> bool {
    !declared(model).is_empty()
        || model.interventions.iter().any(|iv| {
            matches!(
                iv.fire.schedule(),
                Some(InterventionSchedule::AtUnbound(_))
            )
        })
}

/// Binds every external input of `model` from `bindings`, in place, and
/// expands every `InterventionSchedule::AtUnbound` into `AtTimes` or
/// `AtTimesExpr`.
///
/// Refuses, naming the input: a declared input with no binding; a binding for
/// a name the model does not declare; a file that cannot be read; a table file
/// that violates the long-format rules (§4 of proposal
/// `2026-11-30-tables-lists-and-one-file-format.md`); or a forcing file without
/// the declared columns, with an unparseable cell, or with no row for the
/// forcing's stratum. Each bound file is read once, however many declarations
/// read it; what was read (including per-file read/unread column summaries) is
/// returned.
#[expect(clippy::disallowed_methods, reason = "reads each file bound to an external input (`--table`, declared `#[input(identity)]` on the model overrides, or a fit config's `[data.tables]`) and returns its bytes and digest for the caller's identity; `camdl eval`, which stores nothing, drops them")]
pub fn bind(model: &mut ir::Model, bindings: &ExternalBindings) -> Result<BoundFiles, BindError> {
    let declared = declared(model);
    for (name, binding) in bindings.iter() {
        if !declared.contains_key(name) {
            return Err(BindError::Undeclared {
                name: name.to_string(),
                binding: binding.origin.spell(name, &binding.path),
                declared: declared.keys().cloned().collect(),
            });
        }
    }

    let mut read = BoundFiles::default();
    if !declared.is_empty() {
        let mut files: BTreeMap<&str, (String, String)> = BTreeMap::new();
        for (name, readers) in &declared {
            let Some(binding) = bindings.get(name) else {
                return Err(BindError::Unbound {
                    name: name.clone(),
                    readers: readers.iter().map(Reader::describe).collect(),
                });
            };
            let spelled = binding.origin.spell(name, &binding.path);
            let unreadable = |error: String| BindError::Unreadable {
                name: name.clone(),
                binding: spelled.clone(),
                error,
            };
            let bytes = std::fs::read(&binding.path).map_err(|e| unreadable(e.to_string()))?;
            let text = String::from_utf8(bytes.clone())
                .map_err(|_| unreadable("the file is not UTF-8 text".to_string()))?;
            read.files.insert(name.clone(), BoundFile {
                path: binding.path.clone(),
                digest: store::Key::digest_bytes(&bytes),
                bytes,
                columns_read: Vec::new(),
                columns_unread: Vec::new(),
            });
            files.insert(name.as_str(), (spelled, text));
        }

        let mismatch = |name: &str, binding: &str, reader: &Reader, problem: String| {
            BindError::Mismatch {
                name: name.to_string(),
                binding: binding.to_string(),
                reader: reader.describe(),
                problem,
            }
        };

        let dim_levels: HashMap<&str, &[String]> = model
            .model_structure
            .as_ref()
            .map(|ms| ms.dimensions.iter().map(|d| (d.name.as_str(), d.values.as_slice())).collect())
            .unwrap_or_default();
        let all_declared_dims: HashSet<&str> = dim_levels.keys().copied().collect();

        // Track columns read across all tables (and any co-located forcings)
        // per bound file, preserving the file's header order.
        struct FileCols {
            header: Vec<String>,
            read: HashSet<String>,
            has_table_reader: bool,
        }
        let mut file_cols: BTreeMap<String, FileCols> = BTreeMap::new();

        let origin = model.origin.clone();
        let time_unit = model.time_unit.clone();

        for table in &mut model.tables {
            let TableValues::External(ext) = &table.values else { continue };
            let ext_clone = ext.clone();
            let (binding, text) = &files[ext_clone.external.as_str()];
            let reader = Reader::Table { table: table.name.clone() };
            let path = &bindings.get(&ext_clone.external).expect("bound above").path;
            let (values, header, cols_read) = read_table(
                text,
                path,
                table,
                &ext_clone,
                &dim_levels,
                &all_declared_dims,
                origin.as_deref(),
                &time_unit,
            )
            .map_err(|problem| mismatch(&ext_clone.external, binding, &reader, problem))?;

            let entry = file_cols
                .entry(ext_clone.external.clone())
                .or_insert_with(|| FileCols {
                    header,
                    read: HashSet::new(),
                    has_table_reader: true,
                });
            entry.has_table_reader = true;
            entry.read.extend(cols_read);
            table.values = values;
        }

        for tf in &mut model.time_functions {
            let TimeFuncKind::Interpolated(interp) = &mut tf.kind else { continue };
            let InterpSource::External(series) = &interp.source else { continue };
            let (binding, text) = &files[series.external.as_str()];
            let reader = Reader::Forcing { forcing: tf.name.clone() };
            let path = &bindings.get(&series.external).expect("bound above").path;
            let (times, values) = read_series(text, path, series, origin.as_deref(), &time_unit)
                .map_err(|problem| mismatch(&series.external, binding, &reader, problem))?;
            if let Some(entry) = file_cols.get_mut(&series.external) {
                entry.read.insert(series.time_col.clone());
                entry.read.insert(series.value_col.clone());
                if let Some(k) = &series.key {
                    entry.read.insert(k.column.clone());
                }
            }
            interp.source = InterpSource::Knots { times, values };
        }

        for (name, fc) in file_cols {
            if !fc.has_table_reader {
                continue;
            }
            if let Some(bf) = read.files.get_mut(&name) {
                for col in fc.header {
                    if fc.read.contains(&col) {
                        bf.columns_read.push(col);
                    } else {
                        bf.columns_unread.push(col);
                    }
                }
            }
        }
    }

    expand_unbound_schedules(model)?;
    Ok(read)
}

// ── Shared delimited file helpers ─────────────────────────────────────────────

fn separator_for_path(path: &Path, what: &str) -> Result<char, String> {
    match path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
        Some("csv") => Ok(','),
        Some("tsv") => Ok('\t'),
        other => Err(format!(
            "{what} must be a long-format .csv or .tsv file with a header row (got {})",
            other.map(|e| format!("'.{e}'")).unwrap_or_else(|| "no extension".to_string())
        )),
    }
}

/// Strip a leading UTF-8 BOM on line 1, split on `\r\n` or `\n` (never
/// stripping trailing tabs or spaces), and skip whitespace-only lines and
/// lines whose first non-space character is `#`. Yields `(1-based row, line)`.
fn delimited_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    text.lines().enumerate().filter_map(|(i, line)| {
        if line.trim().is_empty() || line.trim_start_matches(' ').starts_with('#') {
            None
        } else {
            Some((i + 1, line))
        }
    })
}

fn split_cells(line: &str, sep: char) -> Vec<&str> {
    line.split(sep).map(|c| c.trim_matches(' ')).collect()
}

// ── Unified long-format table reader ──────────────────────────────────────────

#[allow(clippy::too_many_arguments)]
fn read_table(
    text: &str,
    path: &Path,
    table: &Table,
    ext: &ExternalTable,
    dim_levels: &HashMap<&str, &[String]>,
    all_declared_dims: &HashSet<&str>,
    origin: Option<&str>,
    time_unit: &str,
) -> Result<(TableValues, Vec<String>, Vec<String>), String> {
    let sep = separator_for_path(path, "an external table file")?;
    let mut lines = delimited_lines(text);
    let Some((_, header_line)) = lines.next() else {
        return Err("the file is empty (no header row)".to_string());
    };
    let header: Vec<&str> = split_cells(header_line, sep);

    // Refuse any blank or duplicate column header anywhere in the file.
    let mut header_index: HashMap<&str, usize> = HashMap::with_capacity(header.len());
    for (i, &col) in header.iter().enumerate() {
        if col.is_empty() {
            return Err(format!(
                "blank column header at column {} (the file's columns are: {})",
                i + 1,
                header.join(", ")
            ));
        }
        if header_index.insert(col, i).is_some() {
            return Err(format!(
                "duplicate column header '{col}' (the file's columns are: {})",
                header.join(", ")
            ));
        }
    }

    // Match index columns by each axis's label and the value column by table.name.
    let mut expected_cols: Vec<&str> = table.axes.iter().map(|a| a.label.as_str()).collect();
    expected_cols.push(table.name.as_str());

    let mut missing_cols: Vec<&str> = Vec::new();
    let mut axis_col_indices: Vec<usize> = Vec::with_capacity(table.axes.len());
    for axis in &table.axes {
        match header_index.get(axis.label.as_str()) {
            Some(&i) => axis_col_indices.push(i),
            None => missing_cols.push(axis.label.as_str()),
        }
    }
    let value_col_idx = match header_index.get(table.name.as_str()) {
        Some(&i) => Some(i),
        None => {
            missing_cols.push(table.name.as_str());
            None
        }
    };
    if !missing_cols.is_empty() {
        return Err(format!(
            "missing expected column{} {}; expected [{}], but the file header has [{}]",
            if missing_cols.len() == 1 { "" } else { "s" },
            missing_cols.iter().map(|c| format!("'{c}'")).collect::<Vec<_>>().join(", "),
            expected_cols.join(", "),
            header.join(", "),
        ));
    }
    let value_col_idx = value_col_idx.expect("checked missing_cols above");

    // Validate `ignore` entries: must exist in the file header and must not
    // name an axis or value column of this table.
    let read_set: HashSet<&str> = expected_cols.iter().copied().collect();
    for ig in &ext.ignore {
        if read_set.contains(ig.as_str()) {
            return Err(format!(
                "`ignore` lists column '{ig}', which is an axis or value column of table '{}'",
                table.name
            ));
        }
        if !header_index.contains_key(ig.as_str()) {
            return Err(format!(
                "`ignore` lists column '{ig}', which is not present in the file header [{}]",
                header.join(", ")
            ));
        }
    }

    // Resolve each axis's ordered levels (carried directly on the axis, so
    // non-stratifying dimensions like `round` or `week` work identically to
    // stratifying ones; fall back to `model_structure` only if omitted).
    let mut axis_levels: Vec<&[String]> = Vec::with_capacity(table.axes.len());
    let mut axis_level_maps: Vec<HashMap<&str, usize>> = Vec::with_capacity(table.axes.len());
    for axis in &table.axes {
        let levels: &[String] = if !axis.levels.is_empty() {
            axis.levels.as_slice()
        } else if let Some(&lvs) = dim_levels.get(axis.dim.as_str()) {
            lvs
        } else {
            return Err(format!(
                "dimension '{}' for axis '{}' of table '{}' has no levels",
                axis.dim, axis.label, table.name
            ));
        };
        let map: HashMap<&str, usize> =
            levels.iter().enumerate().map(|(i, lv)| (lv.as_str(), i)).collect();
        axis_levels.push(levels);
        axis_level_maps.push(map);
    }

    // Refuse any unread column whose header matches a declared dimension not on
    // this table, unless explicitly acknowledged in `ext.ignore`.
    let table_dims: HashSet<&str> = table.axes.iter().map(|a| a.dim.as_str()).collect();
    let mut declared_dims: HashSet<&str> = all_declared_dims.clone();
    for d in &ext.declared_dimensions {
        declared_dims.insert(d.as_str());
    }
    let ignored_set: HashSet<&str> = ext.ignore.iter().map(String::as_str).collect();
    for &col in &header {
        if !read_set.contains(col)
            && declared_dims.contains(col)
            && !table_dims.contains(col)
            && !ignored_set.contains(col)
        {
            return Err(format!(
                "unread column '{col}' is a declared dimension that is not an axis of table '{}'. \
                 Add '{col}' as an axis, remove column '{col}' from the file, or acknowledge it \
                 with `ignore = [\"{col}\"]`",
                table.name
            ));
        }
    }

    // Compute total cell count (0 axes → 1 cell).
    let mut cell_count: usize = 1;
    for levels in &axis_levels {
        cell_count = cell_count.checked_mul(levels.len()).ok_or_else(|| {
            format!("table '{}' axis cardinalities overflow cell count", table.name)
        })?;
    }

    if !ext.scale.is_finite() || ext.scale <= 0.0 {
        return Err(format!(
            "table '{}' has invalid unit scale {} (must be finite and positive)",
            table.name, ext.scale
        ));
    }

    let mut scalar_slots: Vec<Option<f64>> = match ext.cell {
        CellCount::One => vec![None; cell_count],
        CellCount::Many => Vec::new(),
    };
    let mut list_buckets: Vec<Vec<Expr>> = match ext.cell {
        CellCount::One => Vec::new(),
        CellCount::Many => vec![Vec::new(); cell_count],
    };

    for (row, line) in lines {
        let cells = split_cells(line, sep);
        if cells.len() != header.len() {
            return Err(format!(
                "row {row}: expected {} column{} (matching the header), got {}",
                header.len(),
                if header.len() == 1 { "" } else { "s" },
                cells.len(),
            ));
        }

        // Resolve axis coordinates into row-major linear cell index.
        let mut cell_idx: usize = 0;
        for (ax_i, axis) in table.axes.iter().enumerate() {
            let level = cells[axis_col_indices[ax_i]];
            let Some(&pos) = axis_level_maps[ax_i].get(level) else {
                return Err(format!(
                    "row {row}: unknown level '{level}' in column '{}' for dimension '{}' \
                     (valid levels: {})",
                    axis.label,
                    axis.dim,
                    axis_levels[ax_i].join(", "),
                ));
            };
            cell_idx = cell_idx * axis_levels[ax_i].len() + pos;
        }

        let raw_cell = cells[value_col_idx];
        let raw_val = parse_table_value(raw_cell, row, &table.name, table.kind, origin, time_unit)?;
        if !ir::table::kind_accepts_value(table.kind, raw_val) {
            return Err(format!(
                "row {row}: value {raw_val} in column '{}' is outside the valid range for kind `{}`",
                table.name, table.kind
            ));
        }
        let scaled = raw_val * ext.scale;
        if !scaled.is_finite() {
            return Err(format!(
                "row {row}: value {raw_val} in column '{}' scaled by {} is not finite ({scaled})",
                table.name, ext.scale
            ));
        }

        match ext.cell {
            CellCount::One => {
                if scalar_slots[cell_idx].is_some() {
                    return Err(format!(
                        "row {row}: duplicate entry for key ({})",
                        describe_coords(cell_idx, &table.axes, &axis_levels),
                    ));
                }
                scalar_slots[cell_idx] = Some(scaled);
            }
            CellCount::Many => {
                list_buckets[cell_idx].push(Expr::const_(scaled));
            }
        }
    }

    let values = match ext.cell {
        CellCount::One => {
            let default_scaled: Option<f64> = match &ext.default {
                None => None,
                Some(TableDefault::Value(v)) => {
                    if !ir::table::kind_accepts_value(table.kind, *v) {
                        return Err(format!(
                            "default value {v} on table '{}' is outside the valid range for kind `{}`",
                            table.name, table.kind
                        ));
                    }
                    let scaled = v * ext.scale;
                    if !scaled.is_finite() {
                        return Err(format!(
                            "default value {v} on table '{}' scaled by {} is not finite ({scaled})",
                            table.name, ext.scale
                        ));
                    }
                    Some(scaled)
                }
                Some(TableDefault::EmptyList) => {
                    return Err(format!(
                        "table '{}' is a scalar table and cannot use `default = []`",
                        table.name
                    ));
                }
            };

            let mut out = Vec::with_capacity(cell_count);
            let mut missing: Vec<String> = Vec::new();
            for (idx, slot) in scalar_slots.into_iter().enumerate() {
                match (slot, default_scaled) {
                    (Some(v), _) => out.push(Expr::const_(v)),
                    (None, Some(def)) => out.push(Expr::const_(def)),
                    (None, None) => {
                        if missing.len() < 5 {
                            missing.push(describe_coords(idx, &table.axes, &axis_levels));
                        }
                    }
                }
            }
            if !missing.is_empty() {
                return Err(format!(
                    "missing cell{} with no `default` declared: {}",
                    if missing.len() == 1 { "" } else { "s" },
                    missing.join("; "),
                ));
            }
            TableValues::Scalars(out)
        }
        CellCount::Many => {
            let allow_empty_cell = match &ext.default {
                None => table.axes.is_empty(),
                Some(TableDefault::EmptyList) => {
                    if table.axes.is_empty() {
                        return Err(format!(
                            "table '{}' has no axes and cannot use `default = []`",
                            table.name
                        ));
                    }
                    true
                }
                Some(TableDefault::Value(_)) => {
                    return Err(format!(
                        "table '{}' is a list table and cannot use a scalar `default`",
                        table.name
                    ));
                }
            };

            if !allow_empty_cell {
                let missing: Vec<String> = list_buckets
                    .iter()
                    .enumerate()
                    .filter(|(_, b)| b.is_empty())
                    .take(5)
                    .map(|(idx, _)| describe_coords(idx, &table.axes, &axis_levels))
                    .collect();
                if !missing.is_empty() {
                    return Err(format!(
                        "no rows for cell{}: {} (add rows or declare `default = []`)",
                        if missing.len() == 1 { "" } else { "s" },
                        missing.join("; "),
                    ));
                }
            }

            let mut offsets = Vec::with_capacity(cell_count + 1);
            let mut flat = Vec::new();
            offsets.push(0);
            for bucket in list_buckets {
                flat.extend(bucket);
                offsets.push(flat.len());
            }
            TableValues::Lists { offsets, values: flat }
        }
    };

    let header_owned: Vec<String> = header.into_iter().map(str::to_string).collect();
    let cols_read: Vec<String> = expected_cols.into_iter().map(str::to_string).collect();
    Ok((values, header_owned, cols_read))
}

fn parse_table_value(
    cell: &str,
    row: usize,
    col_name: &str,
    kind: ParamKind,
    origin: Option<&str>,
    time_unit: &str,
) -> Result<f64, String> {
    if cell.is_empty() {
        return Err(format!("row {row}: blank value in column '{col_name}'"));
    }
    match kind {
        ParamKind::Instant => match cell.parse::<f64>() {
            Ok(v) if v.is_finite() => Ok(v),
            Ok(_) => Err(format!(
                "row {row}: non-finite value '{cell}' in column '{col_name}'"
            )),
            Err(_) => match ir::caltime::parse_iso_date(cell) {
                Ok(_) => match origin {
                    Some(o) => ir::caltime::date_to_internal(o, cell, time_unit).map_err(|e| {
                        format!("row {row}: date '{cell}' in column '{col_name}': {e}")
                    }),
                    None => Err(format!(
                        "row {row}: value '{cell}' in column '{col_name}' is a calendar date, \
                         but the model declares no `origin`; add `origin = date(\"YYYY-MM-DD\")` \
                         to the model, or use numbers in model time"
                    )),
                },
                Err(
                    e @ (ir::caltime::CalError::ZoneUnsupported { .. }
                    | ir::caltime::CalError::DatetimeUnsupported(_)
                    | ir::caltime::CalError::OutOfRange(_)),
                ) => Err(format!("row {row}: value '{cell}' in column '{col_name}': {e}")),
                Err(_) => Err(format!(
                    "row {row}: value '{cell}' in column '{col_name}' is neither a finite number \
                     nor an ISO date ('YYYY-MM-DD')"
                )),
            },
        },
        ParamKind::Duration => {
            if ir::caltime::parse_iso_date(cell).is_ok() {
                return Err(format!(
                    "row {row}: value '{cell}' in column '{col_name}' is an ISO date, which is \
                     not valid for a `duration` table (a duration is a length; use `instant` \
                     for a date)"
                ));
            }
            match cell.parse::<f64>() {
                Ok(v) if v.is_finite() => Ok(v),
                Ok(_) => Err(format!(
                    "row {row}: non-finite value '{cell}' in column '{col_name}'"
                )),
                Err(_) => Err(format!(
                    "row {row}: value '{cell}' in column '{col_name}' is not a number"
                )),
            }
        }
        ParamKind::Count
        | ParamKind::Rate
        | ParamKind::Probability
        | ParamKind::Positive
        | ParamKind::Real => match cell.parse::<f64>() {
            Ok(v) if v.is_finite() => Ok(v),
            Ok(_) => Err(format!(
                "row {row}: non-finite value '{cell}' in column '{col_name}'"
            )),
            Err(_) => {
                if ir::caltime::parse_iso_date(cell).is_ok() {
                    Err(format!(
                        "row {row}: value '{cell}' in column '{col_name}' is an ISO date, which \
                         is only valid for an `instant` table (this table has kind `{kind}`)"
                    ))
                } else {
                    Err(format!(
                        "row {row}: value '{cell}' in column '{col_name}' is not a number"
                    ))
                }
            }
        },
    }
}

/// Human-readable coordinate description for row-major `cell_idx` (e.g.
/// `src=north, dst=south`).
fn describe_coords(mut cell_idx: usize, axes: &[TableAxis], axis_levels: &[&[String]]) -> String {
    if axes.is_empty() {
        return "scalar cell".to_string();
    }
    let mut parts = vec![String::new(); axes.len()];
    for i in (0..axes.len()).rev() {
        let sz = axis_levels[i].len();
        let pos = cell_idx % sz;
        cell_idx /= sz;
        parts[i] = format!("{}={}", axes[i].label, axis_levels[i][pos]);
    }
    parts.join(", ")
}

// ── Schedule expansion (AtUnbound → AtTimes / AtTimesExpr) ───────────────────

/// Expand every `InterventionSchedule::AtUnbound(entries)` on
/// `model.interventions`, preserving `iv.schedule_sources`.
fn expand_unbound_schedules(model: &mut ir::Model) -> Result<(), BindError> {
    let has_unbound = model.interventions.iter().any(|iv| {
        matches!(iv.fire.schedule(), Some(InterventionSchedule::AtUnbound(_)))
    });
    if !has_unbound {
        return Ok(());
    }

    // Snapshot bound scalar and list tables and model constants so we can
    // borrow them while mutating `model.interventions`.
    let scalar_tables: HashMap<String, Vec<Expr>> = model
        .tables
        .iter()
        .filter_map(|t| match &t.values {
            TableValues::Scalars(vs) => Some((t.name.clone(), vs.clone())),
            _ => None,
        })
        .collect();
    let list_tables: HashMap<String, (Vec<usize>, Vec<Expr>)> = model
        .tables
        .iter()
        .filter_map(|t| match &t.values {
            TableValues::Lists { offsets, values } => {
                Some((t.name.clone(), (offsets.clone(), values.clone())))
            }
            _ => None,
        })
        .collect();
    let const_values: HashMap<&str, f64> =
        model.constants.iter().map(|c| (c.name.as_str(), c.value)).collect();

    for iv in &mut model.interventions {
        let FireSource::Scheduled(InterventionSchedule::AtUnbound(entries)) = &iv.fire else {
            continue;
        };
        let mut expanded: Vec<Expr> = Vec::new();
        for entry in entries {
            match entry {
                ScheduleEntry::List { table, cell } => {
                    let Some((offsets, values)) = list_tables.get(table) else {
                        return Err(BindError::Schedule {
                            intervention: iv.name.clone(),
                            problem: format!(
                                "list table '{table}' was not found or is not a bound list table"
                            ),
                        });
                    };
                    if *cell + 1 >= offsets.len() {
                        return Err(BindError::Schedule {
                            intervention: iv.name.clone(),
                            problem: format!(
                                "list table '{table}' cell index {cell} is out of range \
                                 (table has {} cell{})",
                                offsets.len().saturating_sub(1),
                                if offsets.len().saturating_sub(1) == 1 { "" } else { "s" },
                            ),
                        });
                    }
                    expanded.extend_from_slice(&values[offsets[*cell]..offsets[*cell + 1]]);
                }
                ScheduleEntry::Time(expr) => {
                    let subst = subst_scalar_tables(expr, &scalar_tables, &const_values).map_err(
                        |problem| BindError::Schedule {
                            intervention: iv.name.clone(),
                            problem,
                        },
                    )?;
                    expanded.push(subst);
                }
            }
        }

        // Fold each entry to a constant `f64` where possible. Constant entries
        // become `Expr::const_(v)` even in a mixed schedule so collision checks
        // see them as `ResolvedExpr::Const(v)`.
        let mut folded: Vec<f64> = Vec::with_capacity(expanded.len());
        let mut all_const = true;
        for expr in &mut expanded {
            match const_eval_expr(expr, &const_values) {
                Some(v) if v.is_finite() => {
                    *expr = Expr::const_(v);
                    folded.push(v);
                }
                _ => {
                    all_const = false;
                }
            }
        }

        // `iv.schedule_sources` is preserved untouched.
        iv.fire = if all_const {
            FireSource::Scheduled(InterventionSchedule::AtTimes(folded))
        } else {
            FireSource::Scheduled(InterventionSchedule::AtTimesExpr(expanded))
        };
    }

    Ok(())
}

/// Recursively substitute `Expr::TableLookup` targeting a bound scalar table
/// at a constant index with that table's cell expression.
fn subst_scalar_tables(
    expr: &Expr,
    scalar_tables: &HashMap<String, Vec<Expr>>,
    const_values: &HashMap<&str, f64>,
) -> Result<Expr, String> {
    use ir::expr::*;
    match expr {
        Expr::TableLookup(w) => {
            let new_indices: Vec<Expr> = w
                .table_lookup
                .indices
                .iter()
                .map(|i| subst_scalar_tables(i, scalar_tables, const_values))
                .collect::<Result<_, _>>()?;
            if let Some(vals) = scalar_tables.get(&w.table_lookup.table) {
                if new_indices.len() == 1 {
                    if let Some(idx_f) = const_eval_expr(&new_indices[0], const_values) {
                        if !idx_f.is_finite() {
                            return Err(format!(
                                "table lookup of '{}' has non-finite index {idx_f}",
                                w.table_lookup.table
                            ));
                        }
                        let idx = idx_f.floor() as isize;
                        if idx < 0 || (idx as usize) >= vals.len() {
                            return Err(format!(
                                "table lookup of '{}' index {idx} is out of range [0, {})",
                                w.table_lookup.table,
                                vals.len()
                            ));
                        }
                        return Ok(vals[idx as usize].clone());
                    }
                }
            }
            Ok(Expr::TableLookup(TableLookupWrap {
                table_lookup: TableLookupExpr {
                    table: w.table_lookup.table.clone(),
                    indices: new_indices,
                },
            }))
        }
        Expr::BinOp(w) => Ok(Expr::bin_op(
            w.bin_op.op.clone(),
            subst_scalar_tables(&w.bin_op.left, scalar_tables, const_values)?,
            subst_scalar_tables(&w.bin_op.right, scalar_tables, const_values)?,
        )),
        Expr::UnOp(w) => Ok(Expr::un_op(
            w.un_op.op.clone(),
            subst_scalar_tables(&w.un_op.arg, scalar_tables, const_values)?,
        )),
        Expr::Cond(w) => Ok(Expr::Cond(CondWrap {
            cond: CondExpr {
                pred: Box::new(subst_scalar_tables(&w.cond.pred, scalar_tables, const_values)?),
                then: Box::new(subst_scalar_tables(&w.cond.then, scalar_tables, const_values)?),
                else_: Box::new(subst_scalar_tables(&w.cond.else_, scalar_tables, const_values)?),
            },
        })),
        Expr::UncheckedDim(w) => Ok(Expr::UncheckedDim(UncheckedDimWrap {
            unchecked_dim: UncheckedDimExpr {
                inner: Box::new(subst_scalar_tables(
                    &w.unchecked_dim.inner,
                    scalar_tables,
                    const_values,
                )?),
                dim: w.unchecked_dim.dim,
                reason: w.unchecked_dim.reason.clone(),
            },
        })),
        Expr::Reduce(w) => Ok(Expr::Reduce(ReduceWrap {
            reduce: w
                .reduce
                .iter()
                .map(|e| subst_scalar_tables(e, scalar_tables, const_values))
                .collect::<Result<_, _>>()?,
        })),
        other => Ok(other.clone()),
    }
}

/// Const-fold an `Expr` to a finite `f64`, mirroring
/// `fit::contrasts::const_eval_expr` (`Const`, `ConstRef`, `UnitLiteral`,
/// `UncheckedDim`, unary `Neg`, `+ - * /`).
fn const_eval_expr(e: &Expr, const_values: &HashMap<&str, f64>) -> Option<f64> {
    let val = match e {
        Expr::Const(c) => c.value,
        Expr::ConstRef(c) => *const_values.get(c.const_ref.as_str())?,
        Expr::UnitLiteral(w) => w.unit_literal.value,
        Expr::UncheckedDim(w) => const_eval_expr(&w.unchecked_dim.inner, const_values)?,
        Expr::UnOp(w) => {
            let v = const_eval_expr(&w.un_op.arg, const_values)?;
            match w.un_op.op {
                UnOp::Neg => -v,
                _ => return None,
            }
        }
        Expr::BinOp(w) => {
            let l = const_eval_expr(&w.bin_op.left, const_values)?;
            let r = const_eval_expr(&w.bin_op.right, const_values)?;
            match w.bin_op.op {
                BinOp::Add => l + r,
                BinOp::Sub => l - r,
                BinOp::Mul => l * r,
                BinOp::Div if r != 0.0 => l / r,
                _ => return None,
            }
        }
        _ => return None,
    };
    val.is_finite().then_some(val)
}

// ── External forcing series reader ────────────────────────────────────────────

/// The knots an external forcing reads from `text`, as `camdlc` would write
/// them for `data = "path"`: `Const(t)` times and `Const(v)` values, each value
/// `Const(v) × Const(value_scale)` when the scale is not 1.
fn read_series(
    text: &str,
    path: &Path,
    series: &ExternalSeries,
    origin: Option<&str>,
    time_unit: &str,
) -> Result<(Vec<Expr>, Vec<Expr>), String> {
    let sep = separator_for_path(path, "a forcing's data file")?;
    let mut lines = delimited_lines(text);
    let Some((_, header_line)) = lines.next() else {
        return Err("the file is empty (no header row)".to_string());
    };
    let header: Vec<&str> = split_cells(header_line, sep);
    let column = |name: &str| -> Result<usize, String> {
        header.iter().position(|h| *h == name).ok_or_else(|| {
            format!("no column '{name}' in its header (the columns are: {})", header.join(", "))
        })
    };
    let time_i = column(&series.time_col)?;
    let value_i = column(&series.value_col)?;
    let key = match &series.key {
        Some(k) => Some((column(&k.column)?, k.level.as_str())),
        None => None,
    };

    let mut times = Vec::new();
    let mut values = Vec::new();
    for (row, line) in lines {
        let cells = split_cells(line, sep);
        let cell = |i: usize| cells.get(i).copied().unwrap_or("");
        if let Some((key_i, level)) = key {
            if cell(key_i) != level {
                continue;
            }
        }
        let t_cell = cell(time_i);
        let t = match t_cell.parse::<f64>() {
            Ok(t) => t,
            Err(_) => match origin {
                Some(o) if ir::caltime::parse_iso_date(t_cell).is_ok() => {
                    ir::caltime::date_to_internal(o, t_cell, time_unit).map_err(|e| {
                        format!("row {row}: time cell '{t_cell}' is not a resolvable date ({e:?})")
                    })?
                }
                None if ir::caltime::parse_iso_date(t_cell).is_ok() => {
                    return Err(format!(
                        "row {row}: time cell '{t_cell}' is a date but the model declares no \
                         origin; add `origin = date(\"YYYY-MM-DD\")` to the model, or use \
                         numbers in model time"
                    ))
                }
                _ => {
                    return Err(format!(
                        "row {row}: time cell '{t_cell}' in column '{}' is neither a number \
                         nor an ISO date",
                        series.time_col
                    ))
                }
            },
        };
        let v_cell = cell(value_i);
        let v: f64 = v_cell.parse().map_err(|_| {
            format!(
                "row {row}: value cell '{v_cell}' in column '{}' is not a number",
                series.value_col
            )
        })?;
        times.push(Expr::const_(t));
        values.push(if series.value_scale == 1.0 {
            Expr::const_(v)
        } else {
            Expr::bin_op(BinOp::Mul, Expr::const_(v), Expr::const_(series.value_scale))
        });
    }
    if times.is_empty() {
        return Err(match &series.key {
            Some(k) => format!("no rows where column '{}' = '{}'", k.column, k.level),
            None => "the file has a header but no data rows".to_string(),
        });
    }
    Ok((times, values))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ir::intervention::{Action, AddAction, Intervention, InterventionKind};
    use ir::model::{
        Compartment, CompartmentKind, Dimension, InitialConditions, Model, ModelStructure,
        OutputConfig, OutputSchedule, SimulationConfig,
    };
    use ir::table::OobPolicy;
    use tempfile::TempDir;

    fn base_model(dims: Vec<(&str, Vec<&str>)>, origin: Option<&str>, time_unit: &str) -> Model {
        Model {
            name: "ext_test".into(),
            version: "0.1".into(),
            time_unit: time_unit.into(),
            description: None,
            origin: origin.map(str::to_string),
            origin_rata_die: None,
            compartments: vec![Compartment { name: "S".into(), kind: CompartmentKind::Integer }],
            transitions: vec![],
            noise_processes: vec![],
            ode_equations: vec![],
            time_functions: vec![],
            tables: vec![],
            interventions: vec![],
            observations: vec![],
            parameters: vec![],
            constants: vec![],
            bindings: vec![],
            per_eval_bindings: vec![],
            initial_conditions: InitialConditions::constants([("S".into(), 100.0)]),
            derived_compartments: vec![],
            reparameterizations: vec![],
            ic_grad: Default::default(),
            output: OutputConfig {
                times: OutputSchedule::AtTimes(vec![0.0, 10.0]),
                trajectory: true,
                observations: false,
            },
            simulation: SimulationConfig {
                t_start: 0.0,
                t_end: 10.0,
                dt: Some(1.0),
                rng_seed: Some(1),
                integrator: Default::default(),
                t_end_anchor: None,
                t_start_anchor: None,
            },
            presets: vec![],
            model_structure: Some(ModelStructure {
                dimensions: dims
                    .into_iter()
                    .map(|(n, vs)| Dimension {
                        name: n.into(),
                        values: vs.into_iter().map(str::to_string).collect(),
                    })
                    .collect(),
                compartment_dims: Default::default(),
                base_compartments: vec!["S".into()],
                transmission_transitions: vec![],
                infectious_compartments: vec![],
            }),
            balance: None,
            identity_tracked_compartments: vec![],
            quantities: vec![],
            contrasts: vec![],
            lets: vec![],
        }
    }

    fn ext_table(
        name: &str,
        axes: &[(&str, &str)],
        kind: ParamKind,
        external: &str,
        cell: CellCount,
        default: Option<TableDefault>,
        scale: f64,
        ignore: &[&str],
    ) -> Table {
        Table {
            name: name.into(),
            axes: axes
                .iter()
                .map(|(l, d)| TableAxis { label: (*l).into(), dim: (*d).into(), levels: vec![] })
                .collect(),
            kind,
            values: TableValues::External(ExternalTable {
                external: external.into(),
                cell,
                default,
                scale,
                ignore: ignore.iter().map(|s| (*s).into()).collect(),
                declared_dimensions: vec![],
            }),
            out_of_bounds: OobPolicy::Error,
        }
    }

    fn write_tmp(dir: &TempDir, filename: &str, contents: &str) -> PathBuf {
        let p = dir.path().join(filename);
        std::fs::write(&p, contents).unwrap();
        p
    }

    #[test]
    fn scalar_table_row_order_bom_crlf_and_repeated_dim() {
        let dir = TempDir::new().unwrap();
        // Repeated dimension `patch` with labels `src` and `dst`, columns in
        // reverse order (`dst` before `src`), leading UTF-8 BOM, CRLF endings,
        // comment lines, blank lines, and extra metadata column `note`.
        let p = write_tmp(
            &dir,
            "mobility.tsv",
            "\u{FEFF}# leading comment\r\n\r\ndst\tsrc\tmobility\tnote\r\n  # inner comment\r\nb\ta\t2.0\tx\r\na\tb\t4.0\ty\r\n",
        );
        let mut m = base_model(vec![("patch", vec!["a", "b"])], None, "days");
        m.tables.push(ext_table(
            "mobility",
            &[("src", "patch"), ("dst", "patch")],
            ParamKind::Rate,
            "mob",
            CellCount::One,
            Some(TableDefault::Value(0.5)),
            0.1,
            &[],
        ));
        let bindings = ExternalBindings::from_cli([("mob", &p)]);
        let bound = bind(&mut m, &bindings).expect("valid long-format table");
        // Row-major: (a,a)=default(0.5*0.1), (a,b)=2.0*0.1, (b,a)=4.0*0.1, (b,b)=default(0.5*0.1)
        let TableValues::Scalars(vals) = &m.tables[0].values else {
            panic!("expected Scalars");
        };
        let nums: Vec<f64> = vals
            .iter()
            .map(|e| match e {
                Expr::Const(c) => c.value,
                other => panic!("expected Const, got {other:?}"),
            })
            .collect();
        assert_eq!(nums, vec![0.05, 0.2, 0.4, 0.05]);

        let bf = bound.iter().next().unwrap().1;
        assert_eq!(bf.columns_read, vec!["dst", "src", "mobility"]);
        assert_eq!(bf.columns_unread, vec!["note"]);
        let notices = bound.column_notices();
        assert_eq!(notices.len(), 1);
        assert_eq!(notices[0].code, "external-table-columns");
        assert!(notices[0].message.contains("unread columns: note"));
    }

    #[test]
    fn refuses_bad_extension_trailing_blank_short_row_dup_header_and_unknown_level() {
        let dir = TempDir::new().unwrap();
        let make_model = || {
            let mut m = base_model(vec![("patch", vec!["a", "b"])], None, "days");
            m.tables.push(ext_table(
                "pop",
                &[("patch", "patch")],
                ParamKind::Count,
                "pop",
                CellCount::One,
                None,
                1.0,
                &[],
            ));
            m
        };

        // Bad extension (.json)
        let p = write_tmp(&dir, "pop.json", "[1, 2]");
        let err = bind(&mut make_model(), &ExternalBindings::from_cli([("pop", &p)])).unwrap_err();
        assert!(err.to_string().contains(".csv or .tsv"), "{err}");

        // Trailing blank TSV cell must be refused as blank value, NOT short row
        let p = write_tmp(&dir, "blank.tsv", "patch\tpop\na\t\nb\t2\n");
        let err = bind(&mut make_model(), &ExternalBindings::from_cli([("pop", &p)])).unwrap_err();
        assert!(err.to_string().contains("blank value"), "{err}");

        // Short row
        let p = write_tmp(&dir, "short.csv", "patch,pop\na\nb,2\n");
        let err = bind(&mut make_model(), &ExternalBindings::from_cli([("pop", &p)])).unwrap_err();
        assert!(err.to_string().contains("expected 2 columns"), "{err}");

        // Duplicate column header (even unread)
        let p = write_tmp(&dir, "dup_hdr.csv", "patch,pop,meta,meta\na,1,x,y\nb,2,x,y\n");
        let err = bind(&mut make_model(), &ExternalBindings::from_cli([("pop", &p)])).unwrap_err();
        assert!(err.to_string().contains("duplicate column header 'meta'"), "{err}");

        // Unknown level
        let p = write_tmp(&dir, "bad_lv.csv", "patch,pop\na,1\nc,2\n");
        let err = bind(&mut make_model(), &ExternalBindings::from_cli([("pop", &p)])).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("unknown level 'c'") && msg.contains("patch"), "{msg}");

        // Duplicate key
        let p = write_tmp(&dir, "dup_key.csv", "patch,pop\na,1\na,2\n");
        let err = bind(&mut make_model(), &ExternalBindings::from_cli([("pop", &p)])).unwrap_err();
        assert!(err.to_string().contains("duplicate entry"), "{err}");

        // Missing cell without default
        let p = write_tmp(&dir, "missing.csv", "patch,pop\na,1\n");
        let err = bind(&mut make_model(), &ExternalBindings::from_cli([("pop", &p)])).unwrap_err();
        assert!(err.to_string().contains("patch=b"), "{err}");
    }

    #[test]
    fn unread_declared_dimension_column_refused_unless_ignored() {
        let dir = TempDir::new().unwrap();
        let p = write_tmp(&dir, "cal.tsv", "year\tsummer_start\n1950\t10\n1951\t20\n");

        let mut m = base_model(vec![("year", vec!["1950", "1951"])], None, "days");
        m.tables.push(ext_table(
            "summer_start",
            &[],
            ParamKind::Instant,
            "cal",
            CellCount::Many,
            None,
            1.0,
            &[],
        ));
        let err = bind(&mut m, &ExternalBindings::from_cli([("cal", &p)])).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("year") && msg.contains("ignore = [\"year\"]"), "{msg}");

        // Acknowledged with ignore = ["year"] succeeds.
        let mut m2 = base_model(vec![("year", vec!["1950", "1951"])], None, "days");
        m2.tables.push(ext_table(
            "summer_start",
            &[],
            ParamKind::Instant,
            "cal",
            CellCount::Many,
            None,
            1.0,
            &["year"],
        ));
        bind(&mut m2, &ExternalBindings::from_cli([("cal", &p)])).expect("ignored dim col ok");

        // Stale ignore entry not in header is refused.
        let mut m3 = base_model(vec![("year", vec!["1950", "1951"])], None, "days");
        m3.tables.push(ext_table(
            "summer_start",
            &[],
            ParamKind::Instant,
            "cal",
            CellCount::Many,
            None,
            1.0,
            &["year", "stale"],
        ));
        let err3 = bind(&mut m3, &ExternalBindings::from_cli([("cal", &p)])).unwrap_err();
        assert!(err3.to_string().contains("stale"), "{err3}");
    }

    #[test]
    fn kind_ranges_instant_dates_and_duration_date_refusal() {
        let dir = TempDir::new().unwrap();

        // Probability out of [0, 1] refused reporting raw value
        let p = write_tmp(&dir, "prob.csv", "patch,p\na,1.5\n");
        let mut m = base_model(vec![("patch", vec!["a"])], None, "days");
        m.tables.push(ext_table("p", &[("patch", "patch")], ParamKind::Probability, "p", CellCount::One, None, 1.0, &[]));
        let err = bind(&mut m, &ExternalBindings::from_cli([("p", &p)])).unwrap_err();
        assert!(err.to_string().contains("1.5") && err.to_string().contains("probability"), "{err}");

        // Duration with ISO date is explicitly refused
        let p = write_tmp(&dir, "dur.csv", "patch,d\na,2020-01-15\n");
        let mut m = base_model(vec![("patch", vec!["a"])], Some("2020-01-01"), "days");
        m.tables.push(ext_table("d", &[("patch", "patch")], ParamKind::Duration, "d", CellCount::One, None, 1.0, &[]));
        let err = bind(&mut m, &ExternalBindings::from_cli([("d", &p)])).unwrap_err();
        assert!(err.to_string().contains("duration is a length"), "{err}");

        // Instant with ISO date under origin works (including pre-origin); fails without origin
        let p = write_tmp(&dir, "inst.tsv", "summer\n2020-01-15\n2019-12-25\n");
        let mut m_no_orig = base_model(vec![], None, "days");
        m_no_orig.tables.push(ext_table("summer", &[], ParamKind::Instant, "cal", CellCount::Many, None, 1.0, &[]));
        let err = bind(&mut m_no_orig, &ExternalBindings::from_cli([("cal", &p)])).unwrap_err();
        assert!(err.to_string().contains("origin"), "{err}");

        let mut m_weeks = base_model(vec![], Some("2020-01-01"), "weeks");
        m_weeks.tables.push(ext_table("summer", &[], ParamKind::Instant, "cal", CellCount::Many, None, 1.0, &[]));
        bind(&mut m_weeks, &ExternalBindings::from_cli([("cal", &p)])).expect("dates resolve");
        let TableValues::Lists { offsets, values } = &m_weeks.tables[0].values else {
            panic!("expected Lists");
        };
        assert_eq!(offsets, &vec![0, 2]);
        assert_eq!(values, &vec![Expr::const_(2.0), Expr::const_(-1.0)]);

        // Overflow after scaling refused
        let p = write_tmp(&dir, "ovf.csv", "patch,r\na,1e308\n");
        let mut m = base_model(vec![("patch", vec!["a"])], None, "days");
        m.tables.push(ext_table("r", &[("patch", "patch")], ParamKind::Rate, "r", CellCount::One, None, 100.0, &[]));
        let err = bind(&mut m, &ExternalBindings::from_cli([("r", &p)])).unwrap_err();
        assert!(err.to_string().contains("not finite"), "{err}");
    }

    #[test]
    fn list_tables_empty_and_schedule_expansion_preserves_sources() {
        let dir = TempDir::new().unwrap();
        let p_camp = write_tmp(&dir, "camp.tsv", "patch\tcampaigns\nnorth\t2020-03-01\nnorth\t2020-01-15\n");
        let p_empty = write_tmp(&dir, "empty.tsv", "empty_cal\n");
        let p_start = write_tmp(&dir, "start.tsv", "patch\tstart\nnorth\t5\nsouth\t12\n");

        // Indexed list without default = [] refuses missing south.
        let mut m_fail = base_model(vec![("patch", vec!["north", "south"])], Some("2020-01-01"), "days");
        m_fail.tables.push(ext_table(
            "campaigns",
            &[("patch", "patch")],
            ParamKind::Instant,
            "camp",
            CellCount::Many,
            None,
            1.0,
            &[],
        ));
        let err = bind(&mut m_fail, &ExternalBindings::from_cli([("camp", &p_camp)])).unwrap_err();
        assert!(err.to_string().contains("patch=south"), "{err}");

        // With default = [], empty 0-axis list, and scalar table: test AtUnbound expansion.
        let mut m = base_model(vec![("patch", vec!["north", "south"])], Some("2020-01-01"), "days");
        m.tables.push(ext_table(
            "campaigns",
            &[("patch", "patch")],
            ParamKind::Instant,
            "camp",
            CellCount::Many,
            Some(TableDefault::EmptyList),
            1.0,
            &[],
        ));
        m.tables.push(ext_table(
            "empty_cal",
            &[],
            ParamKind::Instant,
            "empty",
            CellCount::Many,
            None,
            1.0,
            &[],
        ));
        m.tables.push(ext_table(
            "start",
            &[("patch", "patch")],
            ParamKind::Instant,
            "start",
            CellCount::One,
            None,
            1.0,
            &[],
        ));
        let add = vec![Action::Add(AddAction {
            compartment: "S".into(),
            count: Expr::const_(1.0),
            count_grad: Default::default(),
        })];
        m.interventions = vec![
            // List + scalar lookup + arithmetic → folds to AtTimes, preserving file order!
            Intervention {
                name: "iv_north".into(),
                base_name: Some("iv".into()),
                fire: FireSource::Scheduled(InterventionSchedule::AtUnbound(vec![
                    ScheduleEntry::List { table: "campaigns".into(), cell: 0 },
                    ScheduleEntry::Time(Expr::bin_op(
                        BinOp::Add,
                        Expr::TableLookup(ir::expr::TableLookupWrap {
                            table_lookup: ir::expr::TableLookupExpr {
                                table: "start".into(),
                                indices: vec![Expr::const_(0.0)],
                            },
                        }),
                        Expr::const_(2.0),
                    )),
                ])),
                actions: add.clone(),
                kind: InterventionKind::Event,
                schedule_sources: vec!["camp".into(), "start".into()],
            },
            // Empty list → AtTimes([])
            Intervention {
                name: "iv_empty".into(),
                base_name: None,
                fire: FireSource::Scheduled(InterventionSchedule::AtUnbound(vec![
                    ScheduleEntry::List { table: "empty_cal".into(), cell: 0 },
                ])),
                actions: add.clone(),
                kind: InterventionKind::Event,
                schedule_sources: vec!["empty".into()],
            },
            // Mixed list + param → AtTimesExpr with constant entries folded to Const
            Intervention {
                name: "iv_mixed".into(),
                base_name: None,
                fire: FireSource::Scheduled(InterventionSchedule::AtUnbound(vec![
                    ScheduleEntry::List { table: "campaigns".into(), cell: 0 },
                    ScheduleEntry::Time(Expr::param("t_extra")),
                ])),
                actions: add,
                kind: InterventionKind::Event,
                schedule_sources: vec!["camp".into()],
            },
        ];

        assert!(declares_any(&m));
        let bindings = ExternalBindings::from_cli([
            ("camp", &p_camp),
            ("empty", &p_empty),
            ("start", &p_start),
        ]);
        bind(&mut m, &bindings).expect("bind and expand schedules");
        assert!(!declares_any(&m));

        // 2020-03-01 is 60 days after 2020-01-01 (leap year!), 2020-01-15 is 14 days.
        assert_eq!(
            m.interventions[0].fire,
            FireSource::Scheduled(InterventionSchedule::AtTimes(vec![60.0, 14.0, 7.0]))
        );
        assert_eq!(m.interventions[0].schedule_sources, vec!["camp", "start"]);

        assert_eq!(
            m.interventions[1].fire,
            FireSource::Scheduled(InterventionSchedule::AtTimes(vec![]))
        );
        assert_eq!(m.interventions[1].schedule_sources, vec!["empty"]);

        assert_eq!(
            m.interventions[2].fire,
            FireSource::Scheduled(InterventionSchedule::AtTimesExpr(vec![
                Expr::const_(60.0),
                Expr::const_(14.0),
                Expr::param("t_extra"),
            ]))
        );
        assert_eq!(m.interventions[2].schedule_sources, vec!["camp"]);
    }
}
