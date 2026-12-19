//! The arguments of the run store's maintenance commands: `status`, `verify`,
//! `clean` and `reindex`.

use std::path::PathBuf;

use clap::Args;

use crate::colored_help;

/// The run store a maintenance command reads.
#[derive(Args, Debug, Clone)]
pub struct StoreRootArgs {
    /// The run store's root, where `pfilter` and `simulate` store their
    /// results (default `$CAMDL_STORE`, else `./camdl-store`)
    #[arg(long, value_name = "DIR")]
    pub store: Option<PathBuf>,
}

#[derive(Args, Debug, Clone)]
#[command(after_help = colored_help!("\
Lists every invocation still recorded as running, and every result whose folder
is recorded as running or failed. A run is `running` while its owner, the
process that claimed it, is alive, and `interrupted` once that process has
stopped without finishing; a failed run is listed with the reason it recorded.
An interrupted invocation is listed until `camdl clean` closes its record.
Completed results are not listed: `camdl list` shows them. Writes nothing.

Examples:
  camdl status
  camdl status --store /data/camdl-store
"))]
pub struct StatusArgs {
    #[command(flatten)]
    pub store: StoreRootArgs,
}

#[derive(Args, Debug, Clone)]
#[command(after_help = colored_help!("\
For each completed result, computes the run id again from its `identity.json`
and compares it with the folder's, and computes the SHA-256 of every file its
manifest lists and compares it with the recorded digest. Each result that fails
is reported as damaged, with the file or the id that differs; the next run that
asks for a damaged result moves it to `.quarantine/` and computes it again.
Writes nothing. Exits 0 when every result checked is whole and 1 when any is
damaged.

Examples:
  # Every completed result in the store
  camdl verify

  # One result, by run-id prefix
  camdl verify 318a6e1b

  # Every result of the invocation labelled `baseline`
  camdl verify @baseline
"))]
pub struct VerifyArgs {
    /// The result to check, by run-id prefix or folder, or `@LABEL` for every
    /// result of that invocation (default: every completed result)
    pub handle: Option<String>,

    #[command(flatten)]
    pub store: StoreRootArgs,
}

#[derive(Args, Debug, Clone)]
#[command(after_help = colored_help!("\
Deletes:
  - each staging folder (`.staging/`) of an unfinished atomic result, or
    folder a claim was being built in, whose owner was a process on this host
    that has stopped
  - everything in `.quarantine/`, where the store moves the results `--force`
    replaces, damaged results, and folders it cannot read
  - every `.attempts/` folder: the records an interrupted or failed run left
    before it was run again
  - each group and build directory that is empty

It closes the record of each invocation still running whose process on this
host has stopped, as interrupted, so `status` no longer lists it. Staging whose
owner is on another host is left and listed. It deletes no result other than
those in `.quarantine/`, and never touches a completed result, a running or
interrupted run, a run recorded as failed, or the index. A completed result
leaves the store only when `--force` has moved it to `.quarantine/`.

Examples:
  camdl clean
  camdl clean --store /data/camdl-store
"))]
pub struct CleanArgs {
    #[command(flatten)]
    pub store: StoreRootArgs,
}

#[derive(Args, Debug, Clone, store::Inputs)]
#[command(after_help = colored_help!("\
COPY is a partial copy of another run store: its `store.json`, the result
folders wanted, each at the path it had there with the parent folders a nested
result sits in (a fit run inside its fit problem, a prediction inside its fit
run), and the invocation records that listed them.

The copy is moved into this store's `.staging/`, and every result folder in it
is checked as `camdl verify` checks one: its run id computed again from its
`identity.json`, and every file hashed and compared with `run.json`. Nothing is
placed unless every folder passes. Each result then goes to the path it had in
the other store, under that build's directory, beside this build's results. A
result already stored here with the same result files is left in place; one
stored here with other files is refused, naming both folders. One invocation
records every result imported, with the labels the copy's invocation records
gave them, so `camdl list` shows them and `@LABEL` names them. A refused copy
is moved back where it was given; an imported one is gone.

Examples:
  camdl import pull-staging/ --label m4w_mh
  camdl import pull-staging/ --store /data/camdl-store
  camdl import pull-staging/ --label m4w_mh --manifest build/fits/m4w_mh.json
"))]
pub struct ImportArgs {
    /// The copy of another run store to import from
    #[input(recorded)]
    pub copy: PathBuf,

    /// A name for this invocation, found again as `@LABEL`. Refused while an
    /// invocation labelled LABEL is still running.
    #[arg(long, value_name = "TEXT")]
    #[input(store)]
    pub label: Option<String>,

    /// The run store to place the results in (default `$CAMDL_STORE`, else
    /// `./camdl-store`); created when absent
    #[arg(long, value_name = "DIR")]
    #[input(store)]
    pub store: Option<PathBuf>,
    /// Write the output manifest to PATH once the import has succeeded: a
    /// JSON file naming every result placed or found already stored, each
    /// result file by logical name with its SHA-256 and size (run spec
    /// §2.10). Any file at PATH is removed when the command starts.
    #[arg(long, value_name = "PATH")]
    #[input(export)]
    pub manifest: Option<PathBuf>,

    /// Also write a symbolic link to each stored result file under DIR once
    /// the command has succeeded, at DIR/<group>/<label>/<file> (default
    /// `$CAMDL_LINK_ROOT`; run spec §2.11). The label's earlier links are
    /// removed when the command starts, so a failed command leaves none.
    /// Links are for browsing; a workflow depends on --manifest.
    #[arg(long, value_name = "DIR")]
    #[input(export)]
    pub link_root: Option<PathBuf>,
}

#[derive(Args, Debug, Clone)]
#[command(after_help = colored_help!("\
Reads every `identity.json`, `run.json` and invocation record in the run store,
writes the index of completed results and ended invocations as one log, and
removes the index logs of owners known to have stopped. The index is a cache: a
result is found without it, so `reindex` is useful after results were copied
in or removed by hand. `camdl dev reindex` rebuilds the index of
`results/`, the store of `fit` and `profile`.

Examples:
  camdl reindex
  camdl reindex --store /data/camdl-store
"))]
pub struct StoreReindexArgs {
    #[command(flatten)]
    pub store: StoreRootArgs,
}

#[derive(Args, Debug, Clone)]
#[command(after_help = colored_help!("\
Attaches a label to a completed stored result (or moves a label from an earlier
invocation) by writing a new invocation record that lists the result and its
recorded dependencies as reused. Completed result folders are never modified.

When a label moves to a newer result, the earlier holder stays in history and
remains addressable as `@LABEL~1`, `@LABEL~2`, ... . Prefer setting `--label`
when running `fit run`, `simulate`, `pfilter`, or `import`; `camdl dev label`
is for backfilling unlabelled or imported runs.

With `--from-file`, reads a two-column tab-separated file (`<handle>\\t<label>`
per line). Blank lines, `#` comment lines, and an optional header row
(`run_id`/`handle`/`run` and `label`) are skipped. Every row is validated
before any invocation is written; rows are then applied in file order so
repeated labels build `@L~1`, `@L` history in one call.

Examples:
  # Label one stored run by run-id prefix
  camdl dev label 318a6e1b baseline_fit

  # Copy an existing label to a new name
  camdl dev label @old_name new_name

  # Bulk-label from a TSV file (preview first with --dry-run)
  camdl dev label --from-file labels.tsv --dry-run
  camdl dev label --from-file labels.tsv
"))]
pub struct DevLabelArgs {
    /// Stored result to label: run-id prefix, folder path, or `@LABEL`
    #[arg(
        value_name = "HANDLE",
        requires = "label",
        conflicts_with = "from_file",
        required_unless_present = "from_file"
    )]
    pub handle: Option<String>,

    /// Label to attach (1–128 chars; no `/`, `\\`, `~`, leading `.`, or control characters)
    #[arg(
        value_name = "LABEL",
        requires = "handle",
        conflicts_with = "from_file",
        required_unless_present = "from_file"
    )]
    pub label: Option<String>,

    /// Tab-separated mapping file (`<handle>\t<label>` per line) to apply in file order
    #[arg(long, value_name = "TSV", conflicts_with_all = ["handle", "label"])]
    pub from_file: Option<PathBuf>,

    /// Validate all handles and labels and print planned assignments without writing
    #[arg(long)]
    pub dry_run: bool,

    #[command(flatten)]
    pub store: StoreRootArgs,
}
