//! Compiles model text with the `camdlc` of this checkout and runs it with its
//! `camdl`, for tests that compare what two sources compile to or simulate.
//!
//! A test file that uses this module also declares `mod sim_store_cells;`.

#![allow(dead_code)]

use crate::sim_store_cells::{only_sim_cell, SimCell};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

pub const BACKENDS: [&str; 3] = ["ode", "gillespie", "chain-binomial"];

fn built(path: &str) -> PathBuf {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").join(path);
    assert!(p.exists(), "{} is missing: run `make build`", p.display());
    p
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Compiles `src`, written as `<name>.camdl` in `dir`. Returns the path of the
/// IR and what the compiler printed to standard error.
pub fn compile_reporting(dir: &Path, name: &str, src: &str) -> (PathBuf, String) {
    let source = dir.join(format!("{name}.camdl"));
    let ir = dir.join(format!("{name}.ir.json"));
    std::fs::write(&source, src).unwrap();
    let out = Command::new(built("ocaml/_build/default/bin/camdlc.exe"))
        .args([source.as_os_str(), "-o".as_ref(), ir.as_os_str()])
        .output()
        .expect("run camdlc");
    assert!(out.status.success(), "camdlc refused {name}:\n{}\n{src}", stderr(&out));
    (ir, stderr(&out))
}

/// Compiles `src`, written as `<name>.camdl` in `dir`, to IR.
pub fn compile(dir: &Path, name: &str, src: &str) -> PathBuf {
    compile_reporting(dir, name, src).0
}

/// The compiled model of an IR file.
pub fn model_of(ir: &Path) -> ir::Model {
    ir::from_str(&std::fs::read_to_string(ir).unwrap()).expect("parse IR")
}

/// The numerical model hash of an IR file.
pub fn model_hash(ir: &Path) -> String {
    let hash = ir::model_hash::model_ir_hash(&model_of(ir)).to_hex();
    assert_eq!(hash.len(), 64, "a model hash has 64 hexadecimal digits: {hash:?}");
    hash
}

/// Runs `camdl` with these arguments.
pub fn camdl<S: AsRef<std::ffi::OsStr>>(args: &[S]) -> Output {
    Command::new(built("rust/target/release/camdl"))
        .env_remove("CLICOLOR_FORCE")
        .env("NO_COLOR", "1")
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .args(args)
        .output()
        .expect("run camdl")
}

/// One attempt at `camdl simulate`, with the folder that holds its store.
pub struct Attempt {
    pub out: Output,
    dir: tempfile::TempDir,
}

/// Runs `camdl simulate` on an IR file with seed 42 and a store of its own, so
/// no result can come from another run.
pub fn attempt(ir: &Path, backend: &str, dt: &str, extra: &[&str]) -> Attempt {
    let dir = tempfile::tempdir().unwrap();
    let (store, trajectory, streams) =
        (dir.path().join("store"), dir.path().join("trajectory.tsv"), dir.path().join("streams"));
    let mut args: Vec<&std::ffi::OsStr> = vec!["simulate".as_ref(), ir.as_os_str()];
    args.extend(["--store".as_ref(), store.as_os_str()]);
    args.extend(["-o".as_ref(), trajectory.as_os_str()]);
    if !model_of(ir).observations.is_empty() {
        args.extend(["--obs-dir".as_ref(), streams.as_os_str()]);
    }
    args.extend(["--seed", "42", "--backend", backend, "--dt", dt].map(std::ffi::OsStr::new));
    args.extend(extra.iter().map(std::ffi::OsStr::new));
    let out = camdl(&args);
    Attempt { out, dir }
}

impl Attempt {
    /// The message of the error that stopped the run.
    pub fn refusal(&self) -> String {
        let text = stderr(&self.out);
        assert!(!self.out.status.success(), "the run was not refused:\n{text}");
        text.lines()
            .find_map(|l| l.strip_prefix("error: "))
            .unwrap_or_else(|| panic!("no error line in:\n{text}"))
            .to_string()
    }

    /// The finished run. `camdl` reports a result it computed as `stored` and
    /// one it found in the store as `cached`; this run must be the first kind.
    pub fn finished(self) -> Run {
        let text = stderr(&self.out);
        assert!(self.out.status.success(), "the run failed:\n{text}");
        let said = |word: &str| text.lines().any(|l| l.trim_start().starts_with(word));
        assert!(said("stored ") && !said("cached "), "the run was not executed:\n{text}");
        let cell = only_sim_cell(&self.dir.path().join("store"));
        let trajectory = Table::read(&self.dir.path().join("trajectory.tsv"));
        Run { trajectory, cell, dir: self.dir }
    }
}

/// Runs a model that must finish; see [`attempt`].
pub fn simulate(ir: &Path, backend: &str, dt: &str, extra: &[&str]) -> Run {
    attempt(ir, backend, dt, extra).finished()
}

/// A finished run, executed in a store of its own.
pub struct Run {
    pub trajectory: Table,
    pub cell: SimCell,
    dir: tempfile::TempDir,
}

impl Run {
    /// The rows written for one observation stream.
    pub fn stream(&self, name: &str) -> Table {
        Table::read(&self.dir.path().join("streams").join(format!("{name}.tsv")))
    }
}

/// A tab-separated output file, without its comment lines.
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    pub header: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

impl Table {
    pub fn read(path: &Path) -> Table {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let mut lines = text
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
            .map(|l| l.split('\t').map(str::to_string).collect::<Vec<_>>());
        let header = lines.next().expect("a header line");
        let rows: Vec<_> = lines.collect();
        assert!(!rows.is_empty(), "{} has no rows", path.display());
        for row in &rows {
            assert_eq!(row.len(), header.len(), "row does not match the header: {row:?}");
        }
        Table { header, rows }
    }

    /// The values of a column, one per row.
    pub fn column(&self, name: &str) -> Vec<f64> {
        let i = self
            .header
            .iter()
            .position(|h| h == name)
            .unwrap_or_else(|| panic!("no column {name} in {:?}", self.header));
        self.rows.iter().map(|r| r[i].parse().unwrap()).collect()
    }

    /// The value of a column in the row recorded at time `t`.
    pub fn at(&self, t: f64, name: &str) -> f64 {
        let row = self
            .column("time")
            .iter()
            .position(|x| *x == t)
            .unwrap_or_else(|| panic!("no row at time {t}"));
        self.column(name)[row]
    }

    /// Asserts the exact value of each named column at time `t`.
    pub fn assert_at(&self, t: f64, expected: &[(&str, f64)], label: &str) {
        for (name, value) in expected {
            assert_eq!(self.at(t, name), *value, "{label}: {name} at time {t}");
        }
    }
}
