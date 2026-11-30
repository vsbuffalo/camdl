//! gh#191: the chain-binomial inference path carries no real-valued state and
//! never advances a reservoir, so a model coupled to real compartments
//! (`REAL_COMPARTMENTS`) would be fitted with its reservoir frozen at its
//! initial value, a silent misfit. The capability gate
//! (`fit::methods::check_model_capabilities`) refuses such a model; `camdl
//! fit` and `profile` go through it, and this test checks that the standalone
//! `camdl pfilter` does too, without refusing a model that has no real
//! compartments.
//!
//! The gate runs right after the model compiles, before `--data` and the
//! observations are resolved, so an invocation with parameters alone reaches
//! it. The test runs the release binary.

use std::path::{Path, PathBuf};
use std::process::Command;

fn binary() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join("../../target/release/camdl")
}

fn skip_if_missing() -> PathBuf {
    let b = binary();
    assert!(
        b.exists(),
        "release camdl binary missing: {} - run `make build-rust` or `make test`",
        b.display()
    );
    b
}

fn golden(name: &str) -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join(format!("../../../ocaml/golden/{name}.ir.json"))
}

/// `sir_reservoir_mixed` has real compartments (W1..W5); `pfilter` must refuse
/// it with the gh#191 `REAL_COMPARTMENTS` message rather than filter with the
/// reservoir frozen.
#[test]
fn pfilter_rejects_real_coupled_model() {
    let bin = skip_if_missing();
    let out = Command::new(&bin).env_remove("CLICOLOR_FORCE").env("CAMDL_STORE", isolated_store())
        .args([
            "pfilter", &golden("sir_reservoir_mixed").to_string_lossy(),
            "--param", "beta=0.3", "--param", "gamma=0.1", "--param", "xi=0.05",
            "--param", "delta=0.1", "--param", "N0=1000", "--param", "I0=10",
            "--particles", "100", "--seed", "1",
        ])
        .output()
        .expect("spawn camdl pfilter");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "pfilter must reject a real-coupled model; stdout/stderr={}{}",
        String::from_utf8_lossy(&out.stdout), stderr,
    );
    assert!(
        stderr.contains("frozen"),
        "rejection must say why the model is refused; stderr={stderr}"
    );
    assert!(
        stderr.contains("REAL_COMPARTMENTS"),
        "rejection must name the capability; stderr={stderr}"
    );
}

/// Control: `sir_basic` has no real compartments, so the gh#191 gate must not
/// fire. The invocation may still fail later, for want of `--data`, but not
/// with the `REAL_COMPARTMENTS` refusal.
#[test]
fn pfilter_does_not_over_reject_real_free_model() {
    let bin = skip_if_missing();
    let out = Command::new(&bin).env_remove("CLICOLOR_FORCE").env("CAMDL_STORE", isolated_store())
        .args([
            "pfilter", &golden("sir_basic").to_string_lossy(),
            "--param", "beta=0.3", "--param", "gamma=0.1",
            "--param", "N0=1000", "--param", "I0=10",
            "--particles", "100", "--seed", "1",
        ])
        .output()
        .expect("spawn camdl pfilter");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("REAL_COMPARTMENTS"),
        "a real-compartment-free model must not trip the real-compartments gate; stderr={stderr}"
    );
}

/// A run store of its own for one command, so tests that run the same filter
/// at once do not meet in a shared root (a filter run another live process
/// holds is refused).
fn isolated_store() -> std::path::PathBuf {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "camdl-store-{}-{}",
        std::process::id(),
        N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ))
}
