//! gh#105: an end-to-end test whose release `camdl` binary is missing
//! fails with a message naming the path and the fix, rather than returning
//! early and reporting a pass for a test that never ran. `make test` builds
//! the release binary first, so only a bare `cargo test` without a build
//! reaches the guard.
//!
//! The guard is not shared code: each test file's helper (`camdl_bin()`,
//! `skip_if_missing_binary()`, …) carries its own copy of this `assert!`,
//! and the copies' messages differ. This file pins the behaviour of the
//! copy below (a present path is returned, a missing path panics naming
//! `make build-rust` and gh#105); it does not check the other copies.

use std::path::{Path, PathBuf};

/// The guard every e2e helper inlines: a missing release binary is a hard
/// error, not a skip.
fn require_release_binary(p: &Path) -> PathBuf {
    assert!(
        p.exists(),
        "release camdl binary missing: {} - run `make build-rust` or `make test` (gh#105)",
        p.display()
    );
    p.to_path_buf()
}

#[test]
fn present_binary_is_returned() {
    // A path that always exists (the manifest dir itself) stands in for a
    // present binary: the guard must return it without panicking.
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let got = require_release_binary(&here);
    assert_eq!(got, here);
}

#[test]
#[should_panic(expected = "make build-rust")]
fn missing_binary_fails_loud_not_silent() {
    // A path that does not exist: the guard panics instead of returning, so
    // the test fails instead of reporting a pass.
    let missing = PathBuf::from("/nonexistent/camdl/target/release/camdl");
    assert!(!missing.exists(), "test precondition: path must not exist");
    let _ = require_release_binary(&missing);
}

#[test]
#[should_panic(expected = "gh#105")]
fn missing_binary_message_cites_the_issue() {
    // The message cites gh#105, which explains why a missing binary fails
    // the test.
    let missing = PathBuf::from("/nonexistent/camdl/target/release/camdl");
    let _ = require_release_binary(&missing);
}
