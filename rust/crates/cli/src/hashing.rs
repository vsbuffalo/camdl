//! Byte digests and directory-name labels shared across the CLI.
//!
//! Nothing in this module takes part in a run id. A result's identity is
//! built by the store's `Identity` types and the model hash
//! (`ir::model_hash`). The functions here are of two kinds:
//!
//! - **byte digests**: [`sha256_hex`] hashes some bytes. A fit's data files
//!   are hashed once per run by
//!   [`crate::fit::stream_bindings::StreamBindings::digests`], and every site
//!   that computes a fit-level or method-level identity takes its data
//!   digests from there (`crate::fit::read_data_digests`).
//! - **path labels**: [`path_stem_slug`] and [`slug`] make a directory name
//!   readable; the content hash that follows the label is the key.
//!
//! A run-identity or model or fit digest does not belong here. A field that
//! changes stored bytes is identity and must re-key through the store's
//! identity; a re-encoding of the same values is presentation. The guard test
//! below fails if `model_hash(` or `fit_content_hash(` appears as a call in
//! the crate's production source.

use sha2::{Sha256, Digest};

/// Full 64-char SHA-256 of a byte slice, hex-encoded.
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// Extract a directory-safe stem from a file path: basename without
/// extension(s), slugified. Used to label fit / sim output
/// directories so `ls output/fits/` shows recognisable names alongside
/// their content hashes. Multi-dot extensions (`foo.ir.json` →
/// `foo`) collapse by stripping from the first dot.
pub fn path_stem_slug(path: &str) -> Option<String> {
    let name = std::path::Path::new(path).file_name()?.to_str()?;
    let stem = name.split('.').next().filter(|s| !s.is_empty())?;
    Some(slug(stem))
}

/// Convert a scenario name to a filesystem-safe slug: lowercase, non-[a-z0-9_] → '_'.
pub fn slug(name: &str) -> String {
    name.to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect()
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // A result's identity is its store `Identity`, and the model identity is
    // `crate::resolve::model_identity_from_ir`.

    // ── identity-helper guard ────────────────────────────────────────────────

    /// No production source under the cli crate's `src/` (except this module
    /// and `args/`) contains a call named `model_hash(`, `fit_content_hash(`,
    /// `sim_hash(`, `scen_hash(` or `canonical_params(`. With no such function
    /// defined the compiler rejects a stray call; this test also catches a new
    /// function or method of one of those names becoming a run-identity
    /// consumer. Test code (from the first `#[cfg(test)]`, `#[test]` or
    /// `mod tests` line to the end of the file) and comment lines are
    /// excluded.
    #[test]
    fn legacy_identity_helpers_are_gone() {
        let src_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let banned = [
            "model_hash(",
            "fit_content_hash(",
            "sim_hash(",
            "scen_hash(",
            "canonical_params(",
        ];

        let mut offenders: Vec<String> = Vec::new();
        let mut stack = vec![src_root.clone()];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    stack.push(path);
                    continue;
                }
                if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                    continue;
                }
                let rel = path.strip_prefix(&src_root).unwrap()
                    .to_string_lossy().replace('\\', "/");
                // Skip this module (the guard's own banned strings) and `args/`
                // (clap structs never hash).
                if rel == "hashing.rs" || rel.starts_with("args/") {
                    continue;
                }
                let text = std::fs::read_to_string(&path).unwrap();
                let mut in_test = false;
                for line in text.lines() {
                    let trimmed = line.trim_start();
                    if trimmed.starts_with("#[cfg(test)]")
                        || trimmed.starts_with("#[test]")
                        || trimmed.starts_with("mod tests")
                    {
                        in_test = true;
                    }
                    if in_test || trimmed.starts_with("//") {
                        continue;
                    }
                    for b in &banned {
                        if line.contains(b) {
                            offenders.push(format!("{}: {}", rel, line.trim()));
                        }
                    }
                }
            }
        }

        assert!(
            offenders.is_empty(),
            "legacy semantic digests are retired (gh#241) — these production \
             call sites must use the store's identity instead:\n{}",
            offenders.join("\n")
        );
    }

    // ── slug ─────────────────────────────────────────────────────────────────

    #[test]
    fn slug_alphanumeric_passthrough() {
        assert_eq!(slug("baseline"), "baseline");
        assert_eq!(slug("with_sia"), "with_sia");
    }

    #[test]
    fn slug_lowercases() {
        assert_eq!(slug("WithSIA"), "withsia");
    }

    #[test]
    fn slug_replaces_spaces_and_specials() {
        assert_eq!(slug("with sia!"), "with_sia_");
        assert_eq!(slug("r0=3.0"), "r0_3_0");
    }
}
