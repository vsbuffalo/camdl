//! The schema version is checked by this crate, where a document is read, so
//! a reader with no `ir` crate gets the same refusal.
//!
//! Source: the `declared` member of `ocaml/golden/sir_basic.ir.json`, a
//! compiled golden (primary), taken out as text.

use std::path::Path;

use declared::{DeclaredError, DeclaredModel, SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSIONS};

/// The text of the golden's `declared` member, exactly as the compiler wrote it.
fn golden_section_text() -> String {
    #[derive(serde::Deserialize)]
    struct OnlyDeclared {
        declared: Box<serde_json::value::RawValue>,
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../ocaml/golden/sir_basic.ir.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str::<OnlyDeclared>(&text).expect("an envelope with a declared member").declared.get().to_string()
}

fn opening() -> String {
    format!("{{\"schema_version\":{SCHEMA_VERSION}")
}

#[test]
fn the_current_version_reads() {
    let model = DeclaredModel::from_json_str(&golden_section_text()).expect("the current version reads");
    assert!(!model.compartments.is_empty());
}

#[test]
fn a_document_of_an_unknown_version_is_refused_naming_both_versions() {
    let text = golden_section_text();
    assert!(text.starts_with(&opening()), "the section opens with its schema_version");

    // A newer document, with a member no version read here has. The version is
    // what is reported, not the unknown member.
    let future = text.replacen(&opening(), "{\"schema_version\":7,\"added_in_7\":null", 1);
    let err = DeclaredModel::from_json_str(&future).expect_err("version 7 is not read");
    assert_eq!(err, DeclaredError::UnsupportedVersion { found: 7, supported: SUPPORTED_SCHEMA_VERSIONS });
    assert_eq!(err.to_string(), "declared model has schema_version 7; this build reads 1, 2");
}

#[test]
fn the_type_itself_reads_the_current_version_only() {
    // Through the plain derive, with no call to `from_json_str`.
    let text = golden_section_text();
    serde_json::from_str::<DeclaredModel>(&text).expect("the type reads its own version");
    for other in [0, 1, SCHEMA_VERSION + 1] {
        let bare = text.replacen(&opening(), &format!("{{\"schema_version\":{other}"), 1);
        let err = serde_json::from_str::<DeclaredModel>(&bare).expect_err("another version");
        assert!(err.to_string().contains(&format!("schema_version {other} is not {SCHEMA_VERSION}")), "{err}");
    }
}

#[test]
fn a_document_with_no_version_is_malformed() {
    let err = DeclaredModel::from_json_str("{\"compartments\":[]}").expect_err("no version");
    let DeclaredError::Malformed(why) = err else { panic!("{err:?}") };
    assert!(why.contains("missing field `schema_version`"), "{why}");
}

/// A current document is not read with the guard forms of version 1.
#[test]
fn a_malformed_document_is_refused_with_the_reason() {
    let malformed = |change: &dyn Fn(&mut serde_json::Value)| {
        let mut doc: serde_json::Value = serde_json::from_str(&golden_section_text()).expect("JSON");
        change(&mut doc);
        match DeclaredModel::from_json_str(&doc.to_string()) {
            Err(DeclaredError::Malformed(why)) => why,
            other => panic!("expected a malformed document, got {other:?}"),
        }
    };
    let why = malformed(&|d| {
        d["transitions"][0]["guard"] = serde_json::json!({"eq": {"lhs": "a", "rhs": "b"}});
    });
    assert!(why.contains("unknown variant `eq`"), "{why}");
    let why = malformed(&|d| d["added"] = serde_json::json!(null));
    assert!(why.contains("unknown field `added`"), "{why}");
    let why = malformed(&|d| d["transitions"] = serde_json::json!(3));
    assert!(why.contains("invalid type: integer `3`, expected a sequence"), "{why}");
}
