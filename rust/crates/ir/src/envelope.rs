//! The envelope a compiled model is written in, and the version check at the
//! boundary between the OCaml compiler and this runtime.
//!
//! The two sides mirror the IR's shape by hand. A difference between them can
//! fail to parse, or can parse into a different model that simulates
//! wrongly, so each envelope names the IR version it was written at:
//!
//! - `ir_version` must equal [`IR_VERSION`], read from `ir/VERSION` at build
//!   time with `include_str!`. A different version is refused with
//!   [`IrError::VersionMismatch`].
//! - `validated_by` names the compiler that wrote the envelope. The runtime
//!   carries it through and does not act on it; `camdl diff` reports it.
//! - `model` is the compiled [`Model`].
//! - `docs` and `declared` are the documentation dictionary and the declared
//!   model. Both are outside `Model`, so neither the model hash nor a stored
//!   result's key covers them.

use std::collections::BTreeMap;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use crate::Model;
use crate::parameter::DocBlock;

/// The value of one `@tag` in the model's file-header `#'` block: a single
/// string when the tag appears once, or a list of strings in file order when
/// the tag is repeated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TagValue {
    /// The tag appeared once (`"base": "none"`).
    One(String),
    /// The tag appeared more than once, in file order (`"ref": ["A", "B"]`).
    Many(Vec<String>),
}

impl TagValue {
    /// Every value carried by this tag, in file order.
    pub fn as_slice(&self) -> &[String] {
        match self {
            TagValue::One(s) => std::slice::from_ref(s),
            TagValue::Many(vs) => vs.as_slice(),
        }
    }
}

/// The model's own `#'` documentation block (the file header): free-text
/// description paragraphs plus structured `@tag` metadata in file order.
///
/// Unlike a declaration [`DocBlock`] (whose tag vocabulary is closed to
/// `@symbol` and `@ref`), the model header's tag vocabulary is open: every
/// `@tag` line (including `@ref`) is parsed into `tags` keyed by tag name
/// without the leading `@`. Empty fields are omitted from serialization.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelDoc {
    /// Free-text description paragraphs (non-`@tag` lines).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Structured `@tag` entries in first-appearance file order, keyed by tag
    /// name without the leading `@`.
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub tags: IndexMap<String, TagValue>,
}

impl ModelDoc {
    pub fn is_empty(&self) -> bool {
        self.text.is_none() && self.tags.is_empty()
    }
}

fn model_doc_is_absent(doc: &Option<ModelDoc>) -> bool {
    doc.as_ref().is_none_or(ModelDoc::is_empty)
}

/// The model's `#'` documentation dictionary, carried at the envelope level:
/// presentation metadata outside `Model`, and so outside the model hash and
/// every stored result's key. Maps a base declaration name to its doc, by
/// category. Empty for an undocumented model. A downstream consumer (the fit
/// sidecar, a plot, a report) labels any output column by joining the column
/// name against this index.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelDocs {
    /// The model's own doc: the file-header `#'` block — what the model is,
    /// what it is fitted to, and its structured `@tag` metadata. Not a map,
    /// since there is one model. `None` when the file opens with no `#'` block.
    ///
    /// This answers "what is this model?" without opening the `.camdl`. It is
    /// envelope metadata, not a second `Model::description`, because
    /// `Model::description` enters the model hash: correcting it changes the
    /// model identity `camdl` prints and compares, and a description nobody
    /// dares correct is worse than none.
    #[serde(default, skip_serializing_if = "model_doc_is_absent")]
    pub model: Option<ModelDoc>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parameters: BTreeMap<String, DocBlock>,
    /// Model constants' docs (typed constant `let`s), keyed by name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub constants: BTreeMap<String, DocBlock>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub compartments: BTreeMap<String, DocBlock>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub transitions: BTreeMap<String, DocBlock>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub observations: BTreeMap<String, DocBlock>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub dimensions: BTreeMap<String, DocBlock>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub quantities: BTreeMap<String, DocBlock>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub noise: BTreeMap<String, DocBlock>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub reparameterizations: BTreeMap<String, DocBlock>,
}

impl ModelDocs {
    pub fn is_empty(&self) -> bool {
        model_doc_is_absent(&self.model)
            && self.parameters.is_empty()
            && self.constants.is_empty()
            && self.compartments.is_empty()
            && self.transitions.is_empty()
            && self.observations.is_empty()
            && self.dimensions.is_empty()
            && self.quantities.is_empty()
            && self.noise.is_empty()
            && self.reparameterizations.is_empty()
    }
}

/// IR schema version, baked at compile time from `ir/VERSION`.
/// `trim()`-ed at use sites because the file ends with a trailing newline.
pub const IR_VERSION: &str = include_str!("../../../../ir/VERSION");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IrEnvelope {
    /// IR schema version. Must match `IR_VERSION` (after trim).
    pub ir_version: String,
    /// Optional: validator that produced this IR. None when emitted
    /// from a hand-edited JSON or from Rust's `to_string_pretty`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validated_by: Option<String>,
    /// The actual model.
    pub model: Model,
    /// `#'` documentation dictionary (presentation metadata). Absent for an
    /// undocumented model; outside `Model`, so no model identity or stored key
    /// covers it.
    #[serde(default, skip_serializing_if = "ModelDocs::is_empty")]
    pub docs: ModelDocs,
    /// The declared model: the model as its author wrote it, before expansion.
    /// Written by the compiler from the same compile as `model`; like `docs`
    /// it sits outside `Model`, so no model identity or stored key covers it.
    ///
    /// Three states ([`declared::DeclaredSection`]): not recorded (an envelope
    /// written without the compiler), recorded, and recorded at a
    /// `schema_version` this build does not read. The last still loads and
    /// runs, since the section is not the model, and is written back as the
    /// text it was read from.
    ///
    /// The section is a self-contained document versioned by its own
    /// `schema_version`. A reader that wants only this section parses it with
    /// the `declared` crate from the raw JSON and does not need this type or
    /// a matching `ir_version`.
    #[serde(
        default = "declared::DeclaredSection::not_recorded",
        skip_serializing_if = "declared::DeclaredSection::is_not_recorded"
    )]
    pub declared: declared::DeclaredSection,
}

#[derive(Debug, thiserror::Error)]
pub enum IrError {
    #[error("IR version mismatch: this build expects {expected}, JSON declared {found}. \
             The IR is incompatible — rebuild OCaml side (`make build-ocaml`) and \
             re-emit any persisted IR JSON (`make update-golden`).")]
    VersionMismatch { expected: String, found: String },
    #[error("IR JSON parse error: {0}")]
    Parse(String),
}

impl IrEnvelope {
    /// Wraps a `Model` in an envelope at the current `IR_VERSION`, with empty
    /// `docs`. `validated_by` names the producer; a Rust caller building IR
    /// by hand (a test) passes `None`.
    ///
    /// `declared` has no default: a caller wrapping a model it read from a
    /// compiled envelope passes the section it read, and a caller wrapping a
    /// model it built by hand says `DeclaredSection::NotRecorded`. A model
    /// that was read, changed and is being written back goes through
    /// [`IrEnvelope::with_model`] instead, which carries `docs` too.
    pub fn wrap(
        model: Model,
        validated_by: Option<String>,
        declared: declared::DeclaredSection,
    ) -> Self {
        Self {
            ir_version: IR_VERSION.trim().to_string(),
            validated_by,
            model,
            docs: ModelDocs::default(),
            declared,
        }
    }

    /// This envelope with its model replaced: what a command writes after it
    /// read a compiled model and changed it (resolved an observation anchor,
    /// overrode the output schedule). `docs` and `declared` are carried
    /// through unchanged, because both describe the model as its author wrote
    /// it and neither is touched by such a change. `validated_by` is cleared:
    /// the compiler validated the model it wrote, not this one.
    pub fn with_model(self, model: Model) -> Self {
        Self { model, validated_by: None, ..self }
    }

    /// The model, after checking the envelope's version; refuses a different
    /// version with [`IrError::VersionMismatch`]. Discards `docs` (use
    /// [`crate::envelope_from_str`] when you need the documentation dictionary).
    pub fn into_model_checked(self) -> Result<Model, IrError> {
        let expected = IR_VERSION.trim();
        if self.ir_version != expected {
            return Err(IrError::VersionMismatch {
                expected: expected.to_string(),
                found:    self.ir_version,
            });
        }
        let mut model = self.model;
        // Restore the NaN horizon an unresolved anchor implies (JSON has no NaN
        // literal, so it travelled as `null`).
        model.restore_unresolved_horizons();
        Ok(model)
    }
}

#[cfg(test)]
mod doc_dict_tests {
    use super::*;
    use crate::parameter::DocBlock;

    #[test]
    fn model_docs_round_trips_and_omits_empty_categories() {
        let mut docs = ModelDocs::default();
        assert!(docs.is_empty());
        docs.parameters.insert(
            "beta".into(),
            DocBlock { text: Some("rate".into()), symbol: Some("β".into()), reference: None },
        );
        assert!(!docs.is_empty());
        // A generated quantity carries docs too, in the same DocBlock shape.
        docs.quantities.insert(
            "peak_prev".into(),
            DocBlock { text: Some("peak prevalence".into()), symbol: Some("π_max".into()), reference: None },
        );
        let json = serde_json::to_string(&docs).unwrap();
        // Only the populated categories appear (skip_serializing_if on each map).
        assert!(json.contains("parameters"), "{json}");
        assert!(json.contains("quantities"), "{json}");
        assert!(!json.contains("compartments"), "{json}");
        // The model's own slot is absent, not an empty block, when undocumented.
        assert!(!json.contains("\"model\""), "{json}");
        let back: ModelDocs = serde_json::from_str(&json).unwrap();
        assert_eq!(docs, back);
    }

    /// The model's own `#'` block: free-text description plus structured `@tag`
    /// metadata (single values and repeated lists) in file order.
    #[test]
    fn model_docs_carry_the_models_own_doc_block() {
        let mut docs = ModelDocs::default();
        assert!(docs.is_empty(), "a default dictionary documents nothing");
        let mut tags = IndexMap::new();
        tags.insert("family".into(), TagValue::One("he2010".into()));
        tags.insert("base".into(), TagValue::One("none".into()));
        tags.insert("adds".into(), TagValue::One("nothing".into()));
        tags.insert("changes".into(), TagValue::One("nothing".into()));
        tags.insert(
            "features".into(),
            TagValue::One("term_forcing cohort_entry imports mixing_exponent gamma_noise".into()),
        );
        tags.insert(
            "ref".into(),
            TagValue::Many(vec![
                "He, Ionides & King 2010, J R Soc Interface 7:271-283, doi:10.1098/rsif.2009.0151"
                    .into(),
                "Bjørnstad, Finkenstädt & Grenfell 2002".into(),
            ]),
        );
        tags.insert("report".into(), TagValue::One("site/modeling/he2010.qmd".into()));
        docs.model = Some(ModelDoc {
            text: Some("London measles SEIR with term-time forcing.".into()),
            tags,
        });
        // A model doc alone makes the dictionary non-empty, so the envelope
        // serializes `docs` for a model that documents only itself.
        assert!(!docs.is_empty());
        let json = serde_json::to_string(&docs).unwrap();
        assert!(json.contains("\"model\""), "{json}");
        assert!(json.contains("\"tags\""), "{json}");
        assert!(!json.contains("parameters"), "{json}");
        let back: ModelDocs = serde_json::from_str(&json).unwrap();
        assert_eq!(docs, back);
        let back_keys: Vec<&str> =
            back.model.as_ref().unwrap().tags.keys().map(String::as_str).collect();
        assert_eq!(
            back_keys,
            vec!["family", "base", "adds", "changes", "features", "ref", "report"],
            "tag key order must survive JSON round-trip"
        );
    }

    /// The cross-language contract, on a committed golden the OCaml compiler
    /// actually emitted: `ocaml/golden/sir_basic.camdl` opens with a `#'` header
    /// block, so its golden IR must carry `docs.model` and Rust must read its
    /// prose and structured tags in file order.
    #[test]
    fn the_ocaml_compiler_emits_the_model_doc_under_the_key_rust_reads() {
        let json = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../ocaml/golden/sir_basic.ir.json"
        ))
        .expect("read the sir_basic golden");
        let env: IrEnvelope = serde_json::from_str(&json).expect("parse the golden envelope");
        let doc = env.docs.model.expect("sir_basic's header block reached docs.model");
        let text = doc.text.expect("the header block carries prose");
        assert!(
            text.contains("susceptible individuals become infectious"),
            "prose survived the compile: {text:?}"
        );
        assert!(!text.contains("@base"), "tags are split out of prose: {text:?}");
        let tag_keys: Vec<&str> = doc.tags.keys().map(String::as_str).collect();
        assert_eq!(tag_keys, vec!["base", "adds", "changes", "ref"]);
        assert_eq!(doc.tags.get("base"), Some(&TagValue::One("none — root model".into())));
        assert_eq!(doc.tags.get("adds"), Some(&TagValue::One("nothing".into())));
        assert_eq!(doc.tags.get("changes"), Some(&TagValue::One("nothing".into())));
        assert_eq!(
            doc.tags.get("ref"),
            Some(&TagValue::One("Kermack and McKendrick 1927".into()))
        );
        // The parameter docs of the same model are untouched by the model slot.
        assert!(env.docs.parameters.contains_key("beta"));
    }

    /// A model-level doc is read off the envelope and leaves the model alone.
    /// Run on a real committed model (`ir/golden/sir_basic.ir.json`) rather
    /// than a stub, so it covers every field a model actually carries. The
    /// run-identity half of the claim — that the hash does not move — is
    /// asserted in `model_hash`'s tests, beside `model_ir_hash`.
    #[test]
    fn a_model_doc_parses_off_a_real_envelope_without_touching_the_model() {
        let plain = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../ir/golden/sir_basic.ir.json"
        ))
        .expect("read sir_basic.ir.json");
        // Splice a model-level doc into the envelope, leaving `model` untouched.
        let documented = plain.replacen(
            "\"model\":",
            "\"docs\":{\"model\":{\"text\":\"what this model is\"}},\"model\":",
            1,
        );
        assert_ne!(plain, documented, "the splice must actually change the JSON");
        let a: IrEnvelope = serde_json::from_str(&plain).expect("parse plain");
        let b: IrEnvelope = serde_json::from_str(&documented).expect("parse documented");
        assert!(a.docs.model.is_none());
        assert_eq!(
            b.docs.model.and_then(|d| d.text).as_deref(),
            Some("what this model is"),
            "the doc parsed off the envelope"
        );
        assert_eq!(a.model, b.model, "the model itself is untouched");
    }
}
