//! Documents of schema version 1 read into the current form.
//!
//! Source: `fixtures/v1/*.json`, the `declared` members of three compiled
//! models exactly as the compiler wrote them at version 1, each model with a
//! `where` guard. Their sources are `ocaml/golden/<name>.camdl`, and the
//! committed `ocaml/golden/<name>.ir.json` is the same source compiled at the
//! current version, so the two must read as one value. A golden whose source
//! changes needs another model here.
//!
//! The forms those three do not contain are written out by hand below, on one
//! of the documents.

use std::path::Path;

use declared::{
    DeclaredError, DeclaredModel, ExprTree, Guard, IndexItem, NameKind, NameRef, RelOp, SCHEMA_VERSION,
};
use serde_json::{json, Value};

const PUBLISHED: [(&str, &str); 3] = [
    // A cell comparison and an inequality joined by `and`, in the `sum` of a rate.
    ("sir_spatial_where", include_str!("fixtures/v1/sir_spatial_where.json")),
    // A cell comparison on a transition.
    ("sir_shared_noise", include_str!("fixtures/v1/sir_shared_noise.json")),
    // An inequality on a transition.
    ("seir_defines_adj", include_str!("fixtures/v1/seir_defines_adj.json")),
];

fn golden_section(name: &str) -> String {
    section(&format!("ocaml/golden/{name}.ir.json"))
}

/// The `declared` member of a compiled model, by its path in the repository.
fn section(path: &str) -> String {
    #[derive(serde::Deserialize)]
    struct OnlyDeclared {
        declared: Box<serde_json::value::RawValue>,
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").join(path);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str::<OnlyDeclared>(&text).expect("an envelope with a declared member").declared.get().to_string()
}

#[test]
fn a_published_document_reads_as_its_recompilation_does() {
    for (name, text) in PUBLISHED {
        assert!(text.starts_with("{\"schema_version\":1,"), "{name}: the fixture is a version 1 document");
        let old = DeclaredModel::from_json_str(text).unwrap_or_else(|e| panic!("{name}: {e}"));
        let new = DeclaredModel::from_json_str(&golden_section(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(!old.transitions.is_empty(), "{name}: the document has transitions");
        assert_eq!(old, new, "{name}");
    }
}

/// The compiled models that the simulator's constant-folding tests keep hold
/// version 1 sections. No make target regenerates them.
#[test]
fn the_simulator_fixtures_of_version_1_read() {
    for name in [
        "fold_empty_patch_folded",
        "fold_empty_patch_unfolded",
        "fold_empty_patch_coupled_folded",
        "fold_empty_patch_coupled_unfolded",
        "sparse_coupling_ab_div_folded",
        "sparse_coupling_ab_div_unfolded",
    ] {
        let text = section(&format!("rust/crates/sim/tests/fixtures/{name}.ir.json"));
        assert!(text.starts_with("{\"schema_version\":1,"), "{name}: {text:.40}");
        let model = DeclaredModel::from_json_str(&text).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(!model.transitions.is_empty(), "{name}: the document has transitions");
    }
}

#[test]
fn a_document_read_at_version_1_is_written_at_the_current_version() {
    for (name, text) in PUBLISHED {
        let model = DeclaredModel::from_json_str(text).expect("reads");
        let written = serde_json::to_string(&model).expect("serializes");
        assert!(written.starts_with(&format!("{{\"schema_version\":{SCHEMA_VERSION},")), "{name}: {written:.40}");
        assert_eq!(DeclaredModel::from_json_str(&written).expect("reads back"), model, "{name}");
    }
}

/// `seir_defines_adj` as JSON: a transition indexed by `p` and `q` over the
/// dimension `patch`, whose levels are `north`, `south` and `east`.
fn document() -> Value {
    serde_json::from_str(PUBLISHED[2].1).expect("the fixture is JSON")
}

fn guarded_transition(document: &mut Value) -> &mut Value {
    document["transitions"]
        .as_array_mut()
        .expect("transitions")
        .iter_mut()
        .find(|t| !t["guard"].is_null())
        .expect("a guarded transition")
}

fn read(document: &Value) -> Result<DeclaredModel, DeclaredError> {
    DeclaredModel::from_json_str(&document.to_string())
}

fn read_guard(guard: Value) -> Guard {
    let mut doc = document();
    guarded_transition(&mut doc)["guard"] = guard;
    let model = read(&doc).expect("a version 1 document");
    model.transitions.into_iter().find_map(|t| t.guard).expect("the guard")
}

fn ident(name: &str, kind: NameKind) -> ExprTree {
    ExprTree::Ident { name: NameRef { name: name.to_string(), kind } }
}

fn cmp(lhs: ExprTree, op: RelOp, rhs: ExprTree) -> Guard {
    Guard::Cmp { lhs: Box::new(lhs), op, rhs: Box::new(rhs) }
}

fn cell(table: &str, indices: Vec<ExprTree>) -> ExprTree {
    ExprTree::Index {
        name: NameRef { name: table.to_string(), kind: NameKind::Table },
        indices: indices.into_iter().map(|value| IndexItem::Positional { value }).collect(),
    }
}

#[test]
fn every_version_1_guard_becomes_a_comparison_of_name_references() {
    let p = || ident("p", NameKind::IndexVar);
    let q = || ident("q", NameKind::IndexVar);
    let north = || ident("north", NameKind::Level);

    assert_eq!(read_guard(json!({"eq": {"lhs": "p", "rhs": "north"}})), cmp(p(), RelOp::Eq, north()));
    assert_eq!(read_guard(json!({"neq": {"lhs": "p", "rhs": "q"}})), cmp(p(), RelOp::Ne, q()));

    for (word, op) in [
        ("lt", RelOp::Lt),
        ("le", RelOp::Le),
        ("gt", RelOp::Gt),
        ("ge", RelOp::Ge),
        ("eq", RelOp::Eq),
        ("ne", RelOp::Ne),
    ] {
        let guard = read_guard(json!({"table": {
            "table": "adj", "indices": ["p", "north"], "op": word, "operand": {"num": {"value": 0.5}}
        }}));
        assert_eq!(guard, cmp(cell("adj", vec![p(), north()]), op, ExprTree::Const { value: 0.5 }), "{word}");
    }

    // A threshold that is a name the document does not declare as a level.
    let guard = read_guard(json!({"table": {
        "table": "adj", "indices": ["p", "q"], "op": "lt", "operand": {"name": {"name": "radius"}}
    }}));
    assert_eq!(guard, cmp(cell("adj", vec![p(), q()]), RelOp::Lt, ident("radius", NameKind::Unresolved)));

    let one = json!({"eq": {"lhs": "p", "rhs": "north"}});
    let two = json!({"neq": {"lhs": "p", "rhs": "q"}});
    assert_eq!(
        read_guard(json!({"or": {"lhs": one, "rhs": {"and": {"lhs": two, "rhs": one}}}})),
        Guard::Or {
            lhs: Box::new(cmp(p(), RelOp::Eq, north())),
            rhs: Box::new(Guard::And {
                lhs: Box::new(cmp(p(), RelOp::Ne, q())),
                rhs: Box::new(cmp(p(), RelOp::Eq, north())),
            }),
        }
    );
}

/// An index variable is one only inside the declaration or `sum` that binds
/// it, and it hides a level of the same name there.
#[test]
fn a_name_in_a_guard_is_resolved_where_the_guard_sits() {
    let guard = json!({"eq": {"lhs": "north", "rhs": "p"}});
    let mut doc = document();
    guarded_transition(&mut doc)["guard"] = guard.clone();
    let action = json!({"set": {"compartment": "S", "indices": [], "value":
        {"tree": {"const": {"value": 1.0}}, "katex": "1", "katex_loss": [], "reads": []}}});
    let time = json!({"tree": {"const": {"value": 1.0}}, "katex": "1", "katex_loss": [], "reads": []});
    doc["interventions"] = json!([{
        "name": "binds_north", "indices": [{"in": {"var": "north", "dim": "patch"}}], "actions": [action],
        "schedule": {"at_times": {"times": [time]}}, "guard": guard, "source_text": null
    }]);
    doc["reactive_interventions"] = json!([{
        "name": "binds_pairs",
        "indices": [{"consecutive": {"var": "p", "var_next": "north", "dim": "patch"}}],
        "when": {"atom": {"value": time}}, "after": null, "once": null, "cooldown": null,
        "action": action, "guard": guard, "source_text": null
    }]);
    let model = read(&doc).expect("a version 1 document");

    let expected = |north, p| Some(cmp(ident("north", north), RelOp::Eq, ident("p", p)));
    let transition = model.transitions.iter().find(|t| t.guard.is_some()).expect("the transition");
    assert_eq!(transition.guard, expected(NameKind::Level, NameKind::IndexVar));
    assert_eq!(model.interventions[0].guard, expected(NameKind::IndexVar, NameKind::Unresolved));
    assert_eq!(model.reactive_interventions[0].guard, expected(NameKind::IndexVar, NameKind::IndexVar));
}

fn malformed(document: &Value) -> String {
    match read(document) {
        Err(DeclaredError::Malformed(why)) => why,
        other => panic!("expected a malformed document, got {other:?}"),
    }
}

#[test]
fn a_malformed_version_1_document_is_refused_with_the_reason() {
    let with_guard = |guard: Value| {
        let mut doc = document();
        guarded_transition(&mut doc)["guard"] = guard;
        malformed(&doc)
    };
    let name = json!({"ident": {"name": {"name": "p", "kind": "index_var"}}});
    let why = with_guard(json!({"cmp": {"lhs": name, "op": "eq", "rhs": name}}));
    assert!(why.contains("unknown variant `cmp`"), "{why}");
    let why = with_guard(json!({"eq": {"lhs": "p", "rhs": 3}}));
    assert!(why.contains("invalid type: integer `3`, expected a string"), "{why}");
    let why = with_guard(json!({"eq": {"lhs": "p", "rhs": "q", "note": "x"}}));
    assert!(why.contains("unknown field `note`"), "{why}");
    let why = with_guard(json!({"eq": {"lhs": "p"}}));
    assert!(why.contains("missing field `rhs`"), "{why}");

    let mut doc = document();
    doc["not_a_member"] = json!(true);
    let why = malformed(&doc);
    assert!(why.contains("unknown field `not_a_member`"), "{why}");
    let mut doc = document();
    doc["dimensions"] = json!("patch");
    let why = malformed(&doc);
    assert!(why.contains("invalid type: string \"patch\", expected a sequence"), "{why}");
    let why = malformed(&json!([1]));
    assert!(why.contains("invalid type: sequence"), "{why}");
}

/// The `order_by` of a dimension, a `level(D)` table and an `advance(D)` action
/// are read from a document labelled 1 as they are from a current one.
#[test]
fn a_construct_spelled_alike_in_every_version_is_kept() {
    let mut doc = document();
    doc["dimensions"].as_array_mut().expect("dimensions").push(json!({
        "name": "cohort", "source": {"read": {"path": "c.tsv", "column": "c", "order_by": "k"}},
        "levels": ["c0", "c1"], "source_text": null
    }));
    doc["tables"][0]["kind"] = json!({"level": {"dim": "cohort"}});
    let time = json!({"tree": {"const": {"value": 1.0}}, "katex": "1", "katex_loss": [], "reads": []});
    doc["events"] = json!([{
        "name": "birthday", "indices": [], "actions": [{"advance": {"dim": "cohort"}}],
        "schedule": {"at_times": {"times": [time]}}, "guard": null, "source_text": null
    }]);
    let written = serde_json::to_value(read(&doc).expect("reads")).expect("serializes");
    for member in ["dimensions", "tables", "events"] {
        assert_eq!(written[member], doc[member], "{member}");
    }
}
