//! `camdl diff` over compiled models that use typed dimensions, level tables,
//! `advance(D)` and `where` guards: the declared section records each construct
//! as written, with every name resolved (no W203), and a change to one is
//! reported at its own field, also when the numerical model stays the same.

mod compiled_model;
mod sim_store_cells;

use compiled_model::{camdl, compile_reporting, model_hash};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn compile(dir: &Path, name: &str, src: &str) -> PathBuf {
    let (ir, reported) = compile_reporting(dir, name, src);
    assert!(!reported.contains("W203"), "{name}: a name is unresolved:\n{reported}");
    ir
}

fn declared(ir: &Path) -> Value {
    sim_store_cells::read_json(ir)["declared"].clone()
}

/// The report of `camdl diff` on two models it must find different.
fn report(a: &Path, b: &Path) -> String {
    let out = camdl(&["diff".as_ref(), a.as_os_str(), b.as_os_str()]);
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert_eq!(out.status.code(), Some(1), "`camdl diff` found no difference:\n{text}");
    text
}

fn assert_reports(a: &Path, b: &Path, field: &str) {
    let text = report(a, b);
    assert!(text.contains(field) && !text.contains("unresolved"), "no `{field}` in:\n{text}");
}

#[test]
fn an_order_key_that_leaves_the_levels_alone() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    std::fs::write(path.join("coh.tsv"), "coh\tk1\tk2\nc0\t1\t10\nc1\t2\t20\n").unwrap();
    let model = |name: &str, order_by: &str| {
        let src = format!(
            r#"
time_unit = 'days
dimensions {{ coh = read("coh.tsv", column = "coh"{order_by}) }}
compartments {{ S }}
stratify(by = coh)
init {{ S[c in coh] = 10 }}
simulate {{ from = 0 'days  to = 1 'days }}
"#
        );
        compile(path, name, &src)
    };
    let k1 = model("k1", ", order_by = \"k1\"");
    let k2 = model("k2", ", order_by = \"k2\"");
    let unordered = model("unordered", "");
    assert_eq!(declared(&k1)["dimensions"][0]["source"]["read"]["order_by"], "k1");
    assert_eq!(model_hash(&k1), model_hash(&k2));
    assert_reports(&k1, &k2, "order_by");

    // With and without a key, the dimension is the only row reported.
    assert_eq!(model_hash(&unordered), model_hash(&k1));
    let text = report(&unordered, &k1);
    assert!(text.contains("dimension coh") && !text.contains("schema_version"), "{text}");
}

#[test]
fn the_dimension_of_an_advancement() {
    let dir = tempfile::tempdir().unwrap();
    let model = |dim: &str| {
        let src = format!(
            r#"
time_unit = 'days
dimensions {{ age = [a0, a1]  risk = [r0, r1] }}
compartments {{ S }}
stratify(by = age)
stratify(by = risk)
events {{ ev : advance({dim}) at [1 'days] }}
init {{ S[a in age, r in risk] = 10 }}
simulate {{ from = 0 'days  to = 2 'days }}
"#
        );
        compile(dir.path(), dim, &src)
    };
    let (age, risk) = (model("age"), model("risk"));
    assert_eq!(declared(&age)["events"][0]["actions"], json!([{"advance": {"dim": "age"}}]));
    assert_reports(&age, &risk, "advance.dim");
}

#[test]
fn the_output_dimension_of_a_level_table() {
    let dir = tempfile::tempdir().unwrap();
    let model = |output: &str| {
        let src = format!(
            r#"
time_unit = 'days
dimensions {{ coh = [k0, k1]  contact = [child, adult]  risk = [child, adult] }}
compartments {{ S, I }}
stratify(by = coh)
parameters {{ beta : rate in [0.01, 1.0] }}
tables {{ m[coh] : level({output}) = [child, adult] }}
transitions {{ inf[c in coh] : S[c] --> I[c] @ beta * S[c] }}
init {{ S[c in coh] = 100  I[c in coh] = 1 }}
simulate {{ from = 0 'days  to = 2 'days }}
"#
        );
        compile(dir.path(), output, &src)
    };
    let (contact, risk) = (model("contact"), model("risk"));
    let table = &declared(&contact)["tables"][0];
    assert_eq!(table["kind"], json!({"level": {"dim": "contact"}}));
    assert_eq!(table["value"]["tree"]["list"]["items"][0]["ident"]["name"]["kind"], "level");
    // Nothing reads the table, so the numerical model does not depend on it.
    assert_eq!(model_hash(&contact), model_hash(&risk));
    assert_reports(&contact, &risk, "kind.level.dim");
}

#[test]
fn the_operands_of_a_guard() {
    let dir = tempfile::tempdir().unwrap();
    let model = |group: &str| {
        let src = format!(
            r#"
time_unit = 'days
dimensions {{ coh = [k0, k1]  mid = [m0, m1]  grp = [child, adult] }}
compartments {{ S, I }}
stratify(by = coh)
parameters {{ beta : rate in [0.01, 1.0] }}
tables {{
  to_mid[c: coh] : level(mid) = [m0, m1]
  to_grp[m: mid] : level(grp) = [child, adult]
}}
transitions {{
  inf[c in coh] : S[c] --> I[c] @ beta * S[c] where to_grp[m = to_mid[c = c]] == {group}
}}
init {{ S[c in coh] = 100  I[c in coh] = 1 }}
simulate {{ from = 0 'days  to = 2 'days }}
"#
        );
        compile(dir.path(), group, &src)
    };
    let (child, adult) = (model("child"), model("adult"));
    let recorded = declared(&child);
    let cmp = &recorded["transitions"][0]["guard"]["cmp"];
    let index = &cmp["lhs"]["index"];
    assert_eq!(index["name"], json!({"name": "to_grp", "kind": "table"}));
    assert_eq!(index["indices"][0]["named"]["dim"], "m");
    assert_eq!(
        index["indices"][0]["named"]["value"]["index"]["name"],
        json!({"name": "to_mid", "kind": "table"})
    );
    assert_eq!(cmp["rhs"]["ident"]["name"], json!({"name": "child", "kind": "level"}));
    assert_reports(&child, &adult, "guard.cmp.rhs");
}
