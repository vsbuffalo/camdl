//! `camdl diff` over compiled models that use typed dimensions, level tables,
//! `advance(D)` and `where` guards on them:
//! 1. Each construct is recorded as written, with no unresolved name (W203),
//!    and a change to it is reported at its own field.
//! 2. Adding or changing an `order_by` that leaves the level order as it was
//!    keeps the model hash and is still reported.

use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    Path::new(&manifest).join("../../..").canonicalize().unwrap()
}

fn camdlc_bin() -> PathBuf {
    let p = repo_root().join("ocaml/_build/default/bin/camdlc.exe");
    assert!(p.exists(), "branch-built camdlc.exe missing at {}", p.display());
    p
}

fn camdl_bin() -> PathBuf {
    let p = repo_root().join("rust/target/release/camdl");
    assert!(p.exists(), "branch-built camdl missing at {}", p.display());
    p
}

fn tempdir(tag: &str) -> PathBuf {
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!("camdl_declared_{}_{}_{}", tag, std::process::id(), ns));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn compile_ir_checked(dir: &Path, name: &str, src: &str) -> (PathBuf, String) {
    let camdl_path = dir.join(format!("{name}.camdl"));
    let ir_path = dir.join(format!("{name}.ir.json"));
    std::fs::write(&camdl_path, src).unwrap();
    let out = Command::new(camdlc_bin())
        .args([camdl_path.to_str().unwrap(), "-o", ir_path.to_str().unwrap()])
        .output()
        .expect("run camdlc");
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(
        out.status.success(),
        "camdlc failed for {name}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        stderr
    );
    (ir_path, stderr)
}

fn run_diff(a: &Path, b: &Path) -> (i32, String, String) {
    let out = Command::new(camdl_bin())
        .env_remove("CLICOLOR_FORCE")
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .args(["diff", a.to_str().unwrap(), b.to_str().unwrap()])
        .output()
        .expect("run camdl diff");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).to_string(),
        String::from_utf8_lossy(&out.stderr).to_string(),
    )
}

fn declared_json(ir_path: &Path) -> serde_json::Value {
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(ir_path).unwrap()).unwrap();
    v["declared"].clone()
}

fn model_hash(ir_path: &Path) -> String {
    let raw = std::fs::read_to_string(ir_path).unwrap();
    let m = ir::from_str(&raw).expect("parse IR");
    ir::model_hash::model_ir_hash(&m).to_hex()
}

#[test]
fn each_construct_is_recorded_and_its_change_reported() {
    let dir = tempdir("typed_dimensions");
    std::fs::write(dir.join("coh.tsv"), "coh\tk1\tk2\nc0\t1\t10\nc1\t2\t20\n").unwrap();

    // 1. order_by: different order_by columns yielding identical level order
    //    -> identical model_ir_hash, and camdl diff reports the order_by.
    let ob_a = r#"
time_unit = 'days
dimensions { coh = read("coh.tsv", column = "coh", order_by = "k1") }
compartments { S }
stratify(by = coh)
init { S[c in coh] = 10 }
simulate { from = 0 'days  to = 1 'days }
"#;
    let ob_b = ob_a.replace("order_by = \"k1\"", "order_by = \"k2\"");
    let (ir_ob_a, err_ob_a) = compile_ir_checked(&dir, "ob_a", ob_a);
    let (ir_ob_b, _) = compile_ir_checked(&dir, "ob_b", &ob_b);
    assert!(!err_ob_a.contains("W203"), "unexpected W203: {err_ob_a}");
    assert_eq!(
        declared_json(&ir_ob_a)["dimensions"][0]["source"]["read"]["order_by"],
        "k1"
    );
    assert_eq!(
        model_hash(&ir_ob_a),
        model_hash(&ir_ob_b),
        "order_by columns yielding same level order must preserve model_ir_hash"
    );
    let (rc_ob, out_ob, _) = run_diff(&ir_ob_a, &ir_ob_b);
    assert_eq!(rc_ob, 1, "camdl diff must report order_by change; stdout:\n{out_ob}");
    assert!(
        out_ob.contains("order_by"),
        "diff should pinpoint source.read.order_by:\n{out_ob}"
    );

    // 2. advance(D): serialized as dedicated Action::Advance { dim }, never Transfer
    let adv_a = r#"
time_unit = 'days
dimensions { age = [a0, a1]  risk = [r0, r1] }
compartments { S }
stratify(by = age)
stratify(by = risk)
events { ev : advance(age) at [1 'days] }
init { S[a in age, r in risk] = 10 }
simulate { from = 0 'days  to = 2 'days }
"#;
    let adv_b = adv_a.replace("advance(age)", "advance(risk)");
    let (ir_adv_a, err_adv_a) = compile_ir_checked(&dir, "adv_a", adv_a);
    let (ir_adv_b, _) = compile_ir_checked(&dir, "adv_b", &adv_b);
    assert!(!err_adv_a.contains("W203"), "unexpected W203: {err_adv_a}");
    let decl_adv_a = declared_json(&ir_adv_a);
    assert_eq!(
        decl_adv_a["events"][0]["actions"][0],
        serde_json::json!({"advance": {"dim": "age"}})
    );
    let (rc_adv, out_adv, _) = run_diff(&ir_adv_a, &ir_adv_b);
    assert_eq!(rc_adv, 1);
    assert!(
        out_adv.contains("advance.dim"),
        "diff should report actions[0].advance.dim:\n{out_adv}"
    );

    // 3. level(D) tables: TableKind::Level { dim } (no "real" placeholder),
    //    inline cells tagged KLevel (no W203), and the diff tells level(contact) from level(risk).
    let lv_a = r#"
time_unit = 'days
dimensions {
  coh = [k0, k1]
  contact = [child, adult]
  risk = [child, adult]
}
compartments { S, I }
stratify(by = coh)
parameters { beta : rate in [0.01, 1.0] }
tables {
  m[coh] : level(contact) = [child, adult]
}
transitions { inf[c in coh] : S[c] --> I[c] @ beta * S[c] }
init { S[c in coh] = 100  I[c in coh] = 1 }
simulate { from = 0 'days  to = 2 'days }
"#;
    let lv_b = lv_a.replace("level(contact)", "level(risk)");
    let (ir_lv_a, err_lv_a) = compile_ir_checked(&dir, "lv_a", lv_a);
    let (ir_lv_b, err_lv_b) = compile_ir_checked(&dir, "lv_b", &lv_b);
    assert!(!err_lv_a.contains("W203"), "level(D) cells must not fire W203: {err_lv_a}");
    assert!(!err_lv_b.contains("W203"), "level(D) cells must not fire W203: {err_lv_b}");
    let decl_lv_a = declared_json(&ir_lv_a);
    assert_eq!(
        decl_lv_a["tables"][0]["kind"],
        serde_json::json!({"level": {"dim": "contact"}})
    );
    assert_eq!(
        decl_lv_a["tables"][0]["value"]["tree"]["list"]["items"][0]["ident"]["name"]["kind"],
        "level"
    );
    assert_eq!(
        model_hash(&ir_lv_a),
        model_hash(&ir_lv_b),
        "unused level(D) output dim metadata difference preserves compiled numerical model_ir_hash"
    );
    let (rc_lv, out_lv, _) = run_diff(&ir_lv_a, &ir_lv_b);
    assert_eq!(rc_lv, 1, "camdl diff must distinguish level(contact) vs level(risk):\n{out_lv}");
    assert!(
        out_lv.contains("kind.level.dim") && !out_lv.contains("unresolved"),
        "diff must report kind.level.dim without unresolved warnings:\n{out_lv}"
    );

    // 4. Generalized guards (GCmp): nested level-table lookup + named axes + name references.
    let grd_a = r#"
time_unit = 'days
dimensions {
  coh = [k0, k1]
  mid = [m0, m1]
  grp = [child, adult]
}
compartments { S, I }
stratify(by = coh)
parameters { beta : rate in [0.01, 1.0] }
tables {
  to_mid[c: coh] : level(mid) = [m0, m1]
  to_grp[m: mid] : level(grp) = [child, adult]
}
transitions {
  inf[c in coh] : S[c] --> I[c] @ beta * S[c] where to_grp[m = to_mid[c = c]] == child
}
init { S[c in coh] = 100  I[c in coh] = 1 }
simulate { from = 0 'days  to = 2 'days }
"#;
    let grd_b = grd_a.replace("== child", "== adult");
    let (ir_grd_a, err_grd_a) = compile_ir_checked(&dir, "grd_a", grd_a);
    let (ir_grd_b, _) = compile_ir_checked(&dir, "grd_b", &grd_b);
    assert!(!err_grd_a.contains("W203"), "nested GCmp must not fire W203: {err_grd_a}");
    let decl_grd_a = declared_json(&ir_grd_a);
    let g_cmp = &decl_grd_a["transitions"][0]["guard"]["cmp"];
    assert_eq!(g_cmp["lhs"]["index"]["name"], serde_json::json!({"name": "to_grp", "kind": "table"}));
    assert_eq!(g_cmp["lhs"]["index"]["indices"][0]["named"]["dim"], "m");
    assert_eq!(
        g_cmp["lhs"]["index"]["indices"][0]["named"]["value"]["index"]["name"],
        serde_json::json!({"name": "to_mid", "kind": "table"})
    );
    assert_eq!(g_cmp["rhs"]["ident"]["name"], serde_json::json!({"name": "child", "kind": "level"}));
    let (rc_grd, out_grd, _) = run_diff(&ir_grd_a, &ir_grd_b);
    assert_eq!(rc_grd, 1);
    assert!(out_grd.contains("guard.cmp.rhs"), "diff must report guard.cmp.rhs:\n{out_grd}");

    // 5. A dimension read without `order_by` against one read with it: the
    //    compiled model is the same and the dimension is the one row reported.
    let plain_src = r#"
time_unit = 'days
dimensions { coh = read("coh.tsv", column = "coh") }
compartments { S }
stratify(by = coh)
init { S[c in coh] = 10 }
simulate { from = 0 'days  to = 1 'days }
"#;
    let (ir_plain, _) = compile_ir_checked(&dir, "plain", plain_src);
    assert_eq!(model_hash(&ir_plain), model_hash(&ir_ob_a));
    let (rc_cross, out_cross, _) = run_diff(&ir_plain, &ir_ob_a);
    assert_eq!(rc_cross, 1);
    assert!(
        out_cross.contains("dimension coh") && !out_cross.contains("schema_version"),
        "the diff must report the dimension and nothing of the format:\n{out_cross}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
